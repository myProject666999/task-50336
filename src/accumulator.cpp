// 逐批累积器：按通道统计 f16 激活值的 min/max/NaN/inf，可合并、与顺序无关。
#include "qstat/qstat.h"

#include <algorithm>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace qstat {

uint16_t order_key(uint16_t bits);
uint16_t key_to_bits(uint16_t key);

namespace detail {

constexpr uint16_t kMinKeySentinel = 0xFC00u;  // +inf 的有序键
constexpr uint16_t kMaxKeySentinel = 0x03FFu;  // -inf 的有序键
constexpr size_t kChunkRows = 16384;           // uint16 NaN 计数每块上限

inline bool is_nan_bits(uint16_t b) { return f16_is_nan(b); }

// ------------------------- 对齐缓冲 -------------------------
template <class T>
class AlignedBuffer {
public:
    AlignedBuffer() = default;
    ~AlignedBuffer() {
        if (p_) std::free(p_);
    }
    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    void resize(size_t n) {
        if (n <= n_) {
            n_used_ = n;
            return;
        }
        std::free(p_);
        const size_t bytes = ((n * sizeof(T)) + 63) / 64 * 64;
        p_ = static_cast<T*>(std::aligned_alloc(64, bytes));
        n_ = n;
        n_used_ = n;
    }
    T* data() { return p_; }
    const T* data() const { return p_; }
    size_t capacity() const { return n_; }
    T& operator[](size_t i) { return p_[i]; }
    const T& operator[](size_t i) const { return p_[i]; }

private:
    T* p_ = nullptr;
    size_t n_ = 0;
    size_t n_used_ = 0;
};

// 每个工作线程的本地统计。只使用 [0, count)。
struct LocalImpl {
    AlignedBuffer<uint16_t> mn;   // 有序键
    AlignedBuffer<uint16_t> mx;   // 有序键
    AlignedBuffer<uint16_t> cnt;  // uint16 NaN 计数（每块刷新）
    AlignedBuffer<uint16_t> inf;  // 0xFFFF 表示见过 inf
    AlignedBuffer<uint64_t> nan;  // 64 位 NaN 计数
    AlignedBuffer<uint8_t> inf_flag;
    size_t offset = 0;  // 起始通道
    size_t count = 0;   // 负责的通道数

    void init_capacity(size_t n) {
        if (mn.capacity() < n) {
            mn.resize(n);
            mx.resize(n);
            cnt.resize(n);
            inf.resize(n);
            nan.resize(n);
            inf_flag.resize(n);
        }
    }
    void reset(size_t off, size_t n) {
        offset = off;
        count = n;
        std::fill(mn.data(), mn.data() + n, kMinKeySentinel);
        std::fill(mx.data(), mx.data() + n, kMaxKeySentinel);
        std::fill_n(cnt.data(), n, uint16_t(0));
        std::fill_n(inf.data(), n, uint16_t(0));
        std::fill_n(nan.data(), n, uint64_t(0));
        std::fill_n(inf_flag.data(), n, uint8_t(0));
    }
    void flush_counts() {
        for (size_t i = 0; i < count; ++i) {
            nan[i] += cnt[i];
            cnt[i] = 0;
            if (inf[i]) inf_flag[i] = 1;
        }
    }
};

struct Local {
    LocalImpl impl;
};

// 扫描矩形 rows × 列 [0,count)，行跨度 stride。结果累加进本地数组。
// 行主序 + 4 行展开：对每条 16 元素 AVX2 寄存器，一次处理连续 4 行，
// 先在寄存器内跨 4 行归约再写回，使每元素的状态内存流量摊薄为 1/4；
// 4 路顺序流对预取友好。列尾（n % 16）走标量循环。
void scan_rect(const uint16_t* base, size_t rows, size_t stride, LocalImpl& L) {
    const size_t n = L.count;
    uint16_t* mn = L.mn.data();
    uint16_t* mx = L.mx.data();
    uint16_t* cnt = L.cnt.data();
    uint16_t* inf = L.inf.data();

    size_t r_done = 0;
    while (r_done < rows) {
        const size_t nr = std::min(kChunkRows, rows - r_done);
        const uint16_t* r0 = base + r_done * stride;
        r_done += nr;

#if defined(__AVX2__)
        const __m256i v_signbit = _mm256_set1_epi16(static_cast<short>(0x8000));
        const __m256i v_low15 = _mm256_set1_epi16(0x7FFF);
        const __m256i v_exp = _mm256_set1_epi16(0x7C00);
        const __m256i v_mant = _mm256_set1_epi16(0x03FF);
        const __m256i v_zero = _mm256_setzero_si256();
        const __m256i v_minkey =
            _mm256_set1_epi16(static_cast<short>(kMinKeySentinel));
        const __m256i v_maxkey =
            _mm256_set1_epi16(static_cast<short>(kMaxKeySentinel));

        // 把一组 16 个 f16 归约为 (键 min, 键 max, NaN 计数, inf 掩码)
        auto reduce16 = [&](const uint16_t* p, __m256i& kmin, __m256i& kmax,
                            __m256i& nanc, __m256i& infm) {
            const __m256i v =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
            const __m256i s = _mm256_srai_epi16(v, 15);  // 负数 -> 0xFFFF
            const __m256i key = _mm256_xor_si256(v, _mm256_or_si256(s, v_signbit));
            const __m256i abs = _mm256_and_si256(v, v_low15);
            const __m256i is_exp = _mm256_cmpeq_epi16(_mm256_and_si256(abs, v_exp), v_exp);
            const __m256i mant_zero =
                _mm256_cmpeq_epi16(_mm256_and_si256(abs, v_mant), v_zero);
            const __m256i nan_mask = _mm256_andnot_si256(mant_zero, is_exp);
            infm = _mm256_cmpeq_epi16(abs, v_exp);
            kmin = _mm256_blendv_epi8(key, v_minkey, nan_mask);
            kmax = _mm256_blendv_epi8(key, v_maxkey, nan_mask);
            nanc = _mm256_and_si256(nan_mask, _mm256_set1_epi16(1));  // NaN 记 1
        };

        size_t r = 0;
        for (; r + 4 <= nr; r += 4) {
            const uint16_t* p0 = r0 + r * stride;
            const uint16_t* p1 = p0 + stride;
            const uint16_t* p2 = p1 + stride;
            const uint16_t* p3 = p2 + stride;
            size_t j = 0;
            for (; j + 16 <= n; j += 16) {
                __m256i a_mn, a_mx, a_nc, a_if;
                reduce16(p0 + j, a_mn, a_mx, a_nc, a_if);
                __m256i mnv = a_mn, mxv = a_mx, cntv = a_nc, infv = a_if;
                reduce16(p1 + j, a_mn, a_mx, a_nc, a_if);
                mnv = _mm256_min_epu16(mnv, a_mn);
                mxv = _mm256_max_epu16(mxv, a_mx);
                cntv = _mm256_add_epi16(cntv, a_nc);
                infv = _mm256_or_si256(infv, a_if);
                reduce16(p2 + j, a_mn, a_mx, a_nc, a_if);
                mnv = _mm256_min_epu16(mnv, a_mn);
                mxv = _mm256_max_epu16(mxv, a_mx);
                cntv = _mm256_add_epi16(cntv, a_nc);
                infv = _mm256_or_si256(infv, a_if);
                reduce16(p3 + j, a_mn, a_mx, a_nc, a_if);
                mnv = _mm256_min_epu16(mnv, a_mn);
                mxv = _mm256_max_epu16(mxv, a_mx);
                cntv = _mm256_add_epi16(cntv, a_nc);
                infv = _mm256_or_si256(infv, a_if);

                __m256i smn =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(mn + j));
                __m256i smx =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(mx + j));
                __m256i scnt =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cnt + j));
                __m256i sinf =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(inf + j));
                smn = _mm256_min_epu16(smn, mnv);
                smx = _mm256_max_epu16(smx, mxv);
                scnt = _mm256_add_epi16(scnt, cntv);
                sinf = _mm256_or_si256(sinf, infv);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(mn + j), smn);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(mx + j), smx);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(cnt + j), scnt);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(inf + j), sinf);
            }
            for (; j < n; ++j) {
                for (int k = 0; k < 4; ++k) {
                    const uint16_t b = (k == 0 ? p0 : k == 1 ? p1 : k == 2 ? p2 : p3)[j];
                    if (is_nan_bits(b)) {
                        ++cnt[j];
                        continue;
                    }
                    if (f16_is_inf(b)) inf[j] = 0xFFFFu;
                    const uint16_t kk = order_key(b);
                    if (kk < mn[j]) mn[j] = kk;
                    if (kk > mx[j]) mx[j] = kk;
                }
            }
        }
        // 剩余不足 4 行
        for (; r < nr; ++r) {
            const uint16_t* p = r0 + r * stride;
            size_t j = 0;
            for (; j + 16 <= n; j += 16) {
                __m256i mnv, mxv, cntv, infv;
                reduce16(p + j, mnv, mxv, cntv, infv);
                __m256i smn =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(mn + j));
                __m256i smx =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(mx + j));
                __m256i scnt =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cnt + j));
                __m256i sinf =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(inf + j));
                smn = _mm256_min_epu16(smn, mnv);
                smx = _mm256_max_epu16(smx, mxv);
                scnt = _mm256_add_epi16(scnt, cntv);
                sinf = _mm256_or_si256(sinf, infv);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(mn + j), smn);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(mx + j), smx);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(cnt + j), scnt);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(inf + j), sinf);
            }
            for (; j < n; ++j) {
                const uint16_t b = p[j];
                if (is_nan_bits(b)) {
                    ++cnt[j];
                    continue;
                }
                if (f16_is_inf(b)) inf[j] = 0xFFFFu;
                const uint16_t kk = order_key(b);
                if (kk < mn[j]) mn[j] = kk;
                if (kk > mx[j]) mx[j] = kk;
            }
        }
#else
        for (size_t r = 0; r < nr; ++r) {
            const uint16_t* p = r0 + r * stride;
            for (size_t c = 0; c < n; ++c) {
                const uint16_t b = p[c];
                if (is_nan_bits(b)) {
                    ++cnt[c];
                    continue;
                }
                if (f16_is_inf(b)) inf[c] = 0xFFFFu;
                const uint16_t kk = order_key(b);
                if (kk < mn[c]) mn[c] = kk;
                if (kk > mx[c]) mx[c] = kk;
            }
        }
#endif
        L.flush_counts();
    }
}

// 把本地统计合并进持久数组的 [offset, offset+count) 段。
void merge_local(const LocalImpl& L, uint16_t* pmin, uint16_t* pmax, uint64_t* pnan,
                 uint8_t* pinf) {
    const size_t n = L.count;
    const size_t off = L.offset;
    for (size_t i = 0; i < n; ++i) {
        const size_t c = off + i;
        if (L.mn[i] < pmin[c]) pmin[c] = L.mn[i];
        if (L.mx[i] > pmax[c]) pmax[c] = L.mx[i];
        pnan[c] += L.nan[i];
        if (L.inf_flag[i]) pinf[c] = 1;
    }
}

// ------------------------- 线程池 -------------------------
class ThreadPool {
public:
    explicit ThreadPool(int workers) {
        for (int i = 0; i < workers; ++i)
            threads_.emplace_back([this] { worker_loop(); });
    }
    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            generation_ = generation_ + 1;
        }
        cv_.notify_all();
        for (auto& t : threads_) t.join();
    }
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    // 调用方（当前线程）与 workers 共同处理 total 个任务（任务号 0..total-1）。
    void run(int total, const std::function<void(int)>& fn) {
        if (threads_.empty() || total <= 1) {
            for (int i = 0; i < total; ++i) fn(i);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            job_ = &fn;
            total_ = total;
            next_ = 0;
            remaining_ = static_cast<int>(threads_.size());
            ++generation_;
        }
        cv_.notify_all();
        drain();
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [this] { return remaining_ == 0; });
        job_ = nullptr;
    }

    int workers() const { return static_cast<int>(threads_.size()); }

private:
    void drain() {
        for (;;) {
            int k;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (next_ >= total_) break;
                k = next_++;
            }
            (*job_)(k);
        }
    }

    void worker_loop() {
        unsigned long seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stop_ || generation_ != seen; });
                if (stop_) return;
                seen = generation_;
            }
            drain();
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (--remaining_ == 0) done_cv_.notify_one();
            }
        }
    }

    std::vector<std::thread> threads_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    bool stop_ = false;
    unsigned long generation_ = 0;
    const std::function<void(int)>* job_ = nullptr;  // 仅在 generation 内有效
    int total_ = 0;
    int next_ = 0;
    int remaining_ = 0;
};
}  // namespace detail

using detail::LocalImpl;
using detail::ThreadPool;

namespace {

int default_threads(int requested) {
    if (requested > 0) return requested;
    const unsigned hc = std::thread::hardware_concurrency();
    return hc ? static_cast<int>(hc) : 1;
}

}  // namespace

// ------------------------------ Accumulator ------------------------------
Accumulator::Accumulator(size_t channels) : channels_(channels) {
    min_key_.assign(channels, 0xFC00u);
    max_key_.assign(channels, 0x03FFu);
    nan_.assign(channels, 0);
    saw_inf_.assign(channels, 0);
}

Accumulator::~Accumulator() = default;
Accumulator::Accumulator(Accumulator&&) noexcept = default;
Accumulator& Accumulator::operator=(Accumulator&&) noexcept = default;

void Accumulator::reset() {
    std::fill(min_key_.begin(), min_key_.end(), uint16_t(0xFC00u));
    std::fill(max_key_.begin(), max_key_.end(), uint16_t(0x03FFu));
    std::fill(nan_.begin(), nan_.end(), uint64_t(0));
    std::fill(saw_inf_.begin(), saw_inf_.end(), uint8_t(0));
}

void Accumulator::accumulate(const uint16_t* data, size_t tokens, int threads) {
    accumulate_range(data, tokens, channels_, 0, channels_, threads);
}

void Accumulator::accumulate_range(const uint16_t* data, size_t tokens,
                                   size_t total_channels, size_t col_begin,
                                   size_t col_count, int threads) {
    if (channels_ == 0 || tokens == 0 || col_count == 0) return;
    if (col_begin >= channels_) return;
    if (col_count > channels_ - col_begin) col_count = channels_ - col_begin;
    if (total_channels < col_begin + col_count) return;
    accumulate_impl(data, tokens, total_channels, col_begin, col_count, threads);
}

void Accumulator::accumulate_impl(const uint16_t* data, size_t tokens,
                                  size_t total_channels, size_t col_begin,
                                  size_t col_count, int threads) {
    const size_t elements = tokens * col_count;
    int t = default_threads(threads);
    if (elements < (1u << 16)) t = 1;
    t = static_cast<int>(std::min<size_t>(t, std::max<size_t>(1, col_count)));
    t = static_cast<int>(std::min<size_t>(t, std::max<size_t>(1, tokens)));

    if (static_cast<int>(locals_.size()) < t) {
        while (static_cast<int>(locals_.size()) < t)
            locals_.emplace_back(new detail::Local);
    }
    if (!pool_ && t > 1) pool_.reset(new ThreadPool(t - 1));
    if (pool_ && pool_->workers() < t - 1) pool_.reset(new ThreadPool(t - 1));

    auto run_jobs = [&](int nthreads, const std::function<void(int)>& fn) {
        if (nthreads <= 1) {
            fn(0);
        } else if (pool_) {
            pool_->run(nthreads, fn);
        } else {
            for (int i = 0; i < nthreads; ++i) fn(i);
        }
    };

    const bool row_partition = tokens >= 256 && t > 1;
    auto& loc = locals_;

    if (row_partition) {
        const size_t base_rows = tokens / t;
        const size_t extra = tokens % t;
        for (int i = 0; i < t; ++i) loc[i]->impl.init_capacity(col_count);
        run_jobs(t, [&](int i) {
            LocalImpl& L = loc[i]->impl;
            L.reset(0, col_count);
            const size_t r0 = i * base_rows + std::min<size_t>(i, extra);
            const size_t rn = base_rows + (static_cast<size_t>(i) < extra ? 1 : 0);
            if (rn == 0) return;
            scan_rect(data + r0 * total_channels + col_begin, rn, total_channels, L);
        });
        for (int i = 0; i < t; ++i)
            detail::merge_local(loc[i]->impl, min_key_.data() + col_begin,
                                max_key_.data() + col_begin, nan_.data() + col_begin,
                                saw_inf_.data() + col_begin);
    } else {
        auto block_begin = [&](int i) {
            return col_count * static_cast<size_t>(i) / t;
        };
        auto block_end = [&](int i) {
            return col_count * static_cast<size_t>(i + 1) / t;
        };
        for (int i = 0; i < t; ++i) {
            const size_t n = block_end(i) - block_begin(i);
            if (n) loc[i]->impl.init_capacity(n);
        }
        run_jobs(t, [&](int i) {
            LocalImpl& L = loc[i]->impl;
            const size_t b = block_begin(i), e = block_end(i);
            if (e == b) {
                L.reset(0, 0);
                return;
            }
            L.reset(b, e - b);
            scan_rect(data + col_begin + b, tokens, total_channels, L);
            detail::merge_local(L, min_key_.data() + col_begin,
                                max_key_.data() + col_begin, nan_.data() + col_begin,
                                saw_inf_.data() + col_begin);
        });
    }
}

void Accumulator::merge(const Accumulator& other) {
    if (other.channels_ != channels_) return;
    for (size_t c = 0; c < channels_; ++c) {
        if (other.min_key_[c] < min_key_[c]) min_key_[c] = other.min_key_[c];
        if (other.max_key_[c] > max_key_[c]) max_key_[c] = other.max_key_[c];
        nan_[c] += other.nan_[c];
        if (other.saw_inf_[c]) saw_inf_[c] = 1;
    }
}

void Accumulator::merge(const ChannelStats& stats) {
    if (stats.channel_count != channels_) return;
    for (size_t c = 0; c < channels_; ++c) {
        const ChannelState& s = stats.channels[c];
        const uint16_t mn = order_key(s.min_bits);
        const uint16_t mx = order_key(s.max_bits);
        if (mn < min_key_[c]) min_key_[c] = mn;
        if (mx > max_key_[c]) max_key_[c] = mx;
        nan_[c] += s.nan_count;
        if (s.saw_inf) saw_inf_[c] = 1;
    }
}

ChannelState Accumulator::channel_state(size_t c) const {
    ChannelState s;
    s.min_bits = min_key_[c] == 0xFC00u ? 0x7C00u
                                        : f16_normalize_zero(key_to_bits(min_key_[c]));
    s.max_bits = max_key_[c] == 0x03FFu ? 0xFC00u
                                        : f16_normalize_zero(key_to_bits(max_key_[c]));
    s.nan_count = nan_[c];
    s.saw_inf = saw_inf_[c] != 0;
    return s;
}

ChannelStats Accumulator::snapshot() const {
    ChannelStats r(channels_);
    for (size_t c = 0; c < channels_; ++c) r.channels[c] = channel_state(c);
    r.recompute_tensor();
    return r;
}

TensorState Accumulator::tensor_state() const {
    TensorState t;
    for (size_t c = 0; c < channels_; ++c) {
        if (min_key_[c] < t.min_bits) t.min_bits = min_key_[c];  // 键比较
        if (max_key_[c] > t.max_bits) t.max_bits = max_key_[c];
        t.nan_count += nan_[c];
        if (saw_inf_[c]) t.saw_inf = true;
    }
    t.min_bits = t.min_bits == 0xFC00u ? 0x7C00u
                                       : f16_normalize_zero(key_to_bits(t.min_bits));
    t.max_bits = t.max_bits == 0x03FFu ? 0xFC00u
                                       : f16_normalize_zero(key_to_bits(t.max_bits));
    return t;
}

QParams Accumulator::channel_qparams(size_t c) const {
    return compute_qparams(channel_state(c));
}

QParams Accumulator::tensor_qparams() const {
    return compute_qparams(tensor_state());
}

}  // namespace qstat
