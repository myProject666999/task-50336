// 精确、可合并且与顺序无关的 min/max/NaN 统计，以及 int8 非对称量化参数。
//
// 内部不变式（以“有序键”工作）：
//   order_key(bits) 把 f16 的数值序映射为 uint16 的无符号整数序
//   （+0 键 0x8000；-0 键 0x7FFF；+inf 键 0xFC00；-inf 键 0x03FF；NaN 无定义）。
//   * 通道的 min_key/max_key 以 +inf 键 / -inf 键为“空集”哨兵。
//   * 出现 NaN 时只增加 nan_count，不参与 min/max。
//   * 出现 ±inf 时置 saw_inf，min/max 仍按普通值更新（最终不可用，仅作标记）。
// 合并运算 = 元素级 min/max + NaN 计数相加 + 标志取或。都可交换、可结合，
// 且 key 上的 min/max 不产生任何舍入，所以合并结果逐位确定，与分片/顺序无关。
#include "qstat/qstat.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace qstat {

// ------------------------------ 状态谓词 ------------------------------
bool ChannelState::empty() const {
    return min_bits == 0x7C00u && max_bits == 0xFC00u;
}
bool ChannelState::valid() const { return !empty() && !saw_inf; }
bool TensorState::empty() const {
    return min_bits == 0x7C00u && max_bits == 0xFC00u;
}
bool TensorState::valid() const { return !empty() && !saw_inf; }

// ------------------------------ 标量喂入 ------------------------------
void observe(ChannelState& s, uint16_t bits) {
    if (f16_is_nan(bits)) {
        ++s.nan_count;
        return;
    }
    if (f16_is_inf(bits)) {
        s.saw_inf = true;
        return;
    }
    const uint16_t b = f16_normalize_zero(bits);
    s.min_bits = f16_min(s.min_bits, b);
    s.max_bits = f16_max(s.max_bits, b);
}

void observe(TensorState& s, uint16_t bits) {
    if (f16_is_nan(bits)) {
        ++s.nan_count;
        return;
    }
    if (f16_is_inf(bits)) {
        s.saw_inf = true;
        return;
    }
    const uint16_t b = f16_normalize_zero(bits);
    s.min_bits = f16_min(s.min_bits, b);
    s.max_bits = f16_max(s.max_bits, b);
}

// ------------------------------ 合并 ------------------------------
ChannelState merge_channel(const ChannelState& a, const ChannelState& b) {
    ChannelState r;
    r.min_bits = f16_min(a.min_bits, b.min_bits);
    r.max_bits = f16_max(a.max_bits, b.max_bits);
    r.nan_count = a.nan_count + b.nan_count;
    r.saw_inf = a.saw_inf || b.saw_inf;
    return r;
}

TensorState merge_tensor(const TensorState& a, const TensorState& b) {
    TensorState r;
    r.min_bits = f16_min(a.min_bits, b.min_bits);
    r.max_bits = f16_max(a.max_bits, b.max_bits);
    r.nan_count = a.nan_count + b.nan_count;
    r.saw_inf = a.saw_inf || b.saw_inf;
    return r;
}

// ------------------------------ 量化参数 ------------------------------
namespace {

// 计算 [lo, hi] 在给定整数零点 zp 下所需的最小标度：
// 使 lo/scale + zp >= -128 且 hi/scale + zp <= 127。若该 zp 无法覆盖（分母为 0
// 或符号不符），返回无穷大表示不可行。
double min_scale_for(const double lo, const double hi, const double zp) {
    double s = 0.0;
    if (hi > 0.0) {
        const double denom = 127.0 - zp;
        if (denom <= 0.0) return std::numeric_limits<double>::infinity();
        s = std::max(s, hi / denom);
    }
    if (lo < 0.0) {
        const double denom = -128.0 - zp;
        if (denom >= 0.0) return std::numeric_limits<double>::infinity();
        s = std::max(s, lo / denom);
    }
    return s;
}

}  // namespace

QParams qparams_from_range(uint16_t min_bits, uint16_t max_bits) {
    QParams p;
    if (!f16_is_finite(min_bits) || !f16_is_finite(max_bits)) return p;
    double lo = static_cast<double>(f16_to_float(f16_normalize_zero(min_bits)));
    double hi = static_cast<double>(f16_to_float(f16_normalize_zero(max_bits)));
    if (lo > hi) std::swap(lo, hi);
    // 区间包含 0（单向范围向 0 扩张；不会引入任何误差）。
    if (lo > 0.0) lo = 0.0;
    if (hi < 0.0) hi = 0.0;

    // 在 256 个整数零点上取覆盖区间的最小标度，即整数零点约束下的最优。
    double best = std::numeric_limits<double>::infinity();
    int32_t best_zp = 0;
    for (int zp = -128; zp <= 127; ++zp) {
        const double s = min_scale_for(lo, hi, static_cast<double>(zp));
        if (s < best) {
            best = s;
            best_zp = zp;
        }
    }
    if (!(best > 0.0) || !std::isfinite(best)) {
        // 全 0 / 退化区间：任一有限正标度都精确（x'=0）。取 1。
        p.valid = true;
        p.scale = 1.0f;
        p.zero_point = 0;
        return p;
    }
    // 单精度舍入可能让端点越过整数边界而饱和；此时以极小因子（远小于
    // 1.005 的上限）放大标度，直到两个有限端点严格落入可表示区间。
    for (int iter = 0; iter < 16; ++iter) {
        const float sf = static_cast<float>(best);
        if (!(sf > 0.0f) || !std::isfinite(sf)) break;
        const double s = static_cast<double>(sf);
        const double qlo = lo / s + static_cast<double>(best_zp);
        const double qhi = hi / s + static_cast<double>(best_zp);
        if (qlo >= -128.0 && qhi <= 127.0) {
            p.valid = true;
            p.scale = sf;
            p.zero_point = best_zp;
            return p;
        }
        best *= 1.0 + 1.0 / 1048576.0;  // 1 + 2^-20
    }
    p.valid = true;
    p.scale = static_cast<float>(best);
    p.zero_point = best_zp;
    return p;
}

QParams compute_qparams(const ChannelState& s) {
    if (s.saw_inf) return QParams{};
    return qparams_from_range(s.min_bits, s.max_bits);
}

QParams compute_qparams(const TensorState& s) {
    if (s.saw_inf) return QParams{};
    return qparams_from_range(s.min_bits, s.max_bits);
}

// ------------------------------ 汇总记录 ------------------------------
ChannelStats::ChannelStats(size_t channels)
    : channel_count(channels), channels(channels) {
    recompute_tensor();
}

void ChannelStats::recompute_tensor() {
    TensorState t;
    for (const ChannelState& c : channels) {
        t.min_bits = f16_min(t.min_bits, c.min_bits);
        t.max_bits = f16_max(t.max_bits, c.max_bits);
        t.nan_count += c.nan_count;
        t.saw_inf = t.saw_inf || c.saw_inf;
    }
    tensor = t;
}

ChannelStats merge_stats(const ChannelStats& a, const ChannelStats& b) {
    if (a.channel_count != b.channel_count) return a;  // 不匹配：返回 a
    ChannelStats r(a.channel_count);
    for (size_t i = 0; i < r.channel_count; ++i)
        r.channels[i] = merge_channel(a.channels[i], b.channels[i]);
    r.recompute_tensor();
    return r;
}

// ------------------------------ 线格式 ------------------------------
namespace {
constexpr uint32_t kMagic = 0x51'53'54'41u;  // "QSTA"
constexpr uint32_t kVersion = 1u;
constexpr size_t kHeader = 16;
constexpr size_t kPerChannel = 12;
// saw_inf 压缩进 NaN 计数的 bit63（NaN 计数 ≤ 1.6e10 < 2^34）。
constexpr uint64_t kInfBit = 1ull << 63;

void put_u32(uint8_t* p, uint32_t v) { std::memcpy(p, &v, 4); }
void put_u64(uint8_t* p, uint64_t v) { std::memcpy(p, &v, 8); }
uint32_t get_u32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
uint64_t get_u64(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}
}  // namespace

size_t serialized_size(size_t channel_count) {
    return kHeader + channel_count * kPerChannel;
}

void serialize(const ChannelStats& s, std::vector<uint8_t>& out) {
    out.resize(serialized_size(s.channel_count));
    put_u32(out.data() + 0, kMagic);
    put_u32(out.data() + 4, kVersion);
    put_u64(out.data() + 8, s.channel_count);
    uint8_t* p = out.data() + kHeader;
    for (size_t i = 0; i < s.channel_count; ++i) {
        const ChannelState& c = s.channels[i];
        std::memcpy(p + 0, &c.min_bits, 2);
        std::memcpy(p + 2, &c.max_bits, 2);
        uint64_t n = c.nan_count | (c.saw_inf ? kInfBit : 0ull);
        put_u64(p + 4, n);
        p += kPerChannel;
    }
}

bool deserialize(const uint8_t* data, size_t size, ChannelStats& out) {
    if (size < kHeader) return false;
    if (get_u32(data) != kMagic || get_u32(data + 4) != kVersion) return false;
    const uint64_t n = get_u64(data + 8);
    if (n > (size - kHeader) / kPerChannel) return false;
    if (size != serialized_size(static_cast<size_t>(n))) return false;
    out.channel_count = static_cast<size_t>(n);
    out.channels.assign(out.channel_count, ChannelState{});
    const uint8_t* p = data + kHeader;
    for (size_t i = 0; i < out.channel_count; ++i) {
        ChannelState& c = out.channels[i];
        std::memcpy(&c.min_bits, p + 0, 2);
        std::memcpy(&c.max_bits, p + 2, 2);
        const uint64_t raw = get_u64(p + 4);
        c.saw_inf = (raw & kInfBit) != 0;
        c.nan_count = raw & ~kInfBit;
        p += kPerChannel;
    }
    out.recompute_tensor();
    return true;
}

}  // namespace qstat
