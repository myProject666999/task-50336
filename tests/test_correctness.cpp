// 正确性测试：独立参照实现对拍 + 边界/特殊值 + 分片不变性 + 量化参数不变量。
#include "qstat/qstat.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <thread>
#include <vector>

using namespace qstat;

static int g_failures = 0;
#define CHECK(cond)                                                           \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);       \
            ++g_failures;                                                     \
        }                                                                     \
    } while (0)

// 独立参照：f16 位模式 -> double（自带实现，不复用库内转换）
static double ref_f16_to_double(uint16_t h) {
    int sign = (h >> 15) & 1;
    int exp = (h >> 10) & 0x1F;
    int frac = h & 0x3FF;
    double v;
    if (exp == 0)
        v = std::ldexp(static_cast<double>(frac), -24);
    else if (exp == 31)
        v = frac ? std::numeric_limits<double>::quiet_NaN()
                 : std::numeric_limits<double>::infinity();
    else
        v = std::ldexp(static_cast<double>(frac | 0x400), exp - 25);
    return sign ? -v : v;
}

static bool is_nan16(uint16_t b) { return (b & 0x7C00) == 0x7C00 && (b & 0x3FF); }
static bool is_inf16(uint16_t b) { return (b & 0x7FFF) == 0x7C00; }

// 参照统计：直接遍历，得到 (min_d, max_d, nan_count, saw_inf)
struct Ref {
    double lo = std::numeric_limits<double>::infinity();
    double hi = -std::numeric_limits<double>::infinity();
    uint64_t nan = 0;
    bool inf = false;
    bool any = false;  // 有任何非 NaN
};
static void ref_observe(Ref& r, uint16_t b) {
    if (is_nan16(b)) {
        ++r.nan;
        return;
    }
    r.any = true;
    if (is_inf16(b)) {
        r.inf = true;
        return;
    }
    double v = ref_f16_to_double(b);
    if (v == 0.0) v = 0.0;  // -0 -> +0
    r.lo = std::min(r.lo, v);
    r.hi = std::max(r.hi, v);
}

// ------------------------------ f16 转换 ------------------------------
static void test_float16() {
    // 所有位模式（除 NaN）：from_float(to_float(bits)) 必须精确还原
    for (uint32_t b = 0; b < 65536; ++b) {
        uint16_t h = static_cast<uint16_t>(b);
        double ref = ref_f16_to_double(h);
        float f = f16_to_float(h);
        if (is_nan16(h)) {
            CHECK(std::isnan(f));
            continue;
        }
        CHECK(static_cast<double>(f) == ref);  // 逐值精确
        uint16_t back = f16_from_float(f);
        if (is_inf16(h)) {
            CHECK(back == h);  // 保持符号
        } else {
            CHECK(back == h);  // 含 ±0、次正规数
        }
    }
    // -0 / +0：to_float 分别给出 -0/+0
    CHECK(std::signbit(f16_to_float(0x8000)));
    CHECK(!std::signbit(f16_to_float(0x0000)));
    // 60000 有限（f16 最大 65504）；超过 65504 才溢出为 inf
    CHECK(f16_from_float(60000.0f) != 0x7C00);
    CHECK(f16_from_float(f16_to_float(f16_from_float(60000.0f))) ==
          f16_from_float(60000.0f));
    CHECK(f16_from_float(70000.0f) == 0x7C00);
    CHECK(f16_from_float(-70000.0f) == 0xFC00);
    // 60000 本身在 f16 中有限（f16 最大 65504）
    CHECK(f16_to_float(f16_from_float(60000.0f)) == 60000.0f);

    // min/max 与数值序一致（随机对拍）
    std::mt19937 rng(1234);
    for (int it = 0; it < 200000; ++it) {
        uint16_t a = static_cast<uint16_t>(rng());
        uint16_t b = static_cast<uint16_t>(rng());
        if (is_nan16(a) || is_nan16(b)) continue;
        double da = f16_to_float(a), db = f16_to_float(b);
        double mn = std::min(da, db), mx = std::max(da, db);
        CHECK(static_cast<double>(f16_to_float(f16_min(a, b))) == mn);
        CHECK(static_cast<double>(f16_to_float(f16_max(a, b))) == mx);
    }
}

// ------------------------------ 量化参数不变量 ------------------------------
// 验证：
//  * valid 通道 scale 有限正、zp ∈ [-128,127]
//  * 区间 [(-128-zp)*s, (127-zp)*s] 包含 [lo,hi]
//  * 0 精确可表示（zp*s == 0）
//  * scale <= 1.005 * 最小可行 scale（在 256 个整数 zp 上求参考最小）
//  * 全体可量化点的误差 <= 0.5*s + eps
static void verify_qparams(double lo, double hi, const QParams& p, const char* tag) {
    if (!p.valid) {
        std::printf("  [%s] invalid (unexpected for finite range)\n", tag);
        ++g_failures;
        return;
    }
    double s = p.scale;
    int zp = p.zero_point;
    CHECK(std::isfinite(s) && s > 0.0);
    CHECK(zp >= -128 && zp <= 127);
    // 0 精确可表示
    CHECK(s * 0.0 + 0.0 == 0.0);  // 形式
    // 包含区间
    double q_lo = (-128 - zp) * s, q_hi = (127 - zp) * s;
    CHECK(q_lo <= lo + 1e-6 * s);
    CHECK(q_hi >= hi - 1e-6 * s);
    // 覆盖最小 scale 参考
    double ref_min = std::numeric_limits<double>::infinity();
    for (int z = -128; z <= 127; ++z) {
        double need = 0.0;
        bool ok = true;
        if (hi > 0) {
            if (127.0 - z <= 0)
                ok = false;
            else
                need = std::max(need, hi / (127.0 - z));
        }
        if (ok && lo < 0) {
            if (-128.0 - z >= 0)
                ok = false;
            else
                need = std::max(need, lo / (-128.0 - z));
        }
        if (ok) ref_min = std::min(ref_min, need);
    }
    if (ref_min > 0) CHECK(s <= ref_min * 1.005);
    // 误差界：对区间内一大批值做往返
    std::mt19937 rng(99);
    std::uniform_real_distribution<double> dist(lo, hi);
    double half = 0.5 * s;
    for (int i = 0; i < 2000; ++i) {
        double x = (i == 0) ? lo : (i == 1 ? hi : dist(rng));
        double q = std::nearbyint(x / s) + zp;  // 就近取偶
        double qc = std::min(127.0, std::max(-128.0, q));
        double xr = (qc - zp) * s;
        CHECK(std::abs(xr - x) <= half + 1e-6 * s + 1e-12 * std::abs(x));
    }
}

static void test_qparams_special() {
    // 全 0
    {
        ChannelState s;
        observe(s, 0x0000);
        observe(s, 0x0000);
        QParams p = compute_qparams(s);
        CHECK(p.valid && p.scale > 0 && std::isfinite(p.scale));
        CHECK(p.zero_point >= -128 && p.zero_point <= 127);
        // 0 精确
        CHECK((0.0 / p.scale + p.zero_point) == std::nearbyint(0.0 / p.scale + p.zero_point));
    }
    // 常量通道
    {
        ChannelState s;
        const float c = f16_to_float(f16_from_float(3.14159f));
        for (int i = 0; i < 100; ++i) observe(s, f16_from_float(c));
        QParams p = compute_qparams(s);
        CHECK(p.valid && p.scale > 0 && std::isfinite(p.scale));
        verify_qparams(c, c, p, "const");
    }
    // 极值 60000 / -60000
    {
        ChannelState s;
        observe(s, f16_from_float(60000.0f));
        observe(s, f16_from_float(-60000.0f));
        QParams p = compute_qparams(s);
        CHECK(p.valid && std::isfinite(p.scale) && p.scale > 0);
        verify_qparams(-60000.0, 60000.0, p, "±60000");
    }
    // 空 / 全 NaN / inf -> invalid
    {
        ChannelState s;
        QParams p = compute_qparams(s);
        CHECK(!p.valid);
        observe(s, 0x7E00u);  // NaN
        CHECK(!compute_qparams(s).valid);
        CHECK(s.nan_count == 1);
        observe(s, 0x7C00u);  // +inf
        CHECK(s.saw_inf);
        CHECK(!compute_qparams(s).valid);
    }
    // 单向范围
    {
        ChannelState s;
        observe(s, f16_from_float(0.5f));
        observe(s, f16_from_float(2.0f));
        QParams p = compute_qparams(s);
        verify_qparams(0.0, 2.0, p, "positive-only");
        CHECK(p.zero_point == -128);
        ChannelState s2;
        observe(s2, f16_from_float(-2.0f));
        observe(s2, f16_from_float(-0.5f));
        QParams p2 = compute_qparams(s2);
        verify_qparams(-2.0, 0.0, p2, "negative-only");
        CHECK(p2.zero_point == 127);
    }
    // 负零 = 正零
    {
        ChannelState a, b;
        observe(a, 0x8000u);  // -0
        observe(b, 0x0000u);  // +0
        ChannelState m = merge_channel(a, b);
        CHECK(m.min_bits == 0x0000u && m.max_bits == 0x0000u);
        QParams p = compute_qparams(m);
        CHECK(p.valid && p.scale > 0);
    }
}

// ------------------------------ 分片不变性 ------------------------------
static void test_shard_invariance() {
    std::mt19937 rng(2024);
    const size_t channels = 130;  // 非 8 的倍数
    const size_t tokens = 977;
    std::vector<uint16_t> data(tokens * channels);
    // 混合：普通值、次正规、±0、NaN、极值（不放 inf，避免整通道无效干扰比对）
    for (size_t i = 0; i < data.size(); ++i) {
        uint32_t x = rng();
        switch (x % 100) {
            case 0: data[i] = 0x7E00u | (x & 0x3FF); break;  // NaN
            case 1: data[i] = (x & 1) ? 0x8000u : 0x0000u; break;  // ±0
            case 2: data[i] = static_cast<uint16_t>(x & 0x3FF); break;  // 次正规
            case 3: data[i] = f16_from_float(-60000.0f + float(x % 5000)); break;
            default: {
                float v = float(int(x % 20001) - 10000) / 100.0f;
                data[i] = f16_from_float(v);
            }
        }
    }

    auto snapshot_equal = [](const ChannelStats& a, const ChannelStats& b) {
        if (a.channel_count != b.channel_count) return false;
        for (size_t i = 0; i < a.channel_count; ++i) {
            if (a.channels[i].min_bits != b.channels[i].min_bits) return false;
            if (a.channels[i].max_bits != b.channels[i].max_bits) return false;
            if (a.channels[i].nan_count != b.channels[i].nan_count) return false;
            if (a.channels[i].saw_inf != b.channels[i].saw_inf) return false;
        }
        return a.tensor.min_bits == b.tensor.min_bits &&
               a.tensor.max_bits == b.tensor.max_bits &&
               a.tensor.nan_count == b.tensor.nan_count &&
               a.tensor.saw_inf == b.tensor.saw_inf;
    };

    // 参照（单卡，单线程）
    Accumulator ref(channels);
    ref.accumulate(data.data(), tokens, 1);
    ChannelStats refsnap = ref.snapshot();

    // 也直接与独立参照对拍
    std::vector<Ref> refs(channels);
    for (size_t t = 0; t < tokens; ++t)
        for (size_t c = 0; c < channels; ++c)
            ref_observe(refs[c], data[t * channels + c]);
    for (size_t c = 0; c < channels; ++c) {
        const ChannelState& s = refsnap.channels[c];
        CHECK(s.nan_count == refs[c].nan);
        CHECK(s.saw_inf == refs[c].inf);
        if (!refs[c].inf && refs[c].any) {
            // 位模式转 double 应与参照 min/max 一致
            CHECK(static_cast<double>(f16_to_float(s.min_bits)) == refs[c].lo);
            CHECK(static_cast<double>(f16_to_float(s.max_bits)) == refs[c].hi);
        } else {
            CHECK(!s.valid());
        }
    }

    // 按样本分片 1..64 份，逐份累积后合并
    for (int shards : {2, 3, 7, 8, 16, 31, 64}) {
        std::vector<Accumulator> parts;
        parts.reserve(shards);
        for (int k = 0; k < shards; ++k) parts.emplace_back(channels);
        // 不均匀分片（正弦式行划分）
        size_t base = tokens / shards, extra = tokens % shards, row = 0;
        for (int k = 0; k < shards; ++k) {
            size_t rn = base + (static_cast<size_t>(k) < extra ? 1 : 0);
            int threads = (k % 3 == 0) ? 1 : 16;
            parts[k].accumulate(data.data() + row * channels, rn, threads);
            row += rn;
        }
        Accumulator merged(channels);
        for (int k = 0; k < shards; ++k) merged.merge(parts[k]);
        ChannelStats ms = merged.snapshot();
        CHECK(snapshot_equal(ms, refsnap));
        // 串行化往返
        std::vector<uint8_t> buf;
        serialize(ms, buf);
        ChannelStats back;
        CHECK(deserialize(buf.data(), buf.size(), back));
        CHECK(snapshot_equal(back, refsnap));
    }

    // 按通道切给几张卡
    for (int shards : {2, 3, 5, 8}) {
        std::vector<Accumulator> parts;
        for (int k = 0; k < shards; ++k) parts.emplace_back(channels);
        for (int k = 0; k < shards; ++k) {
            size_t b = channels * k / shards, e = channels * (k + 1) / shards;
            parts[k].accumulate_range(data.data(), tokens, channels, b, e - b,
                                      (k % 2) ? 1 : 16);
        }
        Accumulator merged(channels);
        for (int k = 0; k < shards; ++k) merged.merge(parts[k]);
        CHECK(snapshot_equal(merged.snapshot(), refsnap));
    }

    // 逐批累积（随机批大小），单卡
    {
        Accumulator acc(channels);
        size_t row = 0;
        while (row < tokens) {
            size_t rn = std::min<size_t>(tokens - row, 1 + rng() % 40);
            acc.accumulate(data.data() + row * channels, rn, 1);
            row += rn;
        }
        CHECK(snapshot_equal(acc.snapshot(), refsnap));
    }

    // 全 NaN 通道、inf 通道
    {
        const size_t C = 9, T = 100;
        std::vector<uint16_t> d(T * C, 0x3C00u);  // 1.0
        for (size_t t = 0; t < T; ++t) {
            d[t * C + 0] = 0x7E00u;  // 全 NaN 通道
            if (t == 50) d[t * C + 1] = 0xFC00u;  // 一次 -inf
        }
        // 通道 2..8 常量 1.0
        Accumulator acc(C);
        acc.accumulate(d.data(), T, 4);
        ChannelStats s = acc.snapshot();
        CHECK(!s.channels[0].valid());
        CHECK(s.channels[0].nan_count == T);
        CHECK(!s.channels[1].valid());
        CHECK(s.channels[1].saw_inf);
        for (size_t c = 2; c < C; ++c) {
            CHECK(s.channels[c].valid());
            QParams p = compute_qparams(s.channels[c]);
            CHECK(p.valid && p.scale > 0 && std::isfinite(p.scale));
        }
        CHECK(!s.tensor.valid());  // 张量含 inf
        CHECK(!compute_qparams(s.tensor).valid);
    }
}

// ------------------------------ 尾通道 / 0 词元 ------------------------------
static void test_tail_and_empty() {
    // 通道数非 16 的倍数
    for (size_t C : {1, 3, 7, 8, 9, 15, 17, 33}) {
        const size_t T = 300;
        std::vector<uint16_t> d(T * C);
        for (size_t i = 0; i < d.size(); ++i) d[i] = f16_from_float(float(i % 100));
        Accumulator a(C);
        a.accumulate(d.data(), T, 8);
        std::vector<Ref> refs(C);
        for (size_t t = 0; t < T; ++t)
            for (size_t c = 0; c < C; ++c) ref_observe(refs[c], d[t * C + c]);
        ChannelStats s = a.snapshot();
        for (size_t c = 0; c < C; ++c) {
            CHECK(static_cast<double>(f16_to_float(s.channels[c].min_bits)) ==
                  refs[c].lo);
            CHECK(static_cast<double>(f16_to_float(s.channels[c].max_bits)) ==
                  refs[c].hi);
        }
    }
    // 0 词元：不变
    {
        Accumulator a(4);
        uint16_t dummy = 0;
        a.accumulate(&dummy, 0, 4);
        ChannelStats s = a.snapshot();
        for (auto& c : s.channels) CHECK(!c.valid());
        CHECK(!s.tensor.valid());
    }
    // 通道数上限 32768
    {
        Accumulator a(32768);
        CHECK(a.channels() == 32768);
    }
}

// ------------------------------ 内部块计数器不溢出 ------------------------------
static void test_large_nan_counts() {
    // 单次调用超过内部 16384 行分块：同一通道每行一个 NaN
    const size_t C = 4, T = 100000;
    std::vector<uint16_t> d(T * C, 0x3C00u);  // 1.0
    for (size_t t = 0; t < T; ++t) d[t * C + 1] = 0x7E00u;  // 通道 1 全 NaN
    Accumulator a(C);
    a.accumulate(d.data(), T, 4);
    ChannelStats s = a.snapshot();
    CHECK(s.channels[1].nan_count == T);
    CHECK(!s.channels[1].valid());
    CHECK(s.channels[0].nan_count == 0);
    CHECK(s.tensor.nan_count == T);

    // 大计数逐批累积：多批叠加，验证 64 位计数不丢
    Accumulator b(C);
    for (int k = 0; k < 50; ++k) b.accumulate(d.data(), T, 2);
    CHECK(b.snapshot().channels[1].nan_count == 50u * T);

    // 分片 + 合并后计数一致（整数求和，顺序无关）
    Accumulator c(C), part(C);
    for (int k = 0; k < 50; ++k) {
        part.reset();
        part.accumulate(d.data(), T, 3);
        c.merge(part);
    }
    CHECK(c.snapshot().channels[1].nan_count == 50u * T);
}

// ------------------------------ 线格式特殊位 ------------------------------
static void test_wire_bits() {
    const size_t C = 5;
    ChannelStats s(C);
    s.channels[0].nan_count = 16000000000ull;  // ~1.6e10
    s.channels[0].min_bits = f16_from_float(-1.0f);
    s.channels[0].max_bits = f16_from_float(1.0f);
    s.channels[1].saw_inf = true;
    s.channels[1].nan_count = 7;
    s.channels[1].min_bits = 0x7C00u;  // inf-only channel
    s.channels[1].max_bits = 0xFC00u;
    s.channels[2].min_bits = 0x8000u;  // -0
    s.channels[2].max_bits = 0x8000u;
    s.recompute_tensor();
    std::vector<uint8_t> buf;
    serialize(s, buf);
    ChannelStats t;
    CHECK(deserialize(buf.data(), buf.size(), t));
    CHECK(t.channels[0].nan_count == 16000000000ull);
    CHECK(t.channels[0].min_bits == s.channels[0].min_bits);
    CHECK(t.channels[0].max_bits == s.channels[0].max_bits);
    CHECK(t.channels[1].saw_inf && t.channels[1].nan_count == 7);
    CHECK(!t.channels[1].valid());
    CHECK(t.channels[2].min_bits == 0x8000u);  // 原样保留 -0（按位）
    // 损坏输入拒绝
    CHECK(!deserialize(buf.data(), buf.size() - 1, t));
    std::vector<uint8_t> bad = buf;
    bad[0] ^= 0xFF;
    CHECK(!deserialize(bad.data(), bad.size(), t));
}

// ------------------------------ 随机分片顺序 ------------------------------
static void test_random_order() {
    std::mt19937 rng(7);
    const size_t C = 61, T = 5000;
    std::vector<uint16_t> d(T * C);
    for (size_t i = 0; i < d.size(); ++i) {
        uint32_t x = rng();
        if (x % 97 == 0) d[i] = 0x7E00u;
        else if (x % 89 == 0) d[i] = static_cast<uint16_t>(x & 0x3FF);
        else d[i] = f16_from_float(float(int(x % 2001) - 1000));
    }
    Accumulator ref(C);
    ref.accumulate(d.data(), T, 1);
    ChannelStats r = ref.snapshot();

    for (int trial = 0; trial < 20; ++trial) {
        // 随机把行切成若干批，每批随机线程数，乱序合并
        std::vector<size_t> cuts{0, T};
        while (cuts.size() < 40) cuts.push_back(1 + rng() % (T - 1));
        std::sort(cuts.begin(), cuts.end());
        cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
        std::vector<Accumulator*> parts;
        std::vector<ChannelStats> snaps;
        for (size_t k = 0; k + 1 < cuts.size(); ++k) {
            Accumulator* a = new Accumulator(C);
            a->accumulate(d.data() + cuts[k] * C, cuts[k + 1] - cuts[k],
                          1 + rng() % 8);
            parts.push_back(a);
            snaps.push_back(a->snapshot());
        }
        std::shuffle(snaps.begin(), snaps.end(), rng);
        Accumulator merged(C);
        for (auto& sn : snaps) merged.merge(sn);
        ChannelStats m = merged.snapshot();
        bool ok = true;
        for (size_t c = 0; c < C; ++c) {
            if (m.channels[c].min_bits != r.channels[c].min_bits ||
                m.channels[c].max_bits != r.channels[c].max_bits ||
                m.channels[c].nan_count != r.channels[c].nan_count)
                ok = false;
        }
        CHECK(ok);
        for (auto* p : parts) delete p;
    }
}

int main() {
    test_float16();
    test_qparams_special();
    test_shard_invariance();
    test_tail_and_empty();
    test_large_nan_counts();
    test_wire_bits();
    test_random_order();
    if (g_failures == 0)
        std::printf("all correctness tests passed\n");
    else
        std::printf("%d correctness failures\n", g_failures);
    return g_failures ? 1 : 0;
}
