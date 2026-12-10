// IEEE 754 binary16 辅助：位模式与 float 的精确互转（含次正规数、±0、NaN、±inf），
// 以及基于有序键的精确 min/max。
#include "qstat/qstat.h"

#include <cmath>
#include <cstring>

namespace qstat {
namespace {

inline uint32_t f32_bits(float x) {
    uint32_t b;
    std::memcpy(&b, &x, sizeof(b));
    return b;
}

inline float bits_f32(uint32_t b) {
    float x;
    std::memcpy(&x, &b, sizeof(x));
    return x;
}

}  // namespace

bool f16_is_nan(uint16_t bits) {
    return (bits & 0x7C00u) == 0x7C00u && (bits & 0x03FFu) != 0;
}

bool f16_is_inf(uint16_t bits) { return (bits & 0x7FFFu) == 0x7C00u; }

bool f16_is_finite(uint16_t bits) { return (bits & 0x7C00u) != 0x7C00u; }

uint16_t f16_normalize_zero(uint16_t bits) {
    return bits == 0x8000u ? 0x0000u : bits;
}

float f16_to_float(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x03FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;  // ±0
        } else {
            // 次正规数：规格化为 binary32 正规数
            int shift = 0;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                ++shift;
            }
            mant &= 0x03FFu;
            // value = mant * 2^-24 = 1.frac * 2^(-14-shift)  =>  指数域 = 113 - shift
            out = sign | (static_cast<uint32_t>(113 - shift) << 23) | (mant << 13);
        }
    } else if (exp == 0x1F) {
        out = sign | 0x7F800000u | (mant << 13);  // inf / NaN
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    return bits_f32(out);
}

uint16_t f16_from_float(float x) {
    const uint32_t b = f32_bits(x);
    const uint16_t sign = static_cast<uint16_t>((b >> 16) & 0x8000u);
    const uint32_t abs = b & 0x7FFFFFFFu;
    if (abs >= 0x7F800000u) {  // inf 或 NaN
        if (abs > 0x7F800000u)
            return static_cast<uint16_t>(sign | 0x7E00u);  // 规范 quiet NaN
        return static_cast<uint16_t>(sign | 0x7C00u);     // inf
    }
    const uint32_t exp32 = (abs >> 23) & 0xFFu;
    if (exp32 == 0) return sign;  // f32 ±0 与次正规数在 f16 中下溢为 ±0
    const int e = static_cast<int>(exp32) - 127;
    if (e > 15) return static_cast<uint16_t>(sign | 0x7C00u);  // 上溢为 inf
    const uint32_t mant = abs & 0x7FFFFFu;
    if (e >= -14) {
        // 正规数：取 10 位尾数，就近取偶
        const uint32_t m = mant >> 13;
        const uint32_t rem = mant & 0x1FFFu;
        uint32_t out = static_cast<uint32_t>(sign | ((e + 15) << 10) | m);
        if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) ++out;
        return static_cast<uint16_t>(out);
    }
    // 次正规数 / 下溢：e ∈ [-126, -15]；目标尾数 m = round(v * 2^24)
    const int shift = -(e + 1);  // v = M * 2^(e-23)，m = round(M * 2^(e+1))
    if (shift > 31) return sign;  // 远小于最小次正规数，舍入为 0
    const uint32_t M = mant | 0x800000u;
    uint32_t q = M >> shift;
    const uint32_t rem = M & ((shift >= 32 ? 0xFFFFFFFFu : ((1u << shift) - 1)));
    const uint32_t half = shift == 0 ? 0 : (1u << (shift - 1));
    if (shift > 0 && (rem > half || (rem == half && (q & 1u)))) ++q;
    // q ∈ [0, 1024]；q == 1024 刚好进位到最小正规数（尾数域 0，指数域 1）。
    return static_cast<uint16_t>(sign | q);
}

// 有序键：符号-幅值 -> 无符号整数序，使 f16 的数值序与整数序一致。
// +0 键 0x8000，-0 键 0x7FFF（两者数值相等，输出时再由 f16_normalize_zero 归一化）。
// 空集哨兵：min 键 0xFC00（对应 +inf），max 键 0x03FF（对应 -inf）。
uint16_t order_key(uint16_t bits) {
    return (bits & 0x8000u) ? static_cast<uint16_t>(~bits)
                            : static_cast<uint16_t>(bits | 0x8000u);
}

uint16_t key_to_bits(uint16_t key) {
    return (key & 0x8000u) ? static_cast<uint16_t>(key & 0x7FFFu)
                           : static_cast<uint16_t>(~key);
}

uint16_t f16_min(uint16_t a, uint16_t b) {
    return order_key(a) <= order_key(b) ? f16_normalize_zero(a)
                                        : f16_normalize_zero(b);
}

uint16_t f16_max(uint16_t a, uint16_t b) {
    return order_key(a) >= order_key(b) ? f16_normalize_zero(a)
                                        : f16_normalize_zero(b);
}

}  // namespace qstat
