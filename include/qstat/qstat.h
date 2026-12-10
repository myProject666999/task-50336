// qstat —— 激活值取值范围统计与 int8 非对称量化参数（ONNX QuantizeLinear 语义）
//
// 设计要点
// --------
//  * 统计是精确、可合并、与顺序无关的：每个通道只保存
//      min/max（半精度原始位模式）+ NaN 计数 + “见过无穷”标志。
//    合并 = 两个半精度值上的精确 min/max（按位比较，不产生舍入）
//            + NaN 计数相加 + 无穷标志取或。
//    上述运算都可交换、可结合且不产生舍入，因此同一份校准数据无论
//    按样本分到 1~64 张卡、按通道切给几张卡、按什么批次与顺序调用，
//    合并后的 min/max/NaN 计数/无效标志都逐位相同；量化参数由合并后的
//    区间单点导出，因此也与卡数无关。
//  * 每通道持久状态 16 字节（min 2 + max 2 + NaN 计数 8 + 无穷标志 1 + 填充），
//    落在 16 字节预算内。跨卡汇总线格式每通道 12 字节
//    （无穷标志压进 NaN 计数的最高位；NaN 计数 ≤ 1.6e10 < 2^34）。
//  * 整个张量的统计由通道统计合并得出：min/max 取各通道极值，
//    NaN 计数求和，无穷标志取或；状态 16 字节（上限 64 字节）。
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace qstat {

// -------------------- 半精度（IEEE 754 binary16）位操作 --------------------
// 一律使用位模式，保证与具体 CPU 的 f16 支持无关，并能区分 -0/+0、识别 NaN/inf。
uint16_t f16_from_float(float x);
float f16_to_float(uint16_t bits);
bool f16_is_nan(uint16_t bits);
bool f16_is_inf(uint16_t bits);
bool f16_is_finite(uint16_t bits);
// 把 -0 归一化为 +0；其余位模式保持不变（NaN 保持原样以便识别）。
uint16_t f16_normalize_zero(uint16_t bits);
// 两个 f16 求 min/max：返回参与比较者之一的位模式（无舍入），零归一化为 +0。
uint16_t f16_min(uint16_t a, uint16_t b);
uint16_t f16_max(uint16_t a, uint16_t b);

// ------------------------------ 统计状态 ------------------------------
// 单通道统计。sizeof == 16（<= 16 字节预算）。按位可拷贝。
struct ChannelState {
    // 字段顺序按对齐排列，使 sizeof == 16。
    uint64_t nan_count = 0;
    uint16_t min_bits = 0x7C00u;  // +inf：空集哨兵（未见到有限值）
    uint16_t max_bits = 0xFC00u;  // -inf：空集哨兵
    bool saw_inf = false;         // 见过任何 +inf/-inf：通道无效

    bool empty() const;  // 没有任何有限值（空 / 全 NaN）
    bool valid() const;  // 有有限值且未见过 inf
};
static_assert(sizeof(ChannelState) <= 16, "per-channel budget");

// 整个张量的统计（由通道统计合并得到）。sizeof == 16。
struct TensorState {
    uint64_t nan_count = 0;
    uint16_t min_bits = 0x7C00u;
    uint16_t max_bits = 0xFC00u;
    bool saw_inf = false;

    bool empty() const;
    bool valid() const;
};
static_assert(sizeof(TensorState) <= 64, "tensor budget");

// 合并（可交换、可结合；对每个分片恰好合并一次）。
ChannelState merge_channel(const ChannelState& a, const ChannelState& b);
TensorState merge_tensor(const TensorState& a, const TensorState& b);

// 把单个值喂入统计（参照实现 / 小规模输入）。
void observe(ChannelState& s, uint16_t bits);
void observe(TensorState& s, uint16_t bits);

// ------------------------------ 量化参数 ------------------------------
// ONNX QuantizeLinear / DequantizeLinear 的非对称 int8 定义：
//   y      = clamp(round(x / scale) + zero_point, -128, 127)
//   x'     = (y - zero_point) * scale
// 其中 round 为“就近取偶”。要求：
//   * 可表示区间 [(-128-zp)*scale, (127-zp)*scale] 包含 0，且 y = zp 时 x' 精确为 0；
//   * zero_point 为 [-128,127] 内的整数；
//   * 区间内每个值的量化-反量化误差 <= 0.5*scale（外加一次单精度舍入）；
//   * scale 不超过覆盖该范围所需最小 scale 的 1.005 倍。
struct QParams {
    bool valid = false;    // 空 / 全 NaN / 含 inf 的通道为 false
    float scale = 0.0f;    // valid 时为有限正数
    int32_t zero_point = 0;
};

QParams compute_qparams(const ChannelState& s);
QParams compute_qparams(const TensorState& s);
// 由已确认有效的有限 f16 区间导出参数（min_bits <= max_bits，可能有 min==max）。
// 在 256 个整数零点上取覆盖区间所需的最小 scale，是整数零点约束下的最优解。
QParams qparams_from_range(uint16_t min_bits, uint16_t max_bits);

// ------------------------------ 汇总记录 ------------------------------
// 一张卡 / 一个分片的汇总：与通道总数同长，未拥有的通道留空（空集）。
struct ChannelStats {
    size_t channel_count = 0;
    std::vector<ChannelState> channels;
    TensorState tensor;  // 由 channels 导出（线格式里不单独传输）

    ChannelStats() = default;
    explicit ChannelStats(size_t channels);
    void recompute_tensor();
};

// 合并两个分片（要求通道数相同；空通道是单位元）。
ChannelStats merge_stats(const ChannelStats& a, const ChannelStats& b);

// 线格式：magic(4) + version(4) + channel_count(8) + channel_count*12 字节。
// 每通道：[min_bits u16][max_bits u16][nan_count u64（bit63 = saw_inf）]。
// 80 层 × 8192 通道 ≈ 7.9 MB < 11 MB；数据量与卡数无关。
size_t serialized_size(size_t channel_count);
void serialize(const ChannelStats& s, std::vector<uint8_t>& out);
bool deserialize(const uint8_t* data, size_t size, ChannelStats& out);

// ------------------------------ 累积器 ------------------------------
// 逐批累积。数据布局 [tokens][total_channels]，元素为 binary16 位模式。
// 同一份数据无论按 1~64 份分片、按通道切分、按任意批大小与顺序喂入，
// 最终 ChannelStats 逐位相同（NaN 计数为整数求和）。
// 半精度位模式 <-> 有序键（内部使用，也导出便于测试）。
uint16_t order_key(uint16_t bits);
uint16_t key_to_bits(uint16_t key);

namespace detail {
class ThreadPool;  // 仅供 Accumulator 使用的内部线程池
struct Local;      // 每线程工作区
}  // namespace detail

class Accumulator {
public:
    explicit Accumulator(size_t channels);
    ~Accumulator();
    Accumulator(Accumulator&&) noexcept;
    Accumulator& operator=(Accumulator&&) noexcept;
    Accumulator(const Accumulator&) = delete;
    Accumulator& operator=(const Accumulator&) = delete;

    size_t channels() const { return channels_; }

    // 累积一整块（全部通道）。threads <= 0 表示自动。
    void accumulate(const uint16_t* data, size_t tokens, int threads = 1);
    // 只累积列区间 [col_begin, col_begin+col_count)，行跨度 total_channels。
    void accumulate_range(const uint16_t* data, size_t tokens,
                          size_t total_channels, size_t col_begin,
                          size_t col_count, int threads = 1);

    // 合并另一份同通道数的累积器 / 汇总。
    void merge(const Accumulator& other);
    void merge(const ChannelStats& stats);

    // 快照。
    ChannelStats snapshot() const;
    TensorState tensor_state() const;
    ChannelState channel_state(size_t c) const;

    // 便捷：直接取参数。
    QParams channel_qparams(size_t c) const;
    QParams tensor_qparams() const;

    // 重置为“已累积 0 个元素”（保留通道数）。
    void reset();

private:
    size_t channels_ = 0;
    // 持久状态（SoA）：f16 有序键（见 .cpp），13 字节有效数据，16 字节对齐开销。
    std::vector<uint16_t> min_key_;  // +inf 键（0xFC00）为空集哨兵
    std::vector<uint16_t> max_key_;  // -inf 键（0x03FF）为空集哨兵
    std::vector<uint64_t> nan_;
    std::vector<uint8_t> saw_inf_;

    std::unique_ptr<detail::ThreadPool> pool_;
    std::vector<std::unique_ptr<detail::Local>> locals_;

    void accumulate_impl(const uint16_t* data, size_t tokens,
                         size_t total_channels, size_t col_begin, size_t col_count,
                         int threads);
};

// 半精度位模式 <-> 有序键（内部使用，也导出便于测试）。
uint16_t order_key(uint16_t bits);
uint16_t key_to_bits(uint16_t key);

}  // namespace qstat
