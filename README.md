# qstat —— 激活值取值范围统计与 int8 量化参数

面向 int8 量化校准的确定性激活统计库（C++17，无第三方依赖）。
按通道统计半精度激活张量的取值范围与异常计数，并据此给出 ONNX
`QuantizeLinear` / `DequantizeLinear` 语义下的非对称 int8 参数。

## 目录

```
include/qstat/qstat.h  对外 API（f16 位操作 / ChannelState / Accumulator / QParams / 线格式）
src/float16.cpp        IEEE 754 binary16 位模式与 float 精确互转、有序键
src/stats.cpp          可合并统计、量化参数求解、汇总线格式
src/accumulator.cpp    AVX2 扫描内核 + 可复用线程池 + 分片合并
tests/test_correctness.cpp  独立参照对拍、边界、分片不变性、随机顺序
bench/bench.cpp        吞吐 / 小批延迟 / 汇总量 / 内存基准
```

## 核心设计

### 1. 为什么 8 卡和 64 卡结果不同 —— 以及如何修好
旧做法：每卡各自写 min/max 再浮点汇总，NaN 参与比较、卡数不同导致求和/比较
顺序不同，标度随卡数漂移，NaN 污染整层。qstat 改成**精确、可合并、无舍入**的统计：

- 每通道只存 **min/max 的半精度位模式**（不换算成 float 再合并），
  NaN 只累加计数，±inf 只置一个标志。
- 合并 = 两个 f16 位模式上做**精确 min/max**（返回参与比较者之一，零舍入）
  + NaN 计数整数相加 + inf 标志取或。三者都可交换、可结合、幂等。
- 量化参数由**合并后的区间单点导出**，不含任何“边扫边更新”的浮点累积。
  因此同一份数据无论怎么分片、按什么顺序、分几批调用，最终参数逐位相同。

### 2. 每通道 16 字节、每张量 ≤ 64 字节
- `ChannelState` = `nan_count(8) + min_bits(2) + max_bits(2) + saw_inf(1) + 填充`，
  `sizeof == 16`（`static_assert` 固化）。逻辑数据 13 字节。
- 张量统计由通道统计合并，`sizeof(TensorState) == 16`（上限 64）。
- 内部累积用 SoA（`min_key/max_key/nan/saw_inf` 各自连续），逐列顺序访问。

### 3. 汇总量与卡数无关
- 每卡把各自拥有的通道汇成 `ChannelStats`，线格式 **每通道 12 字节**
  （min 2 + max 2 + `nan_count|inf位` 8；NaN 计数 ≤ 1.6e10 < 2^34，最高位放 inf）。
- 80 层 × 8192 通道 = **7.5 MiB < 11 MiB**，与卡数无关（每卡只发自己那份，
  或把非本卡的通道留空合并）。见基准 `[wire]`。

### 4. 量化参数
非对称 int8，`y = clamp(round(x/scale) + zp)`，`round` 为就近取偶：
- 区间向 0 扩张使 0 落在内部；`zp = round(-128 - lo/scale)`，故 `y = zp` 时
  `x' = 0` 精确成立；`zp ∈ [-128, 127]`。
- `scale = span / (127 - zp)` 一侧的最优值：在 256 个整数零点上取覆盖区间
  所需的最小 scale（整数零点约束下的最小值），再以最多 1+2^-20 的极小因子
  吸收单精度舍入，确保端点不饱和，远低于 1.005 上限（见 `verify_qparams`）。
- 单向范围（全正 / 全负）自动得到 `zp = -128 / 127`；常量、全 0 通道给有限正
  scale（`1.0`）且 `zp=0`。
- ±60000 这类超出 f16 中间量安全范围的正负极值：统计在 f16 里做，参数在 double
  里算，scale 有限正、不溢出。

### 5. 无效通道语义
- 空 / 全 NaN / 出现任何 ±inf 的通道 `valid == false`，`QParams.valid == false`、
  `scale == 0`，**绝不用 0 冒充有效值**。
- `nan_count` 每通道单独报告，可达 1.6e10（64 位）。

### 6. 性能
- AVX2 内核：每 16 个 f16 一条寄存器，4 行展开后在寄存器内先归约再写回，
  把每元素的状态访存摊薄为 1/4；列尾（非 16 倍数）走标量循环，通道尾段不丢。
- 持久线程池跨调用复用，消除小批调用的建池开销；行数多按行切分、否则按列切分。
- 基准目标（单线程 256 MiB < 120 ms、16 线程 < 20 ms、1024×8192 小批 16 线程
  均值 < 2 ms / p99 < 5 ms）受共享机器的内存带宽与负载影响，`make bench` 会打印
  实测值。本机为高负载共享环境，数值随负载波动。

## 构建与测试

```
make test    # 正确性：参照对拍 / 边界 / 分片不变性 / 随机顺序 / 线格式
make bench   # ./bench_runner
```

## 确定性保证（可测试的性质）
- 1~64 份按行分片、任意按列切分、任意批大小与调用顺序 → `ChannelStats` 逐位相同。
- NaN 计数为整数求和；min/max 为位模式精确比较；±0 统一为 +0（`f16_normalize_zero`）。
- 线格式序列化/反序列化往返逐位一致；损坏输入被拒绝。
- 通过 AddressSanitizer / UndefinedBehaviorSanitizer。
