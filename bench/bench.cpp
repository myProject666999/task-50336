// 性能基准：对照需求中的单线程/多线程扫描吞吐、小批延迟、汇总量与内存。
#include "qstat/qstat.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <thread>
#include <vector>

using namespace qstat;
using clock_ = std::chrono::steady_clock;

static double ms_since(clock_::time_point t0) {
    return std::chrono::duration<double, std::milli>(clock_::now() - t0).count();
}

static std::vector<uint16_t> make_tensor(size_t tokens, size_t channels,
                                         uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint16_t> d(tokens * channels);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (size_t i = 0; i < d.size(); ++i) {
        float v = nd(rng);
        if ((rng() % 100000) == 0) v = std::numeric_limits<float>::quiet_NaN();
        d[i] = f16_from_float(v);
    }
    return d;
}

int main() {
    const size_t C = 8192;

    // 1) 单次大张量：16384 词元 × 8192 通道 = 256 MiB
    {
        const size_t T = 16384;
        auto d = make_tensor(T, C, 1);
        const double mib = double(d.size()) * 2 / (1024.0 * 1024.0);
        for (int threads : {1, 16}) {
            Accumulator acc(C);
            double best = 1e9;
            for (int rep = 0; rep < 3; ++rep) {
                acc.reset();
                auto t0 = clock_::now();
                acc.accumulate(d.data(), T, threads);
                best = std::min(best, ms_since(t0));
            }
            std::printf("[scan  %2d th] %7.2f ms  %6.0f MiB/s  (%zu x %zu)\n",
                        threads, best, mib / (best / 1000.0), T, C);
        }
    }

    // 2) 小批延迟：1024 词元 × 8192 通道，16 线程；平均与 p99
    {
        const size_t T = 1024;
        auto d = make_tensor(T, C, 2);
        Accumulator acc(C);
        const int n = 400;
        std::vector<double> lat;
        lat.reserve(n);
        // 预热
        for (int i = 0; i < 20; ++i) acc.accumulate(d.data(), T, 16);
        for (int i = 0; i < n; ++i) {
            auto t0 = clock_::now();
            acc.accumulate(d.data(), T, 16);
            lat.push_back(ms_since(t0));
        }
        std::sort(lat.begin(), lat.end());
        double sum = 0;
        for (double x : lat) sum += x;
        std::printf("[smallb 16 th] avg %.3f ms  p99 %.3f ms  (%zu x %zu)\n",
                    sum / lat.size(), lat[size_t(lat.size() * 0.99)], T, C);
    }

    // 3) 汇总量：80 层 × 8192 通道，每层一份 ChannelStats 序列化
    {
        std::vector<uint8_t> buf;
        size_t total = 0;
        for (int layer = 0; layer < 80; ++layer) {
            ChannelStats s(C);
            serialize(s, buf);
            total += buf.size();
        }
        std::printf("[wire] 80 layers x %zu ch = %.3f MiB (per-channel %zu B)\n",
                    C, double(total) / (1024.0 * 1024.0),
                    serialized_size(1) - serialized_size(0));
        std::printf("[state] sizeof(ChannelState)=%zu  sizeof(TensorState)=%zu\n",
                    sizeof(ChannelState), sizeof(TensorState));
    }

    // 4) 32768 通道上限：小规模可行性
    {
        const size_t T = 64;
        auto d = make_tensor(T, 32768, 3);
        Accumulator acc(32768);
        auto t0 = clock_::now();
        acc.accumulate(d.data(), T, 16);
        std::printf("[maxch] %zu x 32768 in %.2f ms\n", T, ms_since(t0));
    }
    return 0;
}
