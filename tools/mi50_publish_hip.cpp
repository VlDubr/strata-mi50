// Compare separate and fused publication on an idle gfx906 device.
// hipcc -O3 -std=c++17 --offload-arch=gfx906 -Iengine/src/dsv41_mi50 -Iengine/include/strata/hip_compat -c tools/mi50_publish_hip.cpp -o /tmp/publish.o
// hipcc --offload-arch=gfx906 /tmp/publish.o "$OBJ"/ds4_kernels.cu.o -o /tmp/publish
// /tmp/publish 0
#include "ds4_kernels.cuh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::ds4;

static void check(hipError_t err) {
    if (err == hipSuccess) return;
    std::fprintf(stderr, "%s\n", hipGetErrorString(err));
    std::exit(1);
}

struct Data {
    float x[2*5120], logits[2048], bias[384], alternate[384];
    unsigned long long resident[384];
};

struct Output {
    float w[2*kPicks];
    int idx[2*kPicks];
    unsigned long long plan[2*kPicks];
};

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const int device = std::atoi(argv[1]);
    check(hipSetDevice(device));
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, device));
    if (std::strncmp(prop.gcnArchName, "gfx906", 6) ||
        (prop.gcnArchName[6] && prop.gcnArchName[6] != ':')) return 2;
    std::printf("GPU%d %s\n", device, prop.gcnArchName);
    Req *mail, *mapped;
    check(hipHostMalloc((void**)&mail, sizeof(Req), hipHostMallocMapped | hipHostMallocPortable));
    check(hipHostGetDevicePointer((void**)&mapped, mail, 0));
    Data* in;
    Output* out;
    check(hipMalloc((void**)&in, sizeof(Data)));
    check(hipMalloc((void**)&out, sizeof(Output)));
    hipStream_t stream;
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    hipEvent_t start, stop;
    check(hipEventCreate(&start));
    check(hipEventCreate(&stop));

    std::mt19937 rng(1214);
    auto next = [&] { return (int(rng() % 10000) - 5000) * .001f; };
    Data host;
    static Req expected;
    unsigned seq = 0;
    for (int rows : {1, 2}) for (int cpu : {0, 1, 2}) {
        auto launch = [&](bool fused, unsigned id) {
            route_publish(in->logits, in->bias, 384, 5, rows, 1.25f, in->resident, in->x, 5120,
                          out->idx, out->w, out->plan, mapped, id, stream, in->alternate, 2, 0, 0,
                          0, in->alternate, 1, fused);
        };
        for (int trial = 0; trial < 64; ++trial) {
            for (float& x : host.x) x = next();
            for (float& x : host.logits) x = trial ? next() : 0;
            for (float& x : host.bias) x = trial ? next() : 0;
            for (float& x : host.alternate) x = trial ? next() : 0;
            for (int i = 0; i < 384; ++i)
                host.resident[i] = cpu == 2 || (cpu == 1 && i % 4 == 0) ? 0ull : 0x10000ull + 256*i;
            check(hipMemcpy(in, &host, sizeof(host), hipMemcpyHostToDevice));
            Output values[2];
            for (int mode = 0; mode < 2; ++mode) {
                std::memset(mail, 0x5a, sizeof(Req));
                check(hipMemsetAsync(out, 0x5a, sizeof(Output), stream));
                launch(mode, ++seq);
                check(hipGetLastError());
                // Read the payload before waiting on a HIP event or stream,
                // using exactly the sequence counter observed by serve_lane.
                const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                while (*(volatile unsigned*)&mail->seq != seq)
                    if (std::chrono::steady_clock::now() > until) return 3;
                std::atomic_thread_fence(std::memory_order_acquire);
                if (mail->T != rows || mail->na[0] || mail->na[1]) return 4;
                if (mode) {
                    expected.seq = seq;
                    if (std::memcmp(mail, &expected, sizeof(Req))) return 5;
                }
                check(hipStreamSynchronize(stream));
                if (!mode) std::memcpy(&expected, mail, sizeof(Req));
                check(hipMemcpy(&values[mode], out, sizeof(Output), hipMemcpyDeviceToHost));
                for (int t = 0; t < rows; ++t) {
                    bool transfer = false;
                    for (int i = 0; i < 5; ++i) {
                        int id = mail->ids[t][i];
                        if (id < 0 || id >= 384 || values[mode].idx[t*kPicks+i] != id ||
                            values[mode].w[t*kPicks+i] != mail->w[t][i] ||
                            values[mode].plan[t*kPicks+i] != host.resident[id]) return 6;
                        transfer |= !host.resident[id];
                    }
                    if (transfer && std::memcmp(&host.x[t*5120], mail->x[t], 5120*sizeof(float))) return 7;
                }
            }
            if (std::memcmp(&values[0], &values[1], sizeof(Output))) return 8;
        }
        std::vector<float> times[2];
        for (int r = 0; r < 11; ++r) for (int k = 0; k < 2; ++k) {
            const int mode = k ^ (r & 1);
            check(hipEventRecord(start, stream));
            for (int i = 0; i < 256; ++i) launch(mode, ++seq);
            check(hipEventRecord(stop, stream));
            check(hipEventSynchronize(stop));
            float ms;
            check(hipEventElapsedTime(&ms, start, stop));
            times[mode].push_back(ms * 1000 / 256);
        }
        for (auto& v : times) std::sort(v.begin(), v.end());
        std::printf("rows=%d cpu=%d exact=64 separate=%.3f fused=%.3f us\n",
                    rows, cpu, times[0][5], times[1][5]);
    }
    check(hipEventDestroy(start));
    check(hipEventDestroy(stop));
    check(hipStreamDestroy(stream));
    check(hipFree(in));
    check(hipFree(out));
    check(hipHostFree(mail));
}
