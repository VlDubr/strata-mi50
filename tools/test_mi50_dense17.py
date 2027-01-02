"""CPU regression test for mi50_dense17.cpp. CXX=g++ or clang++, no GPU needed."""

import os
from pathlib import Path
import runpy
import subprocess
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
# Reuse the fat probe's CPU allocation, event and BLAS type definitions.
STUB = runpy.run_path(str(HERE / "test_mi50_fat17.py"))["STUB"].split("int hipblasGemmEx(")[0]
STUB += r"""
#include <cassert>
constexpr int hipMemcpyDeviceToDevice = 77;
int hipMemcpyAsync(void* p, const void* q, size_t n, int kind, void*) {
    if (kind == hipMemcpyDeviceToHost) assert(n == 16);
    return hipMemcpy(p,q,n,kind);
}
#define __global__
struct dim3 { unsigned x; explicit dim3(unsigned v=0) : x(v) {} };
dim3 gridDim, blockDim, blockIdx, threadIdx;
void atomicMin(unsigned* dst, unsigned v) { *dst = std::min(*dst,v); }
// Execute each grid-stride loop serially with a tiny grid.
#define hipLaunchKernelGGL(kernel, grid, block, shared, stream, ...) do { \
    (void)(stream); gridDim.x = 2; blockDim.x = 4; \
    for (blockIdx.x = 0; blockIdx.x < gridDim.x; ++blockIdx.x) \
        for (threadIdx.x = 0; threadIdx.x < blockDim.x; ++threadIdx.x) kernel(__VA_ARGS__); \
} while (false)

void fill(int m, int n, void* c, int ldc) {
    for (int r = 0; r < n; ++r) std::memset(static_cast<unsigned*>(c)+r*ldc, 0, m*4);
}
unsigned a0;
int hipblasGemmEx(void*, int, int, int m, int n, int k, const float*, const void* a,
                  int, int lda, const void*, int, int ldb, const float*, void* c, int, int ldc, int, int) {
    assert(lda == k && ldb >= k && ldc >= m);
    a0 = *static_cast<const unsigned*>(a);
    if (!std::getenv("SKIP_WRITE")) fill(m,n,c,ldc);
    elapsed = 2;
    return 0;
}
int rocblas_gemm_ex_get_solutions(void*, int, int, int, int, int, const float*, const void*,
    int, int, const void*, int, int, const float*, void*, int, int, void*, int, int, int,
    int, int, int* list, int* count) {
    const int ids[] = {-2,1,2,3,4,5,-605559675,-605559675};
    if (!list) *count = sizeof(ids)/sizeof(int);
    else std::copy(ids,ids+*count,list);
    return 0;
}
int rocblas_gemm_ex(void*, int, int, int m, int n, int, const float*, const void* a,
    int, int, const void*, int, int, const float*, void* c, int, int ldc, void*, int, int,
    int, int algo, int id, int) {
    assert(algo == rocblas_gemm_algo_solution_index);
    assert(*static_cast<const unsigned*>(a) == a0);
    if (id == -2) return 7;
    auto* out = static_cast<unsigned*>(c);
    const int last = (n-1)*ldc + m-1;
    fill(m,n,c,ldc);
    if (id == 1) out[last] = 0x80000000u;  // +0 vs -0
    if (id == 2) out[-1] = 0;
    if (id == 3) out[last+1] = 0;
    if (id == 4) *static_cast<unsigned*>(const_cast<void*>(a)) ^= 1;
    if (id == 5) out[last] = UINT_MAX;     // unwritten
    elapsed = 0.5;
    return 0;
}
"""


class Dense17(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for header in ("hip/hip_runtime.h", "hip/hip_fp16.h", "hipblas/hipblas.h",
                       "hipblas/hipblas-version.h", "rocblas/rocblas.h"):
            path = root / header
            path.parent.mkdir(exist_ok=True)
            path.write_text(STUB if header == "hip/hip_runtime.h" else "")
        cls.exe = root / "probe"
        subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-O2", "-Wall",
                        "-Wextra", "-Werror", "-I", root, HERE / "mi50_dense17.cpp",
                        "-o", cls.exe], check=True)

    def probe(self, *args, code=0, **env):
        run = subprocess.run([self.exe, *map(str, args)], capture_output=True, text=True,
                             env={**os.environ, **env}, timeout=30)
        self.assertEqual(run.returncode, code, run.stdout + run.stderr)
        return run.stdout

    def test_shapes(self):
        lines = self.probe("--list").splitlines()
        expected = [
            (6528,768,1280,1280,32768,0,0), (128,768,1280,1280,32768,0,32640),
            (1024,768,4096,32768,8192,28672,7168), (1024,768,8192,8192,5120,0,0),
            (1536,3072,5120,5120,2304,0,0), (768,3072,5120,5120,2304,0,1536),
            (3584,3072,2304,2304,5120,0,0), (1536,3072,2304,2304,5120,0,3584),
            (1280,3072,5120,5120,1280,0,0), (512,3072,5120,5120,512,0,0),
        ]
        self.assertEqual(len(lines), len(expected))
        for i, (line, shape) in enumerate(zip(lines, expected)):
            data = dict(x.split("=") for x in line.split()[1:])
            self.assertEqual(int(data["index"]), i)
            self.assertEqual(data["lda"], data["k"])
            self.assertEqual(tuple(int(data[k]) for k in "m n k ldb ldc b0 c0".split()), shape)

    def test_guard_and_signed_best(self):
        out = self.probe(0, 5, 5, 3, 0)
        self.assertIn("status=mismatch row=3071 col=767", out)
        self.assertIn("tested=7 exact=1 mismatch=2 guard_rejected=3 errors=1 missing=0", out)
        self.assertIn("best=-605559675 ms=0.500000 default_ms=2.000000 gain=4.000", out)

    def test_check_only(self):
        out = self.probe(1, 1, 2, 0, 1, "-605559675")
        self.assertEqual(out.count("tested=1 exact=1"), 2)
        self.assertNotRegex(out, r"ms=|event|gain=")
        out = self.probe(1, 3, 3, 0, 2, "-605559675,99", code=5)
        self.assertIn("missing=1", out)
        self.probe(1, 3, 3, 0, 2, "1", code=5)
        self.probe(1, 3, 3, 0, 2, code=3, SKIP_WRITE="1")

    def test_bounds(self):
        for args in [(1,0,10,1,0), (1,3,2,1,0), (1,0,1,-1,0),
                     (1,0,1,3,-1), (1,1,1,3,1,"-2147483649"), ()]:
            self.probe(*args, code=2)


if __name__ == "__main__":
    unittest.main()
