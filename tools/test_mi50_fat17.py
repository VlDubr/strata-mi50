"""Host regression tests. Run with CXX=g++ python3 tools/test_mi50_fat17.py.

Compile the probe unmodified against tiny in-memory HIP/BLAS doubles. These
exercise control flow, input generation and comparison, not GPU arithmetic.
"""

import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest


STUB = r"""
#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using hipStream_t = void*;
using hipEvent_t = void*;
using hipError_t = int;
struct hipDeviceProp_t { const char* gcnArchName = "gfx906"; };
enum { hipSuccess, hipErrorInvalidValue, hipStreamNonBlocking, hipMemcpyDeviceToHost,
       hipMemcpyHostToDevice, HIPBLAS_OP_T, HIPBLAS_OP_N, HIP_R_16F, HIP_R_32F,
       HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT };
const char* hipGetErrorString(int) { return "error"; }
int hipMalloc(void** p, size_t n) { *p = std::malloc(n); return !*p; }
void hipFree(void* p) { std::free(p); }
int hipMemcpy(void* p, const void* q, size_t n, int) { std::memcpy(p,q,n); return 0; }
int hipMemsetAsync(void* p, int c, size_t n, void*) { std::memset(p,c,n); return 0; }
int hipSetDevice(int) { return 0; }
int hipGetDeviceProperties(hipDeviceProp_t*, int) { return 0; }
int hipRuntimeGetVersion(int*) { return 0; }
int hipDriverGetVersion(int*) { return 0; }
int hipGetLastError() { return 0; }
int hipStreamCreateWithFlags(void**, int) { return 0; }
int hipStreamSynchronize(void*) { return 0; }
int hipStreamDestroy(void*) { return 0; }
int hipEventCreate(void**) { std::puts("event"); return 0; }
int hipEventRecord(void*, void*) { return 0; }
int hipEventSynchronize(void*) { return 0; }
int hipEventDestroy(void*) { return 0; }
float elapsed;
int hipEventElapsedTime(float* t, void*, void*) { *t = elapsed; return 0; }
using __half = uint16_t;
// Capture the top 16 bits of each generated float for deterministic seed tests.
__half __float2half_rn(float x) { uint32_t b; std::memcpy(&b, &x, 4); return b >> 16; }

using rocblas_int = int;
using rocblas_status = int;
using hipblasStatus_t = int;
using rocblas_handle = void*;
using hipblasHandle_t = void*;
enum { rocblas_status_success, rocblas_operation_transpose, rocblas_operation_none,
       rocblas_datatype_f16_r, rocblas_datatype_f32_r, rocblas_gemm_algo_standard,
       rocblas_gemm_algo_solution_index, HIPBLAS_STATUS_SUCCESS = 0 };
int rocblas_get_version_string(char*, size_t) { return 0; }
int rocblas_create_handle(void**) { return 0; }
int hipblasCreate(void**) { return 0; }
int hipblasSetStream(void*, void*) { return 0; }
int rocblas_set_stream(void*, void*) { return 0; }
int hipblasDestroy(void*) { return 0; }
int rocblas_destroy_handle(void*) { return 0; }

int hipblasGemmEx(void*, int, int, int m, int n, int, const float*, const void* a,
                  int, int, const void* b, int, int, const float*, void* c, int, int, int, int) {
    std::printf("production a=%u b=%u\n", unsigned(*static_cast<const uint16_t*>(a)),
                unsigned(*static_cast<const uint16_t*>(b)));
    if (!std::getenv("SKIP_WRITE")) std::memset(c, 0, m*n*4);
    elapsed = 2;
    return 0;
}
int rocblas_gemm_ex_get_solutions(void*, int, int, int, int n, int, const float*, const void*,
    int, int, const void*, int, int, const float*, void*, int, int, void*, int, int, int,
    int, int, int* list, int* count) {
    const int ids[] = {INT_MIN, -605559675, -2, -1, 0, 1, 2, INT_MAX, -605559675};
    if (!list) *count = sizeof(ids)/sizeof(int);
    else if (n == 25 && std::getenv("ENUM_ERROR")) return 9;
    else std::copy(ids, ids+*count, list);
    return 0;
}
int rocblas_gemm_ex(void*, int, int, int m, int n, int, const float*, const void*,
    int, int, const void*, int, int, const float*, void* c, int, int, void*, int, int,
    int, int algo, int id, int) {
    std::memset(c, 0, m*n*4);
    if (algo == rocblas_gemm_algo_standard) { std::puts("standard"); return 0; }
    std::printf("candidate %d\n", id);
    elapsed = id == -605559675 ? 0.5f : 1.0f;
    if (id == -2) return 7;
    if (id == 1) static_cast<uint32_t*>(c)[m*n-1] = 0x80000000u; // -0 vs +0
    if (id == 2) static_cast<uint32_t*>(c)[m*n] = 0;
    return 0;
}
"""


class Fat17(unittest.TestCase):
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
                        "-Wextra", "-Werror", "-I", root, Path(__file__).with_name("mi50_fat17.cpp"),
                        "-o", cls.exe], check=True)

    def probe(self, *args, code=0, **env):
        p = subprocess.run([self.exe, "1", "--shape", "down", *args], timeout=15,
                           capture_output=True, text=True, env={**os.environ, **env})
        self.assertEqual(p.returncode, code, p.stdout + p.stderr)
        return p.stdout

    def test_signed_ranges_and_filter(self):
        out = self.probe("24", "--check-only", "--solutions=-2147483648--2147483647",
                         "--solutions", "-605559675,-1-0,2147483646-2147483647", code=5)
        self.assertIn("selected=5", out)
        self.assertIn("exact=5 missing=2 status=reject", out)
        for i in (-2147483648, -605559675, -1, 0, 2147483647):
            self.assertEqual(out.count(f"id={i} status=exact"), 1)

    def test_invalid_args(self):
        for text in ("2147483648", "-2147483649", "-2147483648-2147483647",
                     "-1--2", "-4-", "--5", "1,2x", "1,,2", "1,", ""):
            with self.subTest(text=text):
                self.probe("--solutions", text, code=2)
        for arg in ("--n=0", "--n=-2", "--n=65536", "--seed=-1", "--seed=2147483648",
                    "--seed=1x", "--seed", "--check-only=1"):
            with self.subTest(arg=arg):
                self.probe(arg, code=2)

    def test_negative_winner_despite_rejections(self):
        out = self.probe("24", "--solutions", "0", "--solutions", "all")
        self.assertIn("best shape=down n=24 solution=-605559675 ms=0.500000", out)
        self.assertIn("gain=4.000", out)
        self.assertIn("solutions=8 exact=5 mismatch=1 guard_rejected=1 errors=1 cases_with_exact=1", out)
        self.assertIn("status=mismatch first_diff=122879", out)

    def test_no_exact(self):
        out = self.probe("24", "--solutions", "-2,1,2")
        self.assertIn("solution=none", out)
        self.assertIn("cases_with_exact=0", out)

    def test_check_only(self):
        out = self.probe("--n", "24-26", "26", "--solutions", "-605559675", "--check-only")
        self.assertEqual(out.count("production a="), 3)
        self.assertEqual(out.count("candidate -605559675"), 3)
        self.assertEqual(out.count("status=pass"), 3)
        self.assertNotRegex(out, r"event|standard|best |ms=|gain=")
        self.assertIn("cases_with_exact=3", out)

    def test_check_failures(self):
        out = self.probe("24-26", "--check-only", "--solutions", "-2--1,1-2", code=5)
        self.assertIn("cases=3 solutions=12 exact=3 mismatch=3 guard_rejected=3 errors=3", out)
        out = self.probe("24", "--check-only", "--solutions", "99", code=5)
        self.assertIn("exact=0 missing=1 status=reject", out)
        out = self.probe("24-26", "--check-only", "--solutions", "-1", code=2, ENUM_ERROR="1")
        self.assertIn("get_solutions_status=9", out)
        self.assertIn("n=26 exact=1 missing=0 status=pass", out)
        out = self.probe("24", "--check-only", SKIP_WRITE="1", code=3)
        self.assertIn("nonfinite=122880", out)

    def test_seeds(self):
        def prefix(*args):
            out = self.probe("24", "--check-only", "--solutions", "0", *args)
            return re.search(r"production a=(\d+) b=(\d+)", out).groups()
        original = prefix()
        # Legacy SplitMix64 sequence for down, n=24 (top 16 bits before FP16 conversion).
        self.assertEqual(original, ("48872", "48988"))
        self.assertEqual(original, prefix("--seed=0"))
        other = prefix("--seed", "1")
        self.assertEqual(other, prefix("--seed=1"))
        self.assertNotEqual(original[0], other[0])
        self.assertNotEqual(original[1], other[1])


if __name__ == "__main__":
    unittest.main()
