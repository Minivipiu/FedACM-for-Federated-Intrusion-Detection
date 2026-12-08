"""Native fused CPU kernels for TabularFedACM (100% bit-exact with PyTorch CPU).

Combines:
- Bit-exact AVX-512 SGEMM microkernel (sequential-K FMA, 0 diffs vs MKL sgemm_,
  hitting Zen 5's full 512-bit FMA throughput with fused bias + optional ReLU).
- Direct MKL VML (vsSqrt) with subnormal/zero bypass and SLEEF (Sleef_expf16 /
  Sleef_logf16) for exact CE/KD/softmax/entropy.
- AVX-512 exact PyTorch MT19937 fused ReLU+Dropout.
- Full bit-exact support for all methods/comparators: FedACM, FedAvg, FedAvg+NCM,
  FedProx, FedProto, FedProK (feature replay), LwF, EWC, and Mask-CE.
- Fast streaming C++ inference/extraction kernels for evaluate, reextract, and
  concept extraction (minimal memory footprint, zero DataLoader overhead).
"""
from __future__ import annotations

import ctypes
import fcntl
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import torch

_CPP_SOURCE = r"""
#include <ATen/ATen.h>
#include <ATen/CPUGeneratorImpl.h>
#include <ATen/ops/_log_softmax_cpu_dispatch.h>
#include <ATen/ops/_log_softmax_backward_data_cpu_dispatch.h>
#include <ATen/ops/_cdist_forward.h>
#include <ATen/ops/_cdist_backward.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <vector>

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__BMI2__)
#include <immintrin.h>
#define FEDACM_AVX512 1
#else
#define FEDACM_AVX512 0
#endif

typedef void (*sgemm_fn)(
    const char*, const char*, const int*, const int*, const int*,
    const float*, const float*, const int*, const float*, const int*,
    const float*, float*, const int*
);
typedef void (*vssqrt_fn)(const int, const float*, float*);
typedef void (*vsln_fn)(const int, const float*, float*);
#if FEDACM_AVX512
typedef __m512 (*sleef16_fn)(__m512);
static sleef16_fn g_sleef_exp = nullptr;
static sleef16_fn g_sleef_log = nullptr;
#endif
static sgemm_fn g_sgemm = nullptr;
static vssqrt_fn g_vssqrt = nullptr;
static vsln_fn g_vsln = nullptr;

extern "C" int init_kernel(const char* libtorch_cpu_path) {
    void* handle = dlopen(libtorch_cpu_path, RTLD_LAZY | RTLD_NOLOAD);
    if (!handle) handle = dlopen(libtorch_cpu_path, RTLD_LAZY);
    if (!handle) return 0;
    g_sgemm = (sgemm_fn)dlsym(handle, "sgemm_");
    g_vssqrt = (vssqrt_fn)dlsym(handle, "vsSqrt");
    g_vsln = (vsln_fn)dlsym(handle, "vsLn");
#if FEDACM_AVX512
    g_sleef_exp = (sleef16_fn)dlsym(handle, "Sleef_expf16_u10avx512f");
    g_sleef_log = (sleef16_fn)dlsym(handle, "Sleef_logf16_u10avx512f");
#endif
    return (g_sgemm != nullptr && g_vssqrt != nullptr) ? 1 : 0;
}

// 64-byte-aligned single-allocation scratch arena matching PyTorch's c10::alloc_cpu alignment.
struct AlignedArena {
    uint8_t* base = nullptr;
    size_t cap = 0;
    size_t off = 0;
    explicit AlignedArena(size_t bytes) {
        cap = (bytes + 63ULL) & ~63ULL;
        void* p = nullptr;
        if (posix_memalign(&p, 64, cap) == 0) base = static_cast<uint8_t*>(p);
    }
    ~AlignedArena() { std::free(base); }
    template <typename T>
    T* alloc(size_t count) {
        size_t sz = ((count * sizeof(T)) + 63ULL) & ~63ULL;
        T* ptr = reinterpret_cast<T*>(base + off);
        off += sz;
        return ptr;
    }
    template <typename T>
    T* calloc(size_t count) {
        T* ptr = alloc<T>(count);
        std::memset(ptr, 0, count * sizeof(T));
        return ptr;
    }
};

#if FEDACM_AVX512
// Fast 8x8 AVX2 blocked transpose: src[rows, cols] -> dst[cols, rows].
static inline void transpose_f32(const float* __restrict__ src, float* __restrict__ dst, int rows, int cols) {
    int r = 0;
    for (; r + 8 <= rows; r += 8) {
        int c = 0;
        for (; c + 8 <= cols; c += 8) {
            __m256 r0 = _mm256_loadu_ps(src + (r + 0) * cols + c);
            __m256 r1 = _mm256_loadu_ps(src + (r + 1) * cols + c);
            __m256 r2 = _mm256_loadu_ps(src + (r + 2) * cols + c);
            __m256 r3 = _mm256_loadu_ps(src + (r + 3) * cols + c);
            __m256 r4 = _mm256_loadu_ps(src + (r + 4) * cols + c);
            __m256 r5 = _mm256_loadu_ps(src + (r + 5) * cols + c);
            __m256 r6 = _mm256_loadu_ps(src + (r + 6) * cols + c);
            __m256 r7 = _mm256_loadu_ps(src + (r + 7) * cols + c);
            __m256 t0 = _mm256_unpacklo_ps(r0, r1), t1 = _mm256_unpackhi_ps(r0, r1);
            __m256 t2 = _mm256_unpacklo_ps(r2, r3), t3 = _mm256_unpackhi_ps(r2, r3);
            __m256 t4 = _mm256_unpacklo_ps(r4, r5), t5 = _mm256_unpackhi_ps(r4, r5);
            __m256 t6 = _mm256_unpacklo_ps(r6, r7), t7 = _mm256_unpackhi_ps(r6, r7);
            __m256 u0 = _mm256_shuffle_ps(t0, t2, 0x44), u1 = _mm256_shuffle_ps(t0, t2, 0xEE);
            __m256 u2 = _mm256_shuffle_ps(t1, t3, 0x44), u3 = _mm256_shuffle_ps(t1, t3, 0xEE);
            __m256 u4 = _mm256_shuffle_ps(t4, t6, 0x44), u5 = _mm256_shuffle_ps(t4, t6, 0xEE);
            __m256 u6 = _mm256_shuffle_ps(t5, t7, 0x44), u7 = _mm256_shuffle_ps(t5, t7, 0xEE);
            _mm256_storeu_ps(dst + (c + 0) * rows + r, _mm256_permute2f128_ps(u0, u4, 0x20));
            _mm256_storeu_ps(dst + (c + 1) * rows + r, _mm256_permute2f128_ps(u1, u5, 0x20));
            _mm256_storeu_ps(dst + (c + 2) * rows + r, _mm256_permute2f128_ps(u2, u6, 0x20));
            _mm256_storeu_ps(dst + (c + 3) * rows + r, _mm256_permute2f128_ps(u3, u7, 0x20));
            _mm256_storeu_ps(dst + (c + 4) * rows + r, _mm256_permute2f128_ps(u0, u4, 0x31));
            _mm256_storeu_ps(dst + (c + 5) * rows + r, _mm256_permute2f128_ps(u1, u5, 0x31));
            _mm256_storeu_ps(dst + (c + 6) * rows + r, _mm256_permute2f128_ps(u2, u6, 0x31));
            _mm256_storeu_ps(dst + (c + 7) * rows + r, _mm256_permute2f128_ps(u3, u7, 0x31));
        }
        for (; c < cols; ++c)
            for (int rr = 0; rr < 8; ++rr) dst[c * rows + r + rr] = src[(r + rr) * cols + c];
    }
    for (; r < rows; ++r)
        for (int c = 0; c < cols; ++c) dst[c * rows + r] = src[r * cols + c];
}

// Bit-exact sequential-K AVX-512 SGEMM microkernel (0 diffs vs MKL sgemm_ for K <= 128).
// Computes C[M, N] = op(A)[M, K] @ B[K, N] (+ bias[N]) (optional ReLU).
// If ACCUM_C is true, adds result to existing C (used for FedProK replay classifier grad).
template <bool A_TRANS, bool ADD_BIAS, bool RELU_OUT, bool ACCUM_C = false>
static inline void gemm_avx512_core(
    const float* __restrict__ A, int lda,
    const float* __restrict__ B, int ldb,
    const float* __restrict__ bias,
    float* __restrict__ C, int ldc,
    int M, int N, int K
) {
    auto a_ptr = [&](int i, int k) -> const float* {
        if constexpr (!A_TRANS) return A + i * lda + k;
        else return A + k * lda + i;
    };

    int j = 0;
    for (; j + 64 <= N; j += 64) {
        __m512 vb0, vb1, vb2, vb3;
        if constexpr (ADD_BIAS) {
            vb0 = _mm512_loadu_ps(bias + j + 0);
            vb1 = _mm512_loadu_ps(bias + j + 16);
            vb2 = _mm512_loadu_ps(bias + j + 32);
            vb3 = _mm512_loadu_ps(bias + j + 48);
        }
        const __m512 vz = _mm512_setzero_ps();
        int i = 0;
        for (; i + 6 <= M; i += 6) {
            __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps(), c02 = _mm512_setzero_ps(), c03 = _mm512_setzero_ps();
            __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps(), c12 = _mm512_setzero_ps(), c13 = _mm512_setzero_ps();
            __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps(), c22 = _mm512_setzero_ps(), c23 = _mm512_setzero_ps();
            __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps(), c32 = _mm512_setzero_ps(), c33 = _mm512_setzero_ps();
            __m512 c40 = _mm512_setzero_ps(), c41 = _mm512_setzero_ps(), c42 = _mm512_setzero_ps(), c43 = _mm512_setzero_ps();
            __m512 c50 = _mm512_setzero_ps(), c51 = _mm512_setzero_ps(), c52 = _mm512_setzero_ps(), c53 = _mm512_setzero_ps();
            for (int k = 0; k < K; ++k) {
                const float* br = B + k * ldb + j;
                __m512 b0 = _mm512_loadu_ps(br + 0);
                __m512 b1 = _mm512_loadu_ps(br + 16);
                __m512 b2 = _mm512_loadu_ps(br + 32);
                __m512 b3 = _mm512_loadu_ps(br + 48);
                __m512 a;
                a = _mm512_set1_ps(*a_ptr(i + 0, k)); c00 = _mm512_fmadd_ps(a, b0, c00); c01 = _mm512_fmadd_ps(a, b1, c01); c02 = _mm512_fmadd_ps(a, b2, c02); c03 = _mm512_fmadd_ps(a, b3, c03);
                a = _mm512_set1_ps(*a_ptr(i + 1, k)); c10 = _mm512_fmadd_ps(a, b0, c10); c11 = _mm512_fmadd_ps(a, b1, c11); c12 = _mm512_fmadd_ps(a, b2, c12); c13 = _mm512_fmadd_ps(a, b3, c13);
                a = _mm512_set1_ps(*a_ptr(i + 2, k)); c20 = _mm512_fmadd_ps(a, b0, c20); c21 = _mm512_fmadd_ps(a, b1, c21); c22 = _mm512_fmadd_ps(a, b2, c22); c23 = _mm512_fmadd_ps(a, b3, c23);
                a = _mm512_set1_ps(*a_ptr(i + 3, k)); c30 = _mm512_fmadd_ps(a, b0, c30); c31 = _mm512_fmadd_ps(a, b1, c31); c32 = _mm512_fmadd_ps(a, b2, c32); c33 = _mm512_fmadd_ps(a, b3, c33);
                a = _mm512_set1_ps(*a_ptr(i + 4, k)); c40 = _mm512_fmadd_ps(a, b0, c40); c41 = _mm512_fmadd_ps(a, b1, c41); c42 = _mm512_fmadd_ps(a, b2, c42); c43 = _mm512_fmadd_ps(a, b3, c43);
                a = _mm512_set1_ps(*a_ptr(i + 5, k)); c50 = _mm512_fmadd_ps(a, b0, c50); c51 = _mm512_fmadd_ps(a, b1, c51); c52 = _mm512_fmadd_ps(a, b2, c52); c53 = _mm512_fmadd_ps(a, b3, c53);
            }
            auto store4 = [&](int row, __m512 v0, __m512 v1, __m512 v2, __m512 v3) {
                float* cr = C + row * ldc + j;
                if constexpr (ADD_BIAS) { v0 = _mm512_add_ps(v0, vb0); v1 = _mm512_add_ps(v1, vb1); v2 = _mm512_add_ps(v2, vb2); v3 = _mm512_add_ps(v3, vb3); }
                if constexpr (RELU_OUT) { v0 = _mm512_max_ps(v0, vz); v1 = _mm512_max_ps(v1, vz); v2 = _mm512_max_ps(v2, vz); v3 = _mm512_max_ps(v3, vz); }
                if constexpr (ACCUM_C) {
                    v0 = _mm512_add_ps(_mm512_loadu_ps(cr + 0), v0);
                    v1 = _mm512_add_ps(_mm512_loadu_ps(cr + 16), v1);
                    v2 = _mm512_add_ps(_mm512_loadu_ps(cr + 32), v2);
                    v3 = _mm512_add_ps(_mm512_loadu_ps(cr + 48), v3);
                }
                _mm512_storeu_ps(cr + 0, v0); _mm512_storeu_ps(cr + 16, v1); _mm512_storeu_ps(cr + 32, v2); _mm512_storeu_ps(cr + 48, v3);
            };
            store4(i + 0, c00, c01, c02, c03); store4(i + 1, c10, c11, c12, c13);
            store4(i + 2, c20, c21, c22, c23); store4(i + 3, c30, c31, c32, c33);
            store4(i + 4, c40, c41, c42, c43); store4(i + 5, c50, c51, c52, c53);
        }
        for (; i < M; ++i) {
            __m512 c0 = _mm512_setzero_ps(), c1 = _mm512_setzero_ps(), c2 = _mm512_setzero_ps(), c3 = _mm512_setzero_ps();
            for (int k = 0; k < K; ++k) {
                const float* br = B + k * ldb + j;
                __m512 a = _mm512_set1_ps(*a_ptr(i, k));
                c0 = _mm512_fmadd_ps(a, _mm512_loadu_ps(br + 0), c0);
                c1 = _mm512_fmadd_ps(a, _mm512_loadu_ps(br + 16), c1);
                c2 = _mm512_fmadd_ps(a, _mm512_loadu_ps(br + 32), c2);
                c3 = _mm512_fmadd_ps(a, _mm512_loadu_ps(br + 48), c3);
            }
            float* cr = C + i * ldc + j;
            if constexpr (ADD_BIAS) { c0 = _mm512_add_ps(c0, vb0); c1 = _mm512_add_ps(c1, vb1); c2 = _mm512_add_ps(c2, vb2); c3 = _mm512_add_ps(c3, vb3); }
            if constexpr (RELU_OUT) { c0 = _mm512_max_ps(c0, vz); c1 = _mm512_max_ps(c1, vz); c2 = _mm512_max_ps(c2, vz); c3 = _mm512_max_ps(c3, vz); }
            if constexpr (ACCUM_C) {
                c0 = _mm512_add_ps(_mm512_loadu_ps(cr + 0), c0);
                c1 = _mm512_add_ps(_mm512_loadu_ps(cr + 16), c1);
                c2 = _mm512_add_ps(_mm512_loadu_ps(cr + 32), c2);
                c3 = _mm512_add_ps(_mm512_loadu_ps(cr + 48), c3);
            }
            _mm512_storeu_ps(cr + 0, c0); _mm512_storeu_ps(cr + 16, c1); _mm512_storeu_ps(cr + 32, c2); _mm512_storeu_ps(cr + 48, c3);
        }
    }
    for (; j + 32 <= N; j += 32) {
        __m512 vb0, vb1;
        if constexpr (ADD_BIAS) {
            vb0 = _mm512_loadu_ps(bias + j + 0);
            vb1 = _mm512_loadu_ps(bias + j + 16);
        }
        const __m512 vz = _mm512_setzero_ps();
        int i = 0;
        for (; i + 8 <= M; i += 8) {
            __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps();
            __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps();
            __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps();
            __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps();
            __m512 c40 = _mm512_setzero_ps(), c41 = _mm512_setzero_ps();
            __m512 c50 = _mm512_setzero_ps(), c51 = _mm512_setzero_ps();
            __m512 c60 = _mm512_setzero_ps(), c61 = _mm512_setzero_ps();
            __m512 c70 = _mm512_setzero_ps(), c71 = _mm512_setzero_ps();
            for (int k = 0; k < K; ++k) {
                const float* br = B + k * ldb + j;
                __m512 b0 = _mm512_loadu_ps(br + 0);
                __m512 b1 = _mm512_loadu_ps(br + 16);
                __m512 a;
                a = _mm512_set1_ps(*a_ptr(i + 0, k)); c00 = _mm512_fmadd_ps(a, b0, c00); c01 = _mm512_fmadd_ps(a, b1, c01);
                a = _mm512_set1_ps(*a_ptr(i + 1, k)); c10 = _mm512_fmadd_ps(a, b0, c10); c11 = _mm512_fmadd_ps(a, b1, c11);
                a = _mm512_set1_ps(*a_ptr(i + 2, k)); c20 = _mm512_fmadd_ps(a, b0, c20); c21 = _mm512_fmadd_ps(a, b1, c21);
                a = _mm512_set1_ps(*a_ptr(i + 3, k)); c30 = _mm512_fmadd_ps(a, b0, c30); c31 = _mm512_fmadd_ps(a, b1, c31);
                a = _mm512_set1_ps(*a_ptr(i + 4, k)); c40 = _mm512_fmadd_ps(a, b0, c40); c41 = _mm512_fmadd_ps(a, b1, c41);
                a = _mm512_set1_ps(*a_ptr(i + 5, k)); c50 = _mm512_fmadd_ps(a, b0, c50); c51 = _mm512_fmadd_ps(a, b1, c51);
                a = _mm512_set1_ps(*a_ptr(i + 6, k)); c60 = _mm512_fmadd_ps(a, b0, c60); c61 = _mm512_fmadd_ps(a, b1, c61);
                a = _mm512_set1_ps(*a_ptr(i + 7, k)); c70 = _mm512_fmadd_ps(a, b0, c70); c71 = _mm512_fmadd_ps(a, b1, c71);
            }
            auto store2 = [&](int row, __m512 v0, __m512 v1) {
                float* cr = C + row * ldc + j;
                if constexpr (ADD_BIAS) { v0 = _mm512_add_ps(v0, vb0); v1 = _mm512_add_ps(v1, vb1); }
                if constexpr (RELU_OUT) { v0 = _mm512_max_ps(v0, vz); v1 = _mm512_max_ps(v1, vz); }
                if constexpr (ACCUM_C) {
                    v0 = _mm512_add_ps(_mm512_loadu_ps(cr + 0), v0);
                    v1 = _mm512_add_ps(_mm512_loadu_ps(cr + 16), v1);
                }
                _mm512_storeu_ps(cr + 0, v0); _mm512_storeu_ps(cr + 16, v1);
            };
            store2(i + 0, c00, c01); store2(i + 1, c10, c11); store2(i + 2, c20, c21); store2(i + 3, c30, c31);
            store2(i + 4, c40, c41); store2(i + 5, c50, c51); store2(i + 6, c60, c61); store2(i + 7, c70, c71);
        }
        for (; i < M; ++i) {
            __m512 c0 = _mm512_setzero_ps(), c1 = _mm512_setzero_ps();
            for (int k = 0; k < K; ++k) {
                const float* br = B + k * ldb + j;
                __m512 a = _mm512_set1_ps(*a_ptr(i, k));
                c0 = _mm512_fmadd_ps(a, _mm512_loadu_ps(br + 0), c0);
                c1 = _mm512_fmadd_ps(a, _mm512_loadu_ps(br + 16), c1);
            }
            float* cr = C + i * ldc + j;
            if constexpr (ADD_BIAS) { c0 = _mm512_add_ps(c0, vb0); c1 = _mm512_add_ps(c1, vb1); }
            if constexpr (RELU_OUT) { c0 = _mm512_max_ps(c0, vz); c1 = _mm512_max_ps(c1, vz); }
            if constexpr (ACCUM_C) {
                c0 = _mm512_add_ps(_mm512_loadu_ps(cr + 0), c0);
                c1 = _mm512_add_ps(_mm512_loadu_ps(cr + 16), c1);
            }
            _mm512_storeu_ps(cr + 0, c0); _mm512_storeu_ps(cr + 16, c1);
        }
    }
    for (; j < N; j += 16) {
        int rem = N - j;
        __mmask16 km = (rem >= 16) ? 0xFFFF : static_cast<__mmask16>((1U << rem) - 1U);
        __m512 vb0;
        if constexpr (ADD_BIAS) vb0 = _mm512_maskz_loadu_ps(km, bias + j);
        const __m512 vz = _mm512_setzero_ps();
        int i = 0;
        for (; i + 8 <= M; i += 8) {
            __m512 c0 = _mm512_setzero_ps(), c1 = _mm512_setzero_ps(), c2 = _mm512_setzero_ps(), c3 = _mm512_setzero_ps();
            __m512 c4 = _mm512_setzero_ps(), c5 = _mm512_setzero_ps(), c6 = _mm512_setzero_ps(), c7 = _mm512_setzero_ps();
            for (int k = 0; k < K; ++k) {
                __m512 b0 = _mm512_maskz_loadu_ps(km, B + k * ldb + j);
                c0 = _mm512_fmadd_ps(_mm512_set1_ps(*a_ptr(i + 0, k)), b0, c0);
                c1 = _mm512_fmadd_ps(_mm512_set1_ps(*a_ptr(i + 1, k)), b0, c1);
                c2 = _mm512_fmadd_ps(_mm512_set1_ps(*a_ptr(i + 2, k)), b0, c2);
                c3 = _mm512_fmadd_ps(_mm512_set1_ps(*a_ptr(i + 3, k)), b0, c3);
                c4 = _mm512_fmadd_ps(_mm512_set1_ps(*a_ptr(i + 4, k)), b0, c4);
                c5 = _mm512_fmadd_ps(_mm512_set1_ps(*a_ptr(i + 5, k)), b0, c5);
                c6 = _mm512_fmadd_ps(_mm512_set1_ps(*a_ptr(i + 6, k)), b0, c6);
                c7 = _mm512_fmadd_ps(_mm512_set1_ps(*a_ptr(i + 7, k)), b0, c7);
            }
            auto store1 = [&](int row, __m512 v) {
                float* cr = C + row * ldc + j;
                if constexpr (ADD_BIAS) v = _mm512_add_ps(v, vb0);
                if constexpr (RELU_OUT) v = _mm512_max_ps(v, vz);
                if constexpr (ACCUM_C) v = _mm512_add_ps(_mm512_maskz_loadu_ps(km, cr), v);
                _mm512_mask_storeu_ps(cr, km, v);
            };
            store1(i + 0, c0); store1(i + 1, c1); store1(i + 2, c2); store1(i + 3, c3);
            store1(i + 4, c4); store1(i + 5, c5); store1(i + 6, c6); store1(i + 7, c7);
        }
        for (; i < M; ++i) {
            __m512 c0 = _mm512_setzero_ps();
            for (int k = 0; k < K; ++k)
                c0 = _mm512_fmadd_ps(_mm512_set1_ps(*a_ptr(i, k)), _mm512_maskz_loadu_ps(km, B + k * ldb + j), c0);
            float* cr = C + i * ldc + j;
            if constexpr (ADD_BIAS) c0 = _mm512_add_ps(c0, vb0);
            if constexpr (RELU_OUT) c0 = _mm512_max_ps(c0, vz);
            if constexpr (ACCUM_C) c0 = _mm512_add_ps(_mm512_maskz_loadu_ps(km, cr), c0);
            _mm512_mask_storeu_ps(cr, km, c0);
        }
    }
}
#endif

static inline void addmm_nt_fast(
    const float* __restrict__ bias, const float* __restrict__ A,
    const float* __restrict__ W, float* __restrict__ Wt_scratch,
    float* __restrict__ C, int M, int N, int K
) {
#if FEDACM_AVX512
    if (M >= 4 && N >= 12 && K <= 128 && Wt_scratch != nullptr) {
        transpose_f32(W, Wt_scratch, N, K);
        gemm_avx512_core<false, true, false>(A, K, Wt_scratch, N, bias, C, N, M, N, K);
        return;
    }
#endif
    for (int i = 0; i < M; ++i) std::memcpy(C + i * N, bias, N * sizeof(float));
    const char ta = 'T', tb = 'N';
    const float one = 1.0f;
    g_sgemm(&ta, &tb, &N, &M, &K, &one, W, &K, A, &K, &one, C, &N);
}

// Version when Wt[K, N] is ALREADY pre-transposed (teacher cache / eval / reextract / concepts).
template <bool RELU_OUT>
static inline void addmm_pretrans(
    const float* __restrict__ bias, const float* __restrict__ A,
    const float* __restrict__ W, const float* __restrict__ Wt,
    float* __restrict__ C, int M, int N, int K
) {
#if FEDACM_AVX512
    if (M >= 4 && N >= 12 && K <= 128 && Wt != nullptr) {
        gemm_avx512_core<false, true, RELU_OUT>(A, K, Wt, N, bias, C, N, M, N, K);
        return;
    }
#endif
    for (int i = 0; i < M; ++i) std::memcpy(C + i * N, bias, N * sizeof(float));
    const char ta = 'T', tb = 'N';
    const float one = 1.0f;
    g_sgemm(&ta, &tb, &N, &M, &K, &one, W, &K, A, &K, &one, C, &N);
    if constexpr (RELU_OUT) {
        const int tot = M * N;
        for (int k = 0; k < tot; ++k) if (C[k] < 0.0f) C[k] = 0.0f;
    }
}

static inline void mm_nn(const float* A, const float* B, float* C, int M, int N, int K) {
#if FEDACM_AVX512
    if (M >= 4 && N >= 12 && K <= 128) {
        gemm_avx512_core<false, false, false>(A, K, B, N, nullptr, C, N, M, N, K);
        return;
    }
#endif
    const char ta = 'N', tb = 'N';
    const float one = 1.0f, zero = 0.0f;
    g_sgemm(&ta, &tb, &N, &M, &K, &one, B, &N, A, &K, &zero, C, &N);
}

static inline void mm_tn(const float* A, const float* B, float* C, int M, int N, int K) {
#if FEDACM_AVX512
    if (M >= 4 && N >= 12 && K <= 128) {
        gemm_avx512_core<true, false, false>(A, M, B, N, nullptr, C, N, M, N, K);
        return;
    }
#endif
    const char ta = 'N', tb = 'T';
    const float one = 1.0f, zero = 0.0f;
    g_sgemm(&ta, &tb, &N, &M, &K, &one, B, &N, A, &M, &zero, C, &N);
}

static inline void mm_tn_add(const float* A, const float* B, float* C, int M, int N, int K) {
#if FEDACM_AVX512
    if (M >= 4 && N >= 12 && K <= 128) {
        gemm_avx512_core<true, false, false, true>(A, M, B, N, nullptr, C, N, M, N, K);
        return;
    }
#endif
    const char ta = 'N', tb = 'T';
    const float one = 1.0f;
    g_sgemm(&ta, &tb, &N, &M, &K, &one, B, &N, A, &M, &one, C, &N);
}

static inline void sum0_exact(const float* __restrict__ g, float* __restrict__ out, int B, int D, bool accum = false) {
#if FEDACM_AVX512
    if ((D & 15) == 0) {
        for (int j = 0; j < D; j += 16) {
            __m512 acc = _mm512_setzero_ps();
            for (int b = 0; b < B; b += 16) {
                int end = (b + 16 < B) ? (b + 16) : B;
                __m512 sub = _mm512_setzero_ps();
                for (int i = b; i < end; ++i) {
                    sub = _mm512_add_ps(sub, _mm512_loadu_ps(g + i * D + j));
                }
                acc = _mm512_add_ps(acc, sub);
            }
            if (accum) acc = _mm512_add_ps(_mm512_loadu_ps(out + j), acc);
            _mm512_storeu_ps(out + j, acc);
        }
        return;
    }
#endif
    if (B > 64) {
        auto f32_opts = at::TensorOptions().dtype(at::kFloat).device(at::kCPU);
        at::Tensor gt = at::from_blob(const_cast<float*>(g), {B, D}, f32_opts);
        if (!accum) {
            at::Tensor ot = at::from_blob(out, {D}, f32_opts);
            at::sum_out(ot, gt, {0}, false);
        } else {
            at::Tensor tmp = at::sum(gt, {0}, false);
            const float* tp = tmp.data_ptr<float>();
            for (int j = 0; j < D; ++j) out[j] += tp[j];
        }
        return;
    }
    for (int j = 0; j < D; ++j) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        int i = 0;
        for (; i + 3 < B; i += 4) {
            a0 += g[(i + 0) * D + j];
            a1 += g[(i + 1) * D + j];
            a2 += g[(i + 2) * D + j];
            a3 += g[(i + 3) * D + j];
        }
        for (; i < B; ++i) a0 += g[i * D + j];
        float v = ((a0 + a1) + a2) + a3;
        out[j] = accum ? (out[j] + v) : v;
    }
}

#if FEDACM_AVX512
static inline void sleef_exp_arr(const float* __restrict__ in, float* __restrict__ out, int n) {
    int k = 0;
    for (; k + 16 <= n; k += 16) _mm512_storeu_ps(out + k, g_sleef_exp(_mm512_loadu_ps(in + k)));
    if (k < n) {
        __mmask16 km = static_cast<__mmask16>((1U << (n - k)) - 1U);
        _mm512_mask_storeu_ps(out + k, km, g_sleef_exp(_mm512_maskz_loadu_ps(km, in + k)));
    }
}
static inline void sleef_log_arr(const float* __restrict__ in, float* __restrict__ out, int n) {
    int k = 0;
    for (; k + 16 <= n; k += 16) _mm512_storeu_ps(out + k, g_sleef_log(_mm512_loadu_ps(in + k)));
    if (k < n) {
        __mmask16 km = static_cast<__mmask16>((1U << (n - k)) - 1U);
        _mm512_mask_storeu_ps(out + k, km, g_sleef_log(_mm512_maskz_loadu_ps(km, in + k)));
    }
}

static inline void fast_softmax_lt16(const float* __restrict__ in, float* __restrict__ out,
                                     float* __restrict__ sh, float* __restrict__ ex, int B, int C) {
    for (int i = 0; i < B; ++i) {
        const float* r = in + i * C;
        float m = r[0];
        for (int j = 1; j < C; ++j) if (r[j] > m) m = r[j];
        for (int j = 0; j < C; ++j) sh[i * C + j] = r[j] - m;
    }
    sleef_exp_arr(sh, ex, B * C);
    for (int i = 0; i < B; ++i) {
        float s = 0.0f;
        const float* er = ex + i * C;
        for (int j = 0; j < C; ++j) s += er[j];
        float inv_s = 1.0f / s;
        float* orow = out + i * C;
        for (int j = 0; j < C; ++j) orow[j] = er[j] * inv_s;
    }
}

static inline void fast_ce_bwd_lt16(
    const float* __restrict__ z, const int64_t* __restrict__ labels_b,
    const uint8_t* __restrict__ unseen_mask,
    float* __restrict__ gz, float* __restrict__ sh, float* __restrict__ ex,
    float* __restrict__ sums, float* __restrict__ lsums,
    int B, int C, float scale_mul
) {
    const float inv_b = static_cast<float>(-1.0 / static_cast<double>(B)) * scale_mul;
    if (unseen_mask == nullptr) {
        for (int i = 0; i < B; ++i) {
            const float* r = z + i * C;
            float m = r[0];
            for (int j = 1; j < C; ++j) if (r[j] > m) m = r[j];
            for (int j = 0; j < C; ++j) sh[i * C + j] = r[j] - m;
        }
        sleef_exp_arr(sh, ex, B * C);
        for (int i = 0; i < B; ++i) {
            float s = 0.0f;
            const float* er = ex + i * C;
            for (int j = 0; j < C; ++j) s += er[j];
            sums[i] = s;
        }
        sleef_log_arr(sums, lsums, B);
        for (int i = 0; i < B; ++i) {
            float ls = lsums[i];
            float* shr = sh + i * C;
            for (int j = 0; j < C; ++j) shr[j] -= ls;
        }
        sleef_exp_arr(sh, ex, B * C);
        for (int i = 0; i < B; ++i) {
            const float* er = ex + i * C;
            float* gr = gz + i * C;
            int yi = static_cast<int>(labels_b[i]);
            for (int j = 0; j < C; ++j) {
                float g = (j == yi) ? inv_b : 0.0f;
                gr[j] = std::fma(-er[j], inv_b, g);
            }
        }
    } else {
        for (int i = 0; i < B; ++i) {
            const float* r = z + i * C;
            float m = -INFINITY;
            for (int j = 0; j < C; ++j) if (!unseen_mask[j] && r[j] > m) m = r[j];
            for (int j = 0; j < C; ++j) sh[i * C + j] = unseen_mask[j] ? 0.0f : (r[j] - m);
        }
        sleef_exp_arr(sh, ex, B * C);
        for (int i = 0; i < B; ++i) {
            float s = 0.0f;
            const float* er = ex + i * C;
            for (int j = 0; j < C; ++j) if (!unseen_mask[j]) s += er[j];
            sums[i] = s;
        }
        sleef_log_arr(sums, lsums, B);
        for (int i = 0; i < B; ++i) {
            float ls = lsums[i];
            float* shr = sh + i * C;
            for (int j = 0; j < C; ++j) shr[j] = unseen_mask[j] ? 0.0f : (shr[j] - ls);
        }
        sleef_exp_arr(sh, ex, B * C);
        for (int i = 0; i < B; ++i) {
            const float* er = ex + i * C;
            float* gr = gz + i * C;
            int yi = static_cast<int>(labels_b[i]);
            for (int j = 0; j < C; ++j) {
                if (unseen_mask[j]) {
                    gr[j] = 0.0f;
                } else {
                    float g = (j == yi) ? inv_b : 0.0f;
                    gr[j] = std::fma(-er[j], inv_b, g);
                }
            }
        }
    }
}

static inline void fast_kd_bwd_lt16(
    const float* __restrict__ z, const int64_t* __restrict__ kd_ids,
    const float* __restrict__ tprobs, float* __restrict__ gz,
    float* __restrict__ sh, float* __restrict__ ex,
    float* __restrict__ sums, float* __restrict__ lsums,
    int B, int out_dim, int K, float temperature, float kd_mul
) {
    for (int i = 0; i < B; ++i) {
        const float* zr = z + i * out_dim;
        float* sr = sh + i * K;
        float v0 = zr[kd_ids[0]] / temperature;
        sr[0] = v0;
        float m = v0;
        for (int j = 1; j < K; ++j) {
            float v = zr[kd_ids[j]] / temperature;
            sr[j] = v;
            if (v > m) m = v;
        }
        for (int j = 0; j < K; ++j) sr[j] -= m;
    }
    sleef_exp_arr(sh, ex, B * K);
    for (int i = 0; i < B; ++i) {
        float s = 0.0f;
        const float* er = ex + i * K;
        for (int j = 0; j < K; ++j) s += er[j];
        sums[i] = s;
    }
    sleef_log_arr(sums, lsums, B);
    for (int i = 0; i < B; ++i) {
        float ls = lsums[i];
        float* sr = sh + i * K;
        for (int j = 0; j < K; ++j) sr[j] -= ls;
    }
    sleef_exp_arr(sh, ex, B * K);
    for (int i = 0; i < B; ++i) {
        const float* er = ex + i * K;
        const float* tr = tprobs + i * K;
        float gs = 0.0f;
        for (int j = 0; j < K; ++j) gs += (-tr[j]) * kd_mul;
        float* gr = gz + i * out_dim;
        for (int j = 0; j < K; ++j) {
            float go = (-tr[j]) * kd_mul;
            float g_sl = std::fma(-er[j], gs, go);
            gr[kd_ids[j]] += g_sl / temperature;
        }
    }
}
#endif

static inline float row_norm2_exact(const float* __restrict__ r, int D) {
    if (D % 8 == 0 && D >= 8) {
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int d = 0; d < D; d += 8) {
            for (int l = 0; l < 8; ++l) {
                float v = r[d + l];
                acc[l] += v * v;
            }
        }
        float s = acc[0];
        for (int l = 1; l < 8; ++l) s += acc[l];
        return s;
    }
    float s = 0.0f;
    for (int d = 0; d < D; ++d) s += r[d] * r[d];
    return s;
}

// Zero-allocation exact _euclidean_dist matching PyTorch Distance.cpp bit-for-bit.
// x2_aug_t[D+2, K] is pre-transposed once before the epoch/eval loop.
static inline void euclidean_dist_exact(
    const float* __restrict__ e, const float* __restrict__ x2_aug, const float* __restrict__ x2_aug_t,
    float* __restrict__ x1_aug, float* __restrict__ d_out, int B, int K, int D
) {
    const int D2 = D + 2;
    for (int i = 0; i < B; ++i) {
        const float* er = e + i * D;
        float* xr = x1_aug + i * D2;
        int d = 0;
#if FEDACM_AVX512
        const __m512 vm2 = _mm512_set1_ps(-2.0f);
        for (; d + 16 <= D; d += 16)
            _mm512_storeu_ps(xr + d, _mm512_mul_ps(_mm512_loadu_ps(er + d), vm2));
#endif
        for (; d < D; ++d) xr[d] = er[d] * (-2.0f);
        xr[D] = row_norm2_exact(er, D);
        xr[D + 1] = 1.0f;
    }
#if FEDACM_AVX512
    if (B >= 4 && K >= 12 && D2 <= 128 && x2_aug_t != nullptr) {
        gemm_avx512_core<false, false, false>(x1_aug, D2, x2_aug_t, K, nullptr, d_out, K, B, K, D2);
    } else
#endif
    {
        const char ta = 'T', tb = 'N';
        const float one = 1.0f, zero = 0.0f;
        g_sgemm(&ta, &tb, &K, &B, &D2, &one, x2_aug, &D2, x1_aug, &D2, &zero, d_out, &K);
    }
    const int tot = B * K;
    int idx = 0;
#if FEDACM_AVX512
    const __m512 vz = _mm512_setzero_ps();
    for (; idx + 16 <= tot; idx += 16)
        _mm512_storeu_ps(d_out + idx, _mm512_max_ps(_mm512_loadu_ps(d_out + idx), vz));
#endif
    for (; idx < tot; ++idx) if (d_out[idx] < 0.0f) d_out[idx] = 0.0f;
    g_vssqrt(tot, d_out, d_out);
}

struct PyTorchMTFast {
    uint64_t seed;
    int32_t left;
    int32_t seeded;
    uint64_t next;
    alignas(64) uint32_t state[640];

    void load_from_default() {
        auto gen = at::detail::getDefaultCPUGenerator();
        auto* impl = gen.get<at::CPUGeneratorImpl>();
        auto pod = impl->engine().data();
        seed = pod.seed_;
        left = pod.left_;
        seeded = pod.seeded_ ? 1 : 0;
        next = pod.next_;
        std::memcpy(state, pod.state_.data(), 624 * sizeof(uint32_t));
    }
    void save_to_default() const {
        auto gen = at::detail::getDefaultCPUGenerator();
        auto* impl = gen.get<at::CPUGeneratorImpl>();
        at::mt19937_data_pod pod;
        pod.seed_ = seed;
        pod.left_ = left;
        pod.seeded_ = (seeded != 0);
        pod.next_ = static_cast<uint32_t>(next);
        std::memcpy(pod.state_.data(), state, 624 * sizeof(uint32_t));
        at::mt19937 eng;
        eng.set_data(pod);
        impl->set_engine(eng);
    }
    inline void next_state() {
        left = 624;
        next = 0;
        int i = 0;
#if FEDACM_AVX512
        const __m512i v_umask = _mm512_set1_epi32(0x80000000U);
        const __m512i v_lmask = _mm512_set1_epi32(0x7fffffffU);
        const __m512i v_one   = _mm512_set1_epi32(1);
        const __m512i v_mat   = _mm512_set1_epi32(0x9908b0dfU);
        const __m512i v_zero  = _mm512_setzero_si512();
        for (; i + 16 <= 227; i += 16) {
            __m512i s0 = _mm512_loadu_si512(state + i);
            __m512i s1 = _mm512_loadu_si512(state + i + 1);
            __m512i sm = _mm512_loadu_si512(state + i + 397);
            __m512i y = _mm512_or_si512(_mm512_and_si512(s0, v_umask), _mm512_and_si512(s1, v_lmask));
            __mmask16 odd = _mm512_test_epi32_mask(s1, v_one);
            __m512i mag = _mm512_mask_blend_epi32(odd, v_zero, v_mat);
            _mm512_storeu_si512(state + i, _mm512_xor_si512(sm, _mm512_xor_si512(_mm512_srli_epi32(y, 1), mag)));
        }
#endif
        for (; i < 227; ++i) {
            uint32_t y = (state[i] & 0x80000000U) | (state[i + 1] & 0x7fffffffU);
            state[i] = state[i + 397] ^ (y >> 1) ^ ((state[i + 1] & 1U) ? 0x9908b0dfU : 0U);
        }
#if FEDACM_AVX512
        for (; i + 16 <= 623; i += 16) {
            __m512i s0 = _mm512_loadu_si512(state + i);
            __m512i s1 = _mm512_loadu_si512(state + i + 1);
            __m512i sm = _mm512_loadu_si512(state + i - 227);
            __m512i y = _mm512_or_si512(_mm512_and_si512(s0, v_umask), _mm512_and_si512(s1, v_lmask));
            __mmask16 odd = _mm512_test_epi32_mask(s1, v_one);
            __m512i mag = _mm512_mask_blend_epi32(odd, v_zero, v_mat);
            _mm512_storeu_si512(state + i, _mm512_xor_si512(sm, _mm512_xor_si512(_mm512_srli_epi32(y, 1), mag)));
        }
#endif
        for (; i < 623; ++i) {
            uint32_t y = (state[i] & 0x80000000U) | (state[i + 1] & 0x7fffffffU);
            state[i] = state[i - 227] ^ (y >> 1) ^ ((state[i + 1] & 1U) ? 0x9908b0dfU : 0U);
        }
        uint32_t y = (state[623] & 0x80000000U) | (state[0] & 0x7fffffffU);
        state[623] = state[396] ^ (y >> 1) ^ ((state[0] & 1U) ? 0x9908b0dfU : 0U);
    }
    inline uint32_t next_u32() {
        if (--left == 0) next_state();
        uint32_t y = state[next++];
        y ^= (y >> 11);
        y ^= (y << 7) & 0x9d2c5680U;
        y ^= (y << 15) & 0xefc60000U;
        y ^= (y >> 18);
        return y;
    }
    void relu_dropout(const float* __restrict__ h1, float* __restrict__ d1, uint8_t* __restrict__ mask,
                      int n, uint64_t thresh, float scale) {
        const uint64_t MASK53 = (1ULL << 53) - 1;
        int i = 0;
#if FEDACM_AVX512
        const __m512i v_c1 = _mm512_set1_epi32(0x9d2c5680U);
        const __m512i v_c2 = _mm512_set1_epi32(0xefc60000U);
        const __m512i v_m53 = _mm512_set1_epi64(MASK53);
        const __m512i v_thr = _mm512_set1_epi64(thresh);
        const __m256 v_scale = _mm256_set1_ps(scale);
        const __m256 v_zero = _mm256_setzero_ps();
        const __m512i v_swap = _mm512_setr_epi32(1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14);
        while (i < n) {
            int avail_elems = (left - 1) / 2;
            int todo = n - i;
            if (avail_elems >= 8 && todo >= 8) {
                int chunks = (avail_elems < todo ? avail_elems : todo) / 8;
                for (int c = 0; c < chunks; ++c) {
                    __m512i y = _mm512_loadu_si512(state + next);
                    next += 16;
                    left -= 16;
                    y = _mm512_xor_si512(y, _mm512_srli_epi32(y, 11));
                    y = _mm512_xor_si512(y, _mm512_and_si512(_mm512_slli_epi32(y, 7), v_c1));
                    y = _mm512_xor_si512(y, _mm512_and_si512(_mm512_slli_epi32(y, 15), v_c2));
                    y = _mm512_xor_si512(y, _mm512_srli_epi32(y, 18));
                    __m512i r64 = _mm512_permutexvar_epi32(v_swap, y);
                    __m512i r53 = _mm512_and_si512(r64, v_m53);
                    __mmask8 km = _mm512_cmplt_epu64_mask(r53, v_thr);
                    __m256 vh = _mm256_loadu_ps(h1 + i);
                    __m256 vin = _mm256_max_ps(vh, v_zero);
                    __m256 vout = _mm256_mask_mul_ps(v_zero, km, vin, v_scale);
                    _mm256_storeu_ps(d1 + i, vout);
                    __mmask8 pos = _mm256_cmp_ps_mask(vh, v_zero, _CMP_GT_OQ);
                    uint64_t m8 = _pdep_u64(static_cast<uint64_t>(km & pos), 0x0101010101010101ULL);
                    std::memcpy(mask + i, &m8, 8);
                    i += 8;
                }
            } else {
                uint64_t a = next_u32();
                uint64_t b = next_u32();
                uint64_t r = (a << 32) | b;
                uint8_t k = ((r & MASK53) < thresh) ? 1 : 0;
                float hv = h1[i];
                float av = hv > 0.0f ? hv : 0.0f;
                mask[i] = (k && hv > 0.0f) ? 1 : 0;
                d1[i] = k ? (av * scale) : 0.0f;
                ++i;
            }
        }
#else
        for (; i < n; ++i) {
            uint64_t a = next_u32();
            uint64_t b = next_u32();
            uint64_t r = (a << 32) | b;
            uint8_t k = ((r & MASK53) < thresh) ? 1 : 0;
            float hv = h1[i];
            float av = hv > 0.0f ? hv : 0.0f;
            mask[i] = (k && hv > 0.0f) ? 1 : 0;
            d1[i] = k ? (av * scale) : 0.0f;
        }
#endif
    }
};

static inline void adam_prox_ewc_tiled(
    float* __restrict__ p, const float* __restrict__ g0, const float* __restrict__ g,
    float* __restrict__ m, float* __restrict__ v, int n,
    double half_mu_d, double lr_d, int step,
    const float* __restrict__ ewc_anchor, const float* __restrict__ ewc_fisher, double half_ewc_d
) {
    const float beta2 = 0.999f;
    const float half_mu = static_cast<float>(half_mu_d);
    const float half_ewc = static_cast<float>(half_ewc_d);
    const float one_m_b1 = static_cast<float>(1.0 - 0.9);
    const float one_m_b2 = static_cast<float>(1.0 - 0.999);
    const float bc2_sqrt = static_cast<float>(std::sqrt(1.0 - std::pow(0.999, step)));
    const float ss = static_cast<float>(-lr_d / (1.0 - std::pow(0.9, step)));
    const bool use_prox = (half_mu_d > 0.0);
    const bool use_ewc = (half_ewc_d > 0.0 && ewc_anchor != nullptr && ewc_fisher != nullptr);
    const bool unit_bc2 = (bc2_sqrt == 1.0f);

    // Replace zeros and subnormals (< FLT_MIN) before MKL vsSqrt to avoid the 20x slow VML exception path.
    // Cache normal-float bitmasks so Pass 2 avoids re-reading vb.
    constexpr int TILE = 1024;
    constexpr float FLT_MIN_SAFE = 1.1754944e-38f;
    alignas(64) float v_clean[TILE];
    alignas(64) float sv_tile[TILE];
#if FEDACM_AVX512
    uint16_t norm_masks[TILE / 16];
    const __m512 v_two = _mm512_set1_ps(2.0f);
    const __m512 v_hmu = _mm512_set1_ps(half_mu);
    const __m512 v_hewc = _mm512_set1_ps(half_ewc);
    const __m512 v_b2 = _mm512_set1_ps(beta2);
    const __m512 v_omb1 = _mm512_set1_ps(one_m_b1);
    const __m512 v_omb2 = _mm512_set1_ps(one_m_b2);
    const __m512 v_bc2 = _mm512_set1_ps(bc2_sqrt);
    const __m512 v_eps = _mm512_set1_ps(1e-8f);
    const __m512 v_ss = _mm512_set1_ps(ss);
    const __m512 v_fmin = _mm512_set1_ps(FLT_MIN_SAFE);
    const __m512 v_one = _mm512_set1_ps(1.0f);
#endif

    for (int base = 0; base < n; base += TILE) {
        int len = (base + TILE <= n) ? TILE : (n - base);
        float* pb = p + base;
        const float* g0b = g0 ? (g0 + base) : nullptr;
        const float* gb = g + base;
        float* mb = m + base;
        float* vb = v + base;
        const float* ab = ewc_anchor ? (ewc_anchor + base) : nullptr;
        const float* fb = ewc_fisher ? (ewc_fisher + base) : nullptr;

        int i = 0;
#if FEDACM_AVX512
        if (use_prox && !use_ewc) {
            for (; i + 16 <= len; i += 16) {
                __m512 vp = _mm512_loadu_ps(pb + i);
                __m512 vg0 = _mm512_loadu_ps(g0b + i);
                __m512 vg = _mm512_loadu_ps(gb + i);
                __m512 vu = _mm512_mul_ps(_mm512_mul_ps(_mm512_sub_ps(vp, vg0), v_two), v_hmu);
                vg = _mm512_add_ps(vg, vu);
                __m512 vm = _mm512_loadu_ps(mb + i);
                __m512 vv = _mm512_loadu_ps(vb + i);
                vm = _mm512_fmadd_ps(v_omb1, _mm512_sub_ps(vg, vm), vm);
                vv = _mm512_fmadd_ps(_mm512_mul_ps(v_omb2, vg), vg, _mm512_mul_ps(vv, v_b2));
                _mm512_storeu_ps(mb + i, vm);
                _mm512_storeu_ps(vb + i, vv);
                __mmask16 normal = _mm512_cmp_ps_mask(vv, v_fmin, _CMP_GE_OQ);
                norm_masks[i >> 4] = static_cast<uint16_t>(normal);
                _mm512_store_ps(v_clean + i, _mm512_mask_blend_ps(normal, v_one, vv));
            }
        } else if (!use_prox && !use_ewc) {
            for (; i + 16 <= len; i += 16) {
                __m512 vg = _mm512_loadu_ps(gb + i);
                __m512 vm = _mm512_loadu_ps(mb + i);
                __m512 vv = _mm512_loadu_ps(vb + i);
                vm = _mm512_fmadd_ps(v_omb1, _mm512_sub_ps(vg, vm), vm);
                vv = _mm512_fmadd_ps(_mm512_mul_ps(v_omb2, vg), vg, _mm512_mul_ps(vv, v_b2));
                _mm512_storeu_ps(mb + i, vm);
                _mm512_storeu_ps(vb + i, vv);
                __mmask16 normal = _mm512_cmp_ps_mask(vv, v_fmin, _CMP_GE_OQ);
                norm_masks[i >> 4] = static_cast<uint16_t>(normal);
                _mm512_store_ps(v_clean + i, _mm512_mask_blend_ps(normal, v_one, vv));
            }
        } else {
            for (; i + 16 <= len; i += 16) {
                __m512 vp = _mm512_loadu_ps(pb + i);
                __m512 vg = _mm512_loadu_ps(gb + i);
                if (use_ewc) {
                    __m512 vd = _mm512_mul_ps(_mm512_sub_ps(vp, _mm512_loadu_ps(ab + i)), v_two);
                    __m512 vf = _mm512_mul_ps(_mm512_loadu_ps(fb + i), v_hewc);
                    vg = _mm512_add_ps(vg, _mm512_mul_ps(vd, vf));
                }
                if (use_prox) {
                    __m512 vu = _mm512_mul_ps(_mm512_mul_ps(_mm512_sub_ps(vp, _mm512_loadu_ps(g0b + i)), v_two), v_hmu);
                    vg = _mm512_add_ps(vg, vu);
                }
                __m512 vm = _mm512_loadu_ps(mb + i);
                __m512 vv = _mm512_loadu_ps(vb + i);
                vm = _mm512_fmadd_ps(v_omb1, _mm512_sub_ps(vg, vm), vm);
                vv = _mm512_fmadd_ps(_mm512_mul_ps(v_omb2, vg), vg, _mm512_mul_ps(vv, v_b2));
                _mm512_storeu_ps(mb + i, vm);
                _mm512_storeu_ps(vb + i, vv);
                __mmask16 normal = _mm512_cmp_ps_mask(vv, v_fmin, _CMP_GE_OQ);
                norm_masks[i >> 4] = static_cast<uint16_t>(normal);
                _mm512_store_ps(v_clean + i, _mm512_mask_blend_ps(normal, v_one, vv));
            }
        }
#endif
        for (; i < len; ++i) {
            float gi = gb[i];
            if (use_ewc) {
                gi = gi + ((pb[i] - ab[i]) * 2.0f) * (fb[i] * half_ewc);
            }
            if (use_prox) {
                gi = gi + ((pb[i] - g0b[i]) * 2.0f) * half_mu;
            }
            mb[i] = std::fma(one_m_b1, gi - mb[i], mb[i]);
            float vi = std::fma(one_m_b2 * gi, gi, vb[i] * beta2);
            vb[i] = vi;
            v_clean[i] = (vi >= FLT_MIN_SAFE) ? vi : 1.0f;
        }

        g_vssqrt(len, v_clean, sv_tile);

        i = 0;
#if FEDACM_AVX512
        if (unit_bc2) {
            for (; i + 16 <= len; i += 16) {
                __m512 vp = _mm512_loadu_ps(pb + i);
                __m512 vm = _mm512_loadu_ps(mb + i);
                __mmask16 normal = static_cast<__mmask16>(norm_masks[i >> 4]);
                __m512 vsv = _mm512_maskz_mov_ps(normal, _mm512_load_ps(sv_tile + i));
                __m512 vden = _mm512_add_ps(vsv, v_eps);
                vp = _mm512_add_ps(vp, _mm512_div_ps(_mm512_mul_ps(v_ss, vm), vden));
                _mm512_storeu_ps(pb + i, vp);
            }
        } else {
            for (; i + 16 <= len; i += 16) {
                __m512 vp = _mm512_loadu_ps(pb + i);
                __m512 vm = _mm512_loadu_ps(mb + i);
                __mmask16 normal = static_cast<__mmask16>(norm_masks[i >> 4]);
                __m512 vsv = _mm512_maskz_mov_ps(normal, _mm512_load_ps(sv_tile + i));
                __m512 vden = _mm512_add_ps(_mm512_div_ps(vsv, v_bc2), v_eps);
                vp = _mm512_add_ps(vp, _mm512_div_ps(_mm512_mul_ps(v_ss, vm), vden));
                _mm512_storeu_ps(pb + i, vp);
            }
        }
#endif
        for (; i < len; ++i) {
            float sv = (vb[i] >= FLT_MIN_SAFE) ? sv_tile[i] : 0.0f;
            float den = sv / bc2_sqrt + 1e-8f;
            pb[i] = pb[i] + (ss * mb[i]) / den;
        }
    }
}

extern "C" void train_tabular_cpu_cpp(
    float* flat_p,
    const float* samples,
    const int64_t* labels_all,
    int n_samples,
    int in_dim,
    int h1_dim,
    int h2_dim,
    int emb_dim,
    int out_dim,
    int batch_size,
    int sequential,
    int epochs,
    double learning_rate,
    double fedprox_mu,
    const float* memory_proto,
    int num_protos,
    const int64_t* all_positions,
    int all_matched,
    int any_matched,
    int use_alignment,
    int use_margin,
    double lambda_proto_d,
    double lambda_margin_d,
    double prototype_margin_d,
    const int64_t* kd_ids,
    int num_kd,
    double lambda_kd_d,
    double temperature_d,
    const float* flat_g0,
    const uint8_t* unseen_mask,
    const float* replay_features,
    const int64_t* replay_labels,
    int n_replay,
    double pseudo_weight_d,
    double ewc_lambda_d,
    const float* ewc_anchor,
    const float* ewc_fisher
) {
    if (n_samples <= 0) return;
    const float lambda_proto = static_cast<float>(lambda_proto_d);
    const float lambda_margin = static_cast<float>(lambda_margin_d);
    const float prototype_margin = static_cast<float>(prototype_margin_d);
    const float temperature = static_cast<float>(temperature_d);
    const float pseudo_weight = static_cast<float>(pseudo_weight_d);
    const bool has_replay = (replay_features != nullptr && replay_labels != nullptr && n_replay > 0);

    const int sz_W1 = h1_dim * in_dim, sz_b1 = h1_dim;
    const int sz_W2 = h2_dim * h1_dim, sz_b2 = h2_dim;
    const int sz_W3 = emb_dim * h2_dim, sz_b3 = emb_dim;
    const int sz_W4 = out_dim * emb_dim, sz_b4 = out_dim;
    const int off_W1 = 0, off_b1 = off_W1 + sz_W1;
    const int off_W2 = off_b1 + sz_b1, off_b2 = off_W2 + sz_W2;
    const int off_W3 = off_b2 + sz_b2, off_b3 = off_W3 + sz_W3;
    const int off_W4 = off_b3 + sz_b3, off_b4 = off_W4 + sz_W4;
    const int total_params = off_b4 + sz_b4;

    float* W1 = flat_p + off_W1; float* b1 = flat_p + off_b1;
    float* W2 = flat_p + off_W2; float* b2 = flat_p + off_b2;
    float* W3 = flat_p + off_W3; float* b3 = flat_p + off_b3;
    float* W4 = flat_p + off_W4; float* b4 = flat_p + off_b4;

    const float* tW1 = flat_g0 ? flat_g0 + off_W1 : nullptr;
    const float* tb1 = flat_g0 ? flat_g0 + off_b1 : nullptr;
    const float* tW2 = flat_g0 ? flat_g0 + off_W2 : nullptr;
    const float* tb2 = flat_g0 ? flat_g0 + off_b2 : nullptr;
    const float* tW3 = flat_g0 ? flat_g0 + off_W3 : nullptr;
    const float* tb3 = flat_g0 ? flat_g0 + off_b3 : nullptr;
    const float* tW4 = flat_g0 ? flat_g0 + off_W4 : nullptr;
    const float* tb4 = flat_g0 ? flat_g0 + off_b4 : nullptr;

    const int max_c = std::max(out_dim, std::max(num_kd, 1));
    const int max_p = std::max(num_protos, 1);
    const int emb_aug = emb_dim + 2;
    const int max_w_sz = std::max(std::max(sz_W1, sz_W2), std::max(sz_W3, sz_W4));
    const size_t bs_sz = static_cast<size_t>(batch_size);
    const size_t arena_bytes =
        sizeof(float) * (
            3ULL * total_params +
            static_cast<size_t>(max_w_sz) +
            static_cast<size_t>(total_params) +  // pre-transposed teacher weights
            bs_sz * (in_dim + 3 * h1_dim + 3 * h2_dim + 6 * emb_dim + emb_aug + 7 * out_dim + 7 * max_c + 2 * max_p) +
            4 * bs_sz + 2 * static_cast<size_t>(max_p) * emb_aug
        ) + sizeof(int64_t) * (2 * bs_sz) + sizeof(int) * (2 * bs_sz) + bs_sz * h1_dim + 8192;

    AlignedArena arena(arena_bytes);
    float* flat_g = arena.alloc<float>(total_params);
    float* flat_m = arena.calloc<float>(total_params);
    float* flat_v = arena.calloc<float>(total_params);
    float* gW1 = flat_g + off_W1; float* gb1 = flat_g + off_b1;
    float* gW2 = flat_g + off_W2; float* gb2 = flat_g + off_b2;
    float* gW3 = flat_g + off_W3; float* gb3 = flat_g + off_b3;
    float* gW4 = flat_g + off_W4; float* gb4 = flat_g + off_b4;
    float* Wt_scratch = arena.alloc<float>(max_w_sz);

    float* tW1t = arena.alloc<float>(sz_W1);
    float* tW2t = arena.alloc<float>(sz_W2);
    float* tW3t = arena.alloc<float>(sz_W3);
    float* tW4t = arena.alloc<float>(sz_W4);

    float* feat_buf = arena.alloc<float>(batch_size * in_dim);
    float* h1_buf = arena.alloc<float>(batch_size * h1_dim);
    float* d1_buf = arena.alloc<float>(batch_size * h1_dim);
    uint8_t* mask_buf = arena.alloc<uint8_t>(batch_size * h1_dim);
    float* h2_buf = arena.alloc<float>(batch_size * h2_dim);
    float* a2_buf = arena.alloc<float>(batch_size * h2_dim);
    float* e_buf = arena.alloc<float>(batch_size * emb_dim);
    float* z_buf = arena.alloc<float>(batch_size * out_dim);
    float* lsm_buf = arena.alloc<float>(batch_size * out_dim);
    float* go_ce_buf = arena.alloc<float>(batch_size * out_dim);
    float* gz_buf = arena.alloc<float>(batch_size * out_dim);
    float* ge_buf = arena.alloc<float>(batch_size * emb_dim);
    float* ga2_buf = arena.alloc<float>(batch_size * h2_dim);
    float* gd1_buf = arena.alloc<float>(batch_size * h1_dim);
    float* sh_buf = arena.alloc<float>(batch_size * max_c);
    float* ex_buf = arena.alloc<float>(batch_size * max_c);
    float* sums_buf = arena.alloc<float>(batch_size);
    float* lsums_buf = arena.alloc<float>(batch_size);
    int64_t* labels_b = arena.alloc<int64_t>(batch_size);

    float* rf_buf = arena.alloc<float>(batch_size * emb_dim);
    int64_t* rl_buf = arena.alloc<int64_t>(batch_size);
    float* zr_buf = arena.alloc<float>(batch_size * out_dim);
    float* gzr_buf = arena.alloc<float>(batch_size * out_dim);

    float* sl_buf = arena.alloc<float>(batch_size * max_c);
    float* lsm_kd_buf = arena.alloc<float>(batch_size * max_c);
    float* g_lsm_kd_buf = arena.alloc<float>(batch_size * max_c);
    float* g_sl_buf = arena.alloc<float>(batch_size * max_c);
    float* tprobs_buf = arena.alloc<float>(batch_size * max_c);

    float* me_buf = arena.alloc<float>(batch_size * emb_dim);
    float* gm_buf = arena.alloc<float>(batch_size * emb_dim);
    int* rows_buf = arena.alloc<int>(batch_size);
    int* tpos_buf = arena.alloc<int>(batch_size);
    float* dist_buf = arena.alloc<float>(batch_size * max_p);
    float* ratio_buf = arena.alloc<float>(batch_size * max_p);
    float* rp_buf = arena.alloc<float>(batch_size * emb_dim);
    float* x1_aug_buf = arena.alloc<float>(batch_size * emb_aug);
    float* x2_aug_buf = arena.alloc<float>(max_p * emb_aug);
    float* x2_aug_t_buf = arena.alloc<float>(max_p * emb_aug);

    if (use_margin && num_protos > 0) {
        for (int k = 0; k < num_protos; ++k) {
            const float* pr = memory_proto + k * emb_dim;
            float* xr = x2_aug_buf + k * emb_aug;
            std::memcpy(xr, pr, emb_dim * sizeof(float));
            xr[emb_dim] = 1.0f;
            xr[emb_dim + 1] = row_norm2_exact(pr, emb_dim);
        }
#if FEDACM_AVX512
        transpose_f32(x2_aug_buf, x2_aug_t_buf, num_protos, emb_aug);
#endif
    }

    auto f32_opts = at::TensorOptions().dtype(at::kFloat).device(at::kCPU);
    at::Tensor proto_t = (num_protos > 0)
        ? at::from_blob(const_cast<float*>(memory_proto), {num_protos, emb_dim}, f32_opts)
        : at::Tensor();

    const bool use_kd = (num_kd > 0 && lambda_kd_d > 0.0);
    const bool use_fast_ce = (FEDACM_AVX512 && g_sleef_exp && g_sleef_log && out_dim < 16);
    const bool use_fast_kd = (FEDACM_AVX512 && g_sleef_exp && g_sleef_log && num_kd < 16);

#if FEDACM_AVX512
    if (use_kd && flat_g0 != nullptr) {
        if (in_dim <= 128) transpose_f32(tW1, tW1t, h1_dim, in_dim);
        if (h1_dim <= 128) transpose_f32(tW2, tW2t, h2_dim, h1_dim);
        if (h2_dim <= 128) transpose_f32(tW3, tW3t, emb_dim, h2_dim);
        if (emb_dim <= 128) transpose_f32(tW4, tW4t, out_dim, emb_dim);
    }
#endif

    // Precompute teacher probabilities once in C++ using L2-friendly chunks (256) with fused bias+ReLU AVX-512 GEMM.
    // Guarded to batch_size in [4, 256] so padded tail never exceeds t_chunk and matches GEMM dispatch.
    std::vector<float> teacher_cache;
    const float* teacher_probs_all = nullptr;
    if (use_kd && epochs > 1 && n_samples >= batch_size && batch_size >= 4 && batch_size <= 256) {
        teacher_cache.resize(static_cast<size_t>(n_samples) * num_kd);
        const int t_chunk = 256;
        AlignedArena t_arena(sizeof(float) * t_chunk * (in_dim + h1_dim + h2_dim + emb_dim + out_dim + 3 * max_c) + 1024);
        float* tx_pad = t_arena.alloc<float>(t_chunk * in_dim);
        float* th1 = t_arena.alloc<float>(t_chunk * h1_dim);
        float* th2 = t_arena.alloc<float>(t_chunk * h2_dim);
        float* te = t_arena.alloc<float>(t_chunk * emb_dim);
        float* tz = t_arena.alloc<float>(t_chunk * out_dim);
        float* tsl = t_arena.alloc<float>(t_chunk * max_c);
        float* tsh = t_arena.alloc<float>(t_chunk * max_c);
        float* tex = t_arena.alloc<float>(t_chunk * max_c);

        for (int first = 0; first < n_samples; ) {
            int rem = n_samples - first;
            int count, run_m;
            const float* bx;
            if (rem >= t_chunk) {
                count = t_chunk;
                run_m = t_chunk;
                bx = samples + static_cast<int64_t>(first) * in_dim;
            } else if (rem >= batch_size) {
                count = (rem / batch_size) * batch_size;
                run_m = count;
                bx = samples + static_cast<int64_t>(first) * in_dim;
            } else {
                count = rem;
                run_m = batch_size;
                std::memcpy(tx_pad, samples + static_cast<int64_t>(first) * in_dim,
                            static_cast<size_t>(count) * in_dim * sizeof(float));
                std::memcpy(tx_pad + static_cast<size_t>(count) * in_dim, samples,
                            static_cast<size_t>(batch_size - count) * in_dim * sizeof(float));
                bx = tx_pad;
            }
            addmm_pretrans<true>(tb1, bx, tW1, tW1t, th1, run_m, h1_dim, in_dim);
            addmm_pretrans<true>(tb2, th1, tW2, tW2t, th2, run_m, h2_dim, h1_dim);
            addmm_pretrans<false>(tb3, th2, tW3, tW3t, te, run_m, emb_dim, h2_dim);
            addmm_pretrans<false>(tb4, te, tW4, tW4t, tz, run_m, out_dim, emb_dim);
            for (int i = 0; i < count; ++i) {
                const float* zr = tz + i * out_dim;
                float* sr = tsl + i * num_kd;
                for (int j = 0; j < num_kd; ++j) sr[j] = zr[kd_ids[j]] / temperature;
            }
#if FEDACM_AVX512
            if (use_fast_kd) {
                fast_softmax_lt16(tsl, teacher_cache.data() + static_cast<size_t>(first) * num_kd,
                                  tsh, tex, count, num_kd);
            } else
#endif
            {
                at::Tensor ts_t = at::from_blob(tsl, {count, num_kd}, f32_opts);
                at::Tensor tp_t = at::from_blob(teacher_cache.data() + static_cast<size_t>(first) * num_kd, {count, num_kd}, f32_opts);
                at::softmax_out(tp_t, ts_t, 1);
            }
            first += count;
        }
        teacher_probs_all = teacher_cache.data();
    }

    const double keep_p = 0.9;
    const float drop_scale = static_cast<float>(1.0 / keep_p);
    const double INV53 = 1.0 / static_cast<double>(1ULL << 53);
    uint64_t drop_thresh = static_cast<uint64_t>(keep_p * static_cast<double>(1ULL << 53));
    while (static_cast<double>(drop_thresh) * INV53 < keep_p) ++drop_thresh;
    while (drop_thresh > 0 && static_cast<double>(drop_thresh - 1) * INV53 >= keep_p) --drop_thresh;

    const double kd_scale_num = lambda_kd_d * temperature_d * temperature_d;
    const float kd_scale_f = static_cast<float>(kd_scale_num);
    const double half_mu = 0.5 * fedprox_mu;
    const double half_ewc = 0.5 * ewc_lambda_d;
    int steps = 0;
    int replay_pos = 0;

    for (int ep = 0; ep < epochs; ++ep) {
        at::empty({}, at::TensorOptions().dtype(at::kLong)).random_();
        at::Tensor perm_t;
        const int64_t* perm_ptr = nullptr;
        if (!sequential) {
            int64_t sampler_seed = at::empty({}, at::TensorOptions().dtype(at::kLong)).random_().item<int64_t>();
            auto gen = at::detail::createCPUGenerator(static_cast<uint64_t>(sampler_seed));
            perm_t = at::randperm(n_samples, gen, at::TensorOptions().dtype(at::kLong));
            perm_ptr = perm_t.data_ptr<int64_t>();
        }

        PyTorchMTFast mt;
        mt.load_from_default();

        for (int start = 0; start < n_samples; start += batch_size) {
            int end = start + batch_size;
            if (end > n_samples) end = n_samples;
            const int bs = end - start;
            const bool full = (bs == batch_size);

            const float* x_ptr;
            const int64_t* lbl_ptr;
            if (sequential) {
                x_ptr = samples + static_cast<int64_t>(start) * in_dim;
                lbl_ptr = labels_all + start;
            } else {
                for (int i = 0; i < bs; ++i) {
                    if (i + 4 < bs) {
                        __builtin_prefetch(samples + perm_ptr[start + i + 4] * in_dim, 0, 0);
                    }
                    int64_t idx = perm_ptr[start + i];
                    std::memcpy(feat_buf + i * in_dim, samples + idx * in_dim, in_dim * sizeof(float));
                    labels_b[i] = labels_all[idx];
                }
                x_ptr = feat_buf;
                lbl_ptr = labels_b;
            }

            // Forward pass (AVX-512 bit-exact GEMM)
            addmm_nt_fast(b1, x_ptr, W1, Wt_scratch, h1_buf, bs, h1_dim, in_dim);
            mt.relu_dropout(h1_buf, d1_buf, mask_buf, bs * h1_dim, drop_thresh, drop_scale);
            addmm_nt_fast(b2, d1_buf, W2, Wt_scratch, h2_buf, bs, h2_dim, h1_dim);
            {
                const int n2 = bs * h2_dim;
                int k = 0;
#if FEDACM_AVX512
                const __m512 vz = _mm512_setzero_ps();
                for (; k + 16 <= n2; k += 16)
                    _mm512_store_ps(a2_buf + k, _mm512_max_ps(_mm512_load_ps(h2_buf + k), vz));
#endif
                for (; k < n2; ++k) a2_buf[k] = h2_buf[k] > 0.0f ? h2_buf[k] : 0.0f;
            }
            addmm_nt_fast(b3, a2_buf, W3, Wt_scratch, e_buf, bs, emb_dim, h2_dim);
            // Keep W4 transposed in Wt_scratch only when addmm_nt_fast actually transposed it!
            addmm_nt_fast(b4, e_buf, W4, Wt_scratch, z_buf, bs, out_dim, emb_dim);
            const bool w4_transposed = (bs >= 4 && out_dim >= 12 && emb_dim <= 128);

            // CE gradient w.r.t. z
#if FEDACM_AVX512
            if (use_fast_ce) {
                fast_ce_bwd_lt16(z_buf, lbl_ptr, unseen_mask, gz_buf, sh_buf, ex_buf, sums_buf, lsums_buf, bs, out_dim, 1.0f);
            } else
#endif
            {
                float* ce_z = z_buf;
                if (unseen_mask != nullptr) {
                    // Mask into sh_buf without mutating z_buf so KD still reads unmasked student logits.
                    std::memcpy(sh_buf, z_buf, static_cast<size_t>(bs) * out_dim * sizeof(float));
                    for (int i = 0; i < bs; ++i)
                        for (int j = 0; j < out_dim; ++j)
                            if (unseen_mask[j]) sh_buf[i * out_dim + j] = -INFINITY;
                    ce_z = sh_buf;
                }
                std::memset(go_ce_buf, 0, bs * out_dim * sizeof(float));
                const float neg_inv_bs = static_cast<float>(-1.0 / static_cast<double>(bs));
                for (int i = 0; i < bs; ++i) go_ce_buf[i * out_dim + lbl_ptr[i]] = neg_inv_bs;
                at::Tensor z_t = at::from_blob(ce_z, {bs, out_dim}, f32_opts);
                at::Tensor lsm_t = at::from_blob(lsm_buf, {bs, out_dim}, f32_opts);
                at::Tensor go_t = at::from_blob(go_ce_buf, {bs, out_dim}, f32_opts);
                at::Tensor gz_t = at::from_blob(gz_buf, {bs, out_dim}, f32_opts);
                at::cpu::_log_softmax_out(lsm_t, z_t, 1, false);
                at::cpu::_log_softmax_backward_data_out(gz_t, go_t, lsm_t, 1, at::kFloat);
                if (unseen_mask != nullptr) {
                    for (int i = 0; i < bs; ++i)
                        for (int j = 0; j < out_dim; ++j)
                            if (unseen_mask[j]) gz_buf[i * out_dim + j] = 0.0f;
                }
            }

            // KD gradient w.r.t. z
            if (use_kd) {
                const float* tp_ptr;
                if (teacher_probs_all != nullptr && full) {
                    if (sequential) {
                        tp_ptr = teacher_probs_all + static_cast<int64_t>(start) * num_kd;
                    } else {
                        for (int i = 0; i < bs; ++i) {
                            if (i + 4 < bs) __builtin_prefetch(teacher_probs_all + perm_ptr[start + i + 4] * num_kd, 0, 0);
                            std::memcpy(tprobs_buf + i * num_kd,
                                        teacher_probs_all + perm_ptr[start + i] * num_kd,
                                        num_kd * sizeof(float));
                        }
                        tp_ptr = tprobs_buf;
                    }
                } else {
                    addmm_pretrans<true>(tb1, x_ptr, tW1, tW1t, gd1_buf, bs, h1_dim, in_dim);
                    addmm_pretrans<true>(tb2, gd1_buf, tW2, tW2t, ga2_buf, bs, h2_dim, h1_dim);
                    addmm_pretrans<false>(tb3, ga2_buf, tW3, tW3t, me_buf, bs, emb_dim, h2_dim);
                    addmm_pretrans<false>(tb4, me_buf, tW4, tW4t, go_ce_buf, bs, out_dim, emb_dim);
                    for (int i = 0; i < bs; ++i)
                        for (int j = 0; j < num_kd; ++j)
                            sl_buf[i * num_kd + j] = go_ce_buf[i * out_dim + kd_ids[j]] / temperature;
#if FEDACM_AVX512
                    if (use_fast_kd) {
                        fast_softmax_lt16(sl_buf, tprobs_buf, sh_buf, ex_buf, bs, num_kd);
                    } else
#endif
                    {
                        at::Tensor ts_t = at::from_blob(sl_buf, {bs, num_kd}, f32_opts);
                        at::Tensor tp_t = at::from_blob(tprobs_buf, {bs, num_kd}, f32_opts);
                        at::softmax_out(tp_t, ts_t, 1);
                    }
                    tp_ptr = tprobs_buf;
                }
                const float kd_mul = kd_scale_f / static_cast<float>(bs);
#if FEDACM_AVX512
                if (use_fast_kd) {
                    fast_kd_bwd_lt16(z_buf, kd_ids, tp_ptr, gz_buf, sh_buf, ex_buf, sums_buf, lsums_buf,
                                     bs, out_dim, num_kd, temperature, kd_mul);
                } else
#endif
                {
                    for (int i = 0; i < bs; ++i) {
                        const float* zrow = z_buf + i * out_dim;
                        float* srow = sl_buf + i * num_kd;
                        for (int j = 0; j < num_kd; ++j) srow[j] = zrow[kd_ids[j]] / temperature;
                    }
                    const int n_kd = bs * num_kd;
                    for (int k = 0; k < n_kd; ++k) g_lsm_kd_buf[k] = (-tp_ptr[k]) * kd_mul;
                    at::Tensor sl_t = at::from_blob(sl_buf, {bs, num_kd}, f32_opts);
                    at::Tensor lsm_kd_t = at::from_blob(lsm_kd_buf, {bs, num_kd}, f32_opts);
                    at::Tensor g_lsm_t = at::from_blob(g_lsm_kd_buf, {bs, num_kd}, f32_opts);
                    at::Tensor g_sl_t = at::from_blob(g_sl_buf, {bs, num_kd}, f32_opts);
                    at::cpu::_log_softmax_out(lsm_kd_t, sl_t, 1, false);
                    at::cpu::_log_softmax_backward_data_out(g_sl_t, g_lsm_t, lsm_kd_t, 1, at::kFloat);
                    for (int i = 0; i < bs; ++i) {
                        float* grow = gz_buf + i * out_dim;
                        const float* srow = g_sl_buf + i * num_kd;
                        for (int j = 0; j < num_kd; ++j) grow[kd_ids[j]] += srow[j] / temperature;
                    }
                }
            }

            // Classifier backward
            mm_tn(gz_buf, e_buf, gW4, out_dim, emb_dim, bs);
            sum0_exact(gz_buf, gb4, bs, out_dim, false);
            mm_nn(gz_buf, W4, ge_buf, bs, emb_dim, out_dim);

            // FedProK feature-replay classifier loss (reuses transposed W4 in Wt_scratch!)
            if (has_replay) {
                const int rcnt = (bs < n_replay) ? bs : n_replay;
                for (int i = 0; i < rcnt; ++i) {
                    int ridx = (replay_pos + i) % n_replay;
                    std::memcpy(rf_buf + i * emb_dim, replay_features + ridx * emb_dim, emb_dim * sizeof(float));
                    rl_buf[i] = replay_labels[ridx];
                }
                replay_pos = (replay_pos + rcnt) % n_replay;
                addmm_pretrans<false>(b4, rf_buf, W4, w4_transposed ? Wt_scratch : nullptr, zr_buf, rcnt, out_dim, emb_dim);
#if FEDACM_AVX512
                if (use_fast_ce) {
                    fast_ce_bwd_lt16(zr_buf, rl_buf, nullptr, gzr_buf, sh_buf, ex_buf, sums_buf, lsums_buf, rcnt, out_dim, pseudo_weight);
                } else
#endif
                {
                    std::memset(go_ce_buf, 0, rcnt * out_dim * sizeof(float));
                    const float neg_inv_r = static_cast<float>(-1.0 / static_cast<double>(rcnt)) * pseudo_weight;
                    for (int i = 0; i < rcnt; ++i) go_ce_buf[i * out_dim + rl_buf[i]] = neg_inv_r;
                    at::Tensor z_t = at::from_blob(zr_buf, {rcnt, out_dim}, f32_opts);
                    at::Tensor lsm_t = at::from_blob(lsm_buf, {rcnt, out_dim}, f32_opts);
                    at::Tensor go_t = at::from_blob(go_ce_buf, {rcnt, out_dim}, f32_opts);
                    at::Tensor gz_t = at::from_blob(gzr_buf, {rcnt, out_dim}, f32_opts);
                    at::cpu::_log_softmax_out(lsm_t, z_t, 1, false);
                    at::cpu::_log_softmax_backward_data_out(gz_t, go_t, lsm_t, 1, at::kFloat);
                }
                mm_tn_add(gzr_buf, rf_buf, gW4, out_dim, emb_dim, rcnt);
                sum0_exact(gzr_buf, gb4, rcnt, out_dim, true);
            }

            // Proto + Margin gradients w.r.t. e
            if (any_matched) {
                int m_cnt = 0;
                const float* me_ptr;
                if (all_matched) {
                    m_cnt = bs;
                    for (int i = 0; i < bs; ++i)
                        tpos_buf[i] = static_cast<int>(sequential ? all_positions[start + i] : all_positions[perm_ptr[start + i]]);
                    me_ptr = e_buf;
                } else {
                    for (int i = 0; i < bs; ++i) {
                        int pos = static_cast<int>(sequential ? all_positions[start + i] : all_positions[perm_ptr[start + i]]);
                        if (pos >= 0) {
                            rows_buf[m_cnt] = i;
                            tpos_buf[m_cnt] = pos;
                            std::memcpy(me_buf + m_cnt * emb_dim, e_buf + i * emb_dim, emb_dim * sizeof(float));
                            ++m_cnt;
                        }
                    }
                    me_ptr = me_buf;
                }
                if (m_cnt > 0) {
                    bool has_gm = false;
                    if (use_alignment) {
                        const float pf = static_cast<float>(2.0 / static_cast<double>(m_cnt * emb_dim));
#if FEDACM_AVX512
                        const __m512 vpf = _mm512_set1_ps(pf);
                        const __m512 vlp = _mm512_set1_ps(lambda_proto);
                        for (int i = 0; i < m_cnt; ++i) {
                            const float* er = me_ptr + i * emb_dim;
                            const float* pr = memory_proto + tpos_buf[i] * emb_dim;
                            float* gr = gm_buf + i * emb_dim;
                            int d = 0;
                            for (; d + 16 <= emb_dim; d += 16) {
                                __m512 diff = _mm512_sub_ps(_mm512_loadu_ps(er + d), _mm512_loadu_ps(pr + d));
                                _mm512_storeu_ps(gr + d, _mm512_mul_ps(_mm512_mul_ps(diff, vpf), vlp));
                            }
                            for (; d < emb_dim; ++d) gr[d] = ((er[d] - pr[d]) * pf) * lambda_proto;
                        }
#else
                        for (int i = 0; i < m_cnt; ++i) {
                            const float* er = me_ptr + i * emb_dim;
                            const float* pr = memory_proto + tpos_buf[i] * emb_dim;
                            float* gr = gm_buf + i * emb_dim;
                            for (int d = 0; d < emb_dim; ++d) gr[d] = ((er[d] - pr[d]) * pf) * lambda_proto;
                        }
#endif
                        has_gm = true;
                    }
                    if (use_margin) {
                        const bool use_euclid = (m_cnt > 25 || num_protos > 25);
                        const float* d_ptr;
                        at::Tensor d_t_small;
                        at::Tensor me_t_small;
                        if (use_euclid) {
                            euclidean_dist_exact(me_ptr, x2_aug_buf, x2_aug_t_buf, x1_aug_buf, dist_buf, m_cnt, num_protos, emb_dim);
                            d_ptr = dist_buf;
                        } else {
                            me_t_small = at::from_blob(const_cast<float*>(me_ptr), {m_cnt, emb_dim}, f32_opts);
                            d_t_small = at::_cdist_forward(me_t_small, proto_t, 2.0, 2);
                            d_ptr = d_t_small.data_ptr<float>();
                        }
                        const float val = lambda_margin / static_cast<float>(m_cnt);
                        int active_cnt = 0;
                        int active_idx[256];
                        float active_rsum[256];
                        std::memset(ratio_buf, 0, m_cnt * num_protos * sizeof(float));
                        for (int i = 0; i < m_cnt; ++i) {
                            const float* dr = d_ptr + i * num_protos;
                            const int tp = tpos_buf[i];
                            const float pd = dr[tp];
                            float nd = INFINITY;
                            int nj = -1;
                            for (int k = 0; k < num_protos; ++k) {
                                if (k == tp) continue;
                                if (dr[k] < nd) { nd = dr[k]; nj = k; }
                            }
                            if (prototype_margin + pd - nd > 0.0f) {
                                if (use_euclid) {
                                    float rp = (pd == 0.0f) ? 0.0f : (val / pd);
                                    float rn = (nd == 0.0f) ? 0.0f : (-val / nd);
                                    ratio_buf[i * num_protos + tp] = rp;
                                    ratio_buf[i * num_protos + nj] = rn;
                                    if (active_cnt < 256) {
                                        active_idx[active_cnt] = i;
                                        active_rsum[active_cnt] = rp + rn;
                                    }
                                } else {
                                    ratio_buf[i * num_protos + tp] = val;
                                    ratio_buf[i * num_protos + nj] = -val;
                                }
                                ++active_cnt;
                            }
                        }
                        if (active_cnt > 0) {
                            if (use_euclid) {
                                mm_nn(ratio_buf, memory_proto, rp_buf, m_cnt, emb_dim, num_protos);
                                if (!has_gm) std::memset(gm_buf, 0, m_cnt * emb_dim * sizeof(float));
                                if (active_cnt <= 256) {
                                    for (int a = 0; a < active_cnt; ++a) {
                                        int i = active_idx[a];
                                        float rsum = active_rsum[a];
                                        const float* er = me_ptr + i * emb_dim;
                                        const float* rpr = rp_buf + i * emb_dim;
                                        float* gr = gm_buf + i * emb_dim;
                                        int d = 0;
#if FEDACM_AVX512
                                        __m512 vrs = _mm512_set1_ps(rsum);
                                        for (; d + 16 <= emb_dim; d += 16) {
                                            __m512 val_m = _mm512_sub_ps(_mm512_mul_ps(_mm512_loadu_ps(er + d), vrs), _mm512_loadu_ps(rpr + d));
                                            _mm512_storeu_ps(gr + d, has_gm ? _mm512_add_ps(_mm512_loadu_ps(gr + d), val_m) : val_m);
                                        }
#endif
                                        for (; d < emb_dim; ++d) {
                                            float val_m = er[d] * rsum - rpr[d];
                                            gr[d] = has_gm ? (gr[d] + val_m) : val_m;
                                        }
                                    }
                                } else {
                                    for (int i = 0; i < m_cnt; ++i) {
                                        float rsum = 0.0f;
                                        const float* rr = ratio_buf + i * num_protos;
                                        for (int k = 0; k < num_protos; ++k) rsum += rr[k];
                                        const float* er = me_ptr + i * emb_dim;
                                        const float* rpr = rp_buf + i * emb_dim;
                                        float* gr = gm_buf + i * emb_dim;
                                        for (int d = 0; d < emb_dim; ++d) gr[d] += er[d] * rsum - rpr[d];
                                    }
                                }
                            } else {
                                at::Tensor gd_t = at::from_blob(ratio_buf, {m_cnt, num_protos}, f32_opts);
                                at::Tensor gmarg_t = at::_cdist_backward(gd_t, me_t_small, proto_t, 2.0, d_t_small);
                                const float* gp = gmarg_t.data_ptr<float>();
                                if (has_gm) {
                                    for (int k = 0; k < m_cnt * emb_dim; ++k) gm_buf[k] += gp[k];
                                } else {
                                    std::memcpy(gm_buf, gp, m_cnt * emb_dim * sizeof(float));
                                }
                            }
                            has_gm = true;
                        }
                    }
                    if (has_gm) {
                        if (all_matched) {
                            const int ne = bs * emb_dim;
                            int k = 0;
#if FEDACM_AVX512
                            for (; k + 16 <= ne; k += 16)
                                _mm512_store_ps(ge_buf + k, _mm512_add_ps(_mm512_load_ps(ge_buf + k), _mm512_load_ps(gm_buf + k)));
#endif
                            for (; k < ne; ++k) ge_buf[k] += gm_buf[k];
                        } else {
                            for (int i = 0; i < m_cnt; ++i) {
                                float* dst = ge_buf + rows_buf[i] * emb_dim;
                                const float* src = gm_buf + i * emb_dim;
                                for (int d = 0; d < emb_dim; ++d) dst[d] += src[d];
                            }
                        }
                    }
                }
            }

            // Encoder backward
            mm_tn(ge_buf, a2_buf, gW3, emb_dim, h2_dim, bs);
            sum0_exact(ge_buf, gb3, bs, emb_dim, false);
            mm_nn(ge_buf, W3, ga2_buf, bs, h2_dim, emb_dim);
            {
                const int n2 = bs * h2_dim;
                int k = 0;
#if FEDACM_AVX512
                const __m512 vz = _mm512_setzero_ps();
                for (; k + 16 <= n2; k += 16) {
                    __mmask16 pos = _mm512_cmp_ps_mask(_mm512_load_ps(h2_buf + k), vz, _CMP_GT_OQ);
                    _mm512_store_ps(ga2_buf + k, _mm512_maskz_mov_ps(pos, _mm512_load_ps(ga2_buf + k)));
                }
#endif
                for (; k < n2; ++k) if (h2_buf[k] <= 0.0f) ga2_buf[k] = 0.0f;
            }

            mm_tn(ga2_buf, d1_buf, gW2, h2_dim, h1_dim, bs);
            sum0_exact(ga2_buf, gb2, bs, h2_dim, false);
            mm_nn(ga2_buf, W2, gd1_buf, bs, h1_dim, h2_dim);
            {
                const int n1 = bs * h1_dim;
                int k = 0;
#if FEDACM_AVX512
                const __m512 vsc = _mm512_set1_ps(drop_scale);
                for (; k + 16 <= n1; k += 16) {
                    __m128i m16 = _mm_load_si128(reinterpret_cast<const __m128i*>(mask_buf + k));
                    __mmask16 km = _mm_cmpneq_epi8_mask(m16, _mm_setzero_si128());
                    __m512 g1 = _mm512_load_ps(gd1_buf + k);
                    _mm512_store_ps(gd1_buf + k, _mm512_maskz_mul_ps(km, g1, vsc));
                }
#endif
                for (; k < n1; ++k) gd1_buf[k] = mask_buf[k] ? (gd1_buf[k] * drop_scale) : 0.0f;
            }

            mm_tn(gd1_buf, x_ptr, gW1, h1_dim, in_dim, bs);
            sum0_exact(gd1_buf, gb1, bs, h1_dim, false);

            if (steps < 16777216) ++steps;
            adam_prox_ewc_tiled(flat_p, flat_g0, flat_g, flat_m, flat_v,
                                total_params, half_mu, learning_rate, steps,
                                ewc_anchor, ewc_fisher, half_ewc);
        }

        mt.save_to_default();
    }
}

// Fast single-pass streaming encoder for reextract: accumulates exact float64 sums per class.
// Handles classes with (count % 4096) in {1,2,3} via M<4 g_sgemm to stay 100% bit-exact with reference!
extern "C" void reextract_sums_cpp(
    const float* enc_p,
    const float* samples,
    const int64_t* labels_all,
    int n_samples,
    int in_dim,
    int h1_dim,
    int h2_dim,
    int emb_dim,
    int num_classes,
    const int64_t* total_counts,
    double* sums_out,
    int64_t* counts_out
) {
    if (n_samples <= 0) return;
    const int sz_W1 = h1_dim * in_dim, sz_b1 = h1_dim;
    const int sz_W2 = h2_dim * h1_dim, sz_b2 = h2_dim;
    const int sz_W3 = emb_dim * h2_dim;
    const float* W1 = enc_p;
    const float* b1 = W1 + sz_W1;
    const float* W2 = b1 + sz_b1;
    const float* b2 = W2 + sz_W2;
    const float* W3 = b2 + sz_b2;
    const float* b3 = W3 + sz_W3;

    constexpr int CHUNK = 256;
    AlignedArena arena(sizeof(float) * (sz_W1 + sz_W2 + sz_W3 + CHUNK * (h1_dim + h2_dim + emb_dim) + 4 * in_dim) + 1024);
    float* W1t = arena.alloc<float>(sz_W1);
    float* W2t = arena.alloc<float>(sz_W2);
    float* W3t = arena.alloc<float>(sz_W3);
    float* h1 = arena.alloc<float>(CHUNK * h1_dim);
    float* h2 = arena.alloc<float>(CHUNK * h2_dim);
    float* emb = arena.alloc<float>(CHUNK * emb_dim);
    float* tail_x = arena.alloc<float>(4 * in_dim);
#if FEDACM_AVX512
    if (in_dim <= 128) transpose_f32(W1, W1t, h1_dim, in_dim);
    if (h1_dim <= 128) transpose_f32(W2, W2t, h2_dim, h1_dim);
    if (h2_dim <= 128) transpose_f32(W3, W3t, emb_dim, h2_dim);
#endif
    std::memset(sums_out, 0, static_cast<size_t>(num_classes) * emb_dim * sizeof(double));
    std::memset(counts_out, 0, static_cast<size_t>(num_classes) * sizeof(int64_t));

    std::vector<int64_t> tail_thresh(num_classes, INT64_MAX);
    std::vector<std::vector<int>> tail_rows(num_classes);
    bool any_tail = false;
    if (total_counts != nullptr) {
        for (int c = 0; c < num_classes; ++c) {
            int64_t rem = total_counts[c] % 4096;
            if (rem > 0 && rem < 4) {
                tail_thresh[c] = total_counts[c] - rem;
                any_tail = true;
            }
        }
    }

    for (int start = 0; start < n_samples; ) {
        int rem = n_samples - start;
        int bs = (rem > CHUNK) ? (((rem - CHUNK) < 4) ? (CHUNK - 4) : CHUNK) : rem;
        const float* x_ptr = samples + static_cast<int64_t>(start) * in_dim;
        addmm_pretrans<true>(b1, x_ptr, W1, W1t, h1, bs, h1_dim, in_dim);
        addmm_pretrans<true>(b2, h1, W2, W2t, h2, bs, h2_dim, h1_dim);
        addmm_pretrans<false>(b3, h2, W3, W3t, emb, bs, emb_dim, h2_dim);
        for (int i = 0; i < bs; ++i) {
            int64_t c = labels_all[start + i];
            if (c >= 0 && c < num_classes) {
                int64_t prev = counts_out[c]++;
                if (any_tail && prev >= tail_thresh[c]) {
                    tail_rows[c].push_back(start + i);
                } else {
                    double* dst = sums_out + c * emb_dim;
                    const float* er = emb + i * emb_dim;
                    for (int d = 0; d < emb_dim; ++d) dst[d] += static_cast<double>(er[d]);
                }
            }
        }
        start += bs;
    }
    if (any_tail) {
        for (int c = 0; c < num_classes; ++c) {
            int r = static_cast<int>(tail_rows[c].size());
            if (r == 0) continue;
            for (int i = 0; i < r; ++i) {
                std::memcpy(tail_x + i * in_dim,
                            samples + static_cast<int64_t>(tail_rows[c][i]) * in_dim,
                            in_dim * sizeof(float));
            }
            addmm_pretrans<true>(b1, tail_x, W1, W1t, h1, r, h1_dim, in_dim);
            addmm_pretrans<true>(b2, h1, W2, W2t, h2, r, h2_dim, h1_dim);
            addmm_pretrans<false>(b3, h2, W3, W3t, emb, r, emb_dim, h2_dim);
            double* dst = sums_out + c * emb_dim;
            for (int i = 0; i < r; ++i) {
                const float* er = emb + i * emb_dim;
                for (int d = 0; d < emb_dim; ++d) dst[d] += static_cast<double>(er[d]);
            }
        }
    }
}

// Fast single-pass class-bucketed concept extraction: scatters exact embeddings and
// entropies directly into per-class contiguous slices (zero list/cat/mask copies,
// half the GEMMs of two-pass streaming, 100% bit-exact with NumPy np.mean/norm).
extern "C" void concepts_bucketed_cpp(
    const float* flat_p,
    const float* samples,
    const int64_t* labels_all,
    const int64_t* perm_indices,
    int n_samples,
    int in_dim,
    int h1_dim,
    int h2_dim,
    int emb_dim,
    int out_dim,
    int orig_batch_size,
    const int64_t* class_offsets,
    float* emb_bucketed_out,
    float* ent_bucketed_out
) {
    if (n_samples <= 0) return;
    const int sz_W1 = h1_dim * in_dim, sz_b1 = h1_dim;
    const int sz_W2 = h2_dim * h1_dim, sz_b2 = h2_dim;
    const int sz_W3 = emb_dim * h2_dim, sz_b3 = emb_dim;
    const int sz_W4 = out_dim * emb_dim;
    const float* W1 = flat_p;
    const float* b1 = W1 + sz_W1;
    const float* W2 = b1 + sz_b1;
    const float* b2 = W2 + sz_W2;
    const float* W3 = b2 + sz_b2;
    const float* b3 = W3 + sz_W3;
    const float* W4 = b3 + sz_b3;
    const float* b4 = W4 + sz_W4;

    constexpr int CHUNK = 256;
    AlignedArena arena(sizeof(float) * (sz_W1 + sz_W2 + sz_W3 + sz_W4 + CHUNK * (in_dim + h1_dim + h2_dim + emb_dim + 4 * out_dim + 1)) + 2048);
    float* W1t = arena.alloc<float>(sz_W1);
    float* W2t = arena.alloc<float>(sz_W2);
    float* W3t = arena.alloc<float>(sz_W3);
    float* W4t = arena.alloc<float>(sz_W4);
    float* x_buf = arena.alloc<float>(CHUNK * in_dim);
    float* h1 = arena.alloc<float>(CHUNK * h1_dim);
    float* h2 = arena.alloc<float>(CHUNK * h2_dim);
    float* emb = arena.alloc<float>(CHUNK * emb_dim);
    float* z = arena.alloc<float>(CHUNK * out_dim);
    float* sh = arena.alloc<float>(CHUNK * out_dim);
    float* ex = arena.alloc<float>(CHUNK * out_dim);
    float* probs = arena.alloc<float>(CHUNK * out_dim);
    float* ent_chunk = arena.alloc<float>(CHUNK);
#if FEDACM_AVX512
    if (in_dim <= 128) transpose_f32(W1, W1t, h1_dim, in_dim);
    if (h1_dim <= 128) transpose_f32(W2, W2t, h2_dim, h1_dim);
    if (h2_dim <= 128) transpose_f32(W3, W3t, emb_dim, h2_dim);
    if (emb_dim <= 128) transpose_f32(W4, W4t, out_dim, emb_dim);
#endif
    const bool use_fast_sm = (FEDACM_AVX512 && g_sleef_exp && g_sleef_log && out_dim < 16);
    auto f32_opts = at::TensorOptions().dtype(at::kFloat).device(at::kCPU);
    const float ent_scale = static_cast<float>(std::log(static_cast<double>(std::max(out_dim, 2))));

    std::vector<int64_t> cursor(class_offsets, class_offsets + out_dim);
    const int ob = (orig_batch_size > 0) ? orig_batch_size : 64;
    const int n_aligned = (n_samples / ob) * ob;

    for (int start = 0; start < n_samples; ) {
        int rem_span = (start < n_aligned) ? (n_aligned - start) : (n_samples - start);
        int bs = (rem_span > CHUNK) ? (((rem_span - CHUNK) < 4) ? (CHUNK - 4) : CHUNK) : rem_span;
        const float* x_ptr;
        if (perm_indices != nullptr) {
            for (int i = 0; i < bs; ++i) {
                if (i + 4 < bs) __builtin_prefetch(samples + perm_indices[start + i + 4] * in_dim, 0, 0);
                std::memcpy(x_buf + i * in_dim, samples + perm_indices[start + i] * in_dim, in_dim * sizeof(float));
            }
            x_ptr = x_buf;
        } else {
            x_ptr = samples + static_cast<int64_t>(start) * in_dim;
        }
        addmm_pretrans<true>(b1, x_ptr, W1, W1t, h1, bs, h1_dim, in_dim);
        addmm_pretrans<true>(b2, h1, W2, W2t, h2, bs, h2_dim, h1_dim);
        addmm_pretrans<false>(b3, h2, W3, W3t, emb, bs, emb_dim, h2_dim);
        addmm_pretrans<false>(b4, emb, W4, W4t, z, bs, out_dim, emb_dim);
        const int tot = bs * out_dim;
#if FEDACM_AVX512
        if (use_fast_sm) {
            fast_softmax_lt16(z, probs, sh, ex, bs, out_dim);
        } else
#endif
        {
            at::Tensor zt = at::from_blob(z, {bs, out_dim}, f32_opts);
            at::Tensor pt = at::from_blob(probs, {bs, out_dim}, f32_opts);
            at::softmax_out(pt, zt, 1);
        }
        for (int k = 0; k < tot; ++k) sh[k] = probs[k] + 1e-12f;
        if (g_vsln != nullptr) {
            g_vsln(tot, sh, ex);
        } else {
            for (int k = 0; k < tot; ++k) ex[k] = std::log(sh[k]);
        }
        for (int k = 0; k < tot; ++k) ex[k] = probs[k] * ex[k];
        at::Tensor pl_t = at::from_blob(ex, {bs, out_dim}, f32_opts);
        at::Tensor es_t = at::from_blob(ent_chunk, {bs}, f32_opts);
        at::sum_out(es_t, pl_t, {1}, false);
        for (int i = 0; i < bs; ++i) {
            int64_t c = perm_indices ? labels_all[perm_indices[start + i]] : labels_all[start + i];
            if (c < 0 || c >= out_dim) continue;
            int64_t dst_idx = cursor[c]++;
            std::memcpy(emb_bucketed_out + dst_idx * emb_dim, emb + i * emb_dim, emb_dim * sizeof(float));
            ent_bucketed_out[dst_idx] = (-ent_chunk[i]) / ent_scale;
        }
        start += bs;
    }
}

// Fast streaming evaluation kernel for both evaluate_fedacm and evaluate_global.
// If indices != nullptr, gathers samples[indices[i]] on the fly (zero full-test copy for evaluate_global!).
extern "C" double eval_forward_cpp(
    const float* flat_p,
    const float* samples,
    const int64_t* labels_all,
    const int64_t* row_indices,
    int n_samples,
    int in_dim,
    int h1_dim,
    int h2_dim,
    int emb_dim,
    int out_dim,
    int has_memory,
    const float* memory_proto,
    const int64_t* proto_class_ids,
    int num_protos,
    const int64_t* seen_cols,
    int num_seen,
    int compute_loss,
    int loss_batch_size,
    int64_t* y_pred_out,
    float* batch_losses_out
) {
    if (n_samples <= 0) return 0.0;
    const int sz_W1 = h1_dim * in_dim, sz_b1 = h1_dim;
    const int sz_W2 = h2_dim * h1_dim, sz_b2 = h2_dim;
    const int sz_W3 = emb_dim * h2_dim, sz_b3 = emb_dim;
    const int sz_W4 = out_dim * emb_dim;
    const float* W1 = flat_p;
    const float* b1 = W1 + sz_W1;
    const float* W2 = b1 + sz_b1;
    const float* b2 = W2 + sz_W2;
    const float* W3 = b2 + sz_b2;
    const float* b3 = W3 + sz_W3;
    const float* W4 = b3 + sz_b3;
    const float* b4 = W4 + sz_W4;

    const int need_logits = (compute_loss || !has_memory);
    // Keep chunk size an exact multiple of loss_batch_size when computing per-batch losses
    // (and >= loss_batch_size even if called directly with loss_batch_size > 256).
    const int CHUNK = (compute_loss && loss_batch_size > 0)
        ? ((loss_batch_size <= 256) ? ((256 / loss_batch_size) * loss_batch_size) : loss_batch_size)
        : 256;
    const int max_p = std::max(num_protos, 1);
    const int emb_aug = emb_dim + 2;
    const size_t chunk_sz = static_cast<size_t>(CHUNK);
    AlignedArena arena(
        sizeof(float) * (
            static_cast<size_t>(sz_W1) + sz_W2 + sz_W3 + sz_W4 +
            chunk_sz * (in_dim + h1_dim + h2_dim + emb_dim + emb_aug + 3 * out_dim + max_p) +
            2 * static_cast<size_t>(max_p) * emb_aug + 2 * chunk_sz
        ) + 2048
    );
    float* W1t = arena.alloc<float>(sz_W1);
    float* W2t = arena.alloc<float>(sz_W2);
    float* W3t = arena.alloc<float>(sz_W3);
    float* W4t = arena.alloc<float>(sz_W4);
    float* x_buf = arena.alloc<float>(CHUNK * in_dim);
    float* h1 = arena.alloc<float>(CHUNK * h1_dim);
    float* h2 = arena.alloc<float>(CHUNK * h2_dim);
    float* emb = arena.alloc<float>(CHUNK * emb_dim);
    float* z = arena.alloc<float>(CHUNK * out_dim);
    float* sh = arena.alloc<float>(CHUNK * out_dim);
    float* ex = arena.alloc<float>(CHUNK * out_dim);
    float* sums = arena.alloc<float>(CHUNK);
    float* lsums = arena.alloc<float>(CHUNK);
    float* x1_aug = arena.alloc<float>(CHUNK * emb_aug);
    float* x2_aug = arena.alloc<float>(max_p * emb_aug);
    float* x2_aug_t = arena.alloc<float>(max_p * emb_aug);
    float* dists = arena.alloc<float>(CHUNK * max_p);

#if FEDACM_AVX512
    if (in_dim <= 128) transpose_f32(W1, W1t, h1_dim, in_dim);
    if (h1_dim <= 128) transpose_f32(W2, W2t, h2_dim, h1_dim);
    if (h2_dim <= 128) transpose_f32(W3, W3t, emb_dim, h2_dim);
    if (need_logits && emb_dim <= 128) transpose_f32(W4, W4t, out_dim, emb_dim);
#endif

    auto f32_opts = at::TensorOptions().dtype(at::kFloat).device(at::kCPU);
    at::Tensor proto_t;
    if (has_memory && num_protos > 0) {
        proto_t = at::from_blob(const_cast<float*>(memory_proto), {num_protos, emb_dim}, f32_opts);
        for (int k = 0; k < num_protos; ++k) {
            const float* pr = memory_proto + k * emb_dim;
            float* xr = x2_aug + k * emb_aug;
            std::memcpy(xr, pr, emb_dim * sizeof(float));
            xr[emb_dim] = 1.0f;
            xr[emb_dim + 1] = row_norm2_exact(pr, emb_dim);
        }
#if FEDACM_AVX512
        transpose_f32(x2_aug, x2_aug_t, num_protos, emb_aug);
#endif
    }

    const bool use_fast_lsm = (FEDACM_AVX512 && g_sleef_exp && g_sleef_log && out_dim < 16);
    double loss_sum = 0.0;
    int loss_batches = 0;
    const int lb_align = (loss_batch_size > 0) ? loss_batch_size : 64;
    const int n_main = (n_samples / lb_align) * lb_align;

    for (int start = 0; start < n_samples; ) {
        const bool in_main = (start < n_main);
        const int orig_bs = in_main ? lb_align : (n_samples - n_main);
        const int rem_span = in_main ? (n_main - start) : (n_samples - start);
        int bs;
        if (rem_span > CHUNK) {
            bs = (!compute_loss && (rem_span - CHUNK) < 4) ? (CHUNK - 4) : CHUNK;
        } else {
            bs = rem_span;
        }
        const float* x_ptr;
        if (row_indices != nullptr) {
            for (int i = 0; i < bs; ++i) {
                if (i + 4 < bs) __builtin_prefetch(samples + row_indices[start + i + 4] * in_dim, 0, 0);
                std::memcpy(x_buf + i * in_dim, samples + row_indices[start + i] * in_dim, in_dim * sizeof(float));
            }
            x_ptr = x_buf;
        } else {
            x_ptr = samples + static_cast<int64_t>(start) * in_dim;
        }

        addmm_pretrans<true>(b1, x_ptr, W1, W1t, h1, bs, h1_dim, in_dim);
        addmm_pretrans<true>(b2, h1, W2, W2t, h2, bs, h2_dim, h1_dim);
        addmm_pretrans<false>(b3, h2, W3, W3t, emb, bs, emb_dim, h2_dim);
        if (need_logits) {
            addmm_pretrans<false>(b4, emb, W4, W4t, z, bs, out_dim, emb_dim);
        }

        if (compute_loss) {
            // Compute exact log_softmax for all rows in chunk, then reduce per loss_batch_size slice!
#if FEDACM_AVX512
            if (use_fast_lsm) {
                for (int i = 0; i < bs; ++i) {
                    const float* r = z + i * out_dim;
                    float m = r[0];
                    for (int j = 1; j < out_dim; ++j) if (r[j] > m) m = r[j];
                    for (int j = 0; j < out_dim; ++j) sh[i * out_dim + j] = r[j] - m;
                }
                sleef_exp_arr(sh, ex, bs * out_dim);
                for (int i = 0; i < bs; ++i) {
                    float s = 0.0f;
                    const float* er = ex + i * out_dim;
                    for (int j = 0; j < out_dim; ++j) s += er[j];
                    sums[i] = s;
                }
                sleef_log_arr(sums, lsums, bs);
            } else
#endif
            {
                at::Tensor zt = at::from_blob(z, {bs, out_dim}, f32_opts);
                at::Tensor lsmt = at::from_blob(sh, {bs, out_dim}, f32_opts);
                at::cpu::_log_softmax_out(lsmt, zt, 1, false);
            }
            const int lb = (loss_batch_size > 0) ? loss_batch_size : bs;
            if (use_fast_lsm) {
                for (int i = 0; i < bs; ++i) {
                    float ls = lsums[i];
                    float* shr = sh + i * out_dim;
                    for (int j = 0; j < out_dim; ++j) shr[j] -= ls;
                }
            }
            auto i64_opts = at::TensorOptions().dtype(at::kLong).device(at::kCPU);
            for (int off = 0; off < bs; off += lb) {
                int sub = std::min(lb, bs - off);
                at::Tensor lsm_sub = at::from_blob(sh + off * out_dim, {sub, out_dim}, f32_opts);
                at::Tensor tgt_sub;
                std::vector<int64_t> gathered_y;
                if (row_indices != nullptr) {
                    gathered_y.resize(sub);
                    for (int i = 0; i < sub; ++i) gathered_y[i] = labels_all[row_indices[start + off + i]];
                    tgt_sub = at::from_blob(gathered_y.data(), {sub}, i64_opts);
                } else {
                    tgt_sub = at::from_blob(const_cast<int64_t*>(labels_all + start + off), {sub}, i64_opts);
                }
                float bl = std::get<0>(at::nll_loss_forward(lsm_sub, tgt_sub, {}, at::Reduction::Mean, -100)).item<float>();
                if (batch_losses_out != nullptr) batch_losses_out[loss_batches] = bl;
                loss_sum += static_cast<double>(bl);
                ++loss_batches;
            }
        }

        if (has_memory) {
            // Match PyTorch torch.cdist's compute_mode switch (r1 > 25 || r2 > 25) using the original batch size.
            const float* d_ptr;
            at::Tensor d_t_small;
            if (orig_bs > 25 || num_protos > 25) {
                euclidean_dist_exact(emb, x2_aug, x2_aug_t, x1_aug, dists, bs, num_protos, emb_dim);
                d_ptr = dists;
            } else {
                at::Tensor et = at::from_blob(emb, {bs, emb_dim}, f32_opts);
                d_t_small = at::_cdist_forward(et, proto_t, 2.0, 2);
                d_ptr = d_t_small.data_ptr<float>();
            }
            for (int i = 0; i < bs; ++i) {
                const float* dr = d_ptr + i * num_protos;
                int best_k = 0;
                float best_d = dr[0];
                for (int k = 1; k < num_protos; ++k) {
                    if (dr[k] < best_d) { best_d = dr[k]; best_k = k; }
                }
                y_pred_out[start + i] = proto_class_ids[best_k];
            }
        } else if (seen_cols != nullptr && num_seen > 0) {
            for (int i = 0; i < bs; ++i) {
                const float* zr = z + i * out_dim;
                int64_t best_c = seen_cols[0];
                float best_v = zr[best_c];
                for (int k = 1; k < num_seen; ++k) {
                    int64_t c = seen_cols[k];
                    if (zr[c] > best_v) { best_v = zr[c]; best_c = c; }
                }
                y_pred_out[start + i] = best_c;
            }
        } else {
            for (int i = 0; i < bs; ++i) {
                const float* zr = z + i * out_dim;
                int best_c = 0;
                float best_v = zr[0];
                for (int c = 1; c < out_dim; ++c) {
                    if (zr[c] > best_v) { best_v = zr[c]; best_c = c; }
                }
                y_pred_out[start + i] = best_c;
            }
        }
        start += bs;
    }
    return (compute_loss && loss_batches > 0) ? (loss_sum / static_cast<double>(loss_batches)) : 0.0;
}
"""

_LOADED_LIB = None
_TRIED_LOAD = False


def get_native_lib():
    global _LOADED_LIB, _TRIED_LOAD
    if _TRIED_LOAD:
        return _LOADED_LIB
    _TRIED_LOAD = True
    try:
        torch_dir = Path(torch.__file__).resolve().parent
        inc_dir = torch_dir / "include"
        lib_dir = torch_dir / "lib"
        libtorch_cpu = lib_dir / "libtorch_cpu.so"
        if not libtorch_cpu.exists() or not (inc_dir / "ATen" / "ATen.h").exists():
            return None
        key = hashlib.sha256((_CPP_SOURCE + str(torch.__version__) + str(libtorch_cpu)).encode()).hexdigest()[:16]
        cache_dir = Path(tempfile.gettempdir()) / "fedacm_cpu_ext"
        cache_dir.mkdir(parents=True, exist_ok=True)
        so_path = cache_dir / f"fedacm_fast_{key}.so"
        if not so_path.exists():
            lock_path = cache_dir / f"fedacm_fast_{key}.lock"
            with open(lock_path, "w") as lock_f:
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
                try:
                    if not so_path.exists():
                        tmp_cpp = cache_dir / f"fedacm_fast_{key}_{os.getpid()}.cpp"
                        tmp_so = cache_dir / f"fedacm_fast_{key}_{os.getpid()}.so"
                        tmp_cpp.write_text(_CPP_SOURCE)
                        cmd = [
                            "g++", "-O3", "-march=native", "-std=c++20",
                            "-fno-fast-math", "-ffp-contract=off",
                            "-shared", "-fPIC",
                            f"-I{inc_dir}", f"-I{inc_dir / 'torch' / 'csrc' / 'api' / 'include'}",
                            str(tmp_cpp), "-o", str(tmp_so),
                            f"-L{lib_dir}", f"-Wl,-rpath,{lib_dir}", "-ltorch_cpu", "-lc10",
                        ]
                        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                        try:
                            os.replace(tmp_so, so_path)
                        finally:
                            tmp_cpp.unlink(missing_ok=True)
                            tmp_so.unlink(missing_ok=True)
                finally:
                    fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
        lib = ctypes.CDLL(str(so_path))
        lib.init_kernel.argtypes = [ctypes.c_char_p]
        lib.init_kernel.restype = ctypes.c_int
        if lib.init_kernel(str(libtorch_cpu).encode()) != 1:
            return None
        lib.train_tabular_cpu_cpp.argtypes = [
            ctypes.c_void_p,  # flat_p
            ctypes.c_void_p,  # samples
            ctypes.c_void_p,  # labels_all
            ctypes.c_int,     # n_samples
            ctypes.c_int,     # in_dim
            ctypes.c_int,     # h1_dim
            ctypes.c_int,     # h2_dim
            ctypes.c_int,     # emb_dim
            ctypes.c_int,     # out_dim
            ctypes.c_int,     # batch_size
            ctypes.c_int,     # sequential
            ctypes.c_int,     # epochs
            ctypes.c_double,  # learning_rate
            ctypes.c_double,  # fedprox_mu
            ctypes.c_void_p,  # memory_proto
            ctypes.c_int,     # num_protos
            ctypes.c_void_p,  # all_positions
            ctypes.c_int,     # all_matched
            ctypes.c_int,     # any_matched
            ctypes.c_int,     # use_alignment
            ctypes.c_int,     # use_margin
            ctypes.c_double,  # lambda_proto
            ctypes.c_double,  # lambda_margin
            ctypes.c_double,  # prototype_margin
            ctypes.c_void_p,  # kd_ids
            ctypes.c_int,     # num_kd
            ctypes.c_double,  # lambda_kd
            ctypes.c_double,  # temperature
            ctypes.c_void_p,  # flat_g0
            ctypes.c_void_p,  # unseen_mask
            ctypes.c_void_p,  # replay_features
            ctypes.c_void_p,  # replay_labels
            ctypes.c_int,     # n_replay
            ctypes.c_double,  # pseudo_weight
            ctypes.c_double,  # ewc_lambda
            ctypes.c_void_p,  # ewc_anchor
            ctypes.c_void_p,  # ewc_fisher
        ]
        lib.train_tabular_cpu_cpp.restype = None

        lib.reextract_sums_cpp.argtypes = [
            ctypes.c_void_p,  # enc_p
            ctypes.c_void_p,  # samples
            ctypes.c_void_p,  # labels_all
            ctypes.c_int,     # n_samples
            ctypes.c_int,     # in_dim
            ctypes.c_int,     # h1_dim
            ctypes.c_int,     # h2_dim
            ctypes.c_int,     # emb_dim
            ctypes.c_int,     # num_classes
            ctypes.c_void_p,  # total_counts (int64)
            ctypes.c_void_p,  # sums_out (float64)
            ctypes.c_void_p,  # counts_out (int64)
        ]
        lib.reextract_sums_cpp.restype = None

        lib.concepts_bucketed_cpp.argtypes = [
            ctypes.c_void_p,  # flat_p
            ctypes.c_void_p,  # samples
            ctypes.c_void_p,  # labels_all
            ctypes.c_void_p,  # perm_indices (or 0)
            ctypes.c_int,     # n_samples
            ctypes.c_int,     # in_dim
            ctypes.c_int,     # h1_dim
            ctypes.c_int,     # h2_dim
            ctypes.c_int,     # emb_dim
            ctypes.c_int,     # out_dim
            ctypes.c_int,     # orig_batch_size
            ctypes.c_void_p,  # class_offsets (int64)
            ctypes.c_void_p,  # emb_bucketed_out (float32)
            ctypes.c_void_p,  # ent_bucketed_out (float32)
        ]
        lib.concepts_bucketed_cpp.restype = None

        lib.eval_forward_cpp.argtypes = [
            ctypes.c_void_p,  # flat_p
            ctypes.c_void_p,  # samples
            ctypes.c_void_p,  # labels_all
            ctypes.c_void_p,  # row_indices (or 0)
            ctypes.c_int,     # n_samples
            ctypes.c_int,     # in_dim
            ctypes.c_int,     # h1_dim
            ctypes.c_int,     # h2_dim
            ctypes.c_int,     # emb_dim
            ctypes.c_int,     # out_dim
            ctypes.c_int,     # has_memory
            ctypes.c_void_p,  # memory_proto
            ctypes.c_void_p,  # proto_class_ids
            ctypes.c_int,     # num_protos
            ctypes.c_void_p,  # seen_cols
            ctypes.c_int,     # num_seen
            ctypes.c_int,     # compute_loss
            ctypes.c_int,     # loss_batch_size
            ctypes.c_void_p,  # y_pred_out (int64)
            ctypes.c_void_p,  # batch_losses_out (float32 or 0)
        ]
        lib.eval_forward_cpp.restype = ctypes.c_double

        _LOADED_LIB = lib
    except Exception:
        _LOADED_LIB = None
    return _LOADED_LIB
