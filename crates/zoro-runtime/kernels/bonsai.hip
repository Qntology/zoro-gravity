// Ternary Bonsai (`Q2_0_G128`, 34 B per 128 weights) + signed Block-128 Walsh-Hadamard transform (ROCm / HIP).
//
// Avoids `<cmath>` / `<math.h>` so MSVC 14.51+ `__clang_hip_cmath.h` overload collisions never affect compilation.
// Uses native `_Float16` bit-pun (`__half` free) and portable 32-lane sub-group shuffle reduction.

#include <hip/hip_runtime.h>
#include <stdint.h>

#define BONSAI_INV_SQRT_128 0.08838834764831845f

union bp_hu16 {
    _Float16 h;
    uint16_t u;
};

__device__ __forceinline__ float bp_f16_to_f32(uint16_t b) {
    bp_hu16 v;
    v.u = b;
    return (float)v.h;
}

__device__ __forceinline__ float bp_apply_code(uint8_t c, float x) {
    // 0 -> 0.0f, 1 -> +x, 2 -> -x, 3 -> 0.0f (zero multiplication)
    const uint32_t nz = (uint32_t)((c ^ (c >> 1)) & 1u);
    if (!nz) return 0.0f;
    const uint32_t sign_bit = (uint32_t)(c & 2u) << 30;
    return __uint_as_float(__float_as_uint(x) ^ sign_bit);
}

// Grid:  (K / 128, M, 1)
// Block: (64, 1, 1)
// Computes x_rot[M, K] = H_128(s * x) where bit j of sign_bits (1 -> -1, 0 -> +1) signs element j.
extern "C" __global__ void __launch_bounds__(64)
bp_fwht128_signed(const float* __restrict__ x, const uint8_t* __restrict__ sign_bits, float* __restrict__ x_rot, int M, int K) {
    __shared__ float s[128];
    const int blk_k = (int)blockIdx.x * 128;
    const int row = (int)blockIdx.y;
    const int tid = (int)threadIdx.x; // 0..63
    if (row >= M || blk_k >= K) return;

    const float* xr = x + (size_t)row * (size_t)K + blk_k;
    float* orow = x_rot + (size_t)row * (size_t)K + blk_k;

    const int i0_load = tid;
    const int i1_load = tid + 64;
    const int g0 = blk_k + i0_load;
    const int g1 = blk_k + i1_load;
    const uint32_t b0 = (sign_bits[g0 >> 3] >> (g0 & 7)) & 1u;
    const uint32_t b1 = (sign_bits[g1 >> 3] >> (g1 & 7)) & 1u;
    s[i0_load] = b0 ? -xr[i0_load] : xr[i0_load];
    s[i1_load] = b1 ? -xr[i1_load] : xr[i1_load];
    __syncthreads();

    // Stages h = 1, 2, 4, 8, 16, 32 inside LDS
    #pragma unroll
    for (int st = 0; st < 6; ++st) {
        const int h = 1 << st;
        const int pair = tid & (h - 1);
        const int grp = tid >> st;
        const int p0 = grp * (2 * h) + pair;
        const int p1 = p0 + h;
        const float a = s[p0];
        const float b = s[p1];
        __syncthreads();
        s[p0] = a + b;
        s[p1] = a - b;
        __syncthreads();
    }

    // Final stage h = 64 fused with 1/sqrt(128) scaling and direct store
    const float a = s[tid];
    const float b = s[tid + 64];
    orow[tid] = (a + b) * BONSAI_INV_SQRT_128;
    orow[tid + 64] = (a - b) * BONSAI_INV_SQRT_128;
}

// Grid:  (ceil(N / 4), ceil(M / 4), 1)
// Block: (128, 1, 1) -> 4 groups of 32 threads, each handling 1 output row x up to 4 input rows.
// Computes y[M, N] = x_rot[M, K] * dequant(blocks)^T.
extern "C" __global__ void __launch_bounds__(128)
bp_bonsai_q2_0_g128(const float* __restrict__ x_rot, const uint8_t* __restrict__ blocks, float* __restrict__ y, int M, int N, int K) {
    const int tid = (int)threadIdx.x;
    const int wg = tid >> 5;   // 0..3 output row within block
    const int lane = tid & 31; // 0..31 within 32-thread sub-group (128 weights / 32 = 4 per lane)
    const int out_row = (int)blockIdx.x * 4 + wg;
    const int m_base = (int)blockIdx.y * 4;
    if (out_row >= N || m_base >= M) return;

    const int tm = (M - m_base < 4) ? (M - m_base) : 4;
    const int nb = K >> 7; // K / 128
    const size_t row_bytes = (size_t)nb * 34u;
    const uint8_t* wrow = blocks + (size_t)out_row * row_bytes;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const float* xr0 = x_rot + (size_t)m_base * (size_t)K + lane * 4;
    const float* xr1 = (tm > 1) ? (xr0 + K) : xr0;
    const float* xr2 = (tm > 2) ? (xr0 + 2 * (size_t)K) : xr0;
    const float* xr3 = (tm > 3) ? (xr0 + 3 * (size_t)K) : xr0;

    for (int bi = 0; bi < nb; ++bi) {
        const uint8_t* blk = wrow + (size_t)bi * 34u;
        const float d = bp_f16_to_f32((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        const uint8_t qbyte = blk[2 + lane];
        const uint8_t c0 = qbyte & 3u;
        const uint8_t c1 = (qbyte >> 2) & 3u;
        const uint8_t c2 = (qbyte >> 4) & 3u;
        const uint8_t c3 = (qbyte >> 6) & 3u;

        const size_t koff = (size_t)bi * 128u;
        const float4 v0 = *(const float4*)(xr0 + koff);
        float s0 = bp_apply_code(c0, v0.x) + bp_apply_code(c1, v0.y) + bp_apply_code(c2, v0.z) + bp_apply_code(c3, v0.w);
        acc0 = __fmaf_rn(d, s0, acc0);

        if (tm > 1) {
            const float4 v1 = *(const float4*)(xr1 + koff);
            float s1 = bp_apply_code(c0, v1.x) + bp_apply_code(c1, v1.y) + bp_apply_code(c2, v1.z) + bp_apply_code(c3, v1.w);
            acc1 = __fmaf_rn(d, s1, acc1);
        }
        if (tm > 2) {
            const float4 v2 = *(const float4*)(xr2 + koff);
            float s2 = bp_apply_code(c0, v2.x) + bp_apply_code(c1, v2.y) + bp_apply_code(c2, v2.z) + bp_apply_code(c3, v2.w);
            acc2 = __fmaf_rn(d, s2, acc2);
        }
        if (tm > 3) {
            const float4 v3 = *(const float4*)(xr3 + koff);
            float s3 = bp_apply_code(c0, v3.x) + bp_apply_code(c1, v3.y) + bp_apply_code(c2, v3.z) + bp_apply_code(c3, v3.w);
            acc3 = __fmaf_rn(d, s3, acc3);
        }
    }

    // 32-lane sub-warp reduction (compatible with both wave32 and wave64 via explicit width=32)
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_xor(acc0, off, 32);
        if (tm > 1) acc1 += __shfl_xor(acc1, off, 32);
        if (tm > 2) acc2 += __shfl_xor(acc2, off, 32);
        if (tm > 3) acc3 += __shfl_xor(acc3, off, 32);
    }

    if (lane == 0) {
        y[(size_t)m_base * (size_t)N + out_row] = acc0;
        if (tm > 1) y[(size_t)(m_base + 1) * (size_t)N + out_row] = acc1;
        if (tm > 2) y[(size_t)(m_base + 2) * (size_t)N + out_row] = acc2;
        if (tm > 3) y[(size_t)(m_base + 3) * (size_t)N + out_row] = acc3;
    }
}
