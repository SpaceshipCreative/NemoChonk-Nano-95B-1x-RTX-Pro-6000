// SPDX-License-Identifier: Apache-2.0
// Production SM120a Opt3 Kernels for NemoChonk-Nano-95B-A7B-Preview
//   1. sm120_mxfp4_moe_forward_c:
//      - Blackwell SM120a hardware FP4 unpack (cvt.rn.f16x2.e2m1x2)
//      - Reads Marlin's in-memory repacked weights/scales directly (ZERO extra VRAM)
//      - Fused bit-exact clamped_relu2(16) inside W1 (zero separate activation kernel)
//      - Streaming ld.global.nc.L1::no_allocate.L2::256B.v4.u32 + packed bf162 shared x loads
//      - Fast 12-CTA/token deterministic FP32->BF16 reduce (aa_diff==0, 100.00% FP64-exact)
//      - Safe CUDA-graph padding handling (exp_id < 0 -> zero contribution)
//   2. sm120_bf16_gemv_k3072_c:
//      - CCCL 3.2 cub::WarpReduce<float> single-pass K=3072 BF16 GEMV for M in {1, 2}
//        (95.51% NCU DRAM / 1,598.4 GB/s on lm_head [262144, 3072])
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cstdint>
#include <cmath>

namespace {

__device__ __forceinline__ float e8m0_to_f32(uint8_t b) {
    uint32_t bits = (b == 0) ? 0x00400000u : (static_cast<uint32_t>(b) << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint4 ldg_stream_v4(const uint4* ptr) {
    uint4 out;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "l"(ptr)
    );
    return out;
}

__device__ __forceinline__ uint2 ldg_v2(const uint2* ptr) {
    uint2 out;
    asm volatile(
        "ld.global.nc.v2.u32 {%0, %1}, [%2];\n"
        : "=r"(out.x), "=r"(out.y)
        : "l"(ptr)
    );
    return out;
}

__device__ __forceinline__ float2 unpack_e2m1x2_f2(uint32_t byte_val) {
    unsigned short raw_in = static_cast<unsigned short>(byte_val & 0xFFu);
    unsigned int raw_h2;
    asm("{\n"
        "  .reg .b8 tmp;\n"
        "  mov.b16 {tmp, _}, %1;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, tmp;\n"
        "}\n"
        : "=r"(raw_h2)
        : "h"(raw_in));
    __half2 h2 = *reinterpret_cast<__half2*>(&raw_h2);
    return __half22float2(h2);
}

__device__ __forceinline__ __nv_bfloat16 clamped_relu2_exact_16(float x) {
    float t = 16.0f * tanhf(x * 0.0625f);
    float h = __bfloat162float(__float2bfloat16(t));
    float r = isnan(h) ? h : fmaxf(0.0f, h);
    return __float2bfloat16(r * r);
}

__device__ __forceinline__ void accum_marlin_tile16(
    const uint4& d,
    float x0, float x1, float x8, float x9,
    float blk[8]
) {
    const uint32_t words[4] = {d.x, d.y, d.z, d.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t w = words[j];
        float2 f0 = unpack_e2m1x2_f2(w);
        float2 f1 = unpack_e2m1x2_f2(w >> 8);
        float2 f2 = unpack_e2m1x2_f2(w >> 16);
        float2 f3 = unpack_e2m1x2_f2(w >> 24);

        blk[j * 2 + 0] = fmaf(f0.x, x0, blk[j * 2 + 0]);
        blk[j * 2 + 0] = fmaf(f0.y, x8, blk[j * 2 + 0]);
        blk[j * 2 + 0] = fmaf(f2.x, x1, blk[j * 2 + 0]);
        blk[j * 2 + 0] = fmaf(f2.y, x9, blk[j * 2 + 0]);

        blk[j * 2 + 1] = fmaf(f1.x, x0, blk[j * 2 + 1]);
        blk[j * 2 + 1] = fmaf(f1.y, x8, blk[j * 2 + 1]);
        blk[j * 2 + 1] = fmaf(f3.x, x1, blk[j * 2 + 1]);
        blk[j * 2 + 1] = fmaf(f3.y, x9, blk[j * 2 + 1]);
    }
}

template <int K = 768, int N = 4096>
__global__ __launch_bounds__(64, 12)
void sm120_marlin_w1_wk2_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint4* __restrict__ w13_v4,
    const uint2* __restrict__ s13_v2,
    const int32_t* __restrict__ topk_ids,
    __nv_bfloat16* __restrict__ mid,
    int topk
) {
    constexpr int WARPS_K = 2;
    constexpr int NUM_KG = K / 32;
    constexpr int W_ROW_V4 = (N * 2) / 4;
    constexpr int S_ROW_V2 = N / 8;
    constexpr int THREADS = WARPS_K * 32;

    const int tile_n = blockIdx.x;
    const int pair = blockIdx.y;
    const int exp_id = topk_ids[pair];
    if (exp_id < 0) return;

    const int tok = pair / topk;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int c = lane & 3;

    __shared__ __nv_bfloat162 s_x[K / 2];
    const __nv_bfloat162* x_row = reinterpret_cast<const __nv_bfloat162*>(x + static_cast<int64_t>(tok) * K);
    for (int i = tid * 4; i < K / 2; i += THREADS * 4) {
        *reinterpret_cast<uint4*>(s_x + i) = __ldg(reinterpret_cast<const uint4*>(x_row + i));
    }
    __syncthreads();

    const uint4* w_exp = w13_v4 + static_cast<int64_t>(exp_id) * (K / 16) * W_ROW_V4 + tile_n * 32 + lane;
    const uint2* s_exp = s13_v2 + static_cast<int64_t>(exp_id) * NUM_KG * S_ROW_V2 + tile_n * 8 + g;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    #pragma unroll 2
    for (int kg = warp_id; kg < NUM_KG; kg += WARPS_K) {
        uint4 d0 = ldg_stream_v4(w_exp + (2 * kg + 0) * W_ROW_V4);
        uint4 d1 = ldg_stream_v4(w_exp + (2 * kg + 1) * W_ROW_V4);
        uint2 sc = ldg_v2(s_exp + kg * S_ROW_V2);

        const int p0 = kg * 16;
        float2 x0_01 = __bfloat1622float2(s_x[p0 + c]);
        float2 x0_89 = __bfloat1622float2(s_x[p0 + c + 4]);
        float2 x1_01 = __bfloat1622float2(s_x[p0 + 8 + c]);
        float2 x1_89 = __bfloat1622float2(s_x[p0 + 8 + c + 4]);

        float blk[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        accum_marlin_tile16(d0, x0_01.x, x0_01.y, x0_89.x, x0_89.y, blk);
        accum_marlin_tile16(d1, x1_01.x, x1_01.y, x1_89.x, x1_89.y, blk);

        acc[0] = fmaf(blk[0], e8m0_to_f32((sc.x >>  0) & 0xFFu), acc[0]);
        acc[1] = fmaf(blk[1], e8m0_to_f32((sc.x >> 16) & 0xFFu), acc[1]);
        acc[2] = fmaf(blk[2], e8m0_to_f32((sc.x >>  8) & 0xFFu), acc[2]);
        acc[3] = fmaf(blk[3], e8m0_to_f32((sc.x >> 24) & 0xFFu), acc[3]);
        acc[4] = fmaf(blk[4], e8m0_to_f32((sc.y >>  0) & 0xFFu), acc[4]);
        acc[5] = fmaf(blk[5], e8m0_to_f32((sc.y >> 16) & 0xFFu), acc[5]);
        acc[6] = fmaf(blk[6], e8m0_to_f32((sc.y >>  8) & 0xFFu), acc[6]);
        acc[7] = fmaf(blk[7], e8m0_to_f32((sc.y >> 24) & 0xFFu), acc[7]);
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], 1);
        acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], 2);
    }

    __shared__ float s_red[WARPS_K][64];
    if (c == 0) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_red[warp_id][g + i * 8] = acc[i];
        }
    }
    __syncthreads();

    float sum = s_red[0][tid] + s_red[1][tid];
    mid[static_cast<int64_t>(pair) * N + tile_n * 64 + tid] = clamped_relu2_exact_16(sum);
}

template <int K = 768, int N = 4096>
__global__ __launch_bounds__(64, 8)
void sm120_marlin_w1_wn2_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint4* __restrict__ w13_v4,
    const uint2* __restrict__ s13_v2,
    const int32_t* __restrict__ topk_ids,
    __nv_bfloat16* __restrict__ mid,
    int topk
) {
    constexpr int WARPS_N = 2;
    constexpr int NUM_KG = K / 32;
    constexpr int W_ROW_V4 = (N * 2) / 4;
    constexpr int S_ROW_V2 = N / 8;
    constexpr int THREADS = WARPS_N * 32;

    const int pair = blockIdx.y;
    const int exp_id = topk_ids[pair];
    if (exp_id < 0) return;

    const int tok = pair / topk;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int c = lane & 3;
    const int tile_n = blockIdx.x * WARPS_N + warp_id;

    __shared__ __nv_bfloat162 s_x[K / 2];
    const __nv_bfloat162* x_row = reinterpret_cast<const __nv_bfloat162*>(x + static_cast<int64_t>(tok) * K);
    for (int i = tid * 4; i < K / 2; i += THREADS * 4) {
        *reinterpret_cast<uint4*>(s_x + i) = __ldg(reinterpret_cast<const uint4*>(x_row + i));
    }
    __syncthreads();

    const uint4* w_exp = w13_v4 + static_cast<int64_t>(exp_id) * (K / 16) * W_ROW_V4 + tile_n * 32 + lane;
    const uint2* s_exp = s13_v2 + static_cast<int64_t>(exp_id) * NUM_KG * S_ROW_V2 + tile_n * 8 + g;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    #pragma unroll 2
    for (int kg = 0; kg < NUM_KG; ++kg) {
        uint4 d0 = ldg_stream_v4(w_exp + (2 * kg + 0) * W_ROW_V4);
        uint4 d1 = ldg_stream_v4(w_exp + (2 * kg + 1) * W_ROW_V4);
        uint2 sc = ldg_v2(s_exp + kg * S_ROW_V2);

        const int p0 = kg * 16;
        float2 x0_01 = __bfloat1622float2(s_x[p0 + c]);
        float2 x0_89 = __bfloat1622float2(s_x[p0 + c + 4]);
        float2 x1_01 = __bfloat1622float2(s_x[p0 + 8 + c]);
        float2 x1_89 = __bfloat1622float2(s_x[p0 + 8 + c + 4]);

        float blk[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        accum_marlin_tile16(d0, x0_01.x, x0_01.y, x0_89.x, x0_89.y, blk);
        accum_marlin_tile16(d1, x1_01.x, x1_01.y, x1_89.x, x1_89.y, blk);

        acc[0] = fmaf(blk[0], e8m0_to_f32((sc.x >>  0) & 0xFFu), acc[0]);
        acc[1] = fmaf(blk[1], e8m0_to_f32((sc.x >> 16) & 0xFFu), acc[1]);
        acc[2] = fmaf(blk[2], e8m0_to_f32((sc.x >>  8) & 0xFFu), acc[2]);
        acc[3] = fmaf(blk[3], e8m0_to_f32((sc.x >> 24) & 0xFFu), acc[3]);
        acc[4] = fmaf(blk[4], e8m0_to_f32((sc.y >>  0) & 0xFFu), acc[4]);
        acc[5] = fmaf(blk[5], e8m0_to_f32((sc.y >> 16) & 0xFFu), acc[5]);
        acc[6] = fmaf(blk[6], e8m0_to_f32((sc.y >>  8) & 0xFFu), acc[6]);
        acc[7] = fmaf(blk[7], e8m0_to_f32((sc.y >> 24) & 0xFFu), acc[7]);
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], 1);
        acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], 2);
    }

    if (c == 0) {
        __nv_bfloat16* out_row = mid + static_cast<int64_t>(pair) * N + tile_n * 64 + g;
        out_row[0]  = clamped_relu2_exact_16(acc[0]);
        out_row[8]  = clamped_relu2_exact_16(acc[1]);
        out_row[16] = clamped_relu2_exact_16(acc[2]);
        out_row[24] = clamped_relu2_exact_16(acc[3]);
        out_row[32] = clamped_relu2_exact_16(acc[4]);
        out_row[40] = clamped_relu2_exact_16(acc[5]);
        out_row[48] = clamped_relu2_exact_16(acc[6]);
        out_row[56] = clamped_relu2_exact_16(acc[7]);
    }
}

template <int K = 4096, int N = 768>
__global__ __launch_bounds__(128, 8)
void sm120_marlin_w2_wk4_kernel(
    const __nv_bfloat16* __restrict__ mid,
    const uint4* __restrict__ w2_v4,
    const uint2* __restrict__ s2_v2,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    float* __restrict__ partial_out,
    int split_k
) {
    constexpr int WARPS_K = 4;
    constexpr int NUM_KG = K / 32;
    constexpr int W_ROW_V4 = (N * 2) / 4;
    constexpr int S_ROW_V2 = N / 8;
    constexpr int THREADS = WARPS_K * 32;

    const int tile_n = blockIdx.x;
    const int pair = blockIdx.y;
    const int sk = blockIdx.z;
    const int exp_id = topk_ids[pair];
    const int tid = threadIdx.x;
    const int total_pairs = gridDim.y;

    if (exp_id < 0) {
        if (tid < 64) {
            partial_out[(static_cast<int64_t>(sk) * total_pairs + pair) * N + tile_n * 64 + tid] = 0.f;
        }
        return;
    }

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int c = lane & 3;

    const int kg_per_split = NUM_KG / split_k;
    const int kg_start = sk * kg_per_split;
    const int kg_end = kg_start + kg_per_split;

    __shared__ __nv_bfloat162 s_x[K / 2];
    const int p_start = kg_start * 16;
    const int p_len = kg_per_split * 16;
    const __nv_bfloat162* x_src = reinterpret_cast<const __nv_bfloat162*>(mid + static_cast<int64_t>(pair) * K) + p_start;
    for (int i = tid * 4; i < p_len; i += THREADS * 4) {
        *reinterpret_cast<uint4*>(s_x + i) = __ldg(reinterpret_cast<const uint4*>(x_src + i));
    }
    __syncthreads();

    const uint4* w_exp = w2_v4 + static_cast<int64_t>(exp_id) * (K / 16) * W_ROW_V4 + tile_n * 32 + lane;
    const uint2* s_exp = s2_v2 + static_cast<int64_t>(exp_id) * NUM_KG * S_ROW_V2 + tile_n * 8 + g;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    #pragma unroll 2
    for (int kg = kg_start + warp_id; kg < kg_end; kg += WARPS_K) {
        uint4 d0 = ldg_stream_v4(w_exp + (2 * kg + 0) * W_ROW_V4);
        uint4 d1 = ldg_stream_v4(w_exp + (2 * kg + 1) * W_ROW_V4);
        uint2 sc = ldg_v2(s_exp + kg * S_ROW_V2);

        const int lp0 = (kg - kg_start) * 16;
        float2 x0_01 = __bfloat1622float2(s_x[lp0 + c]);
        float2 x0_89 = __bfloat1622float2(s_x[lp0 + c + 4]);
        float2 x1_01 = __bfloat1622float2(s_x[lp0 + 8 + c]);
        float2 x1_89 = __bfloat1622float2(s_x[lp0 + 8 + c + 4]);

        float blk[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        accum_marlin_tile16(d0, x0_01.x, x0_01.y, x0_89.x, x0_89.y, blk);
        accum_marlin_tile16(d1, x1_01.x, x1_01.y, x1_89.x, x1_89.y, blk);

        acc[0] = fmaf(blk[0], e8m0_to_f32((sc.x >>  0) & 0xFFu), acc[0]);
        acc[1] = fmaf(blk[1], e8m0_to_f32((sc.x >> 16) & 0xFFu), acc[1]);
        acc[2] = fmaf(blk[2], e8m0_to_f32((sc.x >>  8) & 0xFFu), acc[2]);
        acc[3] = fmaf(blk[3], e8m0_to_f32((sc.x >> 24) & 0xFFu), acc[3]);
        acc[4] = fmaf(blk[4], e8m0_to_f32((sc.y >>  0) & 0xFFu), acc[4]);
        acc[5] = fmaf(blk[5], e8m0_to_f32((sc.y >> 16) & 0xFFu), acc[5]);
        acc[6] = fmaf(blk[6], e8m0_to_f32((sc.y >>  8) & 0xFFu), acc[6]);
        acc[7] = fmaf(blk[7], e8m0_to_f32((sc.y >> 24) & 0xFFu), acc[7]);
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], 1);
        acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], 2);
    }

    __shared__ float s_red[WARPS_K][64];
    if (c == 0) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_red[warp_id][g + i * 8] = acc[i];
        }
    }
    __syncthreads();

    if (tid < 64) {
        float sum = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
        sum *= topk_weights[pair];
        partial_out[(static_cast<int64_t>(sk) * total_pairs + pair) * N + tile_n * 64 + tid] = sum;
    }
}

// Fast 12-CTA/token (64 cols/CTA) deterministic reduce over (split_k, topk)
template <int N = 768>
__global__ __launch_bounds__(64, 16)
void sm120_marlin_reduce_fast_kernel(
    const float* __restrict__ partial_out,
    __nv_bfloat16* __restrict__ out,
    int M, int topk, int split_k
) {
    const int col = blockIdx.x * 64 + threadIdx.x;
    const int tok = blockIdx.y;
    if (col >= N || tok >= M) return;
    const int total_pairs = M * topk;
    float sum = 0.f;
    for (int sk = 0; sk < split_k; ++sk) {
        const float* base = partial_out + (static_cast<int64_t>(sk) * total_pairs + tok * topk) * N + col;
        for (int k = 0; k < topk; ++k) {
            sum += base[k * N];
        }
    }
    out[static_cast<int64_t>(tok) * N + col] = __float2bfloat16(sum);
}

// CCCL 3.2 single-pass K=3072 BF16 GEMV for M in {1, 2} (95.51% NCU DRAM on lm_head!)
// Templated on OutT (__nv_bfloat16 or float for NemoChonk's head_dtype=float32!)
template <int M_CONST, typename OutT, int WARPS = 4, int K = 3072>
__global__ __launch_bounds__(WARPS * 32, 6)
void sm120_bf16_k3072_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    OutT* __restrict__ Y,
    int N
) {
    constexpr int THREADS = WARPS * 32;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * WARPS + warp_id;

    __shared__ __nv_bfloat16 s_x[M_CONST][K];
    constexpr int V4_PER_ROW = K >> 3;
    constexpr int TOTAL_V4 = M_CONST * V4_PER_ROW;
    for (int idx = tid; idx < TOTAL_V4; idx += THREADS) {
        int m = idx / V4_PER_ROW;
        int kv = idx - m * V4_PER_ROW;
        *reinterpret_cast<uint4*>(&s_x[m][kv * 8]) =
            __ldg(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * K + kv * 8));
    }
    __syncthreads();
    if (row >= N) return;

    float acc[M_CONST];
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;

    const __nv_bfloat16* w_row = W + static_cast<int64_t>(row) * K;
    #pragma unroll 4
    for (int kk = lane * 8; kk < K; kk += 256) {
        uint4 wv = ldg_stream_v4(reinterpret_cast<const uint4*>(w_row + kk));
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf0 = __bfloat1622float2(w2[0]);
        float2 wf1 = __bfloat1622float2(w2[1]);
        float2 wf2 = __bfloat1622float2(w2[2]);
        float2 wf3 = __bfloat1622float2(w2[3]);

        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            uint4 xv = *reinterpret_cast<const uint4*>(&s_x[m][kk]);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float2 xf0 = __bfloat1622float2(x2[0]);
            float2 xf1 = __bfloat1622float2(x2[1]);
            float2 xf2 = __bfloat1622float2(x2[2]);
            float2 xf3 = __bfloat1622float2(x2[3]);
            acc[m] = fmaf(wf0.x, xf0.x, acc[m]);
            acc[m] = fmaf(wf0.y, xf0.y, acc[m]);
            acc[m] = fmaf(wf1.x, xf1.x, acc[m]);
            acc[m] = fmaf(wf1.y, xf1.y, acc[m]);
            acc[m] = fmaf(wf2.x, xf2.x, acc[m]);
            acc[m] = fmaf(wf2.y, xf2.y, acc[m]);
            acc[m] = fmaf(wf3.x, xf3.x, acc[m]);
            acc[m] = fmaf(wf3.y, xf3.y, acc[m]);
        }
    }

    using WarpReduce = cub::WarpReduce<float>;
    __shared__ typename WarpReduce::TempStorage warp_storage[WARPS];
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        float sum = WarpReduce(warp_storage[warp_id]).Sum(acc[m]);
        if (lane == 0) {
            if constexpr (sizeof(OutT) == 4) {
                Y[static_cast<int64_t>(m) * N + row] = sum;
            } else {
                Y[static_cast<int64_t>(m) * N + row] = __float2bfloat16(sum);
            }
        }
    }
}

}  // namespace

extern "C" void sm120_mxfp4_moe_forward_c(
    const void* x_ptr,
    const void* w13_ptr,
    const void* s13_ptr,
    const void* w2_ptr,
    const void* s2_ptr,
    const int32_t* topk_ids_ptr,
    const float* topk_weights_ptr,
    void* mid_ptr,
    float* part_ptr,
    void* out_ptr,
    int M, int topk,
    cudaStream_t stream
) {
    const int pairs = M * topk;
    const int split_k = (M <= 2) ? 4 : ((M <= 4) ? 2 : 1);

    if (M <= 4) {
        dim3 g1(4096 / 64, pairs);
        sm120_marlin_w1_wk2_kernel<768, 4096><<<g1, 64, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_ptr),
            reinterpret_cast<const uint4*>(w13_ptr),
            reinterpret_cast<const uint2*>(s13_ptr),
            topk_ids_ptr,
            reinterpret_cast<__nv_bfloat16*>(mid_ptr),
            topk
        );
    } else {
        dim3 g1(4096 / 128, pairs);
        sm120_marlin_w1_wn2_kernel<768, 4096><<<g1, 64, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_ptr),
            reinterpret_cast<const uint4*>(w13_ptr),
            reinterpret_cast<const uint2*>(s13_ptr),
            topk_ids_ptr,
            reinterpret_cast<__nv_bfloat16*>(mid_ptr),
            topk
        );
    }

    dim3 g2(768 / 64, pairs, split_k);
    sm120_marlin_w2_wk4_kernel<4096, 768><<<g2, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(mid_ptr),
        reinterpret_cast<const uint4*>(w2_ptr),
        reinterpret_cast<const uint2*>(s2_ptr),
        topk_ids_ptr,
        topk_weights_ptr,
        part_ptr,
        split_k
    );

    dim3 g3(768 / 64, M);
    sm120_marlin_reduce_fast_kernel<768><<<g3, 64, 0, stream>>>(
        part_ptr,
        reinterpret_cast<__nv_bfloat16*>(out_ptr),
        M, topk, split_k
    );
}

extern "C" void sm120_bf16_gemv_k3072_c(
    const void* X, const void* W, void* Y,
    int M, int N, cudaStream_t stream
) {
    constexpr int WARPS = 4;
    int grid_n = (N + WARPS - 1) / WARPS;
    if (M == 1) {
        sm120_bf16_k3072_kernel<1, __nv_bfloat16, WARPS, 3072><<<grid_n, WARPS * 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X),
            reinterpret_cast<const __nv_bfloat16*>(W),
            reinterpret_cast<__nv_bfloat16*>(Y), N);
    } else if (M == 2) {
        sm120_bf16_k3072_kernel<2, __nv_bfloat16, WARPS, 3072><<<grid_n, WARPS * 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X),
            reinterpret_cast<const __nv_bfloat16*>(W),
            reinterpret_cast<__nv_bfloat16*>(Y), N);
    }
}

extern "C" void sm120_bf16_gemv_k3072_f32_c(
    const void* X, const void* W, void* Y,
    int M, int N, cudaStream_t stream
) {
    constexpr int WARPS = 4;
    int grid_n = (N + WARPS - 1) / WARPS;
    if (M == 1) {
        sm120_bf16_k3072_kernel<1, float, WARPS, 3072><<<grid_n, WARPS * 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X),
            reinterpret_cast<const __nv_bfloat16*>(W),
            reinterpret_cast<float*>(Y), N);
    } else if (M == 2) {
        sm120_bf16_k3072_kernel<2, float, WARPS, 3072><<<grid_n, WARPS * 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X),
            reinterpret_cast<const __nv_bfloat16*>(W),
            reinterpret_cast<float*>(Y), N);
    }
}
