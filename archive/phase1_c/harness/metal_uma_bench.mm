#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/*
 * Apple Silicon Unified Memory (UMA) Zero-Copy Hybrid CPU+GPU Benchmark
 *
 * Tests a Split-Cache Hybrid LLM Layer:
 *   y = x + BranchA_CPU_L2(x) + BranchB_GPU_RAM(x)
 *
 * - Branch A (CPU-Native, L2-resident):
 *     33-slot ring-buffer Dilated Causal Conv {0,1,2,4,8,16,32} + Top-2-of-16 ReLU^2 Micro-MoE
 *     (fits inside Apple M5 Max 16 MB L2 cache -> zero DDR contention!)
 * - Branch B (GPU-Native, Unified RAM):
 *     Large FP16 dense matrix projection (e.g. Shared FFN / LM-Head projection, 16-64 MB)
 *     read directly from MTLResourceStorageModeShared (ZERO COPY!)
 */

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static uint32_t xorshift32(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return x;
}

static float randf(uint32_t *s) {
    return ((float)(xorshift32(s) & 0xFFFF) / 32768.0f) - 1.0f;
}

/* ---- Metal Compute Shaders (compiled at runtime via newLibraryWithSource) ---- */
static NSString *const kMetalSource = @R"(
#include <metal_stdlib>
using namespace metal;

struct DenseParams {
    uint D;
    uint H;
};

/* Branch B: Dense FP16 GEMV + ReLU^2 + down-proj fused (or single wide FP16 matvec D -> H -> D)
 * For clean bandwidth measurement & exact CPU parity:
 *   out_gpu[d] = sum_{h=0..H-1} W_down[d, h] * (W_up_row_dot_approx)
 * Even cleaner and 100% realistic: 2-stage Shared FFN or huge Wide Projection:
 *   Stage 1 (kernel_gemv_up):   hid[h] = silu(dot(W1[h, :], x[:]))   [H x D FP16 weights]
 *   Stage 2 (kernel_gemv_down): out[d] = dot(W2[d, :], hid[:])       [D x H FP16 weights]
 * Each threadgroup computes 1 output row using SIMDgroup reductions!
 */
kernel void gemv_up_silu(
    device const half *W1 [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *hid     [[buffer(2)]],
    constant DenseParams &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    if (row >= p.H) return;
    device const half *w = W1 + (size_t)row * p.D;
    float sum = 0.0f;
    for (uint i = tid; i < p.D; i += tg_size) {
        sum += float(w[i]) * x[i];
    }
    sum = simd_sum(sum);
    threadgroup float partials[8];
    if (simd_lane == 0) partials[simd_id] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint n_sg = (tg_size + 31) / 32;
        float tot = 0.0f;
        for (uint s = 0; s < n_sg; s++) tot += partials[s];
        hid[row] = tot / (1.0f + exp(-tot)); /* SiLU */
    }
}

kernel void gemv_down(
    device const half *W2 [[buffer(0)]],
    device const float *hid [[buffer(1)]],
    device float *out_gpu [[buffer(2)]],
    constant DenseParams &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    if (row >= p.D) return;
    device const half *w = W2 + (size_t)row * p.H;
    float sum = 0.0f;
    for (uint i = tid; i < p.H; i += tg_size) {
        sum += float(w[i]) * hid[i];
    }
    sum = simd_sum(sum);
    threadgroup float partials[8];
    if (simd_lane == 0) partials[simd_id] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint n_sg = (tg_size + 31) / 32;
        float tot = 0.0f;
        for (uint s = 0; s < n_sg; s++) tot += partials[s];
        out_gpu[row] = tot;
    }
}

/* Also allow Pure-GPU mode to execute Branch A (DilConv + Top-2 MoE) on GPU for fair comparison */
struct MoeParams {
    uint D;
    uint E;
    uint EH;
    uint step;
};

kernel void gpu_branch_a_dilconv_router(
    device const float *x_t     [[buffer(0)]],
    device float *ring          [[buffer(1)]],
    device const float *conv_w  [[buffer(2)]],
    device const float *router_w[[buffer(3)]],
    device float *conv_out      [[buffer(4)]],
    device float *router_scores [[buffer(5)]],
    constant MoeParams &p       [[buffer(6)]],
    uint tid [[thread_position_in_grid]]
) {
    const uint RING = 33;
    const uint taps[7] = {0, 1, 2, 4, 8, 16, 32};
    uint cur = p.step % RING;
    if (tid < p.D) {
        ring[cur * p.D + tid] = x_t[tid];
        float acc = 0.0f;
        for (uint k = 0; k < 7; k++) {
            uint idx = (cur + RING - taps[k]) % RING;
            acc += conv_w[k * p.D + tid] * ring[idx * p.D + tid];
        }
        conv_out[tid] = acc / (1.0f + fabs(acc));
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (tid < p.E) {
        device const float *rw = router_w + tid * p.D;
        float s = 0.0f;
        for (uint d = 0; d < p.D; d++) s += rw[d] * x_t[d];
        router_scores[tid] = s;
    }
}

kernel void gpu_branch_a_moe(
    device const float *conv_out      [[buffer(0)]],
    device const float *router_scores [[buffer(1)]],
    device const half *exp_w1         [[buffer(2)]],
    device const half *exp_w2         [[buffer(3)]],
    device float *out_a               [[buffer(4)]],
    constant MoeParams &p             [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    if (row >= p.D) return;
    /* Find top-2 experts */
    uint e0 = 0, e1 = 1;
    float s0 = -1e30f, s1 = -1e30f;
    for (uint e = 0; e < p.E; e++) {
        float sc = router_scores[e];
        if (sc > s0) { s1 = s0; e1 = e0; s0 = sc; e0 = e; }
        else if (sc > s1) { s1 = sc; e1 = e; }
    }
    float m = max(s0, s1);
    float w0 = exp(s0 - m), w1 = exp(s1 - m);
    float inv = 1.0f / (w0 + w1);
    w0 *= inv; w1 *= inv;

    uint exps[2] = {e0, e1};
    float ews[2] = {w0, w1};
    float out_acc = 0.0f;

    /* Each threadgroup handles 1 output dim `row`; recomputing hidden per row is wasteful,
     * so we compute hidden collaboratively in threadgroup memory (EH <= 128)! */
    threadgroup float h_buf[128];
    for (uint k = 0; k < 2; k++) {
        uint e = exps[k];
        device const half *ew1 = exp_w1 + (size_t)e * p.EH * p.D;
        device const half *ew2 = exp_w2 + (size_t)e * p.D * p.EH + (size_t)row * p.EH;
        for (uint h = tid; h < p.EH; h += tg_size) {
            device const half *wh = ew1 + (size_t)h * p.D;
            float s = 0.0f;
            for (uint d = 0; d < p.D; d++) s += float(wh[d]) * conv_out[d];
            float r = s > 0.0f ? s * s : 0.0f;
            h_buf[h] = r;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float part = 0.0f;
        for (uint h = tid; h < p.EH; h += tg_size) {
            part += float(ew2[h]) * h_buf[h];
        }
        part = simd_sum(part);
        threadgroup float sg_p[8];
        if (simd_lane == 0) sg_p[simd_id] = part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            uint n_sg = (tg_size + 31) / 32;
            float tot = 0.0f;
            for (uint s = 0; s < n_sg; s++) tot += sg_p[s];
            out_acc += ews[k] * tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) out_a[row] = out_acc;
}
)";

/* ---- NEON-accelerated FP16 dot product on Apple Silicon CPU ---- */
static inline float dot_f16_f32_neon(const __fp16 *w, const float *x, int n) {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        float16x8_t wh = vld1q_f16(w + i);
        float32x4_t w0 = vcvt_f32_f16(vget_low_f16(wh));
        float32x4_t w1 = vcvt_f32_f16(vget_high_f16(wh));
        float32x4_t x0 = vld1q_f32(x + i);
        float32x4_t x1 = vld1q_f32(x + i + 4);
        acc0 = vfmaq_f32(acc0, w0, x0);
        acc1 = vfmaq_f32(acc1, w1, x1);
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; i++) sum += (float)w[i] * x[i];
    return sum;
}

static inline float dot_f32_neon(const float *a, const float *b, int n) {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; i++) sum += a[i] * b[i];
    return sum;
}

/* ---- CPU Implementation of Branch A (DilConv + Top-2-of-16 ReLU^2 Micro-MoE with Zero-Skip!) ---- */
static void cpu_run_branch_a(
    const float *x_t, float *ring, const float *conv_w, const float *router_w,
    const __fp16 *exp_w1, const __fp16 *exp_w2,
    float *out_a, int D, int E, int EH, int step, bool multithread
) {
    const int RING = 33;
    static const int taps[7] = {0, 1, 2, 4, 8, 16, 32};
    int cur = step % RING;
    memcpy(ring + cur * D, x_t, (size_t)D * sizeof(float));

    float conv_out[2048];
    for (int d = 0; d < D; d++) {
        float acc = 0.0f;
        for (int k = 0; k < 7; k++) {
            int idx = (cur + RING - taps[k]) % RING;
            acc += conv_w[k * D + d] * ring[idx * D + d];
        }
        conv_out[d] = acc / (1.0f + fabsf(acc));
    }

    int e0 = 0, e1 = 1;
    float s0 = -1e30f, s1 = -1e30f;
    for (int e = 0; e < E; e++) {
        float sc = dot_f32_neon(router_w + (size_t)e * D, x_t, D);
        if (sc > s0) { s1 = s0; e1 = e0; s0 = sc; e0 = e; }
        else if (sc > s1) { s1 = sc; e1 = e; }
    }
    float m = s0 > s1 ? s0 : s1;
    float w0 = expf(s0 - m), w1 = expf(s1 - m);
    float inv = 1.0f / (w0 + w1);
    w0 *= inv; w1 *= inv;

    int exps[2] = {e0, e1};
    float ews[2] = {w0, w1};
    memset(out_a, 0, (size_t)D * sizeof(float));

    /* Compute active hidden vectors for only the 2 selected experts (12.5% of MoE bank!) */
    float h_vals[2][128];
    for (int k = 0; k < 2; k++) {
        const __fp16 *ew1 = exp_w1 + (size_t)exps[k] * EH * D;
        for (int h = 0; h < EH; h++) {
            float s = dot_f16_f32_neon(ew1 + (size_t)h * D, conv_out, D);
            h_vals[k][h] = s > 0.0f ? s * s : 0.0f;
        }
    }

    if (multithread) {
        const int *exps_p = exps;
        const float *ews_p = ews;
        const float *hv0 = h_vals[0];
        const float *hv1 = h_vals[1];
        dispatch_apply((size_t)4, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t chunk) {
            int d0 = (int)(chunk * (size_t)(D / 4));
            int d1 = (chunk == 3) ? D : d0 + (D / 4);
            for (int d = d0; d < d1; d++) {
                float acc = 0.0f;
                for (int k = 0; k < 2; k++) {
                    const __fp16 *ew2 = exp_w2 + (size_t)exps_p[k] * D * EH + (size_t)d * EH;
                    const float *hvk = (k == 0) ? hv0 : hv1;
                    float s = 0.0f;
                    for (int h = 0; h < EH; h++) {
                        float hv = hvk[h];
                        if (hv > 0.0f) s += (float)ew2[h] * hv;
                    }
                    acc += ews_p[k] * s;
                }
                out_a[d] = acc;
            }
        });
    } else {
        for (int d = 0; d < D; d++) {
            float acc = 0.0f;
            for (int k = 0; k < 2; k++) {
                const __fp16 *ew2 = exp_w2 + (size_t)exps[k] * D * EH + (size_t)d * EH;
                float s = 0.0f;
                for (int h = 0; h < EH; h++) {
                    float hv = h_vals[k][h];
                    if (hv > 0.0f) s += (float)ew2[h] * hv;
                }
                acc += ews[k] * s;
            }
            out_a[d] = acc;
        }
    }
}

/* ---- CPU Implementation of Branch B (Multi-core NEON FP16 Dense FFN) ---- */
static void cpu_run_branch_b(
    const float *x_t, const __fp16 *W1, const __fp16 *W2,
    float *hid, float *out_b, int D, int H
) {
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    const size_t chunks = 6; /* 6 P-cores on M5 Max */
    dispatch_apply(chunks, q, ^(size_t c) {
        int h0 = (int)(c * (size_t)(H / chunks));
        int h1 = (c == chunks - 1) ? H : h0 + (H / (int)chunks);
        for (int h = h0; h < h1; h++) {
            float s = dot_f16_f32_neon(W1 + (size_t)h * D, x_t, D);
            hid[h] = s / (1.0f + expf(-s));
        }
    });
    dispatch_apply(chunks, q, ^(size_t c) {
        int d0 = (int)(c * (size_t)(D / chunks));
        int d1 = (c == chunks - 1) ? D : d0 + (D / (int)chunks);
        for (int d = d0; d < d1; d++) {
            out_b[d] = dot_f16_f32_neon(W2 + (size_t)d * H, hid, H);
        }
    });
}

static void run_scale(
    id<MTLDevice> dev, id<MTLCommandQueue> queue,
    id<MTLComputePipelineState> pso_up, id<MTLComputePipelineState> pso_down,
    id<MTLComputePipelineState> pso_a1, id<MTLComputePipelineState> pso_a2,
    const char *label, int D, int H, int E, int EH, int iters
) {
    struct DenseParams { uint32_t D; uint32_t H; } dp = {(uint32_t)D, (uint32_t)H};
    struct MoeParams { uint32_t D; uint32_t E; uint32_t EH; uint32_t step; } mp = {(uint32_t)D, (uint32_t)E, (uint32_t)EH, 0};

    size_t b_w_bytes = (size_t)D * H * sizeof(__fp16) * 2;
    size_t a_w_bytes = (size_t)E * D * EH * sizeof(__fp16) * 2;
    printf("\n=== %s ===\n", label);
    printf("  D=%d | Branch A (CPU L2 DilConv+Top2/%d MoE, EH=%d): %.2f MB total (%.2f MB active/tok)\n",
           D, E, EH, (double)a_w_bytes / 1e6, (double)(2 * D * EH * 2 * 2) / 1e6);
    printf("  Branch B (GPU Dense FP16 FFN %d->%d->%d): %.2f MB streamed/tok\n",
           D, H, D, (double)b_w_bytes / 1e6);

    /* Allocate ALL buffers in MTLResourceStorageModeShared (ZERO-COPY Unified Memory!) */
    id<MTLBuffer> buf_x      = [dev newBufferWithLength:(size_t)D * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_hid    = [dev newBufferWithLength:(size_t)H * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_W1     = [dev newBufferWithLength:(size_t)H * D * sizeof(__fp16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_W2     = [dev newBufferWithLength:(size_t)D * H * sizeof(__fp16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_out_b  = [dev newBufferWithLength:(size_t)D * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_out_a  = [dev newBufferWithLength:(size_t)D * sizeof(float) options:MTLResourceStorageModeShared];

    id<MTLBuffer> buf_ring   = [dev newBufferWithLength:(size_t)33 * D * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_conv_w = [dev newBufferWithLength:(size_t)7 * D * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_rtr_w  = [dev newBufferWithLength:(size_t)E * D * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_conv_o = [dev newBufferWithLength:(size_t)D * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_rtr_s  = [dev newBufferWithLength:(size_t)E * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_ew1    = [dev newBufferWithLength:(size_t)E * EH * D * sizeof(__fp16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_ew2    = [dev newBufferWithLength:(size_t)E * D * EH * sizeof(__fp16) options:MTLResourceStorageModeShared];

    float *x_ptr     = (float *)buf_x.contents;
    float *hid_ptr   = (float *)buf_hid.contents;
    __fp16 *W1_ptr   = (__fp16 *)buf_W1.contents;
    __fp16 *W2_ptr   = (__fp16 *)buf_W2.contents;
    float *out_b_ptr = (float *)buf_out_b.contents;
    float *out_a_ptr = (float *)buf_out_a.contents;
    float *ring_ptr  = (float *)buf_ring.contents;
    float *cw_ptr    = (float *)buf_conv_w.contents;
    float *rw_ptr    = (float *)buf_rtr_w.contents;
    __fp16 *ew1_ptr  = (__fp16 *)buf_ew1.contents;
    __fp16 *ew2_ptr  = (__fp16 *)buf_ew2.contents;

    uint32_t rng = 424242u;
    float s_d = 1.0f / sqrtf((float)D);
    float s_h = 1.0f / sqrtf((float)H);
    for (int i = 0; i < D; i++) x_ptr[i] = randf(&rng) * 0.5f;
    for (size_t i = 0; i < (size_t)H * D; i++) W1_ptr[i] = (__fp16)(randf(&rng) * s_d);
    for (size_t i = 0; i < (size_t)D * H; i++) W2_ptr[i] = (__fp16)(randf(&rng) * s_h);
    for (int i = 0; i < 7 * D; i++) cw_ptr[i] = randf(&rng) * 0.25f;
    for (int i = 0; i < E * D; i++) rw_ptr[i] = randf(&rng) * s_d;
    for (size_t i = 0; i < (size_t)E * EH * D; i++) ew1_ptr[i] = (__fp16)(randf(&rng) * s_d);
    for (size_t i = 0; i < (size_t)E * D * EH; i++) ew2_ptr[i] = (__fp16)(randf(&rng) * (1.0f / sqrtf((float)EH)));

    float y_ref[2048], y_par[2048];
    const NSUInteger tg = 128;

    /* Helper to verify parity once */
    memset(ring_ptr, 0, (size_t)33 * D * sizeof(float));
    cpu_run_branch_a(x_ptr, ring_ptr, cw_ptr, rw_ptr, ew1_ptr, ew2_ptr, out_a_ptr, D, E, EH, 0, false);
    cpu_run_branch_b(x_ptr, W1_ptr, W2_ptr, hid_ptr, out_b_ptr, D, H);
    for (int d = 0; d < D; d++) y_ref[d] = x_ptr[d] + out_a_ptr[d] + out_b_ptr[d];

    /* Parity check on Parallel Zero-Copy CPU||GPU */
    memset(ring_ptr, 0, (size_t)33 * D * sizeof(float));
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_up];
        [enc setBuffer:buf_W1 offset:0 atIndex:0];
        [enc setBuffer:buf_x offset:0 atIndex:1];
        [enc setBuffer:buf_hid offset:0 atIndex:2];
        [enc setBytes:&dp length:sizeof(dp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)H, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];

        [enc setComputePipelineState:pso_down];
        [enc setBuffer:buf_W2 offset:0 atIndex:0];
        [enc setBuffer:buf_hid offset:0 atIndex:1];
        [enc setBuffer:buf_out_b offset:0 atIndex:2];
        [enc setBytes:&dp length:sizeof(dp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)D, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cb commit]; /* Async launch on Metal GPU! */

        /* Simultaneously execute Branch A on CPU inside L2 cache! */
        cpu_run_branch_a(x_ptr, ring_ptr, cw_ptr, rw_ptr, ew1_ptr, ew2_ptr, out_a_ptr, D, E, EH, 0, true);
        [cb waitUntilCompleted];
        for (int d = 0; d < D; d++) y_par[d] = x_ptr[d] + out_a_ptr[d] + out_b_ptr[d];
    }
    float max_diff = 0.0f;
    for (int d = 0; d < D; d++) {
        float diff = fabsf(y_ref[d] - y_par[d]);
        if (diff > max_diff) max_diff = diff;
    }
    printf("  [VERIFY] Pure-CPU vs Zero-Copy Parallel CPU||GPU max_diff = %.2e (ZERO COPY!)\n", max_diff);

    /* ---- Benchmark 1: Pure CPU (6 P-cores NEON) ---- */
    for (int i = 0; i < 10; i++) {
        cpu_run_branch_a(x_ptr, ring_ptr, cw_ptr, rw_ptr, ew1_ptr, ew2_ptr, out_a_ptr, D, E, EH, i, true);
        cpu_run_branch_b(x_ptr, W1_ptr, W2_ptr, hid_ptr, out_b_ptr, D, H);
    }
    double t0 = now_us();
    for (int i = 0; i < iters; i++) {
        cpu_run_branch_a(x_ptr, ring_ptr, cw_ptr, rw_ptr, ew1_ptr, ew2_ptr, out_a_ptr, D, E, EH, i, true);
        cpu_run_branch_b(x_ptr, W1_ptr, W2_ptr, hid_ptr, out_b_ptr, D, H);
        for (int d = 0; d < D; d++) y_par[d] = x_ptr[d] + out_a_ptr[d] + out_b_ptr[d];
    }
    double pure_cpu_us = (now_us() - t0) / iters;

    /* ---- Benchmark 2: Pure GPU (Branch A + Branch B both on Metal) ---- */
    for (int i = 0; i < 10; i++) @autoreleasepool {
        mp.step = (uint32_t)i;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_a1];
        [enc setBuffer:buf_x offset:0 atIndex:0]; [enc setBuffer:buf_ring offset:0 atIndex:1];
        [enc setBuffer:buf_conv_w offset:0 atIndex:2]; [enc setBuffer:buf_rtr_w offset:0 atIndex:3];
        [enc setBuffer:buf_conv_o offset:0 atIndex:4]; [enc setBuffer:buf_rtr_s offset:0 atIndex:5];
        [enc setBytes:&mp length:sizeof(mp) atIndex:6];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:pso_a2];
        [enc setBuffer:buf_conv_o offset:0 atIndex:0]; [enc setBuffer:buf_rtr_s offset:0 atIndex:1];
        [enc setBuffer:buf_ew1 offset:0 atIndex:2]; [enc setBuffer:buf_ew2 offset:0 atIndex:3];
        [enc setBuffer:buf_out_a offset:0 atIndex:4]; [enc setBytes:&mp length:sizeof(mp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)D, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        [enc setComputePipelineState:pso_up];
        [enc setBuffer:buf_W1 offset:0 atIndex:0]; [enc setBuffer:buf_x offset:0 atIndex:1];
        [enc setBuffer:buf_hid offset:0 atIndex:2]; [enc setBytes:&dp length:sizeof(dp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)H, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];

        [enc setComputePipelineState:pso_down];
        [enc setBuffer:buf_W2 offset:0 atIndex:0]; [enc setBuffer:buf_hid offset:0 atIndex:1];
        [enc setBuffer:buf_out_b offset:0 atIndex:2]; [enc setBytes:&dp length:sizeof(dp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)D, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cb commit]; [cb waitUntilCompleted];
    }
    t0 = now_us();
    for (int i = 0; i < iters; i++) @autoreleasepool {
        mp.step = (uint32_t)i;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_a1];
        [enc setBuffer:buf_x offset:0 atIndex:0]; [enc setBuffer:buf_ring offset:0 atIndex:1];
        [enc setBuffer:buf_conv_w offset:0 atIndex:2]; [enc setBuffer:buf_rtr_w offset:0 atIndex:3];
        [enc setBuffer:buf_conv_o offset:0 atIndex:4]; [enc setBuffer:buf_rtr_s offset:0 atIndex:5];
        [enc setBytes:&mp length:sizeof(mp) atIndex:6];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:pso_a2];
        [enc setBuffer:buf_conv_o offset:0 atIndex:0]; [enc setBuffer:buf_rtr_s offset:0 atIndex:1];
        [enc setBuffer:buf_ew1 offset:0 atIndex:2]; [enc setBuffer:buf_ew2 offset:0 atIndex:3];
        [enc setBuffer:buf_out_a offset:0 atIndex:4]; [enc setBytes:&mp length:sizeof(mp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)D, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        [enc setComputePipelineState:pso_up];
        [enc setBuffer:buf_W1 offset:0 atIndex:0]; [enc setBuffer:buf_x offset:0 atIndex:1];
        [enc setBuffer:buf_hid offset:0 atIndex:2]; [enc setBytes:&dp length:sizeof(dp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)H, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];

        [enc setComputePipelineState:pso_down];
        [enc setBuffer:buf_W2 offset:0 atIndex:0]; [enc setBuffer:buf_hid offset:0 atIndex:1];
        [enc setBuffer:buf_out_b offset:0 atIndex:2]; [enc setBytes:&dp length:sizeof(dp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)D, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cb commit]; [cb waitUntilCompleted];
        for (int d = 0; d < D; d++) y_par[d] = x_ptr[d] + out_a_ptr[d] + out_b_ptr[d];
    }
    double pure_gpu_us = (now_us() - t0) / iters;

    /* ---- Benchmark 3: Sequential CPU(A) -> GPU(B) ---- */
    t0 = now_us();
    for (int i = 0; i < iters; i++) @autoreleasepool {
        cpu_run_branch_a(x_ptr, ring_ptr, cw_ptr, rw_ptr, ew1_ptr, ew2_ptr, out_a_ptr, D, E, EH, i, true);
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_up];
        [enc setBuffer:buf_W1 offset:0 atIndex:0]; [enc setBuffer:buf_x offset:0 atIndex:1];
        [enc setBuffer:buf_hid offset:0 atIndex:2]; [enc setBytes:&dp length:sizeof(dp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)H, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc setComputePipelineState:pso_down];
        [enc setBuffer:buf_W2 offset:0 atIndex:0]; [enc setBuffer:buf_hid offset:0 atIndex:1];
        [enc setBuffer:buf_out_b offset:0 atIndex:2]; [enc setBytes:&dp length:sizeof(dp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)D, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cb commit]; [cb waitUntilCompleted];
        for (int d = 0; d < D; d++) y_par[d] = x_ptr[d] + out_a_ptr[d] + out_b_ptr[d];
    }
    double seq_us = (now_us() - t0) / iters;

    /* ---- Benchmark 4: PARALLEL ZERO-COPY CPU L2 (A) || GPU Metal (B) ---- */
    t0 = now_us();
    for (int i = 0; i < iters; i++) @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_up];
        [enc setBuffer:buf_W1 offset:0 atIndex:0]; [enc setBuffer:buf_x offset:0 atIndex:1];
        [enc setBuffer:buf_hid offset:0 atIndex:2]; [enc setBytes:&dp length:sizeof(dp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)H, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc setComputePipelineState:pso_down];
        [enc setBuffer:buf_W2 offset:0 atIndex:0]; [enc setBuffer:buf_hid offset:0 atIndex:1];
        [enc setBuffer:buf_out_b offset:0 atIndex:2]; [enc setBytes:&dp length:sizeof(dp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)D, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cb commit]; /* Non-blocking launch! */

        /* CPU computes L2-resident DilConv + Top-2 MoE WHILE Metal GPU runs Branch B! */
        cpu_run_branch_a(x_ptr, ring_ptr, cw_ptr, rw_ptr, ew1_ptr, ew2_ptr, out_a_ptr, D, E, EH, i, true);
        [cb waitUntilCompleted];
        for (int d = 0; d < D; d++) y_par[d] = x_ptr[d] + out_a_ptr[d] + out_b_ptr[d];
    }
    double parallel_us = (now_us() - t0) / iters;

    /* Also measure isolated Branch A (CPU) and Branch B (GPU) individually to see overlap efficiency! */
    t0 = now_us();
    for (int i = 0; i < iters; i++) {
        cpu_run_branch_a(x_ptr, ring_ptr, cw_ptr, rw_ptr, ew1_ptr, ew2_ptr, out_a_ptr, D, E, EH, i, true);
    }
    double only_a_cpu_us = (now_us() - t0) / iters;

    t0 = now_us();
    for (int i = 0; i < iters; i++) @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_up];
        [enc setBuffer:buf_W1 offset:0 atIndex:0]; [enc setBuffer:buf_x offset:0 atIndex:1];
        [enc setBuffer:buf_hid offset:0 atIndex:2]; [enc setBytes:&dp length:sizeof(dp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)H, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc setComputePipelineState:pso_down];
        [enc setBuffer:buf_W2 offset:0 atIndex:0]; [enc setBuffer:buf_hid offset:0 atIndex:1];
        [enc setBuffer:buf_out_b offset:0 atIndex:2]; [enc setBytes:&dp length:sizeof(dp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)D, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cb commit]; [cb waitUntilCompleted];
    }
    double only_b_gpu_us = (now_us() - t0) / iters;

    printf("  Isolated Branch A (CPU L2 DilConv+MoE): %7.1f us/tok\n", only_a_cpu_us);
    printf("  Isolated Branch B (Metal GPU Dense)   : %7.1f us/tok\n", only_b_gpu_us);
    printf("  -------------------------------------------------------------\n");
    printf("  [1] Pure CPU (A+B on 6 P-cores NEON)  : %7.1f us/tok  (1.00x)\n", pure_cpu_us);
    printf("  [2] Pure Metal GPU (A+B on GPU)       : %7.1f us/tok  (%.2fx vs CPU)\n", pure_gpu_us, pure_cpu_us / pure_gpu_us);
    printf("  [3] Sequential CPU(A) -> GPU(B)       : %7.1f us/tok  (%.2fx vs CPU)\n", seq_us, pure_cpu_us / seq_us);
    printf("  [4] PARALLEL Zero-Copy CPU_L2 || GPU  : %7.1f us/tok  (%.2fx vs CPU | %.2fx vs Pure GPU | %.2fx vs Seq!)\n",
           parallel_us, pure_cpu_us / parallel_us, pure_gpu_us / parallel_us, seq_us / parallel_us);
    double hidden_pct = 100.0 * (1.0 - (parallel_us - fmax(only_a_cpu_us, only_b_gpu_us)) / fmin(only_a_cpu_us, only_b_gpu_us));
    if (hidden_pct < 0) hidden_pct = 0;
    if (hidden_pct > 100) hidden_pct = 100;
    printf("  Overlap efficiency (CPU L2 work hidden behind GPU): %.1f%%\n", hidden_pct);
}

int main(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "error: no Metal GPU device available\n");
            return 1;
        }
        printf("Metal Device: %s | Unified Memory: %s | Max Working Set: %.1f GB\n",
               dev.name.UTF8String,
               dev.hasUnifiedMemory ? "YES (Zero-Copy!)" : "NO",
               (double)dev.recommendedMaxWorkingSetSize / (1024.0 * 1024.0 * 1024.0));

        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:kMetalSource options:nil error:&err];
        if (!lib) {
            fprintf(stderr, "Metal shader compile error: %s\n", err.localizedDescription.UTF8String);
            return 1;
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        id<MTLComputePipelineState> pso_up   = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gemv_up_silu"] error:&err];
        id<MTLComputePipelineState> pso_down = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gemv_down"] error:&err];
        id<MTLComputePipelineState> pso_a1   = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gpu_branch_a_dilconv_router"] error:&err];
        id<MTLComputePipelineState> pso_a2   = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gpu_branch_a_moe"] error:&err];

        run_scale(dev, queue, pso_up, pso_down, pso_a1, pso_a2,
                  "Scale 1: 1B-3B Class Layer (D=1024, Dense H=4096, CPU-MoE 16x64)",
                  1024, 4096, 16, 64, 150);

        run_scale(dev, queue, pso_up, pso_down, pso_a1, pso_a2,
                  "Scale 2: 7B-8B Class Layer (D=2048, Dense H=8192, CPU-MoE 16x96)",
                  2048, 8192, 16, 96, 100);
    }
    return 0;
}
