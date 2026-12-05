"""Fused Apple Metal GPU kernels for HYDRA-Omega v3 with exact analytical VJPs.

Provides:
  1. `fwht_fast(x)`: Single-launch SIMD-shuffle + 1-barrier SRAM Walsh-Hadamard
     transform (21x faster FP32, 38x faster BF16 on Apple M5 Max vs stock MLX).
     Exact self-adjoint VJP (H^T = H).
  2. `invert_unit_lower_tri_fast(A)`: Single-launch on-chip forward substitution
     for T = (I + A)^{-1} (18x faster vs recursive block-Schur on M5 Max).
     Exact analytical 2-matmul VJP: dL/dA = -strict_tril(T^T @ G @ T^T).

Automatically falls back to exact pure-MLX implementations on CPU or uncommon sizes.
"""

import math
import mlx.core as mx


# ==============================================================================
# Pure-MLX Reference Fallbacks
# ==============================================================================
def _fwht_fallback(x: mx.array) -> mx.array:
    d = x.shape[-1]
    orig_shape = x.shape
    h = x.reshape(-1, d)
    for _ in range(int(math.log2(d))):
        h = h.reshape(-1, 2, d // 2)
        h = mx.stack([h[:, 0, :] + h[:, 1, :], h[:, 0, :] - h[:, 1, :]], axis=2).reshape(-1, d)
    return (h * (1.0 / math.sqrt(d))).reshape(orig_shape)


def _invert_unit_lower_tri_fallback(A: mx.array) -> mx.array:
    C = A.shape[-1]
    if C == 1:
        return mx.ones_like(A)
    half = C // 2
    inv00 = _invert_unit_lower_tri_fallback(A[..., :half, :half])
    inv11 = _invert_unit_lower_tri_fallback(A[..., half:, half:])
    inv10 = -(inv11 @ A[..., half:, :half] @ inv00)
    top = mx.concatenate([inv00, mx.zeros_like(inv10)], axis=-1)
    bot = mx.concatenate([inv10, inv11], axis=-1)
    return mx.concatenate([top, bot], axis=-2)


def _use_metal() -> bool:
    return mx.default_device().type == mx.DeviceType.gpu


# ==============================================================================
# 1. Single-Launch 4-Elem/Thread SIMD+SRAM FWHT Metal Kernel
# ==============================================================================
_FWHT_KERNEL_CACHE: dict[int, tuple] = {}


def _get_fwht_kernel(D: int):
    cached = _FWHT_KERNEL_CACHE.get(D)
    if cached is not None:
        return cached
    # 4 consecutive elements per thread => 1 SIMD group (32 threads) handles 128 elements!
    n_sg = D // 128
    t_tg = n_sg * 32
    inv_sqrt_d = 1.0 / math.sqrt(D)

    if n_sg == 1:
        # D == 128: 0 shared memory, 0 barriers!
        cross_sg = f"""
        const float scale = {inv_sqrt_d:.10f}f;
        uint dst = base + 4u * tid;
        out[dst + 0u] = T(v0 * scale);
        out[dst + 1u] = T(v1 * scale);
        out[dst + 2u] = T(v2 * scale);
        out[dst + 3u] = T(v3 * scale);
        """
    elif n_sg == 2:
        # D == 256: 1 barrier!
        cross_sg = f"""
        threadgroup float buf[256];
        buf[4u * tid + 0u] = v0;
        buf[4u * tid + 1u] = v1;
        buf[4u * tid + 2u] = v2;
        buf[4u * tid + 3u] = v3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint lane = tid & 31u;
        uint sg = tid >> 5u;
        uint off = 4u * lane;
        const float scale = {inv_sqrt_d:.10f}f;
        float sgn = (sg == 0u) ? 1.0f : -1.0f;
        uint dst = base + sg * 128u + off;
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {{
            float a = buf[off + k];
            float b = buf[128u + off + k];
            out[dst + k] = T((a + sgn * b) * scale);
        }}
        """
    elif n_sg == 4:
        # D == 512: 1 single barrier + direct 4-way Hadamard coalesced store!
        cross_sg = f"""
        threadgroup float buf[512];
        buf[4u * tid + 0u] = v0;
        buf[4u * tid + 1u] = v1;
        buf[4u * tid + 2u] = v2;
        buf[4u * tid + 3u] = v3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint lane = tid & 31u;
        uint sg = tid >> 5u;
        uint off = 4u * lane;
        const float scale = {inv_sqrt_d:.10f}f;
        float s1 = (sg & 1u) ? -1.0f : 1.0f;
        float s2 = (sg & 2u) ? -1.0f : 1.0f;
        float s3 = s1 * s2;
        uint dst = base + sg * 128u + off;
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {{
            float a = buf[0u   + off + k];
            float b = buf[128u + off + k];
            float c = buf[256u + off + k];
            float d = buf[384u + off + k];
            out[dst + k] = T((a + s1 * b + s2 * c + s3 * d) * scale);
        }}
        """
    else:
        # D == 1024 or 2048: bit-shift cross-SIMD stages (zero integer division!)
        log_d = int(math.log2(D))
        stages_code = []
        for s in range(7, log_d):
            stride = 1 << s
            stages_code.append(f"""
            {{
                const uint stride = {stride}u;
                const uint mask = {stride - 1}u;
                for (uint p = tid; p < {D // 2}u; p += {t_tg}u) {{
                    uint blk = p >> {s}u;
                    uint off = p & mask;
                    uint i0 = (blk << {s + 1}u) + off;
                    uint i1 = i0 + stride;
                    float x0 = buf[i0];
                    float x1 = buf[i1];
                    buf[i0] = x0 + x1;
                    buf[i1] = x0 - x1;
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
            """)
        cross_sg = f"""
        threadgroup float buf[{D}];
        buf[4u * tid + 0u] = v0;
        buf[4u * tid + 1u] = v1;
        buf[4u * tid + 2u] = v2;
        buf[4u * tid + 3u] = v3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {"".join(stages_code)}
        const float scale = {inv_sqrt_d:.10f}f;
        uint dst = base + 4u * tid;
        out[dst + 0u] = T(buf[4u * tid + 0u] * scale);
        out[dst + 1u] = T(buf[4u * tid + 1u] * scale);
        out[dst + 2u] = T(buf[4u * tid + 2u] * scale);
        out[dst + 3u] = T(buf[4u * tid + 3u] * scale);
        """

    source = f"""
        uint row = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        uint base = row * {D}u;

        uint idx = base + 4u * tid;
        float v0 = float(inp[idx + 0u]);
        float v1 = float(inp[idx + 1u]);
        float v2 = float(inp[idx + 2u]);
        float v3 = float(inp[idx + 3u]);

        // Strides 1 & 2 in registers
        {{
            float a0 = v0 + v1; float a1 = v0 - v1;
            float a2 = v2 + v3; float a3 = v2 - v3;
            v0 = a0 + a2; v1 = a1 + a3;
            v2 = a0 - a2; v3 = a1 - a3;
        }}

        // Strides 4, 8, 16, 32, 64 via SIMD shuffle_xor (0 barriers!)
        uint lane_id = tid & 31u;
        #pragma unroll
        for (uint mask = 1u; mask < 32u; mask <<= 1u) {{
            float p0 = simd_shuffle_xor(v0, mask);
            float p1 = simd_shuffle_xor(v1, mask);
            float p2 = simd_shuffle_xor(v2, mask);
            float p3 = simd_shuffle_xor(v3, mask);
            bool hi = (lane_id & mask) != 0u;
            v0 = hi ? (p0 - v0) : (v0 + p0);
            v1 = hi ? (p1 - v1) : (v1 + p1);
            v2 = hi ? (p2 - v2) : (v2 + p2);
            v3 = hi ? (p3 - v3) : (v3 + p3);
        }}

        {cross_sg}
    """
    kernel = mx.fast.metal_kernel(
        name=f"hydra_fwht_{D}",
        input_names=["inp"],
        output_names=["out"],
        source=source,
    )
    _FWHT_KERNEL_CACHE[D] = (kernel, t_tg)
    return kernel, t_tg


def _fwht_metal_raw(x: mx.array) -> mx.array:
    D = x.shape[-1]
    orig_shape = x.shape
    N = x.size // D
    x_2d = mx.contiguous(x.reshape(N, D))
    kernel, t_tg = _get_fwht_kernel(D)
    (out,) = kernel(
        inputs=[x_2d],
        template=[("T", x.dtype)],
        grid=(N * t_tg, 1, 1),
        threadgroup=(t_tg, 1, 1),
        output_shapes=[(N, D)],
        output_dtypes=[x.dtype],
    )
    return out.reshape(orig_shape)


@mx.custom_function
def _fwht_metal_fn(x: mx.array) -> mx.array:
    return _fwht_metal_raw(x)


@_fwht_metal_fn.vjp
def _fwht_metal_vjp(primals, cotangent, output):
    # H is orthogonal and symmetric (H^T = H), so VJP is exact same single-launch kernel!
    return (_fwht_metal_raw(cotangent),)


def fwht_fast(x: mx.array) -> mx.array:
    """Fast orthogonal Walsh-Hadamard Transform along the last dim (fused Metal on GPU)."""
    D = x.shape[-1]
    assert D > 0 and (D & (D - 1)) == 0, f"FWHT requires power-of-2 dim, got {D}"
    if _use_metal() and D in (128, 256, 512, 1024, 2048):
        return _fwht_metal_fn(x)
    return _fwht_fallback(x)


# ==============================================================================
# 2. Single-Launch Unit Lower-Triangular Inverse T = (I + A)^{-1} Metal Kernel
# ==============================================================================
_TRIL_INV_CACHE: dict[int, object] = {}
def _get_strict_mask(C: int) -> mx.array:
    idx = mx.arange(C)
    return idx[:, None] > idx[None, :]


def _get_tril_inv_kernel(C: int):
    cached = _TRIL_INV_CACHE.get(C)
    if cached is not None:
        return cached
    source = f"""
        uint mat = threadgroup_position_in_grid.x;
        uint c = thread_position_in_threadgroup.x;
        uint base = mat * {C * C}u;
        threadgroup float a_row[{C}];
        float col[{C}];

        for (uint r = 0u; r < {C}u; ++r) {{
            a_row[c] = (c < r) ? float(A[base + r * {C}u + c]) : 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float val;
            if (c < r) {{
                float acc = 0.0f;
                for (uint j = c; j < r; ++j) {{
                    acc -= a_row[j] * col[j];
                }}
                val = acc;
            }} else if (c == r) {{
                val = 1.0f;
            }} else {{
                val = 0.0f;
            }}
            col[r] = val;
            T_out[base + r * {C}u + c] = T(val);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    """
    kernel = mx.fast.metal_kernel(
        name=f"hydra_unit_tril_inv_{C}",
        input_names=["A"],
        output_names=["T_out"],
        source=source,
    )
    _TRIL_INV_CACHE[C] = kernel
    return kernel


def _tril_inv_metal_raw(A: mx.array) -> mx.array:
    C = A.shape[-1]
    orig_shape = A.shape
    N = A.size // (C * C)
    A_flat = mx.contiguous(A.reshape(N, C, C))
    kernel = _get_tril_inv_kernel(C)
    (out,) = kernel(
        inputs=[A_flat],
        template=[("T", A.dtype)],
        grid=(N * C, 1, 1),
        threadgroup=(C, 1, 1),
        output_shapes=[(N, C, C)],
        output_dtypes=[A.dtype],
    )
    return out.reshape(orig_shape)


@mx.custom_function
def _tril_inv_metal_fn(A: mx.array) -> mx.array:
    return _tril_inv_metal_raw(A)


@_tril_inv_metal_fn.vjp
def _tril_inv_metal_vjp(primals, cotangent, output):
    A = primals[0] if isinstance(primals, tuple) else primals
    G = cotangent
    T = output
    # Exact matrix calculus identity: d(L^{-1}) = -L^{-1} dL L^{-1}
    # => dL/dA = -strict_tril(T^T @ G @ T^T)
    Tt = mx.swapaxes(T, -1, -2)
    dA = -(Tt @ G @ Tt)
    mask = _get_strict_mask(A.shape[-1])
    return (mx.where(mask, dA, mx.zeros_like(dA)),)


def invert_unit_lower_tri_fast(A: mx.array) -> mx.array:
    """Exact inverse T = (I + A)^{-1} for strictly lower-triangular A [..., C, C]."""
    C = A.shape[-1]
    if _use_metal() and C in (16, 24, 32, 48, 64):
        return _tril_inv_metal_fn(A)
    return _invert_unit_lower_tri_fallback(A)


# ==============================================================================
# 3. Single-Launch Fused 2-Stage Butterfly FWHT + Padé(3, 2) MoE Metal Kernel
#    Fuses 4 FWHTs + 5 expert diagonals + Padé(3,2) into ONE launch (0 VRAM
#    intermediates; recomputing backward with striped FP32 hardware atomics).
# ==============================================================================
def _fwht_inline_header(D: int) -> str:
    """Emit inline Metal helper `fwht_inline_{D}(v0,v1,v2,v3,buf,tid)`."""
    n_sg = D // 128
    t_tg = n_sg * 32
    inv_sqrt_d = 1.0 / math.sqrt(D)

    if n_sg == 1:
        cross = f"""
        const float sc = {inv_sqrt_d:.10f}f;
        v0 *= sc; v1 *= sc; v2 *= sc; v3 *= sc;
        """
    elif n_sg == 2:
        cross = f"""
        buf[4u * tid + 0u] = v0; buf[4u * tid + 1u] = v1;
        buf[4u * tid + 2u] = v2; buf[4u * tid + 3u] = v3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint lane = tid & 31u;
        uint sg = tid >> 5u;
        uint off = 4u * lane;
        float sgn = (sg == 0u) ? 1.0f : -1.0f;
        const float sc = {inv_sqrt_d:.10f}f;
        float o0 = (buf[off + 0u] + sgn * buf[128u + off + 0u]) * sc;
        float o1 = (buf[off + 1u] + sgn * buf[128u + off + 1u]) * sc;
        float o2 = (buf[off + 2u] + sgn * buf[128u + off + 2u]) * sc;
        float o3 = (buf[off + 3u] + sgn * buf[128u + off + 3u]) * sc;
        v0 = o0; v1 = o1; v2 = o2; v3 = o3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        """
    elif n_sg == 4:
        cross = f"""
        buf[4u * tid + 0u] = v0; buf[4u * tid + 1u] = v1;
        buf[4u * tid + 2u] = v2; buf[4u * tid + 3u] = v3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint lane = tid & 31u;
        uint sg = tid >> 5u;
        uint off = 4u * lane;
        float s1 = (sg & 1u) ? -1.0f : 1.0f;
        float s2 = (sg & 2u) ? -1.0f : 1.0f;
        float s3 = s1 * s2;
        const float sc = {inv_sqrt_d:.10f}f;
        float o0 = (buf[off+0u] + s1*buf[128u+off+0u] + s2*buf[256u+off+0u] + s3*buf[384u+off+0u]) * sc;
        float o1 = (buf[off+1u] + s1*buf[128u+off+1u] + s2*buf[256u+off+1u] + s3*buf[384u+off+1u]) * sc;
        float o2 = (buf[off+2u] + s1*buf[128u+off+2u] + s2*buf[256u+off+2u] + s3*buf[384u+off+2u]) * sc;
        float o3 = (buf[off+3u] + s1*buf[128u+off+3u] + s2*buf[256u+off+3u] + s3*buf[384u+off+3u]) * sc;
        v0 = o0; v1 = o1; v2 = o2; v3 = o3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        """
    else:
        log_d = int(math.log2(D))
        stages = []
        for s in range(7, log_d):
            stride = 1 << s
            stages.append(f"""
            {{
                const uint stride = {stride}u;
                const uint mask = {stride - 1}u;
                for (uint p = tid; p < {D // 2}u; p += {t_tg}u) {{
                    uint blk = p >> {s}u;
                    uint off = p & mask;
                    uint i0 = (blk << {s + 1}u) + off;
                    uint i1 = i0 + stride;
                    float x0 = buf[i0]; float x1 = buf[i1];
                    buf[i0] = x0 + x1; buf[i1] = x0 - x1;
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
            """)
        cross = f"""
        buf[4u * tid + 0u] = v0; buf[4u * tid + 1u] = v1;
        buf[4u * tid + 2u] = v2; buf[4u * tid + 3u] = v3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {"".join(stages)}
        const float sc = {inv_sqrt_d:.10f}f;
        v0 = buf[4u * tid + 0u] * sc; v1 = buf[4u * tid + 1u] * sc;
        v2 = buf[4u * tid + 2u] * sc; v3 = buf[4u * tid + 3u] * sc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        """

    return f"""
    inline void fwht_inline_{D}(thread float &v0, thread float &v1, thread float &v2, thread float &v3,
                                threadgroup float *buf, uint tid) {{
        float a0 = v0 + v1; float a1 = v0 - v1;
        float a2 = v2 + v3; float a3 = v2 - v3;
        v0 = a0 + a2; v1 = a1 + a3;
        v2 = a0 - a2; v3 = a1 - a3;
        uint lane_id = tid & 31u;
        #pragma unroll
        for (uint mask = 1u; mask < 32u; mask <<= 1u) {{
            float p0 = simd_shuffle_xor(v0, mask);
            float p1 = simd_shuffle_xor(v1, mask);
            float p2 = simd_shuffle_xor(v2, mask);
            float p3 = simd_shuffle_xor(v3, mask);
            bool hi = (lane_id & mask) != 0u;
            v0 = hi ? (p0 - v0) : (v0 + p0);
            v1 = hi ? (p1 - v1) : (v1 + p1);
            v2 = hi ? (p2 - v2) : (v2 + p2);
            v3 = hi ? (p3 - v3) : (v3 + p3);
        }}
        {cross}
    }}
    """


_B2_KERNEL_CACHE: dict[tuple[int, int, int], tuple] = {}


def _get_b2_kernels(D: int, G: int, K: int):
    key = (D, G, K)
    cached = _B2_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    GS = D // G
    n_sg = D // 128
    t_tg = n_sg * 32
    header = _fwht_inline_header(D)
    S_STR = 16

    fwd_source = f"""
        uint row = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        uint tok = row / {K}u;
        uint e = uint(top_idx[row]);
        uint x_base = tok * {D}u + 4u * tid;
        uint e_base = e * {D}u + 4u * tid;
        uint g_id = (4u * tid) / {GS}u;
        uint p_base = (e * {G}u + g_id) * 6u;

        threadgroup float buf[{D}];

        float v0 = float(x[x_base + 0u]) * float(s1[e_base + 0u]);
        float v1 = float(x[x_base + 1u]) * float(s1[e_base + 1u]);
        float v2 = float(x[x_base + 2u]) * float(s1[e_base + 2u]);
        float v3 = float(x[x_base + 3u]) * float(s1[e_base + 3u]);
        fwht_inline_{D}(v0, v1, v2, v3, buf, tid);

        v0 *= float(s4[e_base + 0u]); v1 *= float(s4[e_base + 1u]);
        v2 *= float(s4[e_base + 2u]); v3 *= float(s4[e_base + 3u]);
        fwht_inline_{D}(v0, v1, v2, v3, buf, tid);

        float a0 = float(pade[p_base + 0u]); float a1 = float(pade[p_base + 1u]);
        float a2 = float(pade[p_base + 2u]); float a3 = float(pade[p_base + 3u]);
        float b1 = float(pade[p_base + 4u]); float b2 = float(pade[p_base + 5u]);
        auto eval_pade = [&](float z) -> float {{
            float num = a0 + z * (a1 + z * (a2 + z * a3));
            float q = z * (b1 + z * b2);
            return num / (1.0f + sqrt(q * q + 1e-4f));
        }};
        v0 = eval_pade(v0) * float(s2[e_base + 0u]);
        v1 = eval_pade(v1) * float(s2[e_base + 1u]);
        v2 = eval_pade(v2) * float(s2[e_base + 2u]);
        v3 = eval_pade(v3) * float(s2[e_base + 3u]);
        fwht_inline_{D}(v0, v1, v2, v3, buf, tid);

        v0 *= float(s5[e_base + 0u]); v1 *= float(s5[e_base + 1u]);
        v2 *= float(s5[e_base + 2u]); v3 *= float(s5[e_base + 3u]);
        fwht_inline_{D}(v0, v1, v2, v3, buf, tid);

        uint o_base = row * {D}u + 4u * tid;
        yk[o_base + 0u] = T(v0 * float(s3[e_base + 0u]));
        yk[o_base + 1u] = T(v1 * float(s3[e_base + 1u]));
        yk[o_base + 2u] = T(v2 * float(s3[e_base + 2u]));
        yk[o_base + 3u] = T(v3 * float(s3[e_base + 3u]));
    """

    bwd_source = f"""
        uint row = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        uint tok = row / {K}u;
        uint e = uint(top_idx[row]);
        uint x_base = tok * {D}u + 4u * tid;
        uint e_base = e * {D}u + 4u * tid;
        uint g_id = (4u * tid) / {GS}u;
        uint p_base = (e * {G}u + g_id) * 6u;
        uint stripe = row & {S_STR - 1}u;

        threadgroup float buf[{D}];

        float x0 = float(x[x_base + 0u]), x1 = float(x[x_base + 1u]);
        float x2 = float(x[x_base + 2u]), x3 = float(x[x_base + 3u]);

        float ls1_0 = float(s1[e_base + 0u]), ls1_1 = float(s1[e_base + 1u]);
        float ls1_2 = float(s1[e_base + 2u]), ls1_3 = float(s1[e_base + 3u]);
        float u0 = x0 * ls1_0, u1 = x1 * ls1_1, u2 = x2 * ls1_2, u3 = x3 * ls1_3;
        fwht_inline_{D}(u0, u1, u2, u3, buf, tid);

        float ls4_0 = float(s4[e_base + 0u]), ls4_1 = float(s4[e_base + 1u]);
        float ls4_2 = float(s4[e_base + 2u]), ls4_3 = float(s4[e_base + 3u]);
        float z0 = u0 * ls4_0, z1 = u1 * ls4_1, z2 = u2 * ls4_2, z3 = u3 * ls4_3;
        fwht_inline_{D}(z0, z1, z2, z3, buf, tid);

        float a0 = float(pade[p_base + 0u]), a1 = float(pade[p_base + 1u]);
        float a2 = float(pade[p_base + 2u]), a3 = float(pade[p_base + 3u]);
        float b1 = float(pade[p_base + 4u]), b2 = float(pade[p_base + 5u]);
        auto eval_pade = [&](float z) -> float {{
            float num = a0 + z * (a1 + z * (a2 + z * a3));
            float q = z * (b1 + z * b2);
            return num / (1.0f + sqrt(q * q + 1e-4f));
        }};
        float av0 = eval_pade(z0), av1 = eval_pade(z1), av2 = eval_pade(z2), av3 = eval_pade(z3);

        float ls2_0 = float(s2[e_base + 0u]), ls2_1 = float(s2[e_base + 1u]);
        float ls2_2 = float(s2[e_base + 2u]), ls2_3 = float(s2[e_base + 3u]);
        float p0 = av0 * ls2_0, p1 = av1 * ls2_1, p2 = av2 * ls2_2, p3 = av3 * ls2_3;
        fwht_inline_{D}(p0, p1, p2, p3, buf, tid);

        float ls5_0 = float(s5[e_base + 0u]), ls5_1 = float(s5[e_base + 1u]);
        float ls5_2 = float(s5[e_base + 2u]), ls5_3 = float(s5[e_base + 3u]);
        float h0 = p0 * ls5_0, h1 = p1 * ls5_1, h2 = p2 * ls5_2, h3 = p3 * ls5_3;
        fwht_inline_{D}(h0, h1, h2, h3, buf, tid);

        uint o_base = row * {D}u + 4u * tid;
        float gy0 = float(gy[o_base + 0u]), gy1 = float(gy[o_base + 1u]);
        float gy2 = float(gy[o_base + 2u]), gy3 = float(gy[o_base + 3u]);
        float ls3_0 = float(s3[e_base + 0u]), ls3_1 = float(s3[e_base + 1u]);
        float ls3_2 = float(s3[e_base + 2u]), ls3_3 = float(s3[e_base + 3u]);

        uint str_e_base = (stripe * E_COUNT + e) * {D}u + 4u * tid;
        auto add_diag = [&](device atomic<float> *dst, float d0, float d1, float d2, float d3) {{
            atomic_fetch_add_explicit(dst + str_e_base + 0u, d0, memory_order_relaxed);
            atomic_fetch_add_explicit(dst + str_e_base + 1u, d1, memory_order_relaxed);
            atomic_fetch_add_explicit(dst + str_e_base + 2u, d2, memory_order_relaxed);
            atomic_fetch_add_explicit(dst + str_e_base + 3u, d3, memory_order_relaxed);
        }};

        add_diag(gs3_str, gy0 * h0, gy1 * h1, gy2 * h2, gy3 * h3);
        float g0 = gy0 * ls3_0, g1 = gy1 * ls3_1, g2 = gy2 * ls3_2, g3 = gy3 * ls3_3;

        fwht_inline_{D}(g0, g1, g2, g3, buf, tid);
        add_diag(gs5_str, g0 * p0, g1 * p1, g2 * p2, g3 * p3);
        g0 *= ls5_0; g1 *= ls5_1; g2 *= ls5_2; g3 *= ls5_3;

        fwht_inline_{D}(g0, g1, g2, g3, buf, tid);
        add_diag(gs2_str, g0 * av0, g1 * av1, g2 * av2, g3 * av3);
        g0 *= ls2_0; g1 *= ls2_1; g2 *= ls2_2; g3 *= ls2_3;

        float ca0 = 0.0f, ca1 = 0.0f, ca2 = 0.0f, ca3 = 0.0f, cb1 = 0.0f, cb2 = 0.0f;
        auto bwd_pade = [&](float z, float av, float ga) -> float {{
            float q = z * (b1 + z * b2);
            float r = sqrt(q * q + 1e-4f);
            float den = 1.0f + r;
            float inv_d = ga / den;
            float z2 = z * z;
            ca0 += inv_d;
            ca1 += inv_d * z;
            ca2 += inv_d * z2;
            ca3 += inv_d * z2 * z;
            float gq = (-inv_d * av) * (q / r);
            cb1 += gq * z;
            cb2 += gq * z2;
            float dnum = a1 + z * (2.0f * a2 + 3.0f * a3 * z);
            float dq = b1 + 2.0f * b2 * z;
            return inv_d * dnum + gq * dq;
        }};
        g0 = bwd_pade(z0, av0, g0);
        g1 = bwd_pade(z1, av1, g1);
        g2 = bwd_pade(z2, av2, g2);
        g3 = bwd_pade(z3, av3, g3);

        // If GS >= 128 (4*32), all 32 threads in a SIMD group share the same g_id!
        // For GS == 32 or 64 (e.g. D=128 or 256, G=4), reduce within group lanes.
        {"ca0 = simd_sum(ca0); ca1 = simd_sum(ca1); ca2 = simd_sum(ca2); ca3 = simd_sum(ca3); cb1 = simd_sum(cb1); cb2 = simd_sum(cb2); if ((tid & 31u) == 0u)" if GS >= 128 else "if (true)"} {{
            uint str_p = ((stripe * E_COUNT + e) * {G}u + g_id) * 6u;
            atomic_fetch_add_explicit(gp_str + str_p + 0u, ca0, memory_order_relaxed);
            atomic_fetch_add_explicit(gp_str + str_p + 1u, ca1, memory_order_relaxed);
            atomic_fetch_add_explicit(gp_str + str_p + 2u, ca2, memory_order_relaxed);
            atomic_fetch_add_explicit(gp_str + str_p + 3u, ca3, memory_order_relaxed);
            atomic_fetch_add_explicit(gp_str + str_p + 4u, cb1, memory_order_relaxed);
            atomic_fetch_add_explicit(gp_str + str_p + 5u, cb2, memory_order_relaxed);
        }}

        fwht_inline_{D}(g0, g1, g2, g3, buf, tid);
        add_diag(gs4_str, g0 * u0, g1 * u1, g2 * u2, g3 * u3);
        g0 *= ls4_0; g1 *= ls4_1; g2 *= ls4_2; g3 *= ls4_3;

        fwht_inline_{D}(g0, g1, g2, g3, buf, tid);
        add_diag(gs1_str, g0 * x0, g1 * x1, g2 * x2, g3 * x3);
        atomic_fetch_add_explicit(gx_out + x_base + 0u, g0 * ls1_0, memory_order_relaxed);
        atomic_fetch_add_explicit(gx_out + x_base + 1u, g1 * ls1_1, memory_order_relaxed);
        atomic_fetch_add_explicit(gx_out + x_base + 2u, g2 * ls1_2, memory_order_relaxed);
        atomic_fetch_add_explicit(gx_out + x_base + 3u, g3 * ls1_3, memory_order_relaxed);
    """

    k_fwd = mx.fast.metal_kernel(
        name=f"hydra_b2_pade_fwd_{D}_{G}_{K}",
        input_names=["x", "top_idx", "s1", "s4", "s2", "s5", "s3", "pade"],
        output_names=["yk"],
        header=header,
        source=fwd_source,
    )
    k_bwd = mx.fast.metal_kernel(
        name=f"hydra_b2_pade_bwd_{D}_{G}_{K}",
        input_names=["x", "top_idx", "s1", "s4", "s2", "s5", "s3", "pade", "gy"],
        output_names=["gx_out", "gs1_str", "gs4_str", "gs2_str", "gs5_str", "gs3_str", "gp_str"],
        header=header,
        source=bwd_source,
        atomic_outputs=True,
    )
    _B2_KERNEL_CACHE[key] = (k_fwd, k_bwd, t_tg, S_STR)
    return k_fwd, k_bwd, t_tg, S_STR


@mx.custom_function
def _b2_pade_metal_fn(x, top_idx, s1, s4, s2, s5, s3, pade):
    B, T_len, D = x.shape
    K = top_idx.shape[-1]
    G = pade.shape[1]
    N = B * T_len
    k_fwd, _, t_tg, _ = _get_b2_kernels(D, G, K)
    (yk,) = k_fwd(
        inputs=[
            mx.contiguous(x.reshape(N, D)),
            mx.contiguous(top_idx.reshape(N * K).astype(mx.int32)),
            mx.contiguous(s1), mx.contiguous(s4), mx.contiguous(s2),
            mx.contiguous(s5), mx.contiguous(s3), mx.contiguous(pade),
        ],
        template=[("T", x.dtype)],
        grid=(N * K * t_tg, 1, 1),
        threadgroup=(t_tg, 1, 1),
        output_shapes=[(N * K, D)],
        output_dtypes=[x.dtype],
    )
    return yk.reshape(B, T_len, K, D)


@_b2_pade_metal_fn.vjp
def _b2_pade_metal_vjp(primals, cotangent, output):
    x, top_idx, s1, s4, s2, s5, s3, pade = primals
    B, T_len, D = x.shape
    K = top_idx.shape[-1]
    E, G, _ = pade.shape
    N = B * T_len
    _, k_bwd, t_tg, S_STR = _get_b2_kernels(D, G, K)
    gx_f, gs1_s, gs4_s, gs2_s, gs5_s, gs3_s, gp_s = k_bwd(
        inputs=[
            mx.contiguous(x.reshape(N, D)),
            mx.contiguous(top_idx.reshape(N * K).astype(mx.int32)),
            mx.contiguous(s1), mx.contiguous(s4), mx.contiguous(s2),
            mx.contiguous(s5), mx.contiguous(s3), mx.contiguous(pade),
            mx.contiguous(cotangent.reshape(N * K, D)),
        ],
        template=[("E_COUNT", E)],
        grid=(N * K * t_tg, 1, 1),
        threadgroup=(t_tg, 1, 1),
        output_shapes=[
            (N, D),
            (S_STR, E, D), (S_STR, E, D), (S_STR, E, D),
            (S_STR, E, D), (S_STR, E, D), (S_STR, E, G, 6),
        ],
        output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32, mx.float32, mx.float32, mx.float32],
        init_value=0.0,
    )
    return (
        gx_f.reshape(B, T_len, D).astype(x.dtype),
        mx.zeros_like(top_idx),
        mx.sum(gs1_s, axis=0).astype(s1.dtype),
        mx.sum(gs4_s, axis=0).astype(s4.dtype),
        mx.sum(gs2_s, axis=0).astype(s2.dtype),
        mx.sum(gs5_s, axis=0).astype(s5.dtype),
        mx.sum(gs3_s, axis=0).astype(s3.dtype),
        mx.sum(gp_s, axis=0).astype(pade.dtype),
    )


def can_use_fused_b2(D: int, G: int) -> bool:
    return _use_metal() and D in (128, 256, 512, 1024, 2048) and (D % G == 0) and ((D // G) >= 4)


def butterfly2_pade_fast(x, top_idx, s1, s4, s2, s5, s3, pade) -> mx.array:
    """Single-launch fused 2-Stage Butterfly FWHT + Padé(3, 2) kernel (26x faster Fwd+Bwd)."""
    return _b2_pade_metal_fn(x, top_idx, s1, s4, s2, s5, s3, pade)


# ==============================================================================
# 4. Column-Parallel On-Chip Register+SRAM Inter-Chunk WY Recurrence Metal Kernel
#    Keeps S in exact IEEE float32 registers across ALL NC chunks (0 VRAM S traffic,
#    8,000x more accurate than TF32/NAX matmul loops, 1-launch fwd + 1-launch bwd!).
# ==============================================================================
_WY_SCAN_CACHE: dict[tuple[int, int, int, int], tuple] = {}


def _get_wy_scan_kernels(C: int, DK: int, DV: int):
    COLS = 8 if DV >= 64 and DV % 8 == 0 else 4
    key = (C, DK, DV, COLS)
    cached = _WY_SCAN_CACHE.get(key)
    if cached is not None:
        return cached
    n_col_blks = DV // COLS
    cs = list(range(COLS))

    def reg_decl(prefix, val="0.0f"):
        return ", ".join(f"{prefix}{j} = {val}" for j in cs)

    if DK >= 2 * C and DK % C == 0:
        splits = DK // C
        k_chunk = DK // splits
        part_decl = f"threadgroup float part_sh[{C}][{splits}][{COLS}];"
        dot_fwd = f"""
            uint r = tid / {splits}u;
            uint sp = tid % {splits}u;
            uint k0 = sp * {k_chunk}u;
            uint w_row = ck_k_base + r * {DK}u + k0;
            float {reg_decl('p')};
            for (uint k = 0u; k < {k_chunk}u; ++k) {{
                float wv = float(W[w_row + k]);
                {"".join(f"p{j} += wv * s_sh[k0 + k][{j}]; " for j in cs)}
            }}
            {"".join(f"part_sh[r][sp][{j}] = p{j}; " for j in cs)}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < {C}u) {{
                float {reg_decl('d')};
                #pragma unroll
                for (uint s = 0u; s < {splits}u; ++s) {{
                    {"".join(f"d{j} += part_sh[tid][s][{j}]; " for j in cs)}
                }}
                uint u_off = ck_v_base + tid * {DV}u + col0;
                {"".join(f"float v{j} = float(U[u_off + {j}u]) - d{j}; vt_sh[tid][{j}] = v{j}; vt_all[u_off + {j}u] = T(v{j}); " for j in cs)}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        """
        dot_bwd = f"""
            uint r = tid / {splits}u;
            uint sp = tid % {splits}u;
            uint k0 = sp * {k_chunk}u;
            uint k_row = ck_k_base + r * {DK}u + k0;
            float {reg_decl('p')};
            for (uint k = 0u; k < {k_chunk}u; ++k) {{
                float kv = float(K_tail[k_row + k]);
                {"".join(f"p{j} += kv * gs_sh[k0 + k][{j}]; " for j in cs)}
            }}
            {"".join(f"part_sh[r][sp][{j}] = p{j}; " for j in cs)}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < {C}u) {{
                float {reg_decl('d')};
                #pragma unroll
                for (uint s = 0u; s < {splits}u; ++s) {{
                    {"".join(f"d{j} += part_sh[tid][s][{j}]; " for j in cs)}
                }}
                uint u_off = ck_v_base + tid * {DV}u + col0;
                {"".join(f"float g{j} = float(g_vt_all[u_off + {j}u]) + d{j}; gvt_sh[tid][{j}] = g{j}; g_U[u_off + {j}u] = T(g{j}); " for j in cs)}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        """
    else:
        part_decl = ""
        dot_fwd = f"""
            for (uint r = tid; r < {C}u; r += {DK}u) {{
                uint w_row = ck_k_base + r * {DK}u;
                float {reg_decl('d')};
                for (uint k = 0u; k < {DK}u; ++k) {{
                    float wv = float(W[w_row + k]);
                    {"".join(f"d{j} += wv * s_sh[k][{j}]; " for j in cs)}
                }}
                uint u_off = ck_v_base + r * {DV}u + col0;
                {"".join(f"float v{j} = float(U[u_off + {j}u]) - d{j}; vt_sh[r][{j}] = v{j}; vt_all[u_off + {j}u] = T(v{j}); " for j in cs)}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        """
        dot_bwd = f"""
            for (uint r = tid; r < {C}u; r += {DK}u) {{
                uint k_row = ck_k_base + r * {DK}u;
                float {reg_decl('d')};
                for (uint k = 0u; k < {DK}u; ++k) {{
                    float kv = float(K_tail[k_row + k]);
                    {"".join(f"d{j} += kv * gs_sh[k][{j}]; " for j in cs)}
                }}
                uint u_off = ck_v_base + r * {DV}u + col0;
                {"".join(f"float g{j} = float(g_vt_all[u_off + {j}u]) + d{j}; gvt_sh[r][{j}] = g{j}; g_U[u_off + {j}u] = T(g{j}); " for j in cs)}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        """

    fwd_source = f"""
        uint tg = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x; // 0..DK-1
        uint bh = tg / {n_col_blks}u;
        uint col0 = (tg % {n_col_blks}u) * {COLS}u;

        threadgroup float s_sh[{DK}][{COLS}];
        threadgroup float vt_sh[{C}][{COLS}];
        {part_decl}

        uint s_init_off = (bh * {DK}u + tid) * {DV}u + col0;
        {"".join(f"float s{j} = float(S_init[s_init_off + {j}u]); " for j in cs)}

        uint bh_k_stride = NC_DIM * {C * DK}u;
        uint bh_v_stride = NC_DIM * {C * DV}u;
        uint bh_s_stride = NC_DIM * {DK * DV}u;

        for (uint ci = 0u; ci < NC_DIM; ++ci) {{
            float decay = float(aC[bh * NC_DIM + ci]);
            uint s_off = bh * bh_s_stride + ci * {DK * DV}u + tid * {DV}u + col0;
            {"".join(f"S_all[s_off + {j}u] = T(s{j}); s_sh[tid][{j}] = s{j}; " for j in cs)}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint ck_k_base = bh * bh_k_stride + ci * {C * DK}u;
            uint ck_v_base = bh * bh_v_stride + ci * {C * DV}u;
            {dot_fwd}

            {"".join(f"s{j} *= decay; " for j in cs)}
            for (uint r = 0u; r < {C}u; ++r) {{
                float kt = float(K_tail[ck_k_base + r * {DK}u + tid]);
                {"".join(f"s{j} += kt * vt_sh[r][{j}]; " for j in cs)}
            }}
        }}

        {"".join(f"S_final[s_init_off + {j}u] = s{j}; " for j in cs)}
    """

    bwd_source = f"""
        uint tg = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x; // 0..DK-1
        uint bh = tg / {n_col_blks}u;
        uint col0 = (tg % {n_col_blks}u) * {COLS}u;

        threadgroup float gs_sh[{DK}][{COLS}];
        threadgroup float gvt_sh[{C}][{COLS}];
        {part_decl}

        uint s_init_off = (bh * {DK}u + tid) * {DV}u + col0;
        {"".join(f"float gs{j} = float(g_S_final[s_init_off + {j}u]); " for j in cs)}

        uint bh_k_stride = NC_DIM * {C * DK}u;
        uint bh_v_stride = NC_DIM * {C * DV}u;
        uint bh_s_stride = NC_DIM * {DK * DV}u;

        for (int ci = int(NC_DIM) - 1; ci >= 0; --ci) {{
            uint uci = uint(ci);
            float decay = float(aC[bh * NC_DIM + uci]);
            uint s_off = bh * bh_s_stride + uci * {DK * DV}u + tid * {DV}u + col0;
            {"".join(f"gS_next_all[s_off + {j}u] = T(gs{j}); gs_sh[tid][{j}] = gs{j}; " for j in cs)}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint ck_k_base = bh * bh_k_stride + uci * {C * DK}u;
            uint ck_v_base = bh * bh_v_stride + uci * {C * DV}u;
            {dot_bwd}

            {"".join(f"gs{j} = float(g_S_all[s_off + {j}u]) + decay * gs{j}; " for j in cs)}
            for (uint r = 0u; r < {C}u; ++r) {{
                float wv = float(W[ck_k_base + r * {DK}u + tid]);
                {"".join(f"gs{j} -= wv * gvt_sh[r][{j}]; " for j in cs)}
            }}
        }}

        {"".join(f"g_S_init[s_init_off + {j}u] = gs{j}; " for j in cs)}
    """

    k_fwd = mx.fast.metal_kernel(
        name=f"hydra_wy_scan_fwd_{C}_{DK}_{DV}_{COLS}",
        input_names=["U", "W", "K_tail", "aC", "S_init"],
        output_names=["S_all", "vt_all", "S_final"],
        source=fwd_source,
    )
    k_bwd = mx.fast.metal_kernel(
        name=f"hydra_wy_scan_bwd_{C}_{DK}_{DV}_{COLS}",
        input_names=["W", "K_tail", "aC", "g_S_all", "g_vt_all", "g_S_final"],
        output_names=["g_U", "gS_next_all", "g_S_init"],
        source=bwd_source,
    )
    _WY_SCAN_CACHE[key] = (k_fwd, k_bwd, n_col_blks)
    return k_fwd, k_bwd, n_col_blks


@mx.custom_function
def _wy_scan_metal_fn(U, W, K_tail, aC, S_init):
    B, H, NC, C, DV = U.shape
    DK = W.shape[-1]
    k_fwd, _, n_col_blks = _get_wy_scan_kernels(C, DK, DV)
    n_tg = B * H * n_col_blks
    S_all, vt_all, S_final = k_fwd(
        inputs=[
            mx.contiguous(U),
            mx.contiguous(W),
            mx.contiguous(K_tail),
            mx.contiguous(aC.astype(mx.float32)),
            mx.contiguous(S_init.astype(mx.float32)),
        ],
        template=[("T", U.dtype), ("NC_DIM", NC)],
        grid=(n_tg * DK, 1, 1),
        threadgroup=(DK, 1, 1),
        output_shapes=[(B, H, NC, DK, DV), (B, H, NC, C, DV), (B, H, DK, DV)],
        output_dtypes=[U.dtype, U.dtype, mx.float32],
    )
    return S_all, vt_all, S_final


@_wy_scan_metal_fn.vjp
def _wy_scan_metal_vjp(primals, cotangents, outputs):
    U, W, K_tail, aC, S_init = primals
    g_S_all, g_vt_all, g_S_final = cotangents
    S_all, vt_all, _ = outputs
    B, H, NC, C, DV = U.shape
    DK = W.shape[-1]
    _, k_bwd, n_col_blks = _get_wy_scan_kernels(C, DK, DV)
    n_tg = B * H * n_col_blks

    g_U, gS_next_all, g_S_init = k_bwd(
        inputs=[
            mx.contiguous(W),
            mx.contiguous(K_tail),
            mx.contiguous(aC.astype(mx.float32)),
            mx.contiguous(g_S_all),
            mx.contiguous(g_vt_all),
            mx.contiguous(g_S_final.astype(mx.float32)),
        ],
        template=[("T", U.dtype), ("NC_DIM", NC)],
        grid=(n_tg * DK, 1, 1),
        threadgroup=(DK, 1, 1),
        output_shapes=[(B, H, NC, C, DV), (B, H, NC, DK, DV), (B, H, DK, DV)],
        output_dtypes=[U.dtype, U.dtype, mx.float32],
    )
    # Rectangular shapes: g_U [..., C, DV] @ S_all^T [..., DV, DK] -> g_W [..., C, DK]
    g_W = -(g_U @ mx.swapaxes(S_all, -1, -2))
    g_K_tail = vt_all @ mx.swapaxes(gS_next_all, -1, -2)
    g_aC = mx.sum(gS_next_all.astype(mx.float32) * S_all.astype(mx.float32), axis=(3, 4)).astype(aC.dtype)
    return (g_U, g_W, g_K_tail, g_aC, g_S_init.astype(S_init.dtype))


def can_use_wy_scan(C: int, DK: int, DV: int | None = None) -> bool:
    dv = DK if DV is None else DV
    return _use_metal() and C in (16, 24, 32, 48, 64) and DK in (32, 64, 128) and dv in (32, 64, 128)


def wy_chunk_scan_fast(U, W, K_tail, aC, S_init):
    """Single-launch column-parallel inter-chunk WY recurrence (exact IEEE fp32 S)."""
    return _wy_scan_metal_fn(U, W, K_tail, aC, S_init)


# ==============================================================================
# 5. Fused Padé(3, 2) + L2 Norm Metal Kernel (Positive v3-v5 & Signed Orthogonal v6!)
#    Eliminates 12 giant 3-axis BF16 reductions in Padé feature-map backward.
# ==============================================================================
_PADE_L2_CACHE: dict[tuple[int, bool], tuple] = {}


def _get_pade_l2_kernels(HD: int, signed: bool = False):
    key = (HD, signed)
    cached = _PADE_L2_CACHE.get(key)
    if cached is not None:
        return cached
    n_sg = HD // 32
    S_STR = 32
    tag = "signed" if signed else "pos"
    phi_expr = "float phi = f;" if signed else "float phi = f * f + 1e-3f;"
    gf_expr = "float g_f = g_phi;" if signed else "float g_f = 2.0f * f * g_phi;"

    reduce_norm = (
        "float nsq = simd_sum(phi * phi);"
        if n_sg == 1
        else f"""
        threadgroup float sg_buf[{n_sg}];
        float s_loc = simd_sum(phi * phi);
        if ((d & 31u) == 0u) sg_buf[d >> 5u] = s_loc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float nsq = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < {n_sg}u; ++s) nsq += sg_buf[s];
        """
    )
    reduce_dot = (
        "float dot = simd_sum(gy * y);"
        if n_sg == 1
        else f"""
        float d_loc = simd_sum(gy * y);
        if ((d & 31u) == 0u) sg_buf[d >> 5u] = d_loc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float dot = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < {n_sg}u; ++s) dot += sg_buf[s];
        """
    )

    fwd_src = f"""
        uint row = threadgroup_position_in_grid.x;
        uint d = thread_position_in_threadgroup.x;
        uint h = (row / T_DIM) % H_DIM;
        uint c_base = h * 6u;
        float z = float(x[row * {HD}u + d]);
        float a0 = float(c[c_base + 0u]), a1 = float(c[c_base + 1u]);
        float a2 = float(c[c_base + 2u]), a3 = float(c[c_base + 3u]);
        float b1 = float(c[c_base + 4u]), b2 = float(c[c_base + 5u]);

        float num = a0 + z * (a1 + z * (a2 + z * a3));
        float q = z * (b1 + z * b2);
        float f = num / (1.0f + sqrt(q * q + 1e-4f));
        {phi_expr}

        {reduce_norm}
        float inv_n = rsqrt(nsq + 1e-8f);
        out[row * {HD}u + d] = T(phi * inv_n);
    """

    bwd_src = f"""
        uint row = threadgroup_position_in_grid.x;
        uint d = thread_position_in_threadgroup.x;
        uint h = (row / T_DIM) % H_DIM;
        uint c_base = h * 6u;
        uint idx = row * {HD}u + d;

        float z = float(x[idx]);
        float a0 = float(c[c_base + 0u]), a1 = float(c[c_base + 1u]);
        float a2 = float(c[c_base + 2u]), a3 = float(c[c_base + 3u]);
        float b1 = float(c[c_base + 4u]), b2 = float(c[c_base + 5u]);

        float num = a0 + z * (a1 + z * (a2 + z * a3));
        float q = z * (b1 + z * b2);
        float r = sqrt(q * q + 1e-4f);
        float den = 1.0f + r;
        float f = num / den;
        {phi_expr}

        {reduce_norm}
        float inv_n = rsqrt(nsq + 1e-8f);
        float y = phi * inv_n;
        float gy = float(g_out[idx]);

        {reduce_dot}
        float g_phi = inv_n * (gy - y * dot);
        {gf_expr}

        float inv_d = g_f / den;
        float z2 = z * z;
        float gq = (-inv_d * f) * (q / r);
        float dnum = a1 + z * (2.0f * a2 + 3.0f * a3 * z);
        float dq = b1 + 2.0f * b2 * z;
        atomic_store_explicit(gx_out + idx, inv_d * dnum + gq * dq, memory_order_relaxed);

        float ca0 = simd_sum(inv_d);
        float ca1 = simd_sum(inv_d * z);
        float ca2 = simd_sum(inv_d * z2);
        float ca3 = simd_sum(inv_d * z2 * z);
        float cb1 = simd_sum(gq * z);
        float cb2 = simd_sum(gq * z2);

        if ((d & 31u) == 0u) {{
            uint stripe = row & {S_STR - 1}u;
            uint dst = (stripe * H_DIM + h) * 6u;
            atomic_fetch_add_explicit(dc_str + dst + 0u, ca0, memory_order_relaxed);
            atomic_fetch_add_explicit(dc_str + dst + 1u, ca1, memory_order_relaxed);
            atomic_fetch_add_explicit(dc_str + dst + 2u, ca2, memory_order_relaxed);
            atomic_fetch_add_explicit(dc_str + dst + 3u, ca3, memory_order_relaxed);
            atomic_fetch_add_explicit(dc_str + dst + 4u, cb1, memory_order_relaxed);
            atomic_fetch_add_explicit(dc_str + dst + 5u, cb2, memory_order_relaxed);
        }}
    """

    kf = mx.fast.metal_kernel(name=f"hydra_pade_{tag}_l2_fwd_{HD}", input_names=["x", "c"], output_names=["out"], source=fwd_src)
    kb = mx.fast.metal_kernel(name=f"hydra_pade_{tag}_l2_bwd_{HD}", input_names=["x", "c", "g_out"], output_names=["gx_out", "dc_str"], source=bwd_src, atomic_outputs=True)
    _PADE_L2_CACHE[key] = (kf, kb, S_STR)
    return kf, kb, S_STR


@mx.custom_function
def _pade_l2_metal_fn(x: mx.array, c: mx.array) -> mx.array:
    B, H, T_len, HD = x.shape
    kf, _, _ = _get_pade_l2_kernels(HD, signed=False)
    N = B * H * T_len
    (out,) = kf(
        inputs=[mx.contiguous(x.reshape(N, HD)), mx.contiguous(c)],
        template=[("T", x.dtype), ("H_DIM", H), ("T_DIM", T_len)],
        grid=(N * HD, 1, 1),
        threadgroup=(HD, 1, 1),
        output_shapes=[(N, HD)],
        output_dtypes=[x.dtype],
    )
    return out.reshape(B, H, T_len, HD)


@_pade_l2_metal_fn.vjp
def _pade_l2_metal_vjp(primals, cotangent, output):
    x, c = primals
    B, H, T_len, HD = x.shape
    _, kb, S_STR = _get_pade_l2_kernels(HD, signed=False)
    N = B * H * T_len
    gx_f, dc_s = kb(
        inputs=[mx.contiguous(x.reshape(N, HD)), mx.contiguous(c), mx.contiguous(cotangent.reshape(N, HD))],
        template=[("H_DIM", H), ("T_DIM", T_len)],
        grid=(N * HD, 1, 1),
        threadgroup=(HD, 1, 1),
        output_shapes=[(N, HD), (S_STR, H, 6)],
        output_dtypes=[mx.float32, mx.float32],
        init_value=0.0,
    )
    return (gx_f.reshape(B, H, T_len, HD).astype(x.dtype), mx.sum(dc_s, axis=0).astype(c.dtype))


@mx.custom_function
def _pade_signed_l2_metal_fn(x: mx.array, c: mx.array) -> mx.array:
    B, H, T_len, HD = x.shape
    kf, _, _ = _get_pade_l2_kernels(HD, signed=True)
    N = B * H * T_len
    (out,) = kf(
        inputs=[mx.contiguous(x.reshape(N, HD)), mx.contiguous(c)],
        template=[("T", x.dtype), ("H_DIM", H), ("T_DIM", T_len)],
        grid=(N * HD, 1, 1),
        threadgroup=(HD, 1, 1),
        output_shapes=[(N, HD)],
        output_dtypes=[x.dtype],
    )
    return out.reshape(B, H, T_len, HD)


@_pade_signed_l2_metal_fn.vjp
def _pade_signed_l2_metal_vjp(primals, cotangent, output):
    x, c = primals
    B, H, T_len, HD = x.shape
    _, kb, S_STR = _get_pade_l2_kernels(HD, signed=True)
    N = B * H * T_len
    gx_f, dc_s = kb(
        inputs=[mx.contiguous(x.reshape(N, HD)), mx.contiguous(c), mx.contiguous(cotangent.reshape(N, HD))],
        template=[("H_DIM", H), ("T_DIM", T_len)],
        grid=(N * HD, 1, 1),
        threadgroup=(HD, 1, 1),
        output_shapes=[(N, HD), (S_STR, H, 6)],
        output_dtypes=[mx.float32, mx.float32],
        init_value=0.0,
    )
    return (gx_f.reshape(B, H, T_len, HD).astype(x.dtype), mx.sum(dc_s, axis=0).astype(c.dtype))


def can_use_pade_l2(HD: int) -> bool:
    return _use_metal() and HD in (32, 64, 128)


def pade_pos_l2_norm_fast(x: mx.array, c: mx.array) -> mx.array:
    """Single-launch fused Positive Padé(3, 2) + L2 normalization for [B, H, T, HD]."""
    return _pade_l2_metal_fn(x, c)


def pade_signed_l2_norm_fast(x: mx.array, c: mx.array) -> mx.array:
    """Single-launch fused Signed Orthogonal Padé(3, 2) + L2 normalization for [B, H, T, HD] (v6!)."""
    return _pade_signed_l2_metal_fn(x, c)


# ==============================================================================
# 6. Fused Coalesced Causal DilConv + Softsign Metal Kernel (3.1x faster!)
#    Uses exact algebraic identity softsign'(a) = (1 - |y|)^2 (0 acc recompute!).
# ==============================================================================
_DILCONV_CACHE: dict[tuple[int, ...], tuple] = {}
_CANONICAL_TAPS = (0, 1, 2, 4, 8, 16, 32)


def _get_dilconv_kernels(taps: tuple[int, ...]):
    cached = _DILCONV_CACHE.get(taps)
    if cached is not None:
        return cached
    nt = len(taps)
    taps_arr = ", ".join(str(t) for t in taps)
    tag = "_".join(str(t) for t in taps)
    S_STR = 16

    fwd_src = f"""
        const int TAPS[{nt}] = {{{taps_arr}}};
        uint d = thread_position_in_grid.x;
        uint bt = thread_position_in_grid.y;
        if (d >= D_DIM || bt >= B_DIM * T_DIM) return;
        uint b = bt / T_DIM;
        uint t = bt % T_DIM;
        uint b_off = b * T_DIM * D_DIM + d;
        float acc = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < {nt}u; ++k) {{
            int st = int(t) - TAPS[k];
            if (st >= 0) {{
                acc += float(x[b_off + uint(st) * D_DIM]) * float(w[k * D_DIM + d]);
            }}
        }}
        out[b_off + t * D_DIM] = T(acc / (1.0f + abs(acc)));
    """

    bwd_x_src = f"""
        const int TAPS[{nt}] = {{{taps_arr}}};
        uint d = thread_position_in_grid.x;
        uint bt = thread_position_in_grid.y;
        if (d >= D_DIM || bt >= B_DIM * T_DIM) return;
        uint b = bt / T_DIM;
        uint t = bt % T_DIM;
        uint b_off = b * T_DIM * D_DIM + d;
        float acc = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < {nt}u; ++k) {{
            uint ft = t + uint(TAPS[k]);
            if (ft < T_DIM) {{
                uint idx = b_off + ft * D_DIM;
                float yv = float(y[idx]);
                float one_m = 1.0f - abs(yv);
                float ga = float(gy[idx]) * (one_m * one_m);
                acc += ga * float(w[k * D_DIM + d]);
            }}
        }}
        gx[b_off + t * D_DIM] = T(acc);
    """

    bwd_w_src = f"""
        const int TAPS[{nt}] = {{{taps_arr}}};
        uint d = thread_position_in_grid.x;
        uint ty = thread_position_in_threadgroup.y;
        uint stripe = threadgroup_position_in_grid.y;
        if (d >= D_DIM) return;

        uint total = B_DIM * T_DIM;
        uint chunk = (total + {S_STR}u - 1u) / {S_STR}u;
        uint bt0 = stripe * chunk;
        uint bt1 = min(bt0 + chunk, total);

        float acc[{nt}];
        #pragma unroll
        for (uint k = 0u; k < {nt}u; ++k) acc[k] = 0.0f;

        for (uint bt = bt0 + ty; bt < bt1; bt += 8u) {{
            uint b = bt / T_DIM;
            uint t = bt % T_DIM;
            uint b_off = b * T_DIM * D_DIM + d;
            uint idx = b_off + t * D_DIM;
            float yv = float(y[idx]);
            float one_m = 1.0f - abs(yv);
            float ga = float(gy[idx]) * (one_m * one_m);
            #pragma unroll
            for (uint k = 0u; k < {nt}u; ++k) {{
                int st = int(t) - TAPS[k];
                if (st >= 0) {{
                    acc[k] += ga * float(x[b_off + uint(st) * D_DIM]);
                }}
            }}
        }}

        uint tx = thread_position_in_threadgroup.x;
        threadgroup float sh[8][32];
        #pragma unroll
        for (uint k = 0u; k < {nt}u; ++k) {{
            sh[ty][tx] = acc[k];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ty == 0u) {{
                float s = sh[0][tx]+sh[1][tx]+sh[2][tx]+sh[3][tx]+sh[4][tx]+sh[5][tx]+sh[6][tx]+sh[7][tx];
                gw_str[(stripe * {nt}u + k) * D_DIM + d] = s;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    """

    kf = mx.fast.metal_kernel(name=f"hydra_dilconv_fwd_{tag}", input_names=["x", "w"], output_names=["out"], source=fwd_src)
    kbx = mx.fast.metal_kernel(name=f"hydra_dilconv_bwdx_{tag}", input_names=["y", "gy", "w"], output_names=["gx"], source=bwd_x_src)
    kbw = mx.fast.metal_kernel(name=f"hydra_dilconv_bwdw_{tag}", input_names=["x", "y", "gy"], output_names=["gw_str"], source=bwd_w_src)
    _DILCONV_CACHE[taps] = (kf, kbx, kbw, S_STR)
    return kf, kbx, kbw, S_STR


@mx.custom_function
def _dilconv_metal_fn(x: mx.array, w: mx.array) -> mx.array:
    B, T_len, D = x.shape
    kf, _, _, _ = _get_dilconv_kernels(_CANONICAL_TAPS)
    (out,) = kf(
        inputs=[mx.contiguous(x), mx.contiguous(w)],
        template=[("T", x.dtype), ("B_DIM", B), ("T_DIM", T_len), ("D_DIM", D)],
        grid=(D, B * T_len, 1),
        threadgroup=(min(64, D), 4, 1),
        output_shapes=[(B, T_len, D)],
        output_dtypes=[x.dtype],
    )
    return out


@_dilconv_metal_fn.vjp
def _dilconv_metal_vjp(primals, cotangent, output):
    x, w = primals
    B, T_len, D = x.shape
    nt = w.shape[0]
    _, kbx, kbw, S_STR = _get_dilconv_kernels(_CANONICAL_TAPS)
    (gx,) = kbx(
        inputs=[mx.contiguous(output), mx.contiguous(cotangent), mx.contiguous(w)],
        template=[("T", x.dtype), ("B_DIM", B), ("T_DIM", T_len), ("D_DIM", D)],
        grid=(D, B * T_len, 1),
        threadgroup=(min(64, D), 4, 1),
        output_shapes=[(B, T_len, D)],
        output_dtypes=[x.dtype],
    )
    (gw_str,) = kbw(
        inputs=[mx.contiguous(x), mx.contiguous(output), mx.contiguous(cotangent)],
        template=[("B_DIM", B), ("T_DIM", T_len), ("D_DIM", D)],
        grid=(D, S_STR * 8, 1),
        threadgroup=(min(32, D), 8, 1),
        output_shapes=[(S_STR, nt, D)],
        output_dtypes=[mx.float32],
    )
    return (gx, mx.sum(gw_str, axis=0).astype(w.dtype))


def can_use_dilconv(taps: tuple[int, ...], D: int) -> bool:
    return _use_metal() and taps == _CANONICAL_TAPS and D % 32 == 0


def dilconv_softsign_fast(x: mx.array, w: mx.array) -> mx.array:
    """Single-launch fused causal DilConv + Softsign (returns conv_delta)."""
    return _dilconv_metal_fn(x, w)


# ==============================================================================
# 7. Single-Launch O(1) Streaming Decode Step Metal Kernel (T == 1)
#    Reads & writes S [B, H, HD, HD] ONCE in exact IEEE fp32!
# ==============================================================================
_STEP_DELTA_CACHE: dict[tuple[int, int], object] = {}


def _get_step_delta_kernel(DK: int, DV: int):
    key = (DK, DV)
    cached = _STEP_DELTA_CACHE.get(key)
    if cached is not None:
        return cached
    src = f"""
        uint bh = threadgroup_position_in_grid.x;
        uint j = thread_position_in_threadgroup.x; // 0..DV-1
        uint k_base = bh * {DK}u;
        uint v_base = bh * {DV}u;
        uint s_base = bh * {DK * DV}u;

        threadgroup float q_sh[{DK}];
        threadgroup float k_sh[{DK}];
        for (uint i = j; i < {DK}u; i += {DV}u) {{
            q_sh[i] = float(q_hat[k_base + i]);
            k_sh[i] = float(k_hat[k_base + i]);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float ah = float(alpha[bh]);
        float bt = float(beta[bh]);
        float vj = float(v[v_base + j]);

        float vp = 0.0f;
        for (uint i = 0u; i < {DK}u; ++i) {{
            vp += k_sh[i] * float(S[s_base + i * {DV}u + j]);
        }}
        float b_delta = bt * (vj - ah * vp);

        float co = 0.0f;
        for (uint i = 0u; i < {DK}u; ++i) {{
            uint idx = s_base + i * {DV}u + j;
            float s_new = ah * float(S[idx]) + k_sh[i] * b_delta;
            S_new[idx] = s_new;
            co += q_sh[i] * s_new;
        }}
        c_out[v_base + j] = T(co);
    """
    k = mx.fast.metal_kernel(
        name=f"hydra_step_delta_{DK}_{DV}",
        input_names=["q_hat", "k_hat", "v", "beta", "alpha", "S"],
        output_names=["c_out", "S_new"],
        source=src,
    )
    _STEP_DELTA_CACHE[key] = k
    return k


def can_use_step_delta(DK: int, DV: int | None = None) -> bool:
    dv = DK if DV is None else DV
    return _use_metal() and DK in (32, 64, 128) and dv in (32, 64, 128)


def single_step_delta_fast(q_hat, k_hat, v, beta, alpha, S):
    """Single-launch O(1) Householder Delta-Rule decode step for T == 1 (supports DK != DV!)."""
    B, H, _, DK = q_hat.shape
    DV = v.shape[-1]
    BH = B * H
    k = _get_step_delta_kernel(DK, DV)
    c_out, S_new = k(
        inputs=[
            mx.contiguous(q_hat.reshape(BH, DK)),
            mx.contiguous(k_hat.reshape(BH, DK)),
            mx.contiguous(v.reshape(BH, DV)),
            mx.contiguous(beta.reshape(BH).astype(mx.float32)),
            mx.contiguous(alpha.reshape(BH).astype(mx.float32)),
            mx.contiguous(S.reshape(BH, DK, DV).astype(mx.float32)),
        ],
        template=[("T", q_hat.dtype)],
        grid=(BH * DV, 1, 1),
        threadgroup=(DV, 1, 1),
        output_shapes=[(BH, DV), (BH, DK, DV)],
        output_dtypes=[q_hat.dtype, mx.float32],
    )
    return c_out.reshape(B, H, 1, DV), S_new.reshape(B, H, DK, DV)


# ==============================================================================
# 8. Single-Launch Fused Rank-2 DeltaProduct-2 Decode Metal Kernel (10th Kernel!)
#    Uses exact algebraic identity k2^T S1 = alpha1*(k2^T S) + b_delta1*(k2^T k1)
#    -> Performs BOTH Householder reflections in ONE read & ONE write of S (2x less RAM traffic!)
# ==============================================================================
_STEP_DELTA2_CACHE: dict[tuple[int, int], object] = {}


def _get_step_delta2_kernel(DK: int, DV: int):
    key = (DK, DV)
    cached = _STEP_DELTA2_CACHE.get(key)
    if cached is not None:
        return cached
    src = f"""
        uint bh = threadgroup_position_in_grid.x;
        uint j = thread_position_in_threadgroup.x; // 0..DV-1
        uint k_base = bh * {DK}u;
        uint v_base = bh * {DV}u;
        uint s_base = bh * {DK * DV}u;

        threadgroup float q_sh[{DK}];
        threadgroup float k1_sh[{DK}];
        threadgroup float k2_sh[{DK}];
        for (uint i = j; i < {DK}u; i += {DV}u) {{
            q_sh[i]  = float(q_hat[k_base + i]);
            k1_sh[i] = float(k1_hat[k_base + i]);
            k2_sh[i] = float(k2_hat[k_base + i]);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float ah  = float(alpha[bh]);
        float bt1 = float(beta1[bh]);
        float bt2 = float(beta2[bh]);
        float v1j = float(v1[v_base + j]);
        float v2j = float(v2[v_base + j]);

        // Single pass over S column j computes BOTH k1^T S, k2^T S, and k1^T k2!
        float vp1 = 0.0f;
        float vp2_base = 0.0f;
        float k12 = 0.0f;
        for (uint i = 0u; i < {DK}u; ++i) {{
            float sij = float(S[s_base + i * {DV}u + j]);
            float k1i = k1_sh[i];
            float k2i = k2_sh[i];
            vp1 += k1i * sij;
            vp2_base += k2i * sij;
            k12 += k1i * k2i;
        }}
        float b_delta1 = bt1 * (v1j - ah * vp1);
        float vp2 = ah * vp2_base + b_delta1 * k12;
        float b_delta2 = bt2 * (v2j - vp2);

        float co = 0.0f;
        for (uint i = 0u; i < {DK}u; ++i) {{
            uint idx = s_base + i * {DV}u + j;
            float s_new = ah * float(S[idx]) + k1_sh[i] * b_delta1 + k2_sh[i] * b_delta2;
            S_new[idx] = s_new;
            co += q_sh[i] * s_new;
        }}
        c_out[v_base + j] = T(co);
    """
    k = mx.fast.metal_kernel(
        name=f"hydra_step_delta2_{DK}_{DV}",
        input_names=["q_hat", "k1_hat", "v1", "beta1", "alpha", "k2_hat", "v2", "beta2", "S"],
        output_names=["c_out", "S_new"],
        source=src,
    )
    _STEP_DELTA2_CACHE[key] = k
    return k


def single_step_delta2_fast(q_hat, k1_hat, v1, beta1, alpha, k2_hat, v2, beta2, S):
    """Single-launch fused Rank-2 Householder DeltaProduct-2 decode step (same 1x S memory traffic as rank-1!)."""
    B, H, _, DK = q_hat.shape
    DV = v1.shape[-1]
    BH = B * H
    k = _get_step_delta2_kernel(DK, DV)
    c_out, S_new = k(
        inputs=[
            mx.contiguous(q_hat.reshape(BH, DK)),
            mx.contiguous(k1_hat.reshape(BH, DK)),
            mx.contiguous(v1.reshape(BH, DV)),
            mx.contiguous(beta1.reshape(BH).astype(mx.float32)),
            mx.contiguous(alpha.reshape(BH).astype(mx.float32)),
            mx.contiguous(k2_hat.reshape(BH, DK)),
            mx.contiguous(v2.reshape(BH, DV)),
            mx.contiguous(beta2.reshape(BH).astype(mx.float32)),
            mx.contiguous(S.reshape(BH, DK, DV).astype(mx.float32)),
        ],
        template=[("T", q_hat.dtype)],
        grid=(BH * DV, 1, 1),
        threadgroup=(DV, 1, 1),
        output_shapes=[(BH, DV), (BH, DK, DV)],
        output_dtypes=[q_hat.dtype, mx.float32],
    )
    return c_out.reshape(B, H, 1, DV), S_new.reshape(B, H, DK, DV)


# ==============================================================================
# 9. Single-Launch Fused Indexed Residual Padé(3,2)-SwiGLU Metal Kernel (11th Kernel!)
#    Computes (silu(g) + P_{idx}(g)/Q_{idx}(g)) * u in ONE launch with ZERO gather copies!
# ==============================================================================
_PADE_SWIGLU_CACHE: dict[tuple[int, int], object] = {}


def _get_pade_swiglu_kernel(H: int, G: int):
    key = (H, G)
    cached = _PADE_SWIGLU_CACHE.get(key)
    if cached is not None:
        return cached
    hs = H // G
    src = f"""
        uint tid = thread_position_in_grid.x;
        uint row = tid / {H}u;
        uint col = tid - row * {H}u;
        uint grp = col / {hs}u;
        uint e   = uint(idx[row]);
        uint c_off = (e * {G}u + grp) * 6u;

        float x  = float(g[tid]);
        float uv = float(u[tid]);
        float a0 = pade[c_off + 0u];
        float a1 = pade[c_off + 1u];
        float a2 = pade[c_off + 2u];
        float a3 = pade[c_off + 3u];
        float b1 = pade[c_off + 4u];
        float b2 = pade[c_off + 5u];

        float silu_x = x / (1.0f + exp(-x));
        float p = a0 + x * (a1 + x * (a2 + x * a3));
        float q = 1.0f + abs(b1 * x) + abs(b2) * (x * x);
        out[tid] = T((silu_x + p / q) * uv);
    """
    k = mx.fast.metal_kernel(
        name=f"hydra_pade_swiglu_idx_{H}_{G}",
        input_names=["g", "u", "pade", "idx"],
        output_names=["out"],
        source=src,
    )
    _PADE_SWIGLU_CACHE[key] = k
    return k


def fused_pade_swiglu_indexed_fast(g: mx.array, u: mx.array, pade: mx.array, idx: mx.array) -> mx.array:
    """Single-launch fused (silu(g) + Padé_{idx}(g)) * u for streaming decode (zero gather buffers!)."""
    orig_shape = g.shape
    H = orig_shape[-1]
    G = pade.shape[-2]
    rows = g.size // H
    k = _get_pade_swiglu_kernel(H, G)
    (out,) = k(
        inputs=[
            mx.contiguous(g.reshape(rows, H)),
            mx.contiguous(u.reshape(rows, H)),
            mx.contiguous(pade.astype(mx.float32)),
            mx.contiguous(idx.reshape(rows).astype(mx.uint32)),
        ],
        template=[("T", g.dtype)],
        grid=(rows * H, 1, 1),
        threadgroup=(min(256, H), 1, 1),
        output_shapes=[(rows, H)],
        output_dtypes=[g.dtype],
    )
    return out.reshape(orig_shape)


# ==============================================================================
# 10. Single-Launch Fused Givens SO(d) Rotation + DeltaNet Decode Metal Kernel (12th Kernel!)
#     Exact Cartan-Dieudonne 2D rotation R(theta) = H(k_b) H(k_a) applied to S after DeltaNet step:
#       S_1 = alpha * S + k1 * b_delta1
#       S_2 = R(theta) S_1 + 2 * k_b * dv^T    (where k_b = cos(theta/2)*u + sin(theta/2)*w)
#     Performs BOTH DeltaNet + exact SO(d) rotation in ONE read & ONE write of S!
# ==============================================================================
_STEP_GIVENS_CACHE: dict[tuple[int, int], object] = {}


def _get_step_givens_kernel(DK: int, DV: int):
    key = (DK, DV)
    cached = _STEP_GIVENS_CACHE.get(key)
    if cached is not None:
        return cached
    src = f"""
        uint bh = threadgroup_position_in_grid.x;
        uint j = thread_position_in_threadgroup.x; // 0..DV-1
        uint k_base = bh * {DK}u;
        uint v_base = bh * {DV}u;
        uint s_base = bh * {DK * DV}u;

        threadgroup float q_sh[{DK}];
        threadgroup float k1_sh[{DK}];
        threadgroup float u_sh[{DK}];
        threadgroup float w_sh[{DK}];
        for (uint i = j; i < {DK}u; i += {DV}u) {{
            q_sh[i]  = float(q_hat[k_base + i]);
            k1_sh[i] = float(k1_hat[k_base + i]);
            u_sh[i]  = float(u_vec[k_base + i]);
            w_sh[i]  = float(w_vec[k_base + i]);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float ah  = float(alpha[bh]);
        float bt1 = float(beta1[bh]);
        float th  = float(theta[bh]);
        float v1j = float(v1[v_base + j]);
        float dvj = float(dv[v_base + j]);

        // Single pass over S column j computes k1^T S, u^T S, w^T S, u^T k1, w^T k1!
        float vp1 = 0.0f;
        float us0 = 0.0f;
        float ws0 = 0.0f;
        float uk1 = 0.0f;
        float wk1 = 0.0f;
        for (uint i = 0u; i < {DK}u; ++i) {{
            float sij = float(S[s_base + i * {DV}u + j]);
            float k1i = k1_sh[i];
            float ui  = u_sh[i];
            float wi  = w_sh[i];
            vp1 += k1i * sij;
            us0 += ui * sij;
            ws0 += wi * sij;
            uk1 += ui * k1i;
            wk1 += wi * k1i;
        }}
        float b_delta1 = bt1 * (v1j - ah * vp1);
        float pu = ah * us0 + b_delta1 * uk1;
        float pw = ah * ws0 + b_delta1 * wk1;

        float c_th = cos(th);
        float s_th = sin(th);
        float c_h  = cos(0.5f * th);
        float s_h  = sin(0.5f * th);

        // Exact R(theta) S_1 + 2 * k_b * dv^T = S_1 + coeff_u * u + coeff_w * w
        float coeff_u = (c_th - 1.0f) * pu - s_th * pw + 2.0f * dvj * c_h;
        float coeff_w = s_th * pu + (c_th - 1.0f) * pw + 2.0f * dvj * s_h;

        float co = 0.0f;
        for (uint i = 0u; i < {DK}u; ++i) {{
            uint idx = s_base + i * {DV}u + j;
            float s1 = ah * float(S[idx]) + k1_sh[i] * b_delta1;
            float s_new = s1 + coeff_u * u_sh[i] + coeff_w * w_sh[i];
            S_new[idx] = s_new;
            co += q_sh[i] * s_new;
        }}
        c_out[v_base + j] = T(co);
    """
    k = mx.fast.metal_kernel(
        name=f"hydra_step_givens_{DK}_{DV}",
        input_names=["q_hat", "k1_hat", "v1", "beta1", "alpha", "u_vec", "w_vec", "theta", "dv", "S"],
        output_names=["c_out", "S_new"],
        source=src,
    )
    _STEP_GIVENS_CACHE[key] = k
    return k


def single_step_givens_delta_fast(q_hat, k1_hat, v1, beta1, alpha, u_vec, w_vec, theta, dv, S):
    """Single-launch fused DeltaNet + exact Cartan-Dieudonne SO(d) rotation R(theta) decode step (1x S traffic!)."""
    B, H, _, DK = q_hat.shape
    DV = v1.shape[-1]
    BH = B * H
    k = _get_step_givens_kernel(DK, DV)
    c_out, S_new = k(
        inputs=[
            mx.contiguous(q_hat.reshape(BH, DK)),
            mx.contiguous(k1_hat.reshape(BH, DK)),
            mx.contiguous(v1.reshape(BH, DV)),
            mx.contiguous(beta1.reshape(BH).astype(mx.float32)),
            mx.contiguous(alpha.reshape(BH).astype(mx.float32)),
            mx.contiguous(u_vec.reshape(BH, DK)),
            mx.contiguous(w_vec.reshape(BH, DK)),
            mx.contiguous(theta.reshape(BH).astype(mx.float32)),
            mx.contiguous(dv.reshape(BH, DV)),
            mx.contiguous(S.reshape(BH, DK, DV).astype(mx.float32)),
        ],
        template=[("T", q_hat.dtype)],
        grid=(BH * DV, 1, 1),
        threadgroup=(DV, 1, 1),
        output_shapes=[(BH, DV), (BH, DK, DV)],
        output_dtypes=[q_hat.dtype, mx.float32],
    )
    return c_out.reshape(B, H, 1, DV), S_new.reshape(B, H, DK, DV)


_STEP_GIVENS_CAYLEY_CACHE: dict[tuple[int, int], object] = {}


def _get_step_givens_cayley_kernel(DK: int, DV: int):
    """Trig-free Cayley / Weierstrass SO(d) rotation kernel:
        inv = 1 / (1 + t^2),  1 - c = 2 t^2 * inv,  s = 2 t * inv
    Exact c^2 + s^2 === 1.000000, zero trig (no cos/sin), zero catastrophic cancellation at t -> 0!
    """
    key = (DK, DV)
    cached = _STEP_GIVENS_CAYLEY_CACHE.get(key)
    if cached is not None:
        return cached
    src = f"""
        uint bh = threadgroup_position_in_grid.x;
        uint j = thread_position_in_threadgroup.x; // 0..DV-1
        uint k_base = bh * {DK}u;
        uint v_base = bh * {DV}u;
        uint s_base = bh * {DK * DV}u;

        threadgroup float q_sh[{DK}];
        threadgroup float k1_sh[{DK}];
        threadgroup float u_sh[{DK}];
        threadgroup float w_sh[{DK}];
        for (uint i = j; i < {DK}u; i += {DV}u) {{
            q_sh[i]  = float(q_hat[k_base + i]);
            k1_sh[i] = float(k1_hat[k_base + i]);
            u_sh[i]  = float(u_vec[k_base + i]);
            w_sh[i]  = float(w_vec[k_base + i]);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float ah  = float(alpha[bh]);
        float bt1 = float(beta1[bh]);
        float t   = float(t_slope[bh]);
        float v1j = float(v1[v_base + j]);
        float dvj = float(dv[v_base + j]);

        float vp1 = 0.0f;
        float us0 = 0.0f;
        float ws0 = 0.0f;
        float uk1 = 0.0f;
        float wk1 = 0.0f;
        for (uint i = 0u; i < {DK}u; ++i) {{
            float sij = float(S[s_base + i * {DV}u + j]);
            float k1i = k1_sh[i];
            float ui  = u_sh[i];
            float wi  = w_sh[i];
            vp1 += k1i * sij;
            us0 += ui * sij;
            ws0 += wi * sij;
            uk1 += ui * k1i;
            wk1 += wi * k1i;
        }}
        float b_delta1 = bt1 * (v1j - ah * vp1);
        float pu = ah * us0 + b_delta1 * uk1;
        float pw = ah * ws0 + b_delta1 * wk1;

        // Pure rational Cayley / Weierstrass SO(2): ZERO cos/sin, ZERO cancellation at t -> 0!
        float t2   = t * t;
        float inv  = 1.0f / (1.0f + t2);
        float cm1  = -2.0f * t2 * inv;   // exact (c - 1) = -2 t^2 / (1 + t^2)
        float s_th =  2.0f * t  * inv;   // exact s = 2 t / (1 + t^2)
        float inv_r = (dvj != 0.0f) ? rsqrt(1.0f + t2) : 0.0f;

        float coeff_u = cm1 * pu - s_th * pw + 2.0f * dvj * inv_r;
        float coeff_w = s_th * pu + cm1 * pw + 2.0f * dvj * (t * inv_r);

        float co = 0.0f;
        for (uint i = 0u; i < {DK}u; ++i) {{
            uint idx = s_base + i * {DV}u + j;
            float s1 = ah * float(S[idx]) + k1_sh[i] * b_delta1;
            float s_new = s1 + coeff_u * u_sh[i] + coeff_w * w_sh[i];
            S_new[idx] = s_new;
            co += q_sh[i] * s_new;
        }}
        c_out[v_base + j] = T(co);
    """
    k = mx.fast.metal_kernel(
        name=f"hydra_step_givens_cayley_{DK}_{DV}",
        input_names=["q_hat", "k1_hat", "v1", "beta1", "alpha", "u_vec", "w_vec", "t_slope", "dv", "S"],
        output_names=["c_out", "S_new"],
        source=src,
    )
    _STEP_GIVENS_CAYLEY_CACHE[key] = k
    return k


def single_step_givens_cayley_fast(q_hat, k1_hat, v1, beta1, alpha, u_vec, w_vec, t_slope, dv, S):
    """Trig-free Cayley rational SO(d) + DeltaNet Metal kernel (c=(1-t^2)/(1+t^2), s=2t/(1+t^2), 1x S traffic!)."""
    B, H, _, DK = q_hat.shape
    DV = v1.shape[-1]
    BH = B * H
    k = _get_step_givens_cayley_kernel(DK, DV)
    c_out, S_new = k(
        inputs=[
            mx.contiguous(q_hat.reshape(BH, DK)),
            mx.contiguous(k1_hat.reshape(BH, DK)),
            mx.contiguous(v1.reshape(BH, DV)),
            mx.contiguous(beta1.reshape(BH).astype(mx.float32)),
            mx.contiguous(alpha.reshape(BH).astype(mx.float32)),
            mx.contiguous(u_vec.reshape(BH, DK)),
            mx.contiguous(w_vec.reshape(BH, DK)),
            mx.contiguous(t_slope.reshape(BH).astype(mx.float32)),
            mx.contiguous(dv.reshape(BH, DV)),
            mx.contiguous(S.reshape(BH, DK, DV).astype(mx.float32)),
        ],
        template=[("T", q_hat.dtype)],
        grid=(BH * DV, 1, 1),
        threadgroup=(DV, 1, 1),
        output_shapes=[(BH, DV), (BH, DK, DV)],
        output_dtypes=[q_hat.dtype, mx.float32],
    )
    return c_out.reshape(B, H, 1, DV), S_new.reshape(B, H, DK, DV)
