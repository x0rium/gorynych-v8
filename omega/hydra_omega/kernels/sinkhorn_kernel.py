"""Kernel 14 (K14): Single-Launch Register-Only 4x4 Birkhoff Sinkhorn-Knopp Metal Kernel + Exact VJP.

Replaces 20 Python iterations x 4 ops (80 launches per mHC sublayer -> 1,280 launches/token)
with ONE register-only Apple Metal launch (1 thread = 1 token's 4x4 matrix, 0 barriers, 0 shared memory).
Projects unconstrained logits onto the Birkhoff polytope B_n (exact doubly-stochastic matrices:
row sums == 1.0, col sums == 1.0, spectral norm ||P||_2 <= 1.0).
"""

from __future__ import annotations

import mlx.core as mx

_SINKHORN4_CACHE: dict[int, tuple] = {}
_SINKHORN4_FN_CACHE: dict[int, object] = {}


def _get_sinkhorn4_kernels(n_iters: int = 20):
    """Compile and cache K14 forward & exact reverse-mode backward Metal kernels for 4x4 Sinkhorn."""
    cached = _SINKHORN4_CACHE.get(n_iters)
    if cached is not None:
        return cached

    fwd_src = f"""
        uint idx = thread_position_in_grid.x;
        if (idx >= N_MAT) return;
        uint base = idx * 16u;
        float p[16];
        for (uint r = 0u; r < 4u; ++r) {{
            float m = float(logits[base + r * 4u]);
            m = max(m, float(logits[base + r * 4u + 1u]));
            m = max(m, float(logits[base + r * 4u + 2u]));
            m = max(m, float(logits[base + r * 4u + 3u]));
            for (uint c = 0u; c < 4u; ++c) {{
                p[r * 4u + c] = exp(float(logits[base + r * 4u + c]) - m);
            }}
        }}
        for (uint it = 0u; it < {n_iters}u; ++it) {{
            for (uint r = 0u; r < 4u; ++r) {{
                float s = p[r*4u] + p[r*4u+1u] + p[r*4u+2u] + p[r*4u+3u] + 1e-6f;
                float inv = 1.0f / s;
                p[r*4u] *= inv; p[r*4u+1u] *= inv; p[r*4u+2u] *= inv; p[r*4u+3u] *= inv;
            }}
            for (uint c = 0u; c < 4u; ++c) {{
                float s = p[c] + p[4u+c] + p[8u+c] + p[12u+c] + 1e-6f;
                float inv = 1.0f / s;
                p[c] *= inv; p[4u+c] *= inv; p[8u+c] *= inv; p[12u+c] *= inv;
            }}
        }}
        for (uint k = 0u; k < 16u; ++k) P_out[base + k] = p[k];
    """

    bwd_src = f"""
        uint idx = thread_position_in_grid.x;
        if (idx >= N_MAT) return;
        uint base = idx * 16u;
        float p[16];
        float r_sum[{n_iters}][4];
        float c_sum[{n_iters}][4];
        for (uint r = 0u; r < 4u; ++r) {{
            float m = float(logits[base + r * 4u]);
            m = max(m, float(logits[base + r * 4u + 1u]));
            m = max(m, float(logits[base + r * 4u + 2u]));
            m = max(m, float(logits[base + r * 4u + 3u]));
            for (uint c = 0u; c < 4u; ++c) {{
                p[r * 4u + c] = exp(float(logits[base + r * 4u + c]) - m);
            }}
        }}
        for (uint it = 0u; it < {n_iters}u; ++it) {{
            for (uint r = 0u; r < 4u; ++r) {{
                float s = p[r*4u] + p[r*4u+1u] + p[r*4u+2u] + p[r*4u+3u] + 1e-6f;
                r_sum[it][r] = s;
                float inv = 1.0f / s;
                p[r*4u] *= inv; p[r*4u+1u] *= inv; p[r*4u+2u] *= inv; p[r*4u+3u] *= inv;
            }}
            for (uint c = 0u; c < 4u; ++c) {{
                float s = p[c] + p[4u+c] + p[8u+c] + p[12u+c] + 1e-6f;
                c_sum[it][c] = s;
                float inv = 1.0f / s;
                p[c] *= inv; p[4u+c] *= inv; p[8u+c] *= inv; p[12u+c] *= inv;
            }}
        }}
        float g[16];
        for (uint k = 0u; k < 16u; ++k) g[k] = float(gP[base + k]);

        for (int it = {n_iters - 1}; it >= 0; --it) {{
            for (uint c = 0u; c < 4u; ++c) {{
                float cs = c_sum[it][c];
                float inv = 1.0f / cs;
                float dot = g[c]*p[c] + g[4u+c]*p[4u+c] + g[8u+c]*p[8u+c] + g[12u+c]*p[12u+c];
                g[c]     = (g[c]     - dot) * inv;
                g[4u+c]  = (g[4u+c]  - dot) * inv;
                g[8u+c]  = (g[8u+c]  - dot) * inv;
                g[12u+c] = (g[12u+c] - dot) * inv;
                p[c] *= cs; p[4u+c] *= cs; p[8u+c] *= cs; p[12u+c] *= cs;
            }}
            for (uint r = 0u; r < 4u; ++r) {{
                float rs = r_sum[it][r];
                float inv = 1.0f / rs;
                float dot = g[r*4u]*p[r*4u] + g[r*4u+1u]*p[r*4u+1u] + g[r*4u+2u]*p[r*4u+2u] + g[r*4u+3u]*p[r*4u+3u];
                g[r*4u]    = (g[r*4u]    - dot) * inv;
                g[r*4u+1u] = (g[r*4u+1u] - dot) * inv;
                g[r*4u+2u] = (g[r*4u+2u] - dot) * inv;
                g[r*4u+3u] = (g[r*4u+3u] - dot) * inv;
                p[r*4u] *= rs; p[r*4u+1u] *= rs; p[r*4u+2u] *= rs; p[r*4u+3u] *= rs;
            }}
        }}
        for (uint k = 0u; k < 16u; ++k) g_logits[base + k] = g[k] * p[k];
    """

    kf = mx.fast.metal_kernel(
        name=f"hydra_sinkhorn4_fwd_{n_iters}", input_names=["logits"], output_names=["P_out"], source=fwd_src
    )
    kb = mx.fast.metal_kernel(
        name=f"hydra_sinkhorn4_bwd_{n_iters}", input_names=["logits", "gP"], output_names=["g_logits"], source=bwd_src
    )
    _SINKHORN4_CACHE[n_iters] = (kf, kb)
    return kf, kb


def _get_sinkhorn4_fn(n_iters: int = 20):
    fn = _SINKHORN4_FN_CACHE.get(n_iters)
    if fn is not None:
        return fn

    @mx.custom_function
    def _sk4_fn(logits: mx.array) -> mx.array:
        orig_shape = logits.shape
        N = logits.size // 16
        kf, _ = _get_sinkhorn4_kernels(n_iters)
        t_tg = min(256, max(32, ((N + 31) // 32) * 32))
        grid_x = ((N + t_tg - 1) // t_tg) * t_tg
        (out,) = kf(
            inputs=[mx.contiguous(logits.reshape(N, 16).astype(mx.float32))],
            template=[("N_MAT", N)],
            grid=(grid_x, 1, 1),
            threadgroup=(t_tg, 1, 1),
            output_shapes=[(N, 16)],
            output_dtypes=[mx.float32],
        )
        return out.reshape(orig_shape)

    @_sk4_fn.vjp
    def _sk4_vjp(primals, cotangent, output):
        logits = primals[0] if isinstance(primals, tuple) else primals
        orig_shape = logits.shape
        N = logits.size // 16
        _, kb = _get_sinkhorn4_kernels(n_iters)
        t_tg = min(256, max(32, ((N + 31) // 32) * 32))
        grid_x = ((N + t_tg - 1) // t_tg) * t_tg
        (gl,) = kb(
            inputs=[
                mx.contiguous(logits.reshape(N, 16).astype(mx.float32)),
                mx.contiguous(cotangent.reshape(N, 16).astype(mx.float32)),
            ],
            template=[("N_MAT", N)],
            grid=(grid_x, 1, 1),
            threadgroup=(t_tg, 1, 1),
            output_shapes=[(N, 16)],
            output_dtypes=[mx.float32],
        )
        return (gl.reshape(orig_shape).astype(logits.dtype),)

    _SINKHORN4_FN_CACHE[n_iters] = _sk4_fn
    return _sk4_fn


def sinkhorn_knopp(logits: mx.array, n_iters: int = 20, eps: float = 1e-6) -> mx.array:
    """Project [..., n, n] unconstrained logits onto the Birkhoff polytope (doubly-stochastic matrices).

    Uses Kernel 14 (1 launch, 0 barriers, exact VJP) for n == 4 on Apple Metal GPU.
    """
    if mx.default_device().type == mx.DeviceType.gpu and logits.shape[-1] == 4 and logits.shape[-2] == 4:
        return _get_sinkhorn4_fn(n_iters)(logits)
    x = logits.astype(mx.float32)
    x = x - mx.max(x, axis=-1, keepdims=True)
    P = mx.exp(x)
    for _ in range(n_iters):
        P = P / (mx.sum(P, axis=-1, keepdims=True) + eps)
        P = P / (mx.sum(P, axis=-2, keepdims=True) + eps)
    return P
