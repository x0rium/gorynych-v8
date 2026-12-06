"""Kernel 15 (K15): Native Apple Metal O(L)-Memory Flash-TopK Attention (FWD + O(L*K*D) BWD).

Ported & extended from `exp-pade/metal_topk.py` into native MLX with GQA (`H // H_kv`) support:
  - ZERO `[B, H, L, L]` score matrix EVER allocated in memory!
  - Forward:  Threadgroup SRAM-tiled `Q @ K^T` (`BQ=32 x BK=32`) + inline `rel_bias` +
              inline `-rec_slope * log1p(qi - kj)` + causal masking + register min-heap
              Exact Top-K Softmax (`K <= 16`, all `L - K` distractors === exact `0.000000`!) +
              sparse `O(L * K * D)` Value gather directly into `Out`.
  - Backward: STRICTLY `O(L * K * D)` FLOPs and `O(L)` memory via Metal 3 `atomic<float>` +
              SIMDgroup `simd_sum` reductions — exact gradients for ALL 6 inputs
              `(dQ, dK, dV, d_scale, d_rel_bias, d_rec_slope)`!
"""

from __future__ import annotations

import mlx.core as mx

_FLASH_TOPK_KERNEL_CACHE: dict[tuple[int, int, int, int, int], tuple] = {}
_FLASH_TOPK_FN_CACHE: dict[tuple[int, int, int, int, int], object] = {}
_FLASH_TOPK_CACHED_KERNEL_CACHE: dict[tuple[int, int, int, int, int, str], object] = {}
_FLASH_TOPK_SPLITK_KERNEL_CACHE: dict[tuple[int, int, int, int, int, str], tuple] = {}


def _use_metal() -> bool:
    return mx.default_device().type == mx.DeviceType.gpu


def can_use_flash_topk(L: int, D_qk: int, D_v: int, top_k: int) -> bool:
    return _use_metal() and L >= 1 and 1 <= top_k <= 16 and 1 <= D_qk <= 64 and 1 <= D_v <= 64


def _get_flash_topk_kernels(D_qk: int, D_v: int, K_top: int, R: int, N_REP: int):
    key = (D_qk, D_v, K_top, R, N_REP)
    cached = _FLASH_TOPK_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached

    rel_stride = 2 * R + 1
    fwd_src = f"""
        const int lid = (int)thread_position_in_threadgroup.x;
        const int gid = (int)threadgroup_position_in_grid.x;
        const int n_qt = (L + 31) / 32;
        const int bh = gid / n_qt;
        const int qt = gid % n_qt;
        const int b  = bh / H;
        const int h  = bh % H;
        const int h_kv = h / {N_REP};
        const int bh_kv = b * H_KV + h_kv;
        const int qi = qt * 32 + lid;
        const bool active = (qi < L);

        const float sc_h  = scale[h];
        const float rec_h = rec_slope[h];
        const int rel_h_off = h * {rel_stride};

        float q_reg[{D_qk}];
        if (active) {{
            const int q_base = (bh * L + qi) * {D_qk};
            for (int d = 0; d < {D_qk}; ++d) {{
                q_reg[d] = Q[q_base + d] * sc_h;
            }}
        }}

        float vals[{K_top}];
        int   idxs[{K_top}];
        for (int k = 0; k < {K_top}; ++k) {{
            vals[k] = -1e20f;
            idxs[k] = -1;
        }}
        int   min_pos = 0;
        float min_val = -1e20f;

        const int max_j_tile = min(L - 1, qt * 32 + 31);
        const int n_kt = (max_j_tile + 32) / 32;
        const int k_bh_base = bh_kv * L * {D_qk};

        threadgroup float K_sh[32][{D_qk}];

        for (int kt = 0; kt < n_kt; ++kt) {{
            const int kj_load = kt * 32 + lid;
            if (kj_load < L) {{
                const int k_off = k_bh_base + kj_load * {D_qk};
                for (int d = 0; d < {D_qk}; ++d) {{
                    K_sh[lid][d] = K_mat[k_off + d];
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active) {{
                const int tile_base = kt * 32;
                const int t_lim = min(32, (qi + 1) - tile_base);
                for (int t = 0; t < t_lim; ++t) {{
                    const int kj = tile_base + t;
                    float s = 0.0f;
                    for (int d = 0; d < {D_qk}; ++d) {{
                        s += q_reg[d] * K_sh[t][d];
                    }}
                    const int diff = kj - qi;
                    const int r_idx = clamp(diff, -{R}, {R}) + {R};
                    s += rel_bias[rel_h_off + r_idx];
                    if (qi > kj) {{
                        s -= rec_h * log(1.0f + float(qi - kj));
                    }}
                    if (s > min_val) {{
                        vals[min_pos] = s;
                        idxs[min_pos] = kj;
                        min_pos = 0;
                        min_val = vals[0];
                        for (int k = 1; k < {K_top}; ++k) {{
                            if (vals[k] < min_val) {{
                                min_val = vals[k];
                                min_pos = k;
                            }}
                        }}
                    }}
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        if (!active) return;

        float mx_v = -1e20f;
        for (int k = 0; k < {K_top}; ++k) {{
            if (idxs[k] >= 0) mx_v = max(mx_v, vals[k]);
        }}
        float sum_e = 0.0f;
        for (int k = 0; k < {K_top}; ++k) {{
            if (idxs[k] >= 0) {{
                vals[k] = exp(vals[k] - mx_v);
                sum_e += vals[k];
            }} else {{
                vals[k] = 0.0f;
            }}
        }}
        const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        const int w_base = (bh * L + qi) * {K_top};
        for (int k = 0; k < {K_top}; ++k) {{
            vals[k] *= inv_sum;
            top_w[w_base + k] = vals[k];
            top_i[w_base + k] = idxs[k];
        }}

        const int o_base = (bh * L + qi) * {D_v};
        const int v_bh_base = bh_kv * L * {D_v};
        for (int d = 0; d < {D_v}; ++d) {{
            float acc = 0.0f;
            for (int k = 0; k < {K_top}; ++k) {{
                int kj = idxs[k];
                if (kj >= 0) {{
                    acc += vals[k] * V[v_bh_base + kj * {D_v} + d];
                }}
            }}
            Out[o_base + d] = acc;
        }}
    """

    bwd_src = f"""
        const int lid = (int)thread_position_in_threadgroup.x;
        const int gid = (int)threadgroup_position_in_grid.x;
        const int n_qt = (L + 31) / 32;
        const int bh = gid / n_qt;
        const int qt = gid % n_qt;
        const int b  = bh / H;
        const int h  = bh % H;
        const int h_kv = h / {N_REP};
        const int bh_kv = b * H_KV + h_kv;
        const int qi = qt * 32 + lid;
        const bool active = (qi < L);

        float d_sc_loc = 0.0f;
        float d_rec_loc = 0.0f;

        if (active) {{
            const int row = bh * L + qi;
            const int w_base = row * {K_top};
            const int q_base = row * {D_qk};
            const int o_base = row * {D_v};
            const int k_bh_base = bh_kv * L * {D_qk};
            const int v_bh_base = bh_kv * L * {D_v};
            const float sc_h = scale[h];
            const int rel_h_off = h * {rel_stride};

            float q_reg[{D_qk}];
            float dq_reg[{D_qk}];
            for (int d = 0; d < {D_qk}; ++d) {{
                q_reg[d] = Q[q_base + d];
                dq_reg[d] = 0.0f;
            }}
            float do_reg[{D_v}];
            for (int d = 0; d < {D_v}; ++d) {{
                do_reg[d] = dOut[o_base + d];
            }}

            float dw[{K_top}];
            float tw[{K_top}];
            int   ti[{K_top}];
            float dot_w_dw = 0.0f;
            for (int m = 0; m < {K_top}; ++m) {{
                int kj = top_i[w_base + m];
                float w = top_w[w_base + m];
                ti[m] = kj;
                tw[m] = w;
                if (kj >= 0) {{
                    int v_off = v_bh_base + kj * {D_v};
                    float acc = 0.0f;
                    for (int d = 0; d < {D_v}; ++d) {{
                        acc += do_reg[d] * V[v_off + d];
                    }}
                    dw[m] = acc;
                    dot_w_dw += w * acc;
                }} else {{
                    dw[m] = 0.0f;
                }}
            }}

            for (int m = 0; m < {K_top}; ++m) {{
                int kj = ti[m];
                if (kj < 0) continue;
                float w = tw[m];
                float ds = w * (dw[m] - dot_w_dw);
                float ds_sc = ds * sc_h;

                if (w != 0.0f) {{
                    int v_off = v_bh_base + kj * {D_v};
                    for (int d = 0; d < {D_v}; ++d) {{
                        atomic_fetch_add_explicit(&dV[v_off + d], w * do_reg[d], memory_order_relaxed);
                    }}
                }}

                int k_off = k_bh_base + kj * {D_qk};
                float qk_dot = 0.0f;
                for (int d = 0; d < {D_qk}; ++d) {{
                    float kv = K_mat[k_off + d];
                    qk_dot += q_reg[d] * kv;
                    dq_reg[d] += ds_sc * kv;
                    atomic_fetch_add_explicit(&dK[k_off + d], ds_sc * q_reg[d], memory_order_relaxed);
                }}
                d_sc_loc += ds * qk_dot;

                int r_idx = clamp(kj - qi, -{R}, {R}) + {R};
                atomic_fetch_add_explicit(&d_rel[rel_h_off + r_idx], ds, memory_order_relaxed);

                if (qi > kj) {{
                    d_rec_loc -= ds * log(1.0f + float(qi - kj));
                }}
            }}

            for (int d = 0; d < {D_qk}; ++d) {{
                atomic_store_explicit(&dQ[q_base + d], dq_reg[d], memory_order_relaxed);
            }}
        }}

        float sc_sum = simd_sum(d_sc_loc);
        float rec_sum = simd_sum(d_rec_loc);
        if (lid == 0) {{
            atomic_fetch_add_explicit(&d_scale[h], sc_sum, memory_order_relaxed);
            atomic_fetch_add_explicit(&d_rec[h], rec_sum, memory_order_relaxed);
        }}
    """

    kf = mx.fast.metal_kernel(
        name=f"hydra_flash_topk_fwd_{D_qk}_{D_v}_{K_top}_{R}_{N_REP}",
        input_names=["Q", "K_mat", "V", "scale", "rel_bias", "rec_slope"],
        output_names=["Out", "top_w", "top_i"],
        source=fwd_src,
    )
    kb = mx.fast.metal_kernel(
        name=f"hydra_flash_topk_bwd_{D_qk}_{D_v}_{K_top}_{R}_{N_REP}",
        input_names=["dOut", "Q", "K_mat", "V", "top_w", "top_i", "scale"],
        output_names=["dQ", "dK", "dV", "d_scale", "d_rel", "d_rec"],
        source=bwd_src,
        atomic_outputs=True,
    )
    _FLASH_TOPK_KERNEL_CACHE[key] = (kf, kb)
    return kf, kb


def _get_flash_topk_fn(D_qk: int, D_v: int, K_top: int, R: int, N_REP: int):
    key = (D_qk, D_v, K_top, R, N_REP)
    fn = _FLASH_TOPK_FN_CACHE.get(key)
    if fn is not None:
        return fn

    @mx.custom_function
    def _ftk_fn(q: mx.array, k: mx.array, v: mx.array, scale: mx.array, rel_bias: mx.array, rec_slope: mx.array):
        B, H, L, _ = q.shape
        H_kv = k.shape[1]
        BH = B * H
        n_qt = (L + 31) // 32
        kf, _ = _get_flash_topk_kernels(D_qk, D_v, K_top, R, N_REP)
        out, top_w, top_i = kf(
            inputs=[
                mx.contiguous(q.reshape(BH, L, D_qk).astype(mx.float32)),
                mx.contiguous(k.reshape(B * H_kv, L, D_qk).astype(mx.float32)),
                mx.contiguous(v.reshape(B * H_kv, L, D_v).astype(mx.float32)),
                mx.contiguous(scale.reshape(H).astype(mx.float32)),
                mx.contiguous(rel_bias.reshape(H, 2 * R + 1).astype(mx.float32)),
                mx.contiguous(rec_slope.reshape(H).astype(mx.float32)),
            ],
            template=[("H", H), ("H_KV", H_kv), ("L", L)],
            grid=(BH * n_qt * 32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(BH, L, D_v), (BH, L, K_top), (BH, L, K_top)],
            output_dtypes=[mx.float32, mx.float32, mx.int32],
        )
        return out.reshape(B, H, L, D_v).astype(q.dtype), top_w, top_i

    @_ftk_fn.vjp
    def _ftk_vjp(primals, cotangents, outputs):
        q, k, v, scale, rel_bias, rec_slope = primals
        dOut = cotangents[0]
        _, top_w, top_i = outputs
        B, H, L, _ = q.shape
        H_kv = k.shape[1]
        BH = B * H
        n_qt = (L + 31) // 32
        _, kb = _get_flash_topk_kernels(D_qk, D_v, K_top, R, N_REP)
        dQ, dK, dV, d_scale, d_rel, d_rec = kb(
            inputs=[
                mx.contiguous(dOut.reshape(BH, L, D_v).astype(mx.float32)),
                mx.contiguous(q.reshape(BH, L, D_qk).astype(mx.float32)),
                mx.contiguous(k.reshape(B * H_kv, L, D_qk).astype(mx.float32)),
                mx.contiguous(v.reshape(B * H_kv, L, D_v).astype(mx.float32)),
                mx.contiguous(top_w),
                mx.contiguous(top_i),
                mx.contiguous(scale.reshape(H).astype(mx.float32)),
            ],
            template=[("H", H), ("H_KV", H_kv), ("L", L)],
            grid=(BH * n_qt * 32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[
                (BH, L, D_qk),
                (B * H_kv, L, D_qk),
                (B * H_kv, L, D_v),
                (H,),
                (H, 2 * R + 1),
                (H,),
            ],
            output_dtypes=[mx.float32] * 6,
            init_value=0,
        )
        return (
            dQ.reshape(B, H, L, D_qk).astype(q.dtype),
            dK.reshape(B, H_kv, L, D_qk).astype(k.dtype),
            dV.reshape(B, H_kv, L, D_v).astype(v.dtype),
            d_scale.reshape(scale.shape).astype(scale.dtype),
            d_rel.reshape(rel_bias.shape).astype(rel_bias.dtype),
            d_rec.reshape(rec_slope.shape).astype(rec_slope.dtype),
        )

    _FLASH_TOPK_FN_CACHE[key] = _ftk_fn
    return _ftk_fn


def flash_topk_causal_reference(
    q: mx.array,          # [B, H, Lq, D_qk]
    k: mx.array,          # [B, H_kv, Lk, D_qk]
    v: mx.array,          # [B, H_kv, Lk, D_v]
    scale: mx.array,      # [H]
    rel_bias: mx.array,   # [H, 2*R + 1]
    rec_slope: mx.array,  # [H]
    top_k: int = 16,
    q_offset: int = 0,
) -> mx.array:
    """Exact reference causal Top-K Softmax Attention (also used for T=1 / chunked streaming decode!)."""
    B, H, Lq, D_qk = q.shape
    H_kv, Lk, D_v = k.shape[1], k.shape[2], v.shape[3]
    n_rep = H // H_kv
    R = (rel_bias.shape[1] - 1) // 2

    qf = q.astype(mx.float32)
    kf = k.astype(mx.float32)
    vf = v.astype(mx.float32)
    if n_rep > 1:
        kf = mx.repeat(kf, n_rep, axis=1)
        vf = mx.repeat(vf, n_rep, axis=1)

    if Lq == 1:
        # Exact FP32 dot product at T=1 decode (matches K15 Metal FMA to 1e-7, zero TF32 tie-break drift!)
        sc = mx.sum(qf * kf, axis=-1, keepdims=False)[:, :, None, :] * scale.astype(mx.float32)[None, :, None, None]
    else:
        sc = (qf @ mx.swapaxes(kf, -1, -2)) * scale.astype(mx.float32)[None, :, None, None]  # [B, H, Lq, Lk]
    qi = mx.arange(Lq, dtype=mx.int32)[:, None] + int(q_offset)
    kj = mx.arange(Lk, dtype=mx.int32)[None, :]
    diff = kj - qi  # [Lq, Lk]
    r_idx = mx.clip(diff, -R, R) + R  # [Lq, Lk]
    # rel_bias: [H, 2R+1] -> gather [H, Lq, Lk]
    rb = rel_bias.astype(mx.float32)[:, r_idx]  # [H, Lq, Lk]
    sc = sc + rb[None, ...]
    dist = mx.maximum(qi - kj, 0).astype(mx.float32)
    sc = sc - rec_slope.astype(mx.float32)[None, :, None, None] * mx.log1p(dist)[None, None, :, :]

    valid = kj <= qi
    sc = mx.where(valid[None, None, :, :], sc, mx.array(-1e20, dtype=mx.float32))

    k_eff = min(top_k, Lk)
    if k_eff < Lk:
        # Exact Top-K indices along Lk (negated argpartition + gather)
        top_idx = mx.stop_gradient(mx.argpartition(-sc, kth=k_eff - 1, axis=-1)[..., :k_eff])  # [B, H, Lq, k_eff]
        top_sc = mx.take_along_axis(sc, top_idx, axis=-1)
        top_w = mx.softmax(top_sc, axis=-1)
        # Gather V at top_idx: [B, H, Lq, k_eff, D_v]
        # Efficient batched gather via flattened index on [B*H, Lk, D_v]
        BH = B * H
        v_flat = vf.reshape(BH, Lk, D_v)
        idx_flat = top_idx.reshape(BH, Lq * k_eff)
        v_g = mx.take_along_axis(v_flat[:, :, :], idx_flat[:, :, None], axis=1).reshape(B, H, Lq, k_eff, D_v)
        out = mx.sum(top_w[..., None] * v_g, axis=-2)
    else:
        w = mx.softmax(sc, axis=-1)
        out = w @ vf
    return out.astype(q.dtype)


def _get_flash_topk_cached_kernel(D_qk: int, D_v: int, K_top: int, R: int, N_REP: int, dtype_tag: str = "f32"):
    """Native Metal O(1)-SRAM Flash-TopK forward kernel for cached streaming prefill & decode (zero FP32 KV copy!)."""
    key = (D_qk, D_v, K_top, R, N_REP, dtype_tag)
    cached = _FLASH_TOPK_CACHED_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached

    rel_stride = 2 * R + 1
    src = f"""
        const int LQ    = dims[0];
        const int LK    = dims[1];
        const int Q_OFF = dims[2];
        const int H     = dims[3];
        const int H_KV  = dims[4];
        const int K_STR = dims[5];
        const int lid = (int)thread_position_in_threadgroup.x;
        const int gid = (int)threadgroup_position_in_grid.x;
        const int n_qt = (LQ + 31) / 32;
        const int bh = gid / n_qt;
        const int qt = gid % n_qt;
        const int b  = bh / H;
        const int h  = bh % H;
        const int h_kv = h / {N_REP};
        const int bh_kv = b * H_KV + h_kv;
        const int qi_loc = qt * 32 + lid;
        const bool active = (qi_loc < LQ);
        const int qi_abs = Q_OFF + qi_loc;

        const float sc_h  = scale[h];
        const float rec_h = rec_slope[h];
        const int rel_h_off = h * {rel_stride};

        float q_reg[{D_qk}];
        if (active) {{
            const int q_base = (bh * LQ + qi_loc) * {D_qk};
            for (int d = 0; d < {D_qk}; ++d) {{
                q_reg[d] = float(Q[q_base + d]) * sc_h;
            }}
        }}

        float vals[{K_top}];
        int   idxs[{K_top}];
        for (int k = 0; k < {K_top}; ++k) {{
            vals[k] = -1e20f;
            idxs[k] = -1;
        }}
        int   min_pos = 0;
        float min_val = -1e20f;

        const int max_j_tile = min(LK - 1, Q_OFF + qt * 32 + 31);
        const int n_kt = (max_j_tile >= 0) ? ((max_j_tile + 32) / 32) : 0;
        const int k_bh_base = bh_kv * K_STR * {D_qk};

        threadgroup float K_sh[32][{D_qk}];

        for (int kt = 0; kt < n_kt; ++kt) {{
            const int kj_load = kt * 32 + lid;
            if (kj_load < LK) {{
                const int k_off = k_bh_base + kj_load * {D_qk};
                for (int d = 0; d < {D_qk}; ++d) {{
                    K_sh[lid][d] = float(K_mat[k_off + d]);
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active) {{
                const int tile_base = kt * 32;
                const int t_lim = min(32, min(LK, qi_abs + 1) - tile_base);
                for (int t = 0; t < t_lim; ++t) {{
                    const int kj = tile_base + t;
                    float s = 0.0f;
                    for (int d = 0; d < {D_qk}; ++d) {{
                        s += q_reg[d] * K_sh[t][d];
                    }}
                    const int diff = kj - qi_abs;
                    const int r_idx = clamp(diff, -{R}, {R}) + {R};
                    s += rel_bias[rel_h_off + r_idx];
                    if (qi_abs > kj) {{
                        s -= rec_h * log(1.0f + float(qi_abs - kj));
                    }}
                    if (s > min_val) {{
                        vals[min_pos] = s;
                        idxs[min_pos] = kj;
                        min_pos = 0;
                        min_val = vals[0];
                        for (int k = 1; k < {K_top}; ++k) {{
                            if (vals[k] < min_val) {{
                                min_val = vals[k];
                                min_pos = k;
                            }}
                        }}
                    }}
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        if (!active) return;

        float mx_v = -1e20f;
        for (int k = 0; k < {K_top}; ++k) {{
            if (idxs[k] >= 0) mx_v = max(mx_v, vals[k]);
        }}
        float sum_e = 0.0f;
        for (int k = 0; k < {K_top}; ++k) {{
            if (idxs[k] >= 0) {{
                vals[k] = exp(vals[k] - mx_v);
                sum_e += vals[k];
            }} else {{
                vals[k] = 0.0f;
            }}
        }}
        const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        for (int k = 0; k < {K_top}; ++k) {{
            vals[k] *= inv_sum;
        }}

        const int o_base = (bh * LQ + qi_loc) * {D_v};
        const int v_bh_base = bh_kv * K_STR * {D_v};
        for (int d = 0; d < {D_v}; ++d) {{
            float acc = 0.0f;
            for (int k = 0; k < {K_top}; ++k) {{
                int kj = idxs[k];
                if (kj >= 0) {{
                    acc += vals[k] * float(V[v_bh_base + kj * {D_v} + d]);
                }}
            }}
            Out[o_base + d] = acc;
        }}
    """
    kern = mx.fast.metal_kernel(
        name=f"k15_flash_topk_cached_{dtype_tag}_d{D_qk}_v{D_v}_k{K_top}_r{R}_g{N_REP}",
        input_names=["Q", "K_mat", "V", "scale", "rel_bias", "rec_slope", "dims"],
        output_names=["Out"],
        source=src,
    )
    _FLASH_TOPK_CACHED_KERNEL_CACHE[key] = kern
    return kern


def _get_flash_topk_splitk_kernels(D_qk: int, D_v: int, K_top: int, R: int, N_REP: int, dtype_tag: str = "bf16"):
    """2-Stage SIMD-Cooperative Split-K Flash-Decoding Metal kernels for Lq==1 long-context (16K..1M+!).

    Stage 1: `BH * N_SPLITS` SIMD-groups (32 threads each) scan `LK` keys in parallel with 100% coalesced
             `D_qk / 32` loads per thread + 1-cycle `simd_sum`, outputting exact per-split Top-K.
    Stage 2: `BH` SIMD-groups merge `N_SPLITS * K_top` candidates into exact global Top-K, compute
             softmax, and gather `V` with coalesced SIMD loads into `Out`.
    """
    key = (D_qk, D_v, K_top, R, N_REP, dtype_tag)
    cached = _FLASH_TOPK_SPLITK_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached

    assert D_qk % 32 == 0 and D_v % 32 == 0
    epq = D_qk // 32
    epv = D_v // 32
    rel_stride = 2 * R + 1

    stage1_src = f"""
        const int LK       = dims[0];
        const int Q_OFF    = dims[1];
        const int H        = dims[2];
        const int H_KV     = dims[3];
        const int K_STR    = dims[4];
        const int N_SPLITS = dims[5];

        const int lid = (int)thread_position_in_threadgroup.x; // 0..31 (1 full SIMD-group)
        const int gid = (int)threadgroup_position_in_grid.x;
        const int bh  = gid / N_SPLITS;
        const int sp  = gid % N_SPLITS;
        const int b   = bh / H;
        const int h   = bh % H;
        const int h_kv = h / {N_REP};
        const int bh_kv = b * H_KV + h_kv;

        const float sc_h  = scale[h];
        const float rec_h = rec_slope[h];
        const int rel_h_off = h * {rel_stride};

        // Load Q coalesced across the 32 SIMD lanes (only {epq} floats per thread!)
        float q_loc[{epq}];
        const int q_base = bh * {D_qk};
        for (int e = 0; e < {epq}; ++e) {{
            q_loc[e] = float(Q[q_base + e * 32 + lid]) * sc_h;
        }}

        const int max_k = min(LK, Q_OFF + 1);
        const int chunk = (max_k + N_SPLITS - 1) / N_SPLITS;
        const int k_start = sp * chunk;
        const int k_end = min(max_k, k_start + chunk);
        const int k_bh_base = bh_kv * K_STR * {D_qk};

        // Only lane 0 maintains the tiny {K_top}-element min-heap; all 32 lanes compute dot product in parallel!
        float vals[{K_top}];
        int   idxs[{K_top}];
        for (int k = 0; k < {K_top}; ++k) {{
            vals[k] = -1e20f;
            idxs[k] = -1;
        }}
        int   min_pos = 0;
        float min_val = -1e20f;

        for (int kj = k_start; kj < k_end; ++kj) {{
            const int k_off = k_bh_base + kj * {D_qk};
            float part = 0.0f;
            for (int e = 0; e < {epq}; ++e) {{
                part += q_loc[e] * float(K_mat[k_off + e * 32 + lid]);
            }}
            float s = simd_sum(part);
            if (lid == 0) {{
                const int diff = kj - Q_OFF;
                const int r_idx = clamp(diff, -{R}, {R}) + {R};
                s += rel_bias[rel_h_off + r_idx];
                if (Q_OFF > kj) {{
                    s -= rec_h * log(1.0f + float(Q_OFF - kj));
                }}
                if (s > min_val) {{
                    vals[min_pos] = s;
                    idxs[min_pos] = kj;
                    min_pos = 0;
                    min_val = vals[0];
                    for (int k = 1; k < {K_top}; ++k) {{
                        if (vals[k] < min_val) {{
                            min_val = vals[k];
                            min_pos = k;
                        }}
                    }}
                }}
            }}
        }}

        if (lid == 0) {{
            const int out_base = (bh * N_SPLITS + sp) * {K_top};
            for (int k = 0; k < {K_top}; ++k) {{
                SplitV[out_base + k] = vals[k];
                SplitI[out_base + k] = idxs[k];
            }}
        }}
    """

    stage2_src = f"""
        const int H        = dims[2];
        const int H_KV     = dims[3];
        const int K_STR    = dims[4];
        const int N_SPLITS = dims[5];

        const int lid = (int)thread_position_in_threadgroup.x; // 0..31
        const int bh  = (int)threadgroup_position_in_grid.x;
        const int b   = bh / H;
        const int h   = bh % H;
        const int h_kv = h / {N_REP};
        const int bh_kv = b * H_KV + h_kv;

        threadgroup float sh_w[{K_top}];
        threadgroup int   sh_i[{K_top}];

        if (lid == 0) {{
            float vals[{K_top}];
            int   idxs[{K_top}];
            for (int k = 0; k < {K_top}; ++k) {{
                vals[k] = -1e20f;
                idxs[k] = -1;
            }}
            int   min_pos = 0;
            float min_val = -1e20f;

            const int n_cand = N_SPLITS * {K_top};
            const int base = bh * n_cand;
            for (int c = 0; c < n_cand; ++c) {{
                int kj = SplitI[base + c];
                if (kj >= 0) {{
                    float s = SplitV[base + c];
                    if (s > min_val) {{
                        vals[min_pos] = s;
                        idxs[min_pos] = kj;
                        min_pos = 0;
                        min_val = vals[0];
                        for (int k = 1; k < {K_top}; ++k) {{
                            if (vals[k] < min_val) {{
                                min_val = vals[k];
                                min_pos = k;
                            }}
                        }}
                    }}
                }}
            }}

            float mx_v = -1e20f;
            for (int k = 0; k < {K_top}; ++k) {{
                if (idxs[k] >= 0) mx_v = max(mx_v, vals[k]);
            }}
            float sum_e = 0.0f;
            for (int k = 0; k < {K_top}; ++k) {{
                if (idxs[k] >= 0) {{
                    vals[k] = exp(vals[k] - mx_v);
                    sum_e += vals[k];
                }} else {{
                    vals[k] = 0.0f;
                }}
            }}
            const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
            for (int k = 0; k < {K_top}; ++k) {{
                sh_w[k] = vals[k] * inv_sum;
                sh_i[k] = idxs[k];
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Coalesced V gather across all 32 SIMD lanes!
        const int v_bh_base = bh_kv * K_STR * {D_v};
        const int o_base = bh * {D_v};
        for (int e = 0; e < {epv}; ++e) {{
            const int d = e * 32 + lid;
            float acc = 0.0f;
            for (int k = 0; k < {K_top}; ++k) {{
                int kj = sh_i[k];
                if (kj >= 0) {{
                    acc += sh_w[k] * float(V[v_bh_base + kj * {D_v} + d]);
                }}
            }}
            Out[o_base + d] = acc;
        }}
    """

    k1 = mx.fast.metal_kernel(
        name=f"k15_splitk_s1_{dtype_tag}_d{D_qk}_k{K_top}_r{R}_g{N_REP}",
        input_names=["Q", "K_mat", "scale", "rel_bias", "rec_slope", "dims"],
        output_names=["SplitV", "SplitI"],
        source=stage1_src,
    )
    k2 = mx.fast.metal_kernel(
        name=f"k15_splitk_s2_{dtype_tag}_v{D_v}_k{K_top}_g{N_REP}",
        input_names=["SplitV", "SplitI", "V", "dims"],
        output_names=["Out"],
        source=stage2_src,
    )
    _FLASH_TOPK_SPLITK_KERNEL_CACHE[key] = (k1, k2)
    return (k1, k2)


def flash_topk_cached_fast(
    q: mx.array,          # [B, H, Lq, D_qk]
    k: mx.array,          # [B, H_kv, K_cap, D_qk]
    v: mx.array,          # [B, H_kv, K_cap, D_v]
    scale: mx.array,      # [H]
    rel_bias: mx.array,   # [H, 2*R + 1]
    rec_slope: mx.array,  # [H]
    top_k: int = 16,
    q_offset: int = 0,
    valid_k: int | None = None,
) -> mx.array:
    """Zero-allocation O(1)-SRAM Metal K15 Flash-TopK (with 2-stage Split-K Flash-Decoding for Lq==1!)."""
    B, H, Lq, D_qk = q.shape
    H_kv, K_cap, D_v = k.shape[1], k.shape[2], v.shape[3]
    Lk = K_cap if valid_k is None else int(valid_k)
    R = (rel_bias.shape[1] - 1) // 2
    n_rep = H // H_kv
    k_eff = min(top_k, Lk)
    if can_use_flash_topk(Lk, D_qk, D_v, k_eff):
        in_dt = q.dtype if (q.dtype == k.dtype == v.dtype and q.dtype in (mx.float32, mx.bfloat16, mx.float16)) else mx.float32
        dtag = "bf16" if in_dt == mx.bfloat16 else ("f16" if in_dt == mx.float16 else "f32")
        BH = B * H

        # Fast-path: 2-stage SIMD-Cooperative Split-K Flash-Decoding for T=1 decode at long context!
        if Lq == 1 and Lk >= 512 and (D_qk % 32 == 0) and (D_v % 32 == 0):
            n_splits = 128 if Lk >= 32768 else (64 if Lk >= 4096 else 16)
            k1, k2 = _get_flash_topk_splitk_kernels(D_qk, D_v, k_eff, R, n_rep, dtype_tag=dtag)
            dims = mx.array([Lk, int(q_offset), H, H_kv, K_cap, n_splits], dtype=mx.int32)
            sv, si = k1(
                inputs=[
                    q.reshape(BH, D_qk).astype(in_dt),
                    k.reshape(B * H_kv, K_cap, D_qk).astype(in_dt),
                    scale.astype(mx.float32),
                    rel_bias.astype(mx.float32),
                    rec_slope.astype(mx.float32),
                    dims,
                ],
                grid=(BH * n_splits * 32, 1, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(BH, n_splits, k_eff), (BH, n_splits, k_eff)],
                output_dtypes=[mx.float32, mx.int32],
            )
            (out,) = k2(
                inputs=[sv, si, v.reshape(B * H_kv, K_cap, D_v).astype(in_dt), dims],
                grid=(BH * 32, 1, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(BH, 1, D_v)],
                output_dtypes=[mx.float32],
            )
            return out.reshape(B, H, 1, D_v).astype(q.dtype)

        kern = _get_flash_topk_cached_kernel(D_qk, D_v, k_eff, R, n_rep, dtype_tag=dtag)
        n_qt = (Lq + 31) // 32
        dims = mx.array([Lq, Lk, int(q_offset), H, H_kv, K_cap], dtype=mx.int32)
        (out,) = kern(
            inputs=[
                q.reshape(BH, Lq, D_qk).astype(in_dt),
                k.reshape(B * H_kv, K_cap, D_qk).astype(in_dt),
                v.reshape(B * H_kv, K_cap, D_v).astype(in_dt),
                scale.astype(mx.float32),
                rel_bias.astype(mx.float32),
                rec_slope.astype(mx.float32),
                dims,
            ],
            grid=(BH * n_qt * 32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(BH, Lq, D_v)],
            output_dtypes=[mx.float32],
        )
        return out.reshape(B, H, Lq, D_v).astype(q.dtype)
    return flash_topk_causal_reference(
        q, k[:, :, :Lk, :], v[:, :, :Lk, :], scale, rel_bias, rec_slope, top_k=top_k, q_offset=q_offset
    )


def flash_topk_causal_fast(
    q: mx.array,          # [B, H, L, D_qk]
    k: mx.array,          # [B, H_kv, L, D_qk]
    v: mx.array,          # [B, H_kv, L, D_v]
    scale: mx.array,      # [H]
    rel_bias: mx.array,   # [H, 2*R + 1]
    rec_slope: mx.array,  # [H]
    top_k: int = 16,
) -> mx.array:
    """TRUE O(L)-memory Flash-TopK causal attention (K15 Metal GPU + exact O(L*K*D) VJP!)."""
    _, H, L, D_qk = q.shape
    H_kv = k.shape[1]
    D_v = v.shape[-1]
    R = (rel_bias.shape[1] - 1) // 2
    n_rep = H // H_kv
    k_eff = min(top_k, L)
    if can_use_flash_topk(L, D_qk, D_v, k_eff):
        out, _, _ = _get_flash_topk_fn(D_qk, D_v, k_eff, R, n_rep)(q, k, v, scale, rel_bias, rec_slope)
        return out
    return flash_topk_causal_reference(q, k, v, scale, rel_bias, rec_slope, top_k=top_k, q_offset=0)
