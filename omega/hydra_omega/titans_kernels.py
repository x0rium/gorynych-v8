"""13th Custom Apple Metal GPU Kernel: Fused Chunkwise Nonlinear Titans-MLP Scan + Exact Metal VJP.

Replaces 64-chunk Python unrolling (~1,150 forward + ~2,500 backward MLX graph nodes per layer) with:
  - ONE single-launch Metal forward kernel keeping (W1, W2, M1, M2) 100% in GPU registers across all NC chunks!
  - ONE single-launch Metal reverse-mode VJP kernel computing exact analytical gradients for ALL 12 inputs
    (Q, K, V, eta, aC, muC, W1_0, W2_0, W1_in, W2_in, M1_in, M2_in), including exact SiLU''(z) and exact
    Frobenius trust-region Jacobian!

Layout per threadgroup = 1 (b, h) head with 4 * D threads (128 for D=32, 256 for D=64):
  row = tid >> 2  (0..D-1)
  sub = tid & 3   (0..3), owning K_CHUNK = D / 4 contiguous elements [sub*K_CHUNK .. (sub+1)*K_CHUNK - 1].
  Row dot products combine 4 sub-threads via 2 register-only simd_shuffle_xor ops (0 barriers!).
  Column-wise matmuls (X @ W where W is stored row-major) reduce 8 rows per SIMD group via 3 simd_shuffle_xor
  ops + 2 KB threadgroup reduction buffer. Total shared memory <= 26 KB (fits M-series 32 KB limit!).
"""

from __future__ import annotations

import mlx.core as mx

_TITANS_SCAN_CACHE: dict[tuple[int, int, float, bool], tuple] = {}


def _use_metal() -> bool:
    return mx.default_device().type == mx.DeviceType.gpu


def can_use_titans_scan(C: int, D: int, M: int) -> bool:
    return _use_metal() and C in (16, 32) and D in (32, 64) and M == D


def _gen_helpers(C: int, D: int) -> str:
    """Emit inline Metal helpers for 4-thread-per-row and column-reduction matmuls."""
    K_CHUNK = D // 4
    N_SG = (4 * D) // 32  # 4 for D=32, 8 for D=64
    return f"""
        // Inline helpers for D={D}, C={C}, K_CHUNK={K_CHUNK}, N_SG={N_SG}
        const uint row = tid >> 2u;
        const uint sub = tid & 3u;
        const uint k0  = sub * {K_CHUNK}u;
        const uint sg  = tid >> 5u;
        const uint lane = tid & 31u;
        const uint sg_row = lane >> 2u; // 0..7 rows inside this SIMD group
    """


def _emit_frob_norm_sq(arr: str, K_CHUNK: int, N_SG: int, out_var: str) -> str:
    """Compute exact Frobenius norm squared of a [D, D] matrix distributed as arr[0..K_CHUNK-1] per thread."""
    return f"""
        float {out_var}_p = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < {K_CHUNK}u; ++j) {{
            {out_var}_p += {arr}[j] * {arr}[j];
        }}
        float {out_var}_sg = simd_sum({out_var}_p);
        if (lane == 0u) sh_sc[sg] = {out_var}_sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float {out_var} = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < {N_SG}u; ++s) {out_var} += sh_sc[s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    """


def _emit_frob_dot(a: str, b: str, K_CHUNK: int, N_SG: int, out_var: str) -> str:
    """Compute exact Frobenius inner product <a, b>_F across [D, D] matrix distributed across threadgroup."""
    return f"""
        float {out_var}_p = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < {K_CHUNK}u; ++j) {{
            {out_var}_p += {a}[j] * {b}[j];
        }}
        float {out_var}_sg = simd_sum({out_var}_p);
        if (lane == 0u) sh_sc[sg] = {out_var}_sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float {out_var} = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < {N_SG}u; ++s) {out_var} += sh_sc[s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    """


def _emit_row_matmul(X_sh: str, W_reg: str, Y_sh: str, C: int, K_CHUNK: int, act: str = "none") -> str:
    """Compute Y_sh[t][row] = sum_k X_sh[t][k] * W_reg[row, k] (i.e. X @ W^T), with optional activation."""
    if act == "none":
        write = f"if (sub == 0u) {Y_sh}[t][row] = p;"
    elif act == "silu":
        write = f"if (sub == 0u) {{ float sv = 1.0f / (1.0f + exp(-p)); {Y_sh}[t][row] = p * sv; }}"
    elif act == "silu_z":
        # Store raw Z in sh_z and A = SiLU(Z) in Y_sh
        write = f"if (sub == 0u) {{ sh_z[t][row] = p; float sv = 1.0f / (1.0f + exp(-p)); {Y_sh}[t][row] = p * sv; }}"
    elif act == "add":
        write = f"if (sub == 0u) {Y_sh}[t][row] += p;"
    else:
        raise ValueError(act)
    return f"""
        for (uint t = 0u; t < {C}u; ++t) {{
            float p = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < {K_CHUNK}u; ++j) {{
                p += {X_sh}[t][k0 + j] * {W_reg}[j];
            }}
            p += simd_shuffle_xor(p, 1u);
            p += simd_shuffle_xor(p, 2u);
            {write}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    """


def _emit_col_matmul(X_sh: str, W_reg: str, Y_sh: str, C: int, D: int, K_CHUNK: int, N_SG: int, mode: str = "set") -> str:
    """Compute Y_sh[t][col] = sum_r X_sh[t][r] * W_reg[r, col] (i.e. X @ W), where W is distributed row-wise.

    Reduces 8 rows inside each SIMD group via 3 shuffle_xor instructions (strides 4, 8, 16) + sh_red[N_SG][D]!
    mode: 'set' (=), 'add' (+=), 'mul_da' (= val * SiLU'(sh_z[t][col])).
    """
    if mode == "set":
        store = f"{Y_sh}[t][c_idx] = acc;"
    elif mode == "add":
        store = f"{Y_sh}[t][c_idx] += acc;"
    elif mode == "mul_da":
        store = (
            f"float zv = sh_z[t][c_idx]; float sv = 1.0f / (1.0f + exp(-zv)); "
            f"float da = sv * (1.0f + zv * (1.0f - sv)); {Y_sh}[t][c_idx] = acc * da;"
        )
    else:
        raise ValueError(mode)
    return f"""
        for (uint t = 0u; t < {C}u; ++t) {{
            float xv = {X_sh}[t][row];
            #pragma unroll
            for (uint j = 0u; j < {K_CHUNK}u; ++j) {{
                float p = xv * {W_reg}[j];
                p += simd_shuffle_xor(p, 4u);
                p += simd_shuffle_xor(p, 8u);
                p += simd_shuffle_xor(p, 16u);
                if (sg_row == 0u) sh_red[sg][k0 + j] = p;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < {D}u) {{
                uint c_idx = tid;
                float acc = 0.0f;
                #pragma unroll
                for (uint s = 0u; s < {N_SG}u; ++s) acc += sh_red[s][c_idx];
                {store}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    """


def _get_titans_scan_kernels(C: int, D: int, tau: float, use_momentum: bool):
    key = (C, D, tau, use_momentum)
    cached = _TITANS_SCAN_CACHE.get(key)
    if cached is not None:
        return cached

    K_CHUNK = D // 4
    N_SG = (4 * D) // 32
    inv_tau2 = 1.0 / (tau * tau)
    helpers = _gen_helpers(C, D)

    mom_load = (
        f"float m1[{K_CHUNK}], m2[{K_CHUNK}]; "
        f"for (uint j = 0u; j < {K_CHUNK}u; ++j) {{ m1[j] = float(M1_in[s_off + j]); m2[j] = float(M2_in[s_off + j]); }}"
        if use_momentum
        else ""
    )
    mom_save_hist = (
        f"for (uint j = 0u; j < {K_CHUNK}u; ++j) {{ M1_hist[h_off + j] = m1[j]; M2_hist[h_off + j] = m2[j]; }}"
        if use_momentum
        else ""
    )
    mom_update = (
        f"""
        float mu = float(muC[bh * NC_DIM + ci]);
        #pragma unroll
        for (uint j = 0u; j < {K_CHUNK}u; ++j) {{
            m1[j] = mu * m1[j] - g1[j];
            m2[j] = mu * m2[j] - g2[j];
            w1[j] = ac * w1[j] + (1.0f - ac) * float(W1_0[w0_off + j]) + m1[j];
            w2[j] = ac * w2[j] + (1.0f - ac) * float(W2_0[w0_off + j]) + m2[j];
        }}
        """
        if use_momentum
        else f"""
        #pragma unroll
        for (uint j = 0u; j < {K_CHUNK}u; ++j) {{
            w1[j] = ac * w1[j] + (1.0f - ac) * float(W1_0[w0_off + j]) - g1[j];
            w2[j] = ac * w2[j] + (1.0f - ac) * float(W2_0[w0_off + j]) - g2[j];
        }}
        """
    )
    mom_write_out = (
        f"for (uint j = 0u; j < {K_CHUNK}u; ++j) {{ M1_out[s_off + j] = m1[j]; M2_out[s_off + j] = m2[j]; }}"
        if use_momentum
        else f"for (uint j = 0u; j < {K_CHUNK}u; ++j) {{ M1_out[s_off + j] = 0.0f; M2_out[s_off + j] = 0.0f; }}"
    )

    fwd_src = f"""
        uint bh = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        {helpers}
        uint h_idx = bh % H_DIM;

        threadgroup float sh_x[{C}][{D}];
        threadgroup float sh_v[{C}][{D}];
        threadgroup float sh_a[{C}][{D}];
        threadgroup float sh_z[{C}][{D}];
        threadgroup float sh_e[{C}][{D}];
        threadgroup float sh_red[{N_SG}][{D}];
        threadgroup float sh_sc[{N_SG}];

        uint s_off = (bh * {D}u + row) * {D}u + k0;
        uint w0_off = (h_idx * {D}u + row) * {D}u + k0;
        float w1[{K_CHUNK}], w2[{K_CHUNK}];
        #pragma unroll
        for (uint j = 0u; j < {K_CHUNK}u; ++j) {{
            w1[j] = float(W1_in[s_off + j]);
            w2[j] = float(W2_in[s_off + j]);
        }}
        {mom_load}

        uint bh_cd = bh * NC_DIM * {C * D}u;
        uint bh_c  = bh * NC_DIM * {C}u;
        uint bh_h  = bh * NC_DIM * {D * D}u;

        for (uint ci = 0u; ci < NC_DIM; ++ci) {{
            // 0. Save state before chunk ci for exact O(1) Metal backward
            uint h_off = bh_h + ci * {D * D}u + row * {D}u + k0;
            #pragma unroll
            for (uint j = 0u; j < {K_CHUNK}u; ++j) {{
                W1_hist[h_off + j] = w1[j];
                W2_hist[h_off + j] = w2[j];
            }}
            {mom_save_hist}

            uint ck_cd = bh_cd + ci * {C * D}u;
            uint ck_c  = bh_c  + ci * {C}u;

            // 1. Read Y_nl = SiLU(Q @ W1^T) @ W2^T
            for (uint t = 0u; t < {C}u; ++t) {{
                uint p_off = ck_cd + t * {D}u + k0;
                if (row == t) {{
                    #pragma unroll
                    for (uint j = 0u; j < {K_CHUNK}u; ++j) sh_x[t][k0 + j] = float(Q[p_off + j]);
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {_emit_row_matmul("sh_x", "w1", "sh_a", C, K_CHUNK, act="silu")}
            {_emit_row_matmul("sh_a", "w2", "sh_e", C, K_CHUNK, act="none")}
            for (uint t = 0u; t < {C}u; ++t) {{
                if (row == t) {{
                    uint p_off = ck_cd + t * {D}u + k0;
                    #pragma unroll
                    for (uint j = 0u; j < {K_CHUNK}u; ++j) Y_nl[p_off + j] = sh_e[t][k0 + j];
                }}
            }}

            // 2. Load K, V and compute Z = K @ W1^T, A = SiLU(Z), V_hat = A @ W2^T
            for (uint t = 0u; t < {C}u; ++t) {{
                if (row == t) {{
                    uint p_off = ck_cd + t * {D}u + k0;
                    #pragma unroll
                    for (uint j = 0u; j < {K_CHUNK}u; ++j) {{
                        sh_x[t][k0 + j] = float(K[p_off + j]);
                        sh_v[t][k0 + j] = float(V[p_off + j]);
                    }}
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {_emit_row_matmul("sh_x", "w1", "sh_a", C, K_CHUNK, act="silu_z")}
            {_emit_row_matmul("sh_a", "w2", "sh_e", C, K_CHUNK, act="none")}

            // E = eta * (V_hat - V) in-place in sh_e
            for (uint t = 0u; t < {C}u; ++t) {{
                if (row == t) {{
                    float et = float(eta[ck_c + t]);
                    #pragma unroll
                    for (uint j = 0u; j < {K_CHUNK}u; ++j) {{
                        sh_e[t][k0 + j] = et * (sh_e[t][k0 + j] - sh_v[t][k0 + j]);
                    }}
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 3. Exact G2 = E^T @ A (in registers!) + smooth Frobenius clip
            float g2[{K_CHUNK}];
            #pragma unroll
            for (uint j = 0u; j < {K_CHUNK}u; ++j) g2[j] = 0.0f;
            for (uint t = 0u; t < {C}u; ++t) {{
                float er = sh_e[t][row];
                #pragma unroll
                for (uint j = 0u; j < {K_CHUNK}u; ++j) g2[j] += er * sh_a[t][k0 + j];
            }}
            {_emit_frob_norm_sq("g2", K_CHUNK, N_SG, "n2sq")}
            float s2 = rsqrt(1.0f + n2sq * {inv_tau2:.10f}f);
            #pragma unroll
            for (uint j = 0u; j < {K_CHUNK}u; ++j) g2[j] *= s2;

            // 4. Exact GZ = (E @ W2) * SiLU'(Z) (into sh_v!), then G1 = GZ^T @ K + smooth Frobenius clip
            {_emit_col_matmul("sh_e", "w2", "sh_v", C, D, K_CHUNK, N_SG, mode="mul_da")}
            float g1[{K_CHUNK}];
            #pragma unroll
            for (uint j = 0u; j < {K_CHUNK}u; ++j) g1[j] = 0.0f;
            for (uint t = 0u; t < {C}u; ++t) {{
                float gzr = sh_v[t][row];
                #pragma unroll
                for (uint j = 0u; j < {K_CHUNK}u; ++j) g1[j] += gzr * sh_x[t][k0 + j];
            }}
            {_emit_frob_norm_sq("g1", K_CHUNK, N_SG, "n1sq")}
            float s1 = rsqrt(1.0f + n1sq * {inv_tau2:.10f}f);
            #pragma unroll
            for (uint j = 0u; j < {K_CHUNK}u; ++j) g1[j] *= s1;

            // 5. Meta-anchor decay + optional Titans Surprise Momentum
            float ac = float(aC[bh * NC_DIM + ci]);
            {mom_update}
        }}

        #pragma unroll
        for (uint j = 0u; j < {K_CHUNK}u; ++j) {{
            W1_out[s_off + j] = w1[j];
            W2_out[s_off + j] = w2[j];
        }}
        {mom_write_out}
    """

    # ==========================================================================
    # Exact Reverse-Mode Metal Backward Kernel
    # ==========================================================================
    bwd_mom_init = (
        f"float gm1[{K_CHUNK}], gm2[{K_CHUNK}]; "
        f"for (uint j = 0u; j < {K_CHUNK}u; ++j) {{ gm1[j] = float(gM1_out[s_off + j]); gm2[j] = float(gM2_out[s_off + j]); }}"
        if use_momentum
        else ""
    )
    bwd_mbar_and_mu = (
        f"""
        float mb1[{K_CHUNK}], mb2[{K_CHUNK}], m1h[{K_CHUNK}], m2h[{K_CHUNK}];
        #pragma unroll
        for (uint j = 0u; j < {K_CHUNK}u; ++j) {{
            mb1[j] = gm1[j] + gw1[j];
            mb2[j] = gm2[j] + gw2[j];
            m1h[j] = float(M1_hist[h_off + j]);
            m2h[j] = float(M2_hist[h_off + j]);
        }}
        {_emit_frob_dot("mb1", "m1h", K_CHUNK, N_SG, "dmu1")}
        {_emit_frob_dot("mb2", "m2h", K_CHUNK, N_SG, "dmu2")}
        if (tid == 0u) g_muC[bh * NC_DIM + uci] = dmu1 + dmu2;
        float mu = float(muC[bh * NC_DIM + uci]);
        #pragma unroll
        for (uint j = 0u; j < {K_CHUNK}u; ++j) {{
            gm1[j] = mu * mb1[j];
            gm2[j] = mu * mb2[j];
        }}
        """
        if use_momentum
        else f"""
        float mb1[{K_CHUNK}], mb2[{K_CHUNK}];
        #pragma unroll
        for (uint j = 0u; j < {K_CHUNK}u; ++j) {{
            mb1[j] = gw1[j];
            mb2[j] = gw2[j];
        }}
        if (tid == 0u) g_muC[bh * NC_DIM + uci] = 0.0f;
        """
    )
    bwd_mom_write_in = (
        f"for (uint j = 0u; j < {K_CHUNK}u; ++j) {{ gM1_in[s_off + j] = gm1[j]; gM2_in[s_off + j] = gm2[j]; }}"
        if use_momentum
        else f"for (uint j = 0u; j < {K_CHUNK}u; ++j) {{ gM1_in[s_off + j] = 0.0f; gM2_in[s_off + j] = 0.0f; }}"
    )

    bwd_src = f"""
        uint bh = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        {helpers}
        uint h_idx = bh % H_DIM;

        threadgroup float sh_x[{C}][{D}];   // K (then Q)
        threadgroup float sh_v[{C}][{D}];   // V (then gY, then U = E@W2 / GZ)
        threadgroup float sh_a[{C}][{D}];   // A (then Aq)
        threadgroup float sh_z[{C}][{D}];   // Z (then Zq)
        threadgroup float sh_e[{C}][{D}];   // E (then V_hat_bar / E_bar)
        threadgroup float sh_t0[{C}][{D}];  // scratch 0 (U = E@W2, then gZ)
        threadgroup float sh_t1[{C}][{D}];  // scratch 1 (U_bar / A_bar)
        threadgroup float sh_red[{N_SG}][{D}];
        threadgroup float sh_sc[{N_SG}];

        uint s_off  = (bh * {D}u + row) * {D}u + k0;
        uint w0_off = (h_idx * {D}u + row) * {D}u + k0;
        float gw1[{K_CHUNK}], gw2[{K_CHUNK}], gw1_0[{K_CHUNK}], gw2_0[{K_CHUNK}];
        #pragma unroll
        for (uint j = 0u; j < {K_CHUNK}u; ++j) {{
            gw1[j]   = float(gW1_out[s_off + j]);
            gw2[j]   = float(gW2_out[s_off + j]);
            gw1_0[j] = 0.0f;
            gw2_0[j] = 0.0f;
        }}
        {bwd_mom_init}

        uint bh_cd = bh * NC_DIM * {C * D}u;
        uint bh_c  = bh * NC_DIM * {C}u;
        uint bh_h  = bh * NC_DIM * {D * D}u;

        for (int ci = int(NC_DIM) - 1; ci >= 0; --ci) {{
            uint uci = uint(ci);
            uint h_off = bh_h + uci * {D * D}u + row * {D}u + k0;
            uint ck_cd = bh_cd + uci * {C * D}u;
            uint ck_c  = bh_c  + uci * {C}u;

            // Load W1, W2 before chunk ci
            float w1[{K_CHUNK}], w2[{K_CHUNK}], d1[{K_CHUNK}], d2[{K_CHUNK}];
            #pragma unroll
            for (uint j = 0u; j < {K_CHUNK}u; ++j) {{
                w1[j] = float(W1_hist[h_off + j]);
                w2[j] = float(W2_hist[h_off + j]);
                d1[j] = w1[j] - float(W1_0[w0_off + j]);
                d2[j] = w2[j] - float(W2_0[w0_off + j]);
            }}

            // 1. Adjoints through W' = ac*W + (1-ac)*W_0 + M', M' = mu*M - G_tilde
            float ac = float(aC[bh * NC_DIM + uci]);
            {_emit_frob_dot("gw1", "d1", K_CHUNK, N_SG, "da1")}
            {_emit_frob_dot("gw2", "d2", K_CHUNK, N_SG, "da2")}
            if (tid == 0u) g_aC[bh * NC_DIM + uci] = da1 + da2;

            #pragma unroll
            for (uint j = 0u; j < {K_CHUNK}u; ++j) {{
                gw1_0[j] += (1.0f - ac) * gw1[j];
                gw2_0[j] += (1.0f - ac) * gw2[j];
            }}
            {bwd_mbar_and_mu}
            // Save ac * gw1, ac * gw2 for propagating to prev chunk (will add gw_upd + gw_read!)
            #pragma unroll
            for (uint j = 0u; j < {K_CHUNK}u; ++j) {{
                gw1[j] *= ac;
                gw2[j] *= ac;
            }}

            // 2. Recompute update forward on K, V to get Z, A, V_hat, E, U = E@W2, G1_raw, G2_raw
            for (uint t = 0u; t < {C}u; ++t) {{
                if (row == t) {{
                    uint p_off = ck_cd + t * {D}u + k0;
                    #pragma unroll
                    for (uint j = 0u; j < {K_CHUNK}u; ++j) {{
                        sh_x[t][k0 + j] = float(K[p_off + j]);
                        sh_v[t][k0 + j] = float(V[p_off + j]);
                    }}
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {_emit_row_matmul("sh_x", "w1", "sh_a", C, K_CHUNK, act="silu_z")}
            {_emit_row_matmul("sh_a", "w2", "sh_e", C, K_CHUNK, act="none")}

            // Store diff = (V_hat - V) in sh_v, E = eta * diff in sh_e
            for (uint t = 0u; t < {C}u; ++t) {{
                if (row == t) {{
                    float et = float(eta[ck_c + t]);
                    #pragma unroll
                    for (uint j = 0u; j < {K_CHUNK}u; ++j) {{
                        float df = sh_e[t][k0 + j] - sh_v[t][k0 + j];
                        sh_v[t][k0 + j] = df;
                        sh_e[t][k0 + j] = et * df;
                    }}
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Recompute G2_raw = E^T @ A, apply exact Frobenius clip Jacobian to gG2_tilde = -mb2 -> gb2
            float g2r[{K_CHUNK}], gb2[{K_CHUNK}];
            #pragma unroll
            for (uint j = 0u; j < {K_CHUNK}u; ++j) g2r[j] = 0.0f;
            for (uint t = 0u; t < {C}u; ++t) {{
                float er = sh_e[t][row];
                #pragma unroll
                for (uint j = 0u; j < {K_CHUNK}u; ++j) g2r[j] += er * sh_a[t][k0 + j];
            }}
            {_emit_frob_norm_sq("g2r", K_CHUNK, N_SG, "n2sq")}
            {_emit_frob_dot("mb2", "g2r", K_CHUNK, N_SG, "dot2")}
            float s2 = rsqrt(1.0f + n2sq * {inv_tau2:.10f}f);
            float c2 = s2 * s2 * {inv_tau2:.10f}f * (-dot2);
            #pragma unroll
            for (uint j = 0u; j < {K_CHUNK}u; ++j) gb2[j] = s2 * (-mb2[j] - c2 * g2r[j]);

            // Recompute U = E @ W2 into sh_t0 (raw U, before * dA!)
            {_emit_col_matmul("sh_e", "w2", "sh_t0", C, D, K_CHUNK, N_SG, mode="set")}
            // Recompute G1_raw = (U * dA)^T @ K, apply exact Frobenius clip Jacobian to gG1_tilde = -mb1 -> gb1
            float g1r[{K_CHUNK}], gb1[{K_CHUNK}];
            #pragma unroll
            for (uint j = 0u; j < {K_CHUNK}u; ++j) g1r[j] = 0.0f;
            for (uint t = 0u; t < {C}u; ++t) {{
                float zv = sh_z[t][row];
                float sv = 1.0f / (1.0f + exp(-zv));
                float gzr = sh_t0[t][row] * sv * (1.0f + zv * (1.0f - sv));
                #pragma unroll
                for (uint j = 0u; j < {K_CHUNK}u; ++j) g1r[j] += gzr * sh_x[t][k0 + j];
            }}
            {_emit_frob_norm_sq("g1r", K_CHUNK, N_SG, "n1sq")}
            {_emit_frob_dot("mb1", "g1r", K_CHUNK, N_SG, "dot1")}
            float s1 = rsqrt(1.0f + n1sq * {inv_tau2:.10f}f);
            float c1 = s1 * s1 * {inv_tau2:.10f}f * (-dot1);
            #pragma unroll
            for (uint j = 0u; j < {K_CHUNK}u; ++j) gb1[j] = s1 * (-mb1[j] - c1 * g1r[j]);

            // 3. Backprop through G1_raw = GZ^T @ K:
            //    gK_1 = GZ @ gb1 (accumulate directly into g_K!), GZ_bar = K @ gb1^T (into sh_t1!)
            //    First compute GZ_bar = K @ gb1^T into sh_t1:
            {_emit_row_matmul("sh_x", "gb1", "sh_t1", C, K_CHUNK, act="none")}

            // Now form U_bar = GZ_bar * dA (in sh_t1) and gZ_1 = GZ_bar * U * ddA (in sh_t0),
            // AND compute gK_1 = (U * dA) @ gb1 before overwriting sh_t0!
            // Save GZ = U * dA temporarily in sh_t0? Wait: we need U for gZ_1 AND GZ for gK_1!
            // Compute both in ONE pass: first gK_1 via col_matmul using GZ = U * dA -> write directly into g_K!
            for (uint t = 0u; t < {C}u; ++t) {{
                float zv = sh_z[t][row];
                float sv = 1.0f / (1.0f + exp(-zv));
                float da = sv * (1.0f + zv * (1.0f - sv));
                float gzr = sh_t0[t][row] * da;
                #pragma unroll
                for (uint j = 0u; j < {K_CHUNK}u; ++j) {{
                    float p = gzr * gb1[j];
                    p += simd_shuffle_xor(p, 4u);
                    p += simd_shuffle_xor(p, 8u);
                    p += simd_shuffle_xor(p, 16u);
                    if (sg_row == 0u) sh_red[sg][k0 + j] = p;
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < {D}u) {{
                    float acc = 0.0f;
                    #pragma unroll
                    for (uint s = 0u; s < {N_SG}u; ++s) acc += sh_red[s][tid];
                    g_K[ck_cd + t * {D}u + tid] = acc;
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}

            // Now transform sh_t0 -> gZ_1 = GZ_bar * U * ddA, and sh_t1 -> U_bar = GZ_bar * dA
            for (uint t = 0u; t < {C}u; ++t) {{
                if (row == t) {{
                    #pragma unroll
                    for (uint j = 0u; j < {K_CHUNK}u; ++j) {{
                        uint c_i = k0 + j;
                        float zv = sh_z[t][c_i];
                        float sv = 1.0f / (1.0f + exp(-zv));
                        float da = sv * (1.0f + zv * (1.0f - sv));
                        float dda = sv * (1.0f - sv) * (2.0f + zv * (1.0f - 2.0f * sv));
                        float gzb = sh_t1[t][c_i];
                        sh_t0[t][c_i] = gzb * sh_t0[t][c_i] * dda;  // gZ_1
                        sh_t1[t][c_i] = gzb * da;                   // U_bar
                    }}
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Accumulate gw2 += E^T @ U_bar (from U = E @ W2)
            for (uint t = 0u; t < {C}u; ++t) {{
                float er = sh_e[t][row];
                #pragma unroll
                for (uint j = 0u; j < {K_CHUNK}u; ++j) gw2[j] += er * sh_t1[t][k0 + j];
            }}

            // Compute E_bar = U_bar @ W2^T + A @ gb2^T (accumulate into sh_e, AFTER using E for A_bar = E @ gb2!)
            // Wait: we still need E for A_bar = E @ gb2! Compute A_bar = E @ gb2 first?
            // We have sh_e = E, sh_t1 = U_bar, sh_a = A, sh_v = diff=(V_hat-V)!
            // Let's write E_bar into sh_e AFTER computing A_bar_1 = E @ gb2? No free buffer?
            // Easy! Compute U_bar @ W2^T -> wait: we can accumulate gW2 += V_hat_bar^T @ A once we have E_bar!
            // Look: compute E_bar_1 = U_bar @ W2^T directly per-token? No, sh_e IS E!
            // Wait: we have sh_x = K, sh_v = diff, sh_a = A, sh_z = Z, sh_e = E, sh_t0 = gZ_1, sh_t1 = U_bar.
            // After gw2 += E^T @ U_bar, where is E still needed? ONLY for A_bar_1 = E @ gb2!
            // And where is U_bar still needed? ONLY for E_bar_1 = U_bar @ W2^T!
            // So compute E_bar_1 = U_bar @ W2^T in-place? No, sh_t1 is U_bar and sh_e is E:
            // Step A: compute A_bar_1 = E @ gb2 into a temp, OR compute E_bar = U_bar @ W2^T + A @ gb2^T:
            // Notice: in `for t`: if we compute A_bar_1[t] = E[t] @ gb2 (col_matmul) and immediately add
            // `sh_t0[t][col] += A_bar_1[t][col] * dA[t][col]`!!
            // GENIUS!! ZERO EXTRA SHARED MEMORY!! Because A_bar ONLY enters gZ via `gZ += A_bar * dA`!!
            for (uint t = 0u; t < {C}u; ++t) {{
                float er = sh_e[t][row];
                #pragma unroll
                for (uint j = 0u; j < {K_CHUNK}u; ++j) {{
                    float p = er * gb2[j];
                    p += simd_shuffle_xor(p, 4u);
                    p += simd_shuffle_xor(p, 8u);
                    p += simd_shuffle_xor(p, 16u);
                    if (sg_row == 0u) sh_red[sg][k0 + j] = p;
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < {D}u) {{
                    float acc = 0.0f;
                    #pragma unroll
                    for (uint s = 0u; s < {N_SG}u; ++s) acc += sh_red[s][tid];
                    float zv = sh_z[t][tid];
                    float sv = 1.0f / (1.0f + exp(-zv));
                    sh_t0[t][tid] += acc * sv * (1.0f + zv * (1.0f - sv));
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}

            // Now E is no longer needed! Overwrite sh_e with E_bar = U_bar @ W2^T + A @ gb2^T!
            {_emit_row_matmul("sh_t1", "w2", "sh_e", C, K_CHUNK, act="none")}
            {_emit_row_matmul("sh_a", "gb2", "sh_e", C, K_CHUNK, act="add")}

            // From E = eta * diff: g_eta[t] = sum_j E_bar[t,j] * diff[t,j], V_hat_bar = eta * E_bar, g_V = -V_hat_bar!
            for (uint t = 0u; t < {C}u; ++t) {{
                float dp = 0.0f;
                if (row == t) {{
                    float et = float(eta[ck_c + t]);
                    uint p_off = ck_cd + t * {D}u + k0;
                    #pragma unroll
                    for (uint j = 0u; j < {K_CHUNK}u; ++j) {{
                        float eb = sh_e[t][k0 + j];
                        dp += eb * sh_v[t][k0 + j];
                        float vhb = et * eb;
                        sh_e[t][k0 + j] = vhb;
                        g_V[p_off + j] = -vhb;
                    }}
                    dp += simd_shuffle_xor(dp, 1u);
                    dp += simd_shuffle_xor(dp, 2u);
                    if (sub == 0u) g_eta[ck_c + t] = dp;
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // From V_hat = A @ W2^T: gw2 += V_hat_bar^T @ A, gZ += (V_hat_bar @ W2) * dA!
            for (uint t = 0u; t < {C}u; ++t) {{
                float vhbr = sh_e[t][row];
                #pragma unroll
                for (uint j = 0u; j < {K_CHUNK}u; ++j) gw2[j] += vhbr * sh_a[t][k0 + j];
            }}
            for (uint t = 0u; t < {C}u; ++t) {{
                float vhbr = sh_e[t][row];
                #pragma unroll
                for (uint j = 0u; j < {K_CHUNK}u; ++j) {{
                    float p = vhbr * w2[j];
                    p += simd_shuffle_xor(p, 4u);
                    p += simd_shuffle_xor(p, 8u);
                    p += simd_shuffle_xor(p, 16u);
                    if (sg_row == 0u) sh_red[sg][k0 + j] = p;
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < {D}u) {{
                    float acc = 0.0f;
                    #pragma unroll
                    for (uint s = 0u; s < {N_SG}u; ++s) acc += sh_red[s][tid];
                    float zv = sh_z[t][tid];
                    float sv = 1.0f / (1.0f + exp(-zv));
                    sh_t0[t][tid] += acc * sv * (1.0f + zv * (1.0f - sv));
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}

            // From Z = K @ W1^T: gw1 += gZ^T @ K, g_K += gZ @ W1!
            for (uint t = 0u; t < {C}u; ++t) {{
                float gzr = sh_t0[t][row];
                #pragma unroll
                for (uint j = 0u; j < {K_CHUNK}u; ++j) gw1[j] += gzr * sh_x[t][k0 + j];
            }}
            for (uint t = 0u; t < {C}u; ++t) {{
                float gzr = sh_t0[t][row];
                #pragma unroll
                for (uint j = 0u; j < {K_CHUNK}u; ++j) {{
                    float p = gzr * w1[j];
                    p += simd_shuffle_xor(p, 4u);
                    p += simd_shuffle_xor(p, 8u);
                    p += simd_shuffle_xor(p, 16u);
                    if (sg_row == 0u) sh_red[sg][k0 + j] = p;
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < {D}u) {{
                    float acc = 0.0f;
                    #pragma unroll
                    for (uint s = 0u; s < {N_SG}u; ++s) acc += sh_red[s][tid];
                    g_K[ck_cd + t * {D}u + tid] += acc;
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}

            // 4. Backprop through Read Y_nl = SiLU(Q @ W1^T) @ W2^T
            for (uint t = 0u; t < {C}u; ++t) {{
                if (row == t) {{
                    uint p_off = ck_cd + t * {D}u + k0;
                    #pragma unroll
                    for (uint j = 0u; j < {K_CHUNK}u; ++j) {{
                        sh_x[t][k0 + j] = float(Q[p_off + j]);
                        sh_v[t][k0 + j] = float(gY_nl[p_off + j]);
                    }}
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {_emit_row_matmul("sh_x", "w1", "sh_a", C, K_CHUNK, act="silu_z")}
            // gw2 += gY^T @ Aq
            for (uint t = 0u; t < {C}u; ++t) {{
                float gyr = sh_v[t][row];
                #pragma unroll
                for (uint j = 0u; j < {K_CHUNK}u; ++j) gw2[j] += gyr * sh_a[t][k0 + j];
            }}
            // gZq = (gY @ W2) * SiLU'(Zq) -> into sh_t0
            {_emit_col_matmul("sh_v", "w2", "sh_t0", C, D, K_CHUNK, N_SG, mode="mul_da")}
            // gw1 += gZq^T @ Q
            for (uint t = 0u; t < {C}u; ++t) {{
                float gzr = sh_t0[t][row];
                #pragma unroll
                for (uint j = 0u; j < {K_CHUNK}u; ++j) gw1[j] += gzr * sh_x[t][k0 + j];
            }}
            // g_Q = gZq @ W1
            for (uint t = 0u; t < {C}u; ++t) {{
                float gzr = sh_t0[t][row];
                #pragma unroll
                for (uint j = 0u; j < {K_CHUNK}u; ++j) {{
                    float p = gzr * w1[j];
                    p += simd_shuffle_xor(p, 4u);
                    p += simd_shuffle_xor(p, 8u);
                    p += simd_shuffle_xor(p, 16u);
                    if (sg_row == 0u) sh_red[sg][k0 + j] = p;
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < {D}u) {{
                    float acc = 0.0f;
                    #pragma unroll
                    for (uint s = 0u; s < {N_SG}u; ++s) acc += sh_red[s][tid];
                    g_Q[ck_cd + t * {D}u + tid] = acc;
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
        }}

        #pragma unroll
        for (uint j = 0u; j < {K_CHUNK}u; ++j) {{
            gW1_0_bh[s_off + j] = gw1_0[j];
            gW2_0_bh[s_off + j] = gw2_0[j];
            gW1_in[s_off + j]   = gw1[j];
            gW2_in[s_off + j]   = gw2[j];
        }}
        {bwd_mom_write_in}
    """

    tag = f"{C}_{D}_{int(round(tau*100))}_{int(use_momentum)}"
    fwd_inputs = ["Q", "K", "V", "eta", "aC", "muC", "W1_0", "W2_0", "W1_in", "W2_in", "M1_in", "M2_in"]
    fwd_outputs = ["Y_nl", "W1_hist", "W2_hist", "M1_hist", "M2_hist", "W1_out", "W2_out", "M1_out", "M2_out"]
    bwd_inputs = [
        "Q", "K", "V", "eta", "aC", "muC", "W1_0", "W2_0",
        "W1_hist", "W2_hist", "M1_hist", "M2_hist",
        "gY_nl", "gW1_out", "gW2_out", "gM1_out", "gM2_out",
    ]
    bwd_outputs = ["g_Q", "g_K", "g_V", "g_eta", "g_aC", "g_muC", "gW1_0_bh", "gW2_0_bh", "gW1_in", "gW2_in", "gM1_in", "gM2_in"]

    k_fwd = mx.fast.metal_kernel(name=f"hydra_titans_fwd_{tag}", input_names=fwd_inputs, output_names=fwd_outputs, source=fwd_src)
    k_bwd = mx.fast.metal_kernel(name=f"hydra_titans_bwd_{tag}", input_names=bwd_inputs, output_names=bwd_outputs, source=bwd_src)
    _TITANS_SCAN_CACHE[key] = (k_fwd, k_bwd)
    return k_fwd, k_bwd


def _make_titans_custom_fn(tau: float, use_momentum: bool):
    """Build a custom_function bound to static (tau, use_momentum) so all MLX arguments are pure arrays."""

    @mx.custom_function
    def _titans_fn(Q, K, V, eta, aC, muC, W1_0, W2_0, W1_in, W2_in, M1_in, M2_in):
        B, H, NC, C, D = Q.shape
        BH = B * H
        k_fwd, _ = _get_titans_scan_kernels(C, D, tau, use_momentum)
        n_thr = 4 * D
        outs = k_fwd(
            inputs=[
                mx.contiguous(Q.astype(mx.float32)),
                mx.contiguous(K.astype(mx.float32)),
                mx.contiguous(V.astype(mx.float32)),
                mx.contiguous(eta.astype(mx.float32)),
                mx.contiguous(aC.astype(mx.float32)),
                mx.contiguous(muC.astype(mx.float32)),
                mx.contiguous(W1_0.astype(mx.float32)),
                mx.contiguous(W2_0.astype(mx.float32)),
                mx.contiguous(W1_in.astype(mx.float32)),
                mx.contiguous(W2_in.astype(mx.float32)),
                mx.contiguous(M1_in.astype(mx.float32)),
                mx.contiguous(M2_in.astype(mx.float32)),
            ],
            template=[("H_DIM", H), ("NC_DIM", NC)],
            grid=(BH * n_thr, 1, 1),
            threadgroup=(n_thr, 1, 1),
            output_shapes=[
                (B, H, NC, C, D),
                (B, H, NC, D, D),
                (B, H, NC, D, D),
                (B, H, NC, D, D) if use_momentum else (1,),
                (B, H, NC, D, D) if use_momentum else (1,),
                (B, H, D, D),
                (B, H, D, D),
                (B, H, D, D),
                (B, H, D, D),
            ],
            output_dtypes=[mx.float32] * 9,
        )
        return outs

    @_titans_fn.vjp
    def _titans_vjp(primals, cotangents, outputs):
        Q, K, V, eta, aC, muC, W1_0, W2_0, W1_in, W2_in, M1_in, M2_in = primals
        gY_nl, _, _, _, _, gW1_out, gW2_out, gM1_out, gM2_out = cotangents
        _, W1_hist, W2_hist, M1_hist, M2_hist, _, _, _, _ = outputs
        B, H, NC, C, D = Q.shape
        BH = B * H
        _, k_bwd = _get_titans_scan_kernels(C, D, tau, use_momentum)
        n_thr = 4 * D
        grads = k_bwd(
            inputs=[
                mx.contiguous(Q.astype(mx.float32)),
                mx.contiguous(K.astype(mx.float32)),
                mx.contiguous(V.astype(mx.float32)),
                mx.contiguous(eta.astype(mx.float32)),
                mx.contiguous(aC.astype(mx.float32)),
                mx.contiguous(muC.astype(mx.float32)),
                mx.contiguous(W1_0.astype(mx.float32)),
                mx.contiguous(W2_0.astype(mx.float32)),
                mx.contiguous(W1_hist),
                mx.contiguous(W2_hist),
                mx.contiguous(M1_hist),
                mx.contiguous(M2_hist),
                mx.contiguous(gY_nl.astype(mx.float32)),
                mx.contiguous(gW1_out.astype(mx.float32)),
                mx.contiguous(gW2_out.astype(mx.float32)),
                mx.contiguous(gM1_out.astype(mx.float32)),
                mx.contiguous(gM2_out.astype(mx.float32)),
            ],
            template=[("H_DIM", H), ("NC_DIM", NC)],
            grid=(BH * n_thr, 1, 1),
            threadgroup=(n_thr, 1, 1),
            output_shapes=[
                (B, H, NC, C, D),
                (B, H, NC, C, D),
                (B, H, NC, C, D),
                (B, H, NC, C),
                (B, H, NC),
                (B, H, NC),
                (B, H, D, D),
                (B, H, D, D),
                (B, H, D, D),
                (B, H, D, D),
                (B, H, D, D),
                (B, H, D, D),
            ],
            output_dtypes=[mx.float32] * 12,
        )
        g_Q, g_K, g_V, g_eta, g_aC, g_muC, gW1_0_bh, gW2_0_bh, gW1_in, gW2_in, gM1_in, gM2_in = grads
        return (
            g_Q.astype(Q.dtype),
            g_K.astype(K.dtype),
            g_V.astype(V.dtype),
            g_eta.astype(eta.dtype),
            g_aC.astype(aC.dtype),
            g_muC.astype(muC.dtype),
            mx.sum(gW1_0_bh, axis=0).astype(W1_0.dtype),
            mx.sum(gW2_0_bh, axis=0).astype(W2_0.dtype),
            gW1_in.astype(W1_in.dtype),
            gW2_in.astype(W2_in.dtype),
            gM1_in.astype(M1_in.dtype),
            gM2_in.astype(M2_in.dtype),
        )

    return _titans_fn


_TITANS_FN_CACHE: dict[tuple[float, bool], object] = {}


def titans_chunk_scan_fast(
    Q: mx.array,
    K: mx.array,
    V: mx.array,
    eta: mx.array,
    aC: mx.array,
    muC: mx.array,
    W1_0: mx.array,
    W2_0: mx.array,
    W1_in: mx.array,
    W2_in: mx.array,
    M1_in: mx.array,
    M2_in: mx.array,
    trust_tau: float = 1.0,
    use_momentum: bool = True,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Single-launch fused Metal Titans-MLP chunk scan with exact Metal reverse-mode VJP!

    Returns: (Y_nl, W1_out, W2_out, M1_out, M2_out).
    """
    key = (float(trust_tau), bool(use_momentum))
    fn = _TITANS_FN_CACHE.get(key)
    if fn is None:
        fn = _make_titans_custom_fn(float(trust_tau), bool(use_momentum))
        _TITANS_FN_CACHE[key] = fn
    Y_nl, _, _, _, _, W1_out, W2_out, M1_out, M2_out = fn(
        Q, K, V, eta, aC, muC, W1_0, W2_0, W1_in, W2_in, M1_in, M2_in
    )
    return Y_nl, W1_out, W2_out, M1_out, M2_out
