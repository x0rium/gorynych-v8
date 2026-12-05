"""Surgical Qwen3.5 -> Gorynych v2 Transplant Architecture on Custom Apple Metal Kernels.

Maps Qwen3.5-0.8B (D=1024) / Qwen3.5-2B (D=2048) / Qwen3.5-9B (D=4096) 1-to-1 into our
native Gorynych v2 Metal engine with ZERO logit drift at step 0:

  - 75% layers (18/24): Qwen3.5 Gated DeltaNet running directly on our fused Metal
    `wy_chunk_scan_fast(C=32, DK=128, DV=128)` and `single_step_delta_fast(DK=128, DV=128)`!
  - 25% layers (6/24):  Qwen3.5 GQA 4:1 Gated Partial-RoPE Attention upgraded seamlessly
    to our Pre-RoPE Semantic Block-Sparse Attention (BSA) for O(1)-compute 32K-256K context!
  - Every layer:        Zero-init parallel Butterfly-2 Padé MoE (`s3 = 0`) on our fused
    Metal `butterfly2_pade_fast(D)` kernel (ready for Russian adaptation & online TTT-Padé!).
  - Layer 2:            Zero-init Context-Gated Multi-Hash `PLE` N-Gram Memory (`wv = 0`).
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from hydra_omega.bsa_kernels import (
    PagedINT8BSACache,
    bsa_int8_flash_decode_fast,
    bsa_mean_score_fast,
    dequantize_int8_per_token,
)
from hydra_omega.fwht import Butterfly2PadeMoE
from hydra_omega.kernels import (
    can_use_step_delta,
    can_use_wy_scan,
    invert_unit_lower_tri_fast,
    single_step_delta_fast,
    wy_chunk_scan_fast,
)
from hydra_omega.memory import LayerCache, SWACache, _get_chunk_tables
from hydra_omega.ple import PLECache, PatternLookupEmbedding


@dataclass
class GorynychQwenConfig:
    vocab_size: int = 248320
    d_model: int = 1024
    n_layers: int = 24
    intermediate_size: int = 3584
    full_attention_interval: int = 4
    # Linear (DeltaNet) layers (75%)
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 16
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    chunk_size: int = 32
    # Attention layers (25% -> GQA 4:1 + Gated + Partial RoPE + Pre-RoPE BSA!)
    num_attention_heads: int = 8
    num_key_value_heads: int = 2
    attn_head_dim: int = 256
    partial_rotary_factor: float = 0.25
    rope_theta: float = 10_000_000.0
    rope_yarn_factor: float = 1.0         # >1.0 enables exact YaRN extension (e.g. 4.0 -> 1M context!)
    rope_orig_max_pos: int = 262144
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True
    # Gorynych v2/v3 native upgrades
    bsa_window: int = 1024
    bsa_block_size: int = 16
    bsa_top_blocks: int = 0       # 0 -> exact full attention; >0 -> O(1)-compute Pre-RoPE BSA!
    bsa_int8_paged: bool = False  # True -> 400K-1M Paged INT8 KV + Bounding-Box Flash-BSA + O(L) Prefill!
    bsa_nope_only: bool = True    # Score strictly on rotation-invariant NoPE dims [rotary_dim..HD]
    bsa_prefill_top_blocks: int = 64
    enable_butterfly_moe: bool = False
    n_experts: int = 16
    top_k: int = 2
    pade_groups: int = 4
    ple_layer: int = -1           # -1 -> off; 2 -> zero-init Context-Gated PLE at Layer 2
    ple_table_size: int = 262144
    ple_dim: int = 128

    @classmethod
    def from_qwen_config(
        cls,
        cfg_path: Path,
        bsa_top_blocks: int = 0,
        bsa_window: int = 1024,
        enable_butterfly_moe: bool = False,
        ple_layer: int = -1,
    ) -> "GorynychQwenConfig":
        raw = json.loads(cfg_path.read_text())
        tc = raw.get("text_config", raw)
        rp = tc.get("rope_parameters", {})
        return cls(
            vocab_size=int(tc["vocab_size"]),
            d_model=int(tc["hidden_size"]),
            n_layers=int(tc["num_hidden_layers"]),
            intermediate_size=int(tc["intermediate_size"]),
            full_attention_interval=int(tc.get("full_attention_interval", 4)),
            linear_num_key_heads=int(tc["linear_num_key_heads"]),
            linear_num_value_heads=int(tc["linear_num_value_heads"]),
            linear_key_head_dim=int(tc["linear_key_head_dim"]),
            linear_value_head_dim=int(tc["linear_value_head_dim"]),
            linear_conv_kernel_dim=int(tc.get("linear_conv_kernel_dim", 4)),
            num_attention_heads=int(tc["num_attention_heads"]),
            num_key_value_heads=int(tc["num_key_value_heads"]),
            attn_head_dim=int(tc["head_dim"]),
            partial_rotary_factor=float(rp.get("partial_rotary_factor", 0.25)),
            rope_theta=float(rp.get("rope_theta", 10_000_000.0)),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            tie_word_embeddings=bool(tc.get("tie_word_embeddings", True)),
            bsa_window=bsa_window,
            bsa_top_blocks=bsa_top_blocks,
            enable_butterfly_moe=enable_butterfly_moe,
            ple_layer=ple_layer,
        )


class GorynychDeltaNet(nn.Module):
    """Qwen3.5 Gated DeltaNet mapped directly onto our fused Apple Metal WY-Scan & StepDelta kernels."""

    def __init__(self, cfg: GorynychQwenConfig):
        super().__init__()
        D = cfg.d_model
        self.hk = cfg.linear_num_key_heads
        self.hv = cfg.linear_num_value_heads
        self.dk = cfg.linear_key_head_dim
        self.dv = cfg.linear_value_head_dim
        self.qk_dim = self.hk * self.dk
        self.v_dim = self.hv * self.dv
        self.qkv_dim = 2 * self.qk_dim + self.v_dim
        self.k_conv = cfg.linear_conv_kernel_dim
        self.chunk_size = cfg.chunk_size
        self.q_scale = 1.0 / math.sqrt(self.dk)

        self.in_proj_qkv = nn.Linear(D, self.qkv_dim, bias=False)
        self.in_proj_z = nn.Linear(D, self.v_dim, bias=False)
        self.in_proj_a = nn.Linear(D, self.hv, bias=False)
        self.in_proj_b = nn.Linear(D, self.hv, bias=False)
        self.conv1d_w = mx.zeros((self.k_conv, self.qkv_dim), dtype=mx.bfloat16)
        self.A_log = mx.zeros((self.hv,), dtype=mx.float32)
        self.dt_bias = mx.zeros((self.hv,), dtype=mx.float32)
        self.norm = nn.RMSNorm(self.dv, eps=cfg.rms_norm_eps)
        self.out_proj = nn.Linear(self.v_dim, D, bias=False)

    def init_cache(self, batch_size: int, dtype=mx.bfloat16) -> LayerCache:
        return LayerCache(
            ring=mx.zeros((batch_size, self.k_conv - 1, self.qkv_dim), dtype=dtype),
            S=mx.zeros((batch_size, self.hv, self.dk, self.dv), dtype=mx.float32),
            pos=0,
        )

    def _wy_scan(
        self,
        q_hat: mx.array,     # [B, H, T, DK]
        k_hat: mx.array,     # [B, H, T, DK]
        v: mx.array,         # [B, H, T, DV]
        beta: mx.array,      # [B, H, T] fp32
        log_alpha: mx.array, # [B, H, T] fp32 <= 0
        S_init: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        B, H, T, DK = q_hat.shape
        DV = v.shape[-1]
        dt = q_hat.dtype
        C = self.chunk_size
        pad = (C - (T % C)) % C
        if pad > 0:
            q_hat = mx.pad(q_hat, [(0, 0), (0, 0), (0, pad), (0, 0)])
            k_hat = mx.pad(k_hat, [(0, 0), (0, 0), (0, pad), (0, 0)])
            v = mx.pad(v, [(0, 0), (0, 0), (0, pad), (0, 0)])
            beta = mx.pad(beta, [(0, 0), (0, 0), (0, pad)])
            log_alpha = mx.pad(log_alpha, [(0, 0), (0, 0), (0, pad)])
        T_pad = T + pad
        NC = T_pad // C

        qc = q_hat.reshape(B, H, NC, C, DK)
        kc = k_hat.reshape(B, H, NC, C, DK)
        vc = v.reshape(B, H, NC, C, DV)
        bc = beta.reshape(B, H, NC, C)
        lc = log_alpha.reshape(B, H, NC, C)

        _, tril_mask, strict_tril, _ = _get_chunk_tables(C)
        g = mx.cumsum(lc, axis=-1)
        decay_mat = mx.where(tril_mask, mx.exp(mx.minimum(g[..., :, None] - g[..., None, :], 0.0)), 0.0)
        decay_strict = mx.where(strict_tril, decay_mat, 0.0)
        g_end = g[..., -1:]
        aC_bhnc = mx.exp(g_end[..., 0])
        p_tail = mx.exp(g_end - g).astype(dt)
        p_q = mx.exp(g).astype(dt)

        kk = (kc @ mx.swapaxes(kc, -1, -2)).astype(mx.float32)
        A = bc[..., :, None] * decay_strict * kk
        T_inv = invert_unit_lower_tri_fast(A).astype(dt)

        bv = vc * bc.astype(dt)[..., :, None]
        bk = kc * (bc.astype(dt) * p_q)[..., :, None]
        U = T_inv @ bv
        W = T_inv @ bk
        k_tail = kc * p_tail[..., :, None]

        qk = (qc @ mx.swapaxes(kc, -1, -2)).astype(mx.float32)
        qk_causal = (qk * decay_mat).astype(dt)
        q_scaled = qc * p_q[..., :, None]

        S0 = mx.zeros((B, H, DK, DV), dtype=mx.float32) if S_init is None else S_init.astype(mx.float32)
        if pad == 0 and can_use_wy_scan(C, DK, DV):
            S_all, vt_all, S = wy_chunk_scan_fast(U, W, k_tail, aC_bhnc, S0)
        else:
            k_tail_T = mx.swapaxes(k_tail, -1, -2)
            S = S0
            S_list, vt_list = [], []
            for ci in range(NC):
                S_c = S.astype(dt)
                vt = U[:, :, ci] - (W[:, :, ci] @ S_c)
                S_list.append(S_c)
                vt_list.append(vt)
                if ci < NC - 1 or pad == 0:
                    S = aC_bhnc[:, :, ci][:, :, None, None] * S + (k_tail_T[:, :, ci] @ vt).astype(mx.float32)
                else:
                    rem = C - pad
                    g_rem = g[:, :, ci, rem - 1 : rem]
                    a_rem = mx.exp(g_rem)[..., None]
                    p_rem = mx.exp(g_rem - g[:, :, ci, :rem]).astype(dt)
                    k_rem = kc[:, :, ci, :rem, :] * p_rem[..., :, None]
                    S = a_rem * S + (mx.swapaxes(k_rem, -1, -2) @ vt[:, :, :rem, :]).astype(mx.float32)
            S_all = mx.stack(S_list, axis=2)
            vt_all = mx.stack(vt_list, axis=2)

        out = ((q_scaled @ S_all) + (qk_causal @ vt_all)).reshape(B, H, T_pad, DV)[:, :, :T, :]
        return out, S

    def __call__(self, x: mx.array, cache: LayerCache | None = None) -> tuple[mx.array, LayerCache | None]:
        B, T, _ = x.shape
        K = self.k_conv
        qkv = self.in_proj_qkv(x)  # [B, T, qkv_dim]
        z = self.in_proj_z(x).reshape(B, T, self.hv, self.dv)

        # Causal depthwise conv1d + SiLU (exact O(1) ring buffer!)
        if cache is None:
            hist = mx.pad(qkv, [(0, 0), (K - 1, 0), (0, 0)])
            new_ring = None
        else:
            hist = mx.concatenate([cache.ring.astype(qkv.dtype), qkv], axis=1)
            new_ring = hist[:, -(K - 1) :, :]

        w = self.conv1d_w.astype(qkv.dtype)  # [K, qkv_dim] where w[0] is oldest (t-K+1) .. w[K-1] is current (t)
        conv_out = hist[:, 0:T] * w[0]
        for j in range(1, K):
            conv_out = conv_out + hist[:, j : j + T] * w[j]
        conv_out = nn.silu(conv_out)

        q = conv_out[..., : self.qk_dim].reshape(B, T, self.hk, self.dk).transpose(0, 2, 1, 3)
        k = conv_out[..., self.qk_dim : 2 * self.qk_dim].reshape(B, T, self.hk, self.dk).transpose(0, 2, 1, 3)
        v = conv_out[..., 2 * self.qk_dim :].reshape(B, T, self.hv, self.dv).transpose(0, 2, 1, 3)

        # GQA key/query repeat if hv > hk
        if self.hv > self.hk:
            rep = self.hv // self.hk
            q = mx.repeat(q, rep, axis=1)
            k = mx.repeat(k, rep, axis=1)

        # L2-normalized keys & scaled L2-normalized queries (exact Qwen3.5 / Gated-DeltaNet!)
        q_hat = (q.astype(mx.float32) * mx.rsqrt(mx.sum(q.astype(mx.float32) ** 2, axis=-1, keepdims=True) + 1e-6) * self.q_scale).astype(x.dtype)
        k_hat = (k.astype(mx.float32) * mx.rsqrt(mx.sum(k.astype(mx.float32) ** 2, axis=-1, keepdims=True) + 1e-6)).astype(x.dtype)

        # Decay log_alpha <= 0 and write gate beta in (0, 1)
        a_in = self.in_proj_a(x).astype(mx.float32) + self.dt_bias.astype(mx.float32)
        log_alpha = (-mx.exp(self.A_log.astype(mx.float32)) * nn.softplus(a_in)).transpose(0, 2, 1)
        beta = mx.sigmoid(self.in_proj_b(x).astype(mx.float32)).transpose(0, 2, 1)

        if cache is not None and T == 1 and can_use_step_delta(self.dk, self.dv):
            alpha_bh = mx.exp(log_alpha[:, :, 0])
            c_out, S_new = single_step_delta_fast(q_hat, k_hat, v, beta, alpha_bh, cache.S)
        else:
            S_in = cache.S if cache is not None else None
            c_out, S_new = self._wy_scan(q_hat, k_hat, v, beta, log_alpha, S_in)

        # Gated RMSNorm readout: RMSNorm(c_out) * SiLU(z) -> out_proj
        c_t = c_out.transpose(0, 2, 1, 3)  # [B, T, hv, dv]
        gated = self.norm(c_t) * nn.silu(z)
        out = self.out_proj(gated.reshape(B, T, self.v_dim))
        new_cache = LayerCache(ring=new_ring, S=S_new, pos=cache.pos + T) if cache is not None else None
        return out, new_cache


class GorynychGatedAttention(nn.Module):
    """Qwen3.5 GQA 4:1 Gated Partial-RoPE Attention with native Pre-RoPE Semantic BSA upgrade!"""

    def __init__(self, cfg: GorynychQwenConfig):
        super().__init__()
        D = cfg.d_model
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = cfg.num_key_value_heads
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = cfg.attn_head_dim
        self.rotary_dim = int(self.head_dim * cfg.partial_rotary_factor)
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.bsa_window = cfg.bsa_window
        self.bsa_block_size = cfg.bsa_block_size
        self.bsa_top_blocks = cfg.bsa_top_blocks
        self.bsa_int8_paged = cfg.bsa_int8_paged and cfg.bsa_top_blocks > 0
        self.bsa_dim_start = self.rotary_dim if (cfg.bsa_nope_only and self.rotary_dim < self.head_dim) else 0
        self.bsa_prefill_top_blocks = cfg.bsa_prefill_top_blocks

        # Qwen3.5 q_proj packs [Q, Gate] interleaved per head: [B, T, H, 2 * HD]
        self.q_proj = nn.Linear(D, self.n_heads * self.head_dim * 2, bias=False)
        self.k_proj = nn.Linear(D, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(D, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, D, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        if cfg.rope_yarn_factor > 1.0:
            exponents = mx.arange(0, self.rotary_dim, 2, dtype=mx.float32) / self.rotary_dim
            base_freqs = cfg.rope_theta ** exponents
            inv_freq = 1.0 / base_freqs
            rotations = cfg.rope_orig_max_pos / (2.0 * math.pi * base_freqs)
            gamma = mx.clip((rotations - 1.0) / (32.0 - 1.0), 0.0, 1.0)
            inv_yarn = (1.0 - gamma) * (inv_freq / cfg.rope_yarn_factor) + gamma * inv_freq
            self.rope = nn.RoPE(self.rotary_dim, traditional=False, base=None, freqs=(1.0 / inv_yarn).astype(mx.float32))
            # Note: with Partial-RoPE (75% NoPE dims!), keep attention scale untouched so NoPE logits stay calibrated!
        else:
            self.rope = nn.RoPE(self.rotary_dim, traditional=False, base=cfg.rope_theta)

    def init_cache(self, batch_size: int, dtype=mx.bfloat16, max_seq_len: int = 8192):
        if self.bsa_int8_paged:
            return PagedINT8BSACache.allocate(
                batch_size=batch_size,
                n_kv_heads=self.n_kv_heads,
                head_dim=self.head_dim,
                block_size=self.bsa_block_size,
                init_cap=max_seq_len,
            )
        use_bsa = self.bsa_top_blocks > 0
        return SWACache(
            k=mx.zeros((batch_size, self.n_kv_heads, 0, self.head_dim), dtype=dtype),
            v=mx.zeros((batch_size, self.n_kv_heads, 0, self.head_dim), dtype=dtype),
            pos=0,
            k_sum=mx.zeros((batch_size, self.n_kv_heads, 0, self.head_dim), dtype=dtype) if use_bsa else None,
            k_sem_tail=mx.zeros((batch_size, self.n_kv_heads, 0, self.head_dim), dtype=dtype) if use_bsa else None,
        )

    def _select_top_blocks(self, scores: mx.array, k_blk: int) -> mx.array:
        """Select Top-K blocks with causal +1 neighbor propagation (eliminates block-boundary needle splits!)."""
        B, H_kv, n_blk = scores.shape
        if k_blk <= 1:
            return mx.zeros((B, H_kv, 1), dtype=mx.int32)
        # Causal +1 neighbor score propagation: if block b matches keywords, block b+1 (answer continuation)
        # inherits 0.999 * score[b] -> zero duplicate indices, zero boundary splits!
        prev_sc = mx.concatenate([mx.full((B, H_kv, 1), -1e9, dtype=scores.dtype), scores[:, :, :-1]], axis=-1)
        eff_scores = mx.maximum(scores, 0.999 * prev_sc)
        # Always pin block 0 (attention sink) and pick Top-(k_blk-1) from blocks 1..n_blk-1
        rem_scores = eff_scores[:, :, 1:]
        k_rem = k_blk - 1
        top_rem = mx.argpartition(-rem_scores, kth=k_rem - 1, axis=-1)[..., :k_rem].astype(mx.int32) + 1
        sink = mx.zeros((B, H_kv, 1), dtype=mx.int32)
        return mx.stop_gradient(mx.concatenate([sink, top_rem], axis=-1))

    def _int8_bsa_decode(self, q_t: mx.array, q_sem_t: mx.array, cache: PagedINT8BSACache) -> mx.array:
        B, H, _, HD = q_t.shape
        W, B_blk, K_blk = self.bsa_window, self.bsa_block_size, self.bsa_top_blocks
        l_tot = cache.pos
        l_old = max(0, l_tot - W)
        n_blk = l_old // B_blk
        if n_blk <= K_blk:
            # Everything fits inside (K_blk * B_blk + W): attend directly to all l_tot INT8 tokens!
            empty_tb = mx.zeros((B, self.n_kv_heads, 0), dtype=mx.int32)
            return bsa_int8_flash_decode_fast(
                q_t, cache.k_q, cache.k_s, cache.v_q, cache.v_s,
                empty_tb, win_start=0, win_len=l_tot, block_size=B_blk, scale=self.scale,
            )
        scores = bsa_mean_score_fast(
            q_sem_t, cache.k_mean_q, cache.k_blk_s, n_blk=n_blk, dim_start=self.bsa_dim_start
        )
        top_blk = self._select_top_blocks(scores, K_blk)
        return bsa_int8_flash_decode_fast(
            q_t, cache.k_q, cache.k_s, cache.v_q, cache.v_s,
            top_blk, win_start=l_tot - W, win_len=W, block_size=B_blk, scale=self.scale,
        )

    def _int8_bsa_prefill(self, q: mx.array, q_sem: mx.array, cache: PagedINT8BSACache, l_prev: int) -> mx.array:
        """Strictly O(L) Chunked BSA Prefill directly over PagedINT8BSACache (zero full-cache copies!)."""
        B, H, T, HD = q.shape
        H_kv, W, B_blk = self.n_kv_heads, self.bsa_window, self.bsa_block_size
        K_pre = max(self.bsa_top_blocks, self.bsa_prefill_top_blocks)
        l_tot = cache.pos
        l_old = max(0, l_prev - W)
        n_blk = l_old // B_blk
        dt = q.dtype

        if n_blk <= K_pre:
            # Short prefix (<= ~3K): exact causal attention over all l_tot INT8 tokens
            k_all = dequantize_int8_per_token(cache.k_q[:, :, :l_tot, :], cache.k_s[:, :, :l_tot], dt)
            v_all = dequantize_int8_per_token(cache.v_q[:, :, :l_tot, :], cache.v_s[:, :, :l_tot], dt)
            if l_prev == 0:
                return mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=self.scale, mask="causal")
            diff = (mx.arange(T)[:, None] + l_prev) - mx.arange(l_tot)[None, :]
            mask = mx.where(diff >= 0, mx.array(0.0, dtype=dt), mx.array(-1e9, dtype=dt))
            return mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=self.scale, mask=mask)

        # O(L) Sparse Prefill: score sub-windows of 256 tokens (+ final token!) against ALL n_blk bounding boxes
        sub_sz = 256
        scores_acc = None
        for s in range(0, T, sub_sz):
            q_sub = mx.mean(q_sem[:, :, s : min(s + sub_sz, T), :], axis=2, keepdims=True)
            sc = bsa_mean_score_fast(
                q_sub, cache.k_mean_q, cache.k_blk_s, n_blk=n_blk, dim_start=self.bsa_dim_start
            )
            scores_acc = sc if scores_acc is None else mx.maximum(scores_acc, sc)
        # Always include the final token's exact query (crucial when a question ends the prompt!)
        sc_last = bsa_mean_score_fast(
            q_sem[:, :, -1:, :], cache.k_mean_q, cache.k_blk_s, n_blk=n_blk, dim_start=self.bsa_dim_start
        )
        scores_acc = mx.maximum(scores_acc, sc_last)
        top_blk = self._select_top_blocks(scores_acc, K_pre)  # [B, H_kv, K_pre]

        # ZERO-COPY O(1) metadata reshape of full Cap (always a multiple of B_blk!) -> gather ONLY K_pre blocks!
        cap_blk = cache.k_q.shape[2] // B_blk
        k_q_blk = cache.k_q.reshape(B, H_kv, cap_blk, B_blk, HD)
        v_q_blk = cache.v_q.reshape(B, H_kv, cap_blk, B_blk, HD)
        k_s_blk = cache.k_s.reshape(B, H_kv, cap_blk, B_blk)
        v_s_blk = cache.v_s.reshape(B, H_kv, cap_blk, B_blk)

        idx5 = top_blk[..., None, None]
        idx4 = top_blk[..., None]
        k_sel_q = mx.take_along_axis(k_q_blk, idx5, axis=2).reshape(B, H_kv, K_pre * B_blk, HD)
        v_sel_q = mx.take_along_axis(v_q_blk, idx5, axis=2).reshape(B, H_kv, K_pre * B_blk, HD)
        k_sel_s = mx.take_along_axis(k_s_blk, idx4, axis=2).reshape(B, H_kv, K_pre * B_blk)
        v_sel_s = mx.take_along_axis(v_s_blk, idx4, axis=2).reshape(B, H_kv, K_pre * B_blk)

        k_sel = dequantize_int8_per_token(k_sel_q, k_sel_s, dt)
        v_sel = dequantize_int8_per_token(v_sel_q, v_sel_s, dt)

        # Local window + current chunk: [l_prev - W .. l_tot)
        loc_start = l_prev - W
        k_loc = dequantize_int8_per_token(cache.k_q[:, :, loc_start:l_tot, :], cache.k_s[:, :, loc_start:l_tot], dt)
        v_loc = dequantize_int8_per_token(cache.v_q[:, :, loc_start:l_tot, :], cache.v_s[:, :, loc_start:l_tot], dt)

        k_cat = mx.concatenate([k_sel, k_loc], axis=2)  # [B, H_kv, K_pre*B_blk + W + T, HD]
        v_cat = mx.concatenate([v_sel, v_loc], axis=2)

        n_past = K_pre * B_blk + W
        n_kv = n_past + T
        # Causal mask: every query t in [0..T-1] attends to all n_past tokens + current chunk tokens <= t
        q_pos = mx.arange(T)[:, None] + n_past
        k_pos = mx.arange(n_kv)[None, :]
        mask = mx.where(k_pos <= q_pos, mx.array(0.0, dtype=dt), mx.array(-1e9, dtype=dt))
        return mx.fast.scaled_dot_product_attention(q, k_cat, v_cat, scale=self.scale, mask=mask)

    def _bsa_step(self, q_t, q_sem_t, k_full, v_full, k_sum, t_abs: int):
        B, H, _, HD = q_t.shape
        H_kv, G, W, B_blk, K_blk = self.n_kv_heads, self.n_rep, self.bsa_window, self.bsa_block_size, self.bsa_top_blocks
        l_old = max(0, t_abs - W + 1)
        n_blk = l_old // B_blk
        if n_blk <= K_blk:
            return mx.fast.scaled_dot_product_attention(
                q_t, k_full[:, :, : t_abs + 1, :], v_full[:, :, : t_abs + 1, :], scale=self.scale, mask=None
            )
        q_grp = q_sem_t.reshape(B, H_kv, G, 1, HD).astype(mx.float32)
        ks = k_sum[:, :, :n_blk, :].astype(mx.float32)
        scores = mx.max(mx.sum(q_grp * ks[:, :, None, :, :], axis=-1), axis=2)
        top_blk = mx.stop_gradient(mx.argpartition(-scores, kth=K_blk - 1, axis=-1)[..., :K_blk])
        k_blk = k_full[:, :, : n_blk * B_blk, :].reshape(B, H_kv, n_blk, B_blk, HD)
        v_blk = v_full[:, :, : n_blk * B_blk, :].reshape(B, H_kv, n_blk, B_blk, HD)
        idx = top_blk[..., None, None]
        k_sel = mx.take_along_axis(k_blk, idx, axis=2).reshape(B, H_kv, K_blk * B_blk, HD)
        v_sel = mx.take_along_axis(v_blk, idx, axis=2).reshape(B, H_kv, K_blk * B_blk, HD)
        k_loc = k_full[:, :, t_abs - W + 1 : t_abs + 1, :]
        v_loc = v_full[:, :, t_abs - W + 1 : t_abs + 1, :]
        return mx.fast.scaled_dot_product_attention(
            q_t, mx.concatenate([k_sel, k_loc], axis=2), mx.concatenate([v_sel, v_loc], axis=2), scale=self.scale, mask=None
        )

    def __call__(self, x: mx.array, cache: SWACache | None = None) -> tuple[mx.array, SWACache | None]:
        B, T, _ = x.shape
        H, H_kv, HD = self.n_heads, self.n_kv_heads, self.head_dim
        qg = self.q_proj(x).reshape(B, T, H, HD * 2)
        q, gate = qg[..., :HD], qg[..., HD:]
        k = self.k_proj(x).reshape(B, T, H_kv, HD)
        v = self.v_proj(x).reshape(B, T, H_kv, HD).transpose(0, 2, 1, 3)

        q = self.q_norm(q).transpose(0, 2, 1, 3)
        k = self.k_norm(k).transpose(0, 2, 1, 3)
        q_sem, k_sem = q, k

        offset = cache.pos if cache is not None else 0
        q = self.rope(q, offset=offset)
        k = self.rope(k, offset=offset)

        if cache is None:
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask="causal")
            new_cache = None
        elif isinstance(cache, PagedINT8BSACache):
            l_prev = cache.pos
            cache.append(k, v, k_sem)
            if T == 1:
                out = self._int8_bsa_decode(q, q_sem, cache)
            else:
                out = self._int8_bsa_prefill(q, q_sem, cache, l_prev=l_prev)
            new_cache = cache
        else:
            l_prev = cache.k.shape[2]
            k_full = mx.concatenate([cache.k.astype(k.dtype), k], axis=2) if l_prev > 0 else k
            v_full = mx.concatenate([cache.v.astype(v.dtype), v], axis=2) if l_prev > 0 else v

            if self.bsa_top_blocks > 0:
                k_sem_buf = (
                    mx.concatenate([cache.k_sem_tail.astype(k_sem.dtype), k_sem], axis=2)
                    if (cache.k_sem_tail is not None and cache.k_sem_tail.shape[2] > 0)
                    else k_sem
                )
                n_new = k_sem_buf.shape[2] // self.bsa_block_size
                if n_new > 0:
                    take = n_new * self.bsa_block_size
                    new_sum = mx.mean(k_sem_buf[:, :, :take, :].reshape(B, H_kv, n_new, self.bsa_block_size, HD), axis=3)
                    k_sum = (
                        mx.concatenate([cache.k_sum.astype(new_sum.dtype), new_sum], axis=2)
                        if (cache.k_sum is not None and cache.k_sum.shape[2] > 0)
                        else new_sum
                    )
                    k_sem_tail = k_sem_buf[:, :, take:, :]
                else:
                    k_sum = cache.k_sum if cache.k_sum is not None else mx.zeros((B, H_kv, 0, HD), dtype=k_sem.dtype)
                    k_sem_tail = k_sem_buf

                if T == 1:
                    out = self._bsa_step(q, q_sem, k_full, v_full, k_sum, t_abs=l_prev)
                else:
                    # Prefill uses FlashAttention (or exact causal mask) while populating k_sum for BSA decode!
                    mask = "causal" if l_prev == 0 else None
                    if l_prev > 0:
                        l_tot = k_full.shape[2]
                        diff = (mx.arange(T)[:, None] + l_prev) - mx.arange(l_tot)[None, :]
                        mask = mx.where(diff >= 0, mx.array(0.0, dtype=q.dtype), mx.array(-1e9, dtype=q.dtype))
                    out = mx.fast.scaled_dot_product_attention(q, k_full, v_full, scale=self.scale, mask=mask)
                new_cache = SWACache(k=k_full, v=v_full, pos=cache.pos + T, k_sum=k_sum, k_sem_tail=k_sem_tail)
            else:
                if T == 1:
                    out = mx.fast.scaled_dot_product_attention(q, k_full, v_full, scale=self.scale, mask=None)
                elif l_prev == 0:
                    out = mx.fast.scaled_dot_product_attention(q, k_full, v_full, scale=self.scale, mask="causal")
                else:
                    l_tot = k_full.shape[2]
                    diff = (mx.arange(T)[:, None] + l_prev) - mx.arange(l_tot)[None, :]
                    mask = mx.where(diff >= 0, mx.array(0.0, dtype=q.dtype), mx.array(-1e9, dtype=q.dtype))
                    out = mx.fast.scaled_dot_product_attention(q, k_full, v_full, scale=self.scale, mask=mask)
                new_cache = SWACache(k=k_full, v=v_full, pos=cache.pos + T)

        out = out.transpose(0, 2, 1, 3) * mx.sigmoid(gate)
        return self.o_proj(out.reshape(B, T, H * HD)), new_cache


class QwenSwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.up_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, d_model, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class GorynychQwenBlock(nn.Module):
    def __init__(self, cfg: GorynychQwenConfig, is_attn: bool):
        super().__init__()
        self.is_attn = is_attn
        self.ln1 = nn.RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.mixer = GorynychGatedAttention(cfg) if is_attn else GorynychDeltaNet(cfg)
        self.ln2 = nn.RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.mlp = QwenSwiGLU(cfg.d_model, cfg.intermediate_size)
        if cfg.enable_butterfly_moe:
            self.moe = Butterfly2PadeMoE(
                d_model=cfg.d_model,
                n_experts=cfg.n_experts,
                top_k=cfg.top_k,
                n_groups=cfg.pade_groups,
                moe_balance=True,
            )
            # Zero-init output diagonal -> EXACT 0.0000 logit drift at step 0!
            self.moe.s3 = mx.zeros_like(self.moe.s3)
        else:
            self.moe = None

    def __call__(self, x: mx.array, cache=None):
        m_out, new_c = self.mixer(self.ln1(x), cache)
        h = x + m_out
        xn2 = self.ln2(h)
        out = h + self.mlp(xn2)
        if self.moe is not None:
            moe_dt = self.moe.s3.dtype
            out = out + self.moe(xn2.astype(moe_dt)).astype(out.dtype)
        return out, new_c


class GorynychQwen(nn.Module):
    """Transplanted Qwen3.5 -> Gorynych v2 Model (Metal WY-Scan + StepDelta + Pre-RoPE BSA + PLE + Butterfly MoE)."""

    def __init__(self, cfg: GorynychQwenConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = [
            GorynychQwenBlock(cfg, is_attn=((i + 1) % cfg.full_attention_interval == 0))
            for i in range(cfg.n_layers)
        ]
        self.ln_f = nn.RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.ple_layer = cfg.ple_layer
        if 0 <= cfg.ple_layer < cfg.n_layers:
            self.ple = PatternLookupEmbedding(cfg.d_model, cfg.ple_table_size, cfg.ple_dim)
            # Zero-init wv -> EXACT 0.0000 logit drift at step 0!
            self.ple.wv.weight = mx.zeros_like(self.ple.wv.weight)
        else:
            self.ple = None

    def init_cache(self, batch_size: int = 1, dtype=mx.bfloat16, max_seq_len: int = 8192) -> list:
        caches = []
        for blk in self.layers:
            if blk.is_attn:
                caches.append(blk.mixer.init_cache(batch_size, dtype=dtype, max_seq_len=max_seq_len))
            else:
                caches.append(blk.mixer.init_cache(batch_size, dtype=dtype))
        if self.ple is not None:
            caches.append(self.ple.init_cache(batch_size))
        return caches

    def __call__(self, tokens: mx.array, cache: list | None = None):
        x = self.tok_emb(tokens)
        new_cache = [] if cache is not None else None
        ple_in = cache[-1] if (cache is not None and self.ple is not None) else None
        ple_out = None
        for i, blk in enumerate(self.layers):
            if self.ple is not None and i == self.ple_layer:
                ple_dt = self.ple.wv.weight.dtype
                x_ple, ple_out = self.ple(x.astype(ple_dt), tokens, ple_in)
                x = x_ple.astype(x.dtype)
            c_in = cache[i] if cache is not None else None
            x, c_out = blk(x, c_in)
            if new_cache is not None:
                new_cache.append(c_out)
        if new_cache is not None and self.ple is not None:
            new_cache.append(ple_out)
        logits = self.tok_emb.as_linear(self.ln_f(x))
        return logits, new_cache

    def freeze_backbone_unfreeze_gorynych_heads(self) -> int:
        """Freeze 100% of transplanted Qwen backbone; unfreeze ONLY Layer-2 PLE + Butterfly-2 Padé MoE."""
        self.freeze()
        if self.ple is not None:
            self.ple.unfreeze()
        for blk in self.layers:
            if blk.moe is not None:
                blk.moe.unfreeze()
                if blk.moe.moe_balance:
                    blk.moe.freeze(keys=["routing_bias"], recurse=False)
        from mlx.utils import tree_flatten
        return sum(v.size for _, v in tree_flatten(self.trainable_parameters()))

    def update_moe_routing_bias(self, tokens: mx.array, gamma: float = 1e-3) -> tuple[int, int, float]:
        """DeepSeek-V3 Aux-Loss-Free routing bias update (no grad!) across all Butterfly-2 Padé MoE layers."""
        x = self.tok_emb(tokens)
        alive_tot, exp_tot, ent_sum, n_moe = 0, 0, 0.0, 0
        for i, blk in enumerate(self.layers):
            if self.ple is not None and i == self.ple_layer:
                ple_dt = self.ple.wv.weight.dtype
                x_ple, _ = self.ple(x.astype(ple_dt), tokens, None)
                x = x_ple.astype(x.dtype)
            m_out, _ = blk.mixer(blk.ln1(x), None)
            h = x + m_out
            xn2 = blk.ln2(h)
            out = h + blk.mlp(xn2)
            if blk.moe is not None:
                moe = blk.moe
                moe_dt = moe.s3.dtype
                x_m = xn2.astype(moe_dt)
                scores = moe.router(x_m)
                sel = scores + moe.routing_bias.astype(scores.dtype) if moe.moe_balance else scores
                top_idx = mx.argpartition(-sel, kth=moe.top_k - 1, axis=-1)[..., : moe.top_k]
                E = moe.n_experts
                flat = top_idx.reshape(-1)
                counts = mx.sum(flat[:, None] == mx.arange(E, dtype=flat.dtype)[None, :], axis=0).astype(mx.float32)
                frac = counts / mx.maximum(mx.sum(counts), 1.0)
                if moe.moe_balance:
                    target = 1.0 / E
                    moe.routing_bias = moe.routing_bias + gamma * mx.sign(target - frac)
                alive = int(mx.sum(counts > 0).item())
                p = mx.maximum(frac, 1e-12)
                ent = float(-mx.sum(p * mx.log(p)).item()) / math.log(E)
                alive_tot += alive
                exp_tot += E
                ent_sum += ent
                n_moe += 1
                out = out + moe(x_m).astype(out.dtype)
            x = out
        return alive_tot, exp_tot, ent_sum / max(n_moe, 1)


def load_qwen35_into_gorynych(
    donor_dir: Path,
    bsa_top_blocks: int = 0,
    bsa_window: int = 1024,
    enable_butterfly_moe: bool = False,
    ple_layer: int = -1,
    keep_token_ids: list[int] | None = None,
    adapter_dtype=mx.bfloat16,
) -> GorynychQwen:
    """Surgically transplant Qwen3.5 safetensors weights into GorynychQwen (with optional RU+EN vocab pruning!)."""
    cfg = GorynychQwenConfig.from_qwen_config(
        donor_dir / "config.json",
        bsa_top_blocks=bsa_top_blocks,
        bsa_window=bsa_window,
        enable_butterfly_moe=enable_butterfly_moe,
        ple_layer=ple_layer,
    )
    if keep_token_ids is not None:
        cfg.vocab_size = len(keep_token_ids)

    model = GorynychQwen(cfg)
    model.set_dtype(mx.bfloat16)
    if adapter_dtype != mx.bfloat16:
        if model.ple is not None:
            model.ple.set_dtype(adapter_dtype)
        for blk in model.layers:
            if blk.moe is not None:
                blk.moe.set_dtype(adapter_dtype)

    # Load all safetensors shards
    st_files = sorted(donor_dir.glob("model*.safetensors"))
    raw: dict[str, mx.array] = {}
    for sf in st_files:
        raw.update(mx.load(str(sf)))

    p = "model.language_model."
    emb = raw[f"{p}embed_tokens.weight"]
    if keep_token_ids is not None:
        emb = emb[mx.array(keep_token_ids, dtype=mx.int32)]
    model.tok_emb.weight = emb.astype(mx.bfloat16)
    model.ln_f.weight = (raw[f"{p}norm.weight"].astype(mx.float32) + 1.0).astype(mx.bfloat16)

    for i, blk in enumerate(model.layers):
        lp = f"{p}layers.{i}."
        blk.ln1.weight = (raw[f"{lp}input_layernorm.weight"].astype(mx.float32) + 1.0).astype(mx.bfloat16)
        blk.ln2.weight = (raw[f"{lp}post_attention_layernorm.weight"].astype(mx.float32) + 1.0).astype(mx.bfloat16)
        blk.mlp.gate_proj.weight = raw[f"{lp}mlp.gate_proj.weight"].astype(mx.bfloat16)
        blk.mlp.up_proj.weight = raw[f"{lp}mlp.up_proj.weight"].astype(mx.bfloat16)
        blk.mlp.down_proj.weight = raw[f"{lp}mlp.down_proj.weight"].astype(mx.bfloat16)

        if blk.is_attn:
            ap = f"{lp}self_attn."
            blk.mixer.q_proj.weight = raw[f"{ap}q_proj.weight"].astype(mx.bfloat16)
            blk.mixer.k_proj.weight = raw[f"{ap}k_proj.weight"].astype(mx.bfloat16)
            blk.mixer.v_proj.weight = raw[f"{ap}v_proj.weight"].astype(mx.bfloat16)
            blk.mixer.o_proj.weight = raw[f"{ap}o_proj.weight"].astype(mx.bfloat16)
            blk.mixer.q_norm.weight = (raw[f"{ap}q_norm.weight"].astype(mx.float32) + 1.0).astype(mx.bfloat16)
            blk.mixer.k_norm.weight = (raw[f"{ap}k_norm.weight"].astype(mx.float32) + 1.0).astype(mx.bfloat16)
        else:
            dp = f"{lp}linear_attn."
            blk.mixer.in_proj_qkv.weight = raw[f"{dp}in_proj_qkv.weight"].astype(mx.bfloat16)
            blk.mixer.in_proj_z.weight = raw[f"{dp}in_proj_z.weight"].astype(mx.bfloat16)
            blk.mixer.in_proj_a.weight = raw[f"{dp}in_proj_a.weight"].astype(mx.bfloat16)
            blk.mixer.in_proj_b.weight = raw[f"{dp}in_proj_b.weight"].astype(mx.bfloat16)
            # Qwen conv1d.weight is [C, 1, K] -> transpose to [K, C]
            blk.mixer.conv1d_w = mx.transpose(raw[f"{dp}conv1d.weight"][:, 0, :], (1, 0)).astype(mx.bfloat16)
            blk.mixer.A_log = raw[f"{dp}A_log"].astype(mx.float32)
            blk.mixer.dt_bias = raw[f"{dp}dt_bias"].astype(mx.float32)
            # Note: linear_attn.norm.weight is plain weight (mean ~ 0.95, NO +1.0!)
            blk.mixer.norm.weight = raw[f"{dp}norm.weight"].astype(mx.bfloat16)
            blk.mixer.out_proj.weight = raw[f"{dp}out_proj.weight"].astype(mx.bfloat16)

    mx.eval(model.parameters())
    return model


def save_gorynych_checkpoint(model: GorynychQwen, out_dir: Path, tokenizer_json: dict | None = None) -> None:
    """Save full GorynychQwen checkpoint (config.json + model.safetensors + optional tokenizer.json)."""
    from dataclasses import asdict
    from mlx.utils import tree_flatten

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(model.cfg), indent=2))
    if tokenizer_json is not None:
        (out_dir / "tokenizer.json").write_text(json.dumps(tokenizer_json, ensure_ascii=False))
    weights = {k: v for k, v in tree_flatten(model.parameters())}
    mx.save_safetensors(str(out_dir / "model.safetensors"), weights)


def load_gorynych_checkpoint(
    ckpt_dir: Path,
    bsa_top_blocks: int | None = None,
    bsa_window: int | None = None,
    bsa_block_size: int | None = None,
    bsa_int8_paged: bool | None = None,
    bsa_nope_only: bool | None = None,
    bsa_prefill_top_blocks: int | None = None,
    rope_yarn_factor: float | None = None,
    enable_butterfly_moe: bool | None = None,
    ple_layer: int | None = None,
    adapter_dtype=mx.bfloat16,
) -> GorynychQwen:
    """Load a saved GorynychQwen checkpoint (optionally attaching/upgrading zero-init MoE, PLE & 1M INT8 BSA!)."""
    raw_cfg = json.loads((ckpt_dir / "config.json").read_text())
    if bsa_top_blocks is not None:
        raw_cfg["bsa_top_blocks"] = bsa_top_blocks
    if bsa_window is not None:
        raw_cfg["bsa_window"] = bsa_window
    if bsa_block_size is not None:
        raw_cfg["bsa_block_size"] = bsa_block_size
    if bsa_int8_paged is not None:
        raw_cfg["bsa_int8_paged"] = bsa_int8_paged
    if bsa_nope_only is not None:
        raw_cfg["bsa_nope_only"] = bsa_nope_only
    if bsa_prefill_top_blocks is not None:
        raw_cfg["bsa_prefill_top_blocks"] = bsa_prefill_top_blocks
    if rope_yarn_factor is not None:
        raw_cfg["rope_yarn_factor"] = rope_yarn_factor
    if enable_butterfly_moe is not None:
        raw_cfg["enable_butterfly_moe"] = enable_butterfly_moe
    if ple_layer is not None:
        raw_cfg["ple_layer"] = ple_layer
    cfg = GorynychQwenConfig(**raw_cfg)
    model = GorynychQwen(cfg)
    model.set_dtype(mx.bfloat16)
    if adapter_dtype != mx.bfloat16:
        if model.ple is not None:
            model.ple.set_dtype(adapter_dtype)
        for blk in model.layers:
            if blk.moe is not None:
                blk.moe.set_dtype(adapter_dtype)

    saved = mx.load(str(ckpt_dir / "model.safetensors"))
    model.load_weights(list(saved.items()), strict=False)
    mx.eval(model.parameters())
    return model


def save_gorynych_adapters(model: GorynychQwen, path: Path) -> int:
    """Save ONLY our native Gorynych v2 heads (Layer-2 PLE + Butterfly-2 Padé MoE) to safetensors."""
    from mlx.utils import tree_flatten

    path.parent.mkdir(parents=True, exist_ok=True)
    adapters = {}
    for k, v in tree_flatten(model.parameters()):
        if k.startswith("ple.") or ".moe." in k:
            adapters[k] = v
    mx.save_safetensors(str(path), adapters)
    return sum(v.size for v in adapters.values())


def load_gorynych_adapters(model: GorynychQwen, path: Path, dtype=None) -> int:
    """Load saved Gorynych v2 heads (Layer-2 PLE + Butterfly-2 Padé MoE) into a GorynychQwen model."""
    saved = mx.load(str(path))
    if dtype is not None:
        saved = {k: (v if k.endswith("routing_bias") else v.astype(dtype)) for k, v in saved.items()}
    model.load_weights(list(saved.items()), strict=False)
    mx.eval(model.parameters())
    return sum(v.size for v in saved.values())
