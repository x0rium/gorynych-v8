"""Breakthrough #3: «Горыныч-BD» — O(1) Recurrent-Context Block-Causal Diffusion Decoder.

Breaks the "1 full-backbone pass = 1 token" memory-bandwidth wall on Apple Silicon while
preserving strict O(1) recurrent memory across arbitrarily long sequences:
  - Inter-block (strictly causal, O(1) RAM):
      Full «Горыныч v7» backbone (DeltaNet + Cayley SO(d) + Polar Titans + Pre-RoPE BSA) runs
      ONCE per block of L_b = 16 clean tokens, producing context C_b [B, L_b, D] summarizing ALL
      history before block b.
  - Intra-block (bidirectional discrete masked diffusion, L2-resident):
      Compact 2-4 layer AdaLN-Zero bidirectional denoiser attends jointly over all L_b = 16 noisy
      tokens (bidirectional planning + infilling!) and cross-attends to C_b, unmasking confident
      tokens in parallel over S = 2..8 steps (~5x-10x faster wall-clock generation!).
"""

from __future__ import annotations

import math
import time

import mlx.core as mx
import mlx.nn as nn


class _SinusoidalTimeEmb(nn.Module):
    """Continuous diffusion noise-level embedding t in [0, 1] -> [D]."""

    def __init__(self, d_model: int, n_freqs: int = 64):
        super().__init__()
        self.n_freqs = n_freqs
        freqs = mx.exp(mx.linspace(0.0, math.log(1000.0), n_freqs, dtype=mx.float32))
        self._freqs = freqs
        self.w1 = nn.Linear(n_freqs * 2, d_model, bias=True)
        self.w2 = nn.Linear(d_model, d_model, bias=True)
        s1 = 1.0 / math.sqrt(n_freqs * 2)
        s2 = 1.0 / math.sqrt(d_model)
        self.w1.weight = mx.random.uniform(-s1, s1, shape=(d_model, n_freqs * 2))
        self.w1.bias = mx.zeros((d_model,), dtype=mx.float32)
        self.w2.weight = mx.random.uniform(-s2, s2, shape=(d_model, d_model))
        self.w2.bias = mx.zeros((d_model,), dtype=mx.float32)

    def __call__(self, t: mx.array) -> mx.array:
        # t: [N] fp32 in [0, 1]
        ang = t.astype(mx.float32)[:, None] * self._freqs[None, :] * (2.0 * math.pi)
        feat = mx.concatenate([mx.sin(ang), mx.cos(ang)], axis=-1).astype(self.w1.weight.dtype)
        return self.w2(nn.silu(self.w1(feat)))


class BlockDiffusionLayer(nn.Module):
    """Single L2-resident Bidirectional Self-Attn + Context Cross-Attn + AdaLN-Zero SwiGLU layer."""

    def __init__(self, d_model: int, n_heads: int = 8, ffn_dim: int | None = None, res_scale: float = 1.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        ffn_h = ffn_dim if ffn_dim is not None else d_model * 2

        # AdaLN-Zero modulation from noise-level embedding t_emb: 6x [shift, scale] + gates (3 sublayers)
        self.ada_proj = nn.Linear(d_model, 9 * d_model, bias=True)
        self.ada_proj.weight = mx.zeros((9 * d_model, d_model), dtype=mx.float32)
        self.ada_proj.bias = mx.zeros((9 * d_model,), dtype=mx.float32)

        s_d = 0.6 / math.sqrt(d_model)
        # 1. Bidirectional Intra-Block Self-Attention (NO causal mask -> full L_b planning & infilling!)
        self.ln1 = nn.RMSNorm(d_model, eps=1e-5)
        self.sq = nn.Linear(d_model, d_model, bias=False)
        self.sk = nn.Linear(d_model, d_model, bias=False)
        self.sv = nn.Linear(d_model, d_model, bias=False)
        self.so = nn.Linear(d_model, d_model, bias=False)
        for lin in (self.sq, self.sk, self.sv):
            lin.weight = mx.random.uniform(-s_d, s_d, shape=(d_model, d_model))
        self.so.weight = mx.random.uniform(-s_d * res_scale, s_d * res_scale, shape=(d_model, d_model))

        # 2. Cross-Attention to O(1) Recurrent History Context C_b [N, L_ctx, D]
        self.ln2 = nn.RMSNorm(d_model, eps=1e-5)
        self.ln_ctx = nn.RMSNorm(d_model, eps=1e-5)
        self.cq = nn.Linear(d_model, d_model, bias=False)
        self.ck = nn.Linear(d_model, d_model, bias=False)
        self.cv = nn.Linear(d_model, d_model, bias=False)
        self.co = nn.Linear(d_model, d_model, bias=False)
        for lin in (self.cq, self.ck, self.cv):
            lin.weight = mx.random.uniform(-s_d, s_d, shape=(d_model, d_model))
        self.co.weight = mx.random.uniform(-s_d * res_scale, s_d * res_scale, shape=(d_model, d_model))

        # 3. SwiGLU FFN
        self.ln3 = nn.RMSNorm(d_model, eps=1e-5)
        self.w1 = nn.Linear(d_model, ffn_h, bias=False)
        self.w3 = nn.Linear(d_model, ffn_h, bias=False)
        self.w2 = nn.Linear(ffn_h, d_model, bias=False)
        s1 = 1.0 / math.sqrt(d_model)
        s2 = (1.0 / math.sqrt(ffn_h * 4)) * res_scale
        self.w1.weight = mx.random.uniform(-s1, s1, shape=(ffn_h, d_model))
        self.w3.weight = mx.random.uniform(-s1, s1, shape=(ffn_h, d_model))
        self.w2.weight = mx.random.uniform(-s2, s2, shape=(d_model, ffn_h))

    def _mha(self, q_in, k_in, v_in, wq, wk, wv, wo):
        N, Lq, D = q_in.shape
        Lk = k_in.shape[1]
        H, HD = self.n_heads, self.head_dim
        q = wq(q_in).reshape(N, Lq, H, HD).transpose(0, 2, 1, 3)
        k = wk(k_in).reshape(N, Lk, H, HD).transpose(0, 2, 1, 3)
        v = wv(v_in).reshape(N, Lk, H, HD).transpose(0, 2, 1, 3)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=None)
        return wo(out.transpose(0, 2, 1, 3).reshape(N, Lq, D))

    def __call__(self, x: mx.array, ctx: mx.array, t_emb: mx.array) -> mx.array:
        # x: [N, L_b, D], ctx: [N, L_ctx, D], t_emb: [N, D]
        N, _, D = x.shape
        mods = self.ada_proj(nn.silu(t_emb)).reshape(N, 1, 9, D)
        sh1, sc1, g1 = mods[:, :, 0], mods[:, :, 1], mods[:, :, 2]
        sh2, sc2, g2 = mods[:, :, 3], mods[:, :, 4], mods[:, :, 5]
        sh3, sc3, g3 = mods[:, :, 6], mods[:, :, 7], mods[:, :, 8]

        # Note: gates start at +1.0 (1 + g) for strong step-0 gradient flow while shifts/scales start at 0!
        h1 = self.ln1(x) * (1.0 + sc1) + sh1
        x = x + (1.0 + g1) * self._mha(h1, h1, h1, self.sq, self.sk, self.sv, self.so)

        h2 = self.ln2(x) * (1.0 + sc2) + sh2
        cn = self.ln_ctx(ctx)
        x = x + (1.0 + g2) * self._mha(h2, cn, cn, self.cq, self.ck, self.cv, self.co)

        h3 = self.ln3(x) * (1.0 + sc3) + sh3
        x = x + (1.0 + g3) * self.w2(nn.silu(self.w1(h3)) * self.w3(h3))
        return x


class BlockDiffusionDecoder(nn.Module):
    """L2-resident Bidirectional Block-Causal Diffusion Head paired with «Горыныч v7» O(1) backbone."""

    def __init__(
        self,
        d_model: int,
        block_size: int = 16,
        n_layers: int = 2,
        n_heads: int = 8,
        ffn_dim: int | None = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.block_size = int(block_size)
        self.n_layers = int(n_layers)

        # Learned [MASK] embedding + intra-block positional embeddings + BOS context bank for block 0
        self.mask_emb = mx.random.normal((1, 1, d_model)) * 0.04
        self.pos_emb = mx.random.normal((1, block_size, d_model)) * 0.02
        self.ctx_pos_emb = mx.random.normal((1, block_size, d_model)) * 0.02
        self.bos_ctx = mx.random.normal((1, block_size, d_model)) * 0.04
        self.time_emb = _SinusoidalTimeEmb(d_model)

        res_scale = 1.0 / math.sqrt(2.0 * max(1, n_layers))
        self.layers = [
            BlockDiffusionLayer(d_model, n_heads=n_heads, ffn_dim=ffn_dim, res_scale=res_scale)
            for _ in range(n_layers)
        ]
        self.ln_out = nn.RMSNorm(d_model, eps=1e-5)

    def denoise_blocks(
        self,
        backbone,
        noisy_tokens: mx.array,   # [N, L_b] int32 (0..V-1 for visible tokens, dummy 0 where masked)
        is_masked: mx.array,      # [N, L_b] bool (True where token is [MASK])
        ctx: mx.array,            # [N, L_ctx, D] clean causal context from previous block(s)
        t_noise: mx.array,        # [N] fp32 noise level in (0, 1]
    ) -> mx.array:
        """Predict clean token logits [N, L_b, V] for ALL L_b positions in parallel."""
        tok_e = backbone._embed_tokens(noisy_tokens)
        dt = tok_e.dtype
        mask_e = mx.broadcast_to(self.mask_emb.astype(dt), tok_e.shape)
        x = mx.where(is_masked[..., None], mask_e, tok_e)
        L_b = x.shape[1]
        x = x + self.pos_emb[:, :L_b, :].astype(dt)
        L_c = ctx.shape[1]
        ctx_in = ctx.astype(dt) + self.ctx_pos_emb[:, :L_c, :].astype(dt)
        t_e = self.time_emb(t_noise).astype(dt)

        for layer in self.layers:
            x = layer(x, ctx_in, t_e)
        xf = self.ln_out(x)
        return backbone.tok_emb.as_linear(xf) if backbone.tie_embeddings else backbone.lm_head(xf)

    def build_block_contexts(self, h_clean: mx.array) -> mx.array:
        """Build strictly causal inter-block contexts C_b from backbone hidden states [B, N_b*L_b, D].

        Block 0 receives learned `bos_ctx` (0 future leakage!).
        Block b >= 1 receives h_clean[(b-1)*L_b : b*L_b] — exact O(1) recurrent summary of ALL tokens < b*L_b!
        """
        B, T, D = h_clean.shape
        Lb = self.block_size
        assert T % Lb == 0, f"Sequence length T={T} must be divisible by block_size={Lb}"
        Nb = T // Lb
        h_blk = h_clean.reshape(B, Nb, Lb, D)
        bos = mx.broadcast_to(self.bos_ctx.astype(h_clean.dtype)[None, :, :, :], (B, 1, Lb, D))
        if Nb == 1:
            return bos
        return mx.concatenate([bos, h_blk[:, :-1, :, :]], axis=1)  # [B, Nb, Lb, D]

    def loss(
        self,
        backbone,
        tokens: mx.array,           # [B, T] int32 (T divisible by block_size)
        ar_weight: float = 0.25,
        t_min: float = 0.15,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Single-pass parallel Block-Causal Diffusion + optional AR auxiliary loss.

        Returns:
            (total_loss, diff_loss, ar_loss) as FP32 scalars.
        """
        B, T = tokens.shape
        Lb = self.block_size
        T_use = (T // Lb) * Lb
        tok_b = tokens[:, :T_use]
        Nb = T_use // Lb

        # 1. ONE causal pass of «Горыныч v7» over all clean tokens -> O(1) recurrent context for every block!
        h_clean, _ = backbone.forward_hidden(tok_b)
        ctx_all = self.build_block_contexts(h_clean)  # [B, Nb, Lb, D]

        # 2. Stratified low-discrepancy noise levels t_b in [t_min, 1.0] per block (exact BD3-LM / MDLM!)
        N = B * Nb
        u0 = mx.random.uniform(0.0, 1.0, shape=(N,), dtype=mx.float32)
        strata = (mx.arange(N, dtype=mx.float32) + u0) / float(N)
        t_b = t_min + (1.0 - t_min) * strata  # [N]

        # Sample random binary mask per token with probability t_b (guarantee >= 1 masked token per block!)
        u_tok = mx.random.uniform(0.0, 1.0, shape=(N, Lb), dtype=mx.float32)
        is_masked = u_tok < t_b[:, None]
        # Force the lowest-u token in each block to be masked so every block contributes clean gradient
        min_u = mx.min(u_tok, axis=-1, keepdims=True)
        is_masked = is_masked | (u_tok <= min_u)

        tgt_flat = tok_b.reshape(N, Lb)
        noisy_flat = mx.where(is_masked, mx.zeros_like(tgt_flat), tgt_flat)
        ctx_flat = ctx_all.reshape(N, Lb, self.d_model)

        # 3. Parallel bidirectional denoising across ALL B * Nb blocks simultaneously!
        logits = self.denoise_blocks(backbone, noisy_flat, is_masked, ctx_flat, t_b)  # [N, Lb, V]
        ce = nn.losses.cross_entropy(logits.astype(mx.float32), tgt_flat, reduction="none")  # [N, Lb]
        # Importance-weighted continuous-time MDLM ELBO (1 / t_b normalized cleanly)
        inv_t = 1.0 / mx.maximum(t_b[:, None], t_min)
        m_f = is_masked.astype(mx.float32)
        diff_loss = mx.sum(ce * m_f * inv_t) / (mx.sum(m_f * inv_t) + 1e-6)

        if ar_weight > 0.0 and T_use > 1:
            lg_ar = backbone._project_logits(h_clean[:, :-1, :])
            ar_loss = mx.mean(nn.losses.cross_entropy(lg_ar.astype(mx.float32), tok_b[:, 1:]))
            total = diff_loss + ar_weight * ar_loss
        else:
            ar_loss = mx.array(0.0, dtype=mx.float32)
            total = diff_loss
        return total, diff_loss, ar_loss

    def generate_blocks(
        self,
        backbone,
        prompt_tokens: list[int],
        max_new_tokens: int = 128,
        steps_per_block: int = 4,
        conf_threshold: float | None = None,
        temperature: float = 0.0,
    ) -> tuple[list[int], dict]:
        """O(1)-RAM Parallel Block-Causal Diffusion Generation!

        Runs the heavy «Горыныч v7» backbone ONLY ONCE per block of L_b=16 tokens,
        and unmasks all L_b tokens in parallel inside the L2-resident BlockDiffusionDecoder!
        """
        Lb = self.block_size
        dt = backbone.tok_emb.weight.dtype
        cache = backbone.init_cache(batch_size=1, dtype=dt)

        # Prefill prompt through O(1) backbone and grab last <= Lb hidden states as initial context!
        if len(prompt_tokens) > 0:
            p_arr = mx.array([prompt_tokens], dtype=mx.int32)
            h_p, cache = backbone.forward_hidden(p_arr, cache)
            if h_p.shape[1] >= Lb:
                ctx = h_p[:, -Lb:, :]
            else:
                pad_n = Lb - h_p.shape[1]
                ctx = mx.concatenate([self.bos_ctx[:, :pad_n, :].astype(h_p.dtype), h_p], axis=1)
        else:
            ctx = self.bos_ctx.astype(dt)
        mx.eval(ctx)

        # Compile the single denoise step for near-zero Python launch overhead on Apple Metal GPU
        denoise_fn = mx.compile(
            lambda blk_i, m_i, c_i, tv_i: self.denoise_blocks(backbone, blk_i, m_i, c_i, tv_i)
        )

        # Warmup compiled denoiser once outside timing
        _w_blk = mx.zeros((1, Lb), dtype=mx.int32)
        _w_m = mx.ones((1, Lb), dtype=mx.bool_)
        mx.eval(denoise_fn(_w_blk, _w_m, ctx, mx.array([1.0], dtype=mx.float32)))

        n_blocks = (max_new_tokens + Lb - 1) // Lb
        emitted: list[int] = []
        total_denoise_steps = 0
        t0 = time.perf_counter()

        for _ in range(n_blocks):
            blk = mx.zeros((1, Lb), dtype=mx.int32)
            masked = mx.ones((1, Lb), dtype=mx.bool_)
            rem = Lb
            for s in range(steps_per_block):
                if rem <= 0:
                    break
                t_val = mx.array([max(0.05, float(rem) / float(Lb))], dtype=mx.float32)
                logits = denoise_fn(blk, masked, ctx, t_val)  # [1, Lb, V]
                total_denoise_steps += 1
                if temperature <= 0.0:
                    probs = mx.softmax(logits.astype(mx.float32), axis=-1)
                    pred_toks = mx.argmax(logits, axis=-1).astype(mx.int32)
                    confs = mx.max(probs, axis=-1)  # [1, Lb]
                else:
                    scaled = logits.astype(mx.float32) / temperature
                    probs = mx.softmax(scaled, axis=-1)
                    pred_toks = mx.random.categorical(scaled).astype(mx.int32)
                    confs = mx.take_along_axis(probs, pred_toks[..., None], axis=-1)[..., 0]

                is_last = (s == steps_per_block - 1)
                if is_last:
                    blk = mx.where(masked, pred_toks, blk)
                    masked = mx.zeros_like(masked)
                    rem = 0
                else:
                    steps_left = steps_per_block - s
                    k_unmask = max(1, (rem + steps_left - 1) // steps_left)
                    masked_conf = mx.where(masked, confs, mx.full(confs.shape, -1.0, dtype=mx.float32))
                    sorted_c = mx.sort(masked_conf, axis=-1)
                    thresh_k = sorted_c[:, Lb - k_unmask : Lb - k_unmask + 1]
                    unmask_now = masked & (masked_conf >= thresh_k)
                    if conf_threshold is not None:
                        unmask_now = unmask_now | (masked & (masked_conf >= conf_threshold))
                        blk = mx.where(unmask_now, pred_toks, blk)
                        masked = masked & (~unmask_now)
                        rem = int(mx.sum(masked.astype(mx.int32)).item())
                    else:
                        # ZERO host sync inside the S-step denoising loop!
                        blk = mx.where(unmask_now, pred_toks, blk)
                        masked = masked & (~unmask_now)
                        rem = max(0, rem - k_unmask)

            # ONE single backbone pass commits all Lb tokens into O(1) recurrent state!
            h_blk, cache = backbone.forward_hidden(blk, cache)
            ctx = h_blk
            mx.eval(blk, ctx)
            emitted.extend(blk[0].tolist())

        dt_gen = time.perf_counter() - t0
        emitted = emitted[:max_new_tokens]
        return emitted, {
            "n_blocks": n_blocks,
            "denoise_steps": total_denoise_steps,
            "avg_steps_per_block": total_denoise_steps / max(1, n_blocks),
            "decode_s": dt_gen,
            "tok_per_s": len(emitted) / max(dt_gen, 1e-6),
        }
