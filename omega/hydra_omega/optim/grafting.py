"""Breakthrough #1: Progressive Architectural Grafting («Корабль Тесея» -> Zero-Teacher Emergence).

Replaces a pretrained donor/teacher model stage-by-stage with pure «Горыныч v8» blocks
(DeltaNet + Cayley SO(d) + Polar Titans + K15 Flash-TopK + 4-stream mHC + Canon-AC),
using the live frozen teacher tail to deliver dense hidden-state + end-to-end CE/KL gradients,
then detaches the teacher completely (`alpha_teacher -> 0`) for autonomous post-training!
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn


def hidden_align_loss(h_student: mx.array, h_teacher: mx.array, eps: float = 1e-5) -> mx.array:
    """Scale-invariant RMS-normalized MSE + Cosine alignment loss between [B, T, D] hidden states."""
    hs = h_student.astype(mx.float32)
    ht = mx.stop_gradient(h_teacher.astype(mx.float32))

    # Scale-normalized MSE (invariant to layerwise RMS growth across depth 0..23!)
    rms_t = mx.sqrt(mx.mean(ht * ht, axis=-1, keepdims=True) + eps)
    mse = mx.mean(((hs - ht) / rms_t) ** 2)

    # Direction alignment (1 - cosine similarity)
    hs_n = hs * mx.rsqrt(mx.sum(hs * hs, axis=-1, keepdims=True) + eps)
    ht_n = ht * mx.rsqrt(mx.sum(ht * ht, axis=-1, keepdims=True) + eps)
    cos_loss = mx.mean(1.0 - mx.sum(hs_n * ht_n, axis=-1))
    return 0.5 * mse + 0.5 * cos_loss


def extract_teacher_checkpoints(
    teacher,
    tokens: mx.array,
    tap_layers: tuple[int, ...],
    return_topk_logits: int = 0,
):
    """Run frozen teacher once (no grads) and capture hidden states at `tap_layers` (+ optional Top-K logits!)."""
    tap_set = set(tap_layers)
    x = teacher.tok_emb(tokens)
    captured: dict[int, mx.array] = {}
    for i, blk in enumerate(teacher.layers):
        x, _ = blk(x, None)
        if i in tap_set:
            captured[i] = mx.stop_gradient(x)
    taps = [captured[i] for i in tap_layers]
    if return_topk_logits > 0:
        lg_t = teacher.tok_emb.as_linear(teacher.ln_f(x)).astype(mx.float32)  # [B, T, V]
        K = int(return_topk_logits)
        top_idx = mx.stop_gradient(mx.argpartition(-lg_t, kth=K - 1, axis=-1)[..., :K])
        top_lg = mx.stop_gradient(mx.take_along_axis(lg_t, top_idx, axis=-1))
        return taps, top_idx, top_lg
    return taps


def topk_logit_kl_loss(
    student_logits: mx.array,
    teacher_top_idx: mx.array,
    teacher_top_logits: mx.array,
    temperature: float = 1.0,
) -> mx.array:
    """Exact Full-Denominator Top-K Knowledge Distillation KL(p_teacher^{topK} || p_student^{full})!

    Uses the FULL-VOCAB logsumexp over all V logits for student so all V - K non-top tokens are
    explicitly suppressed while matching the teacher's exact Top-K probability distribution!
    """
    T = float(temperature)
    lg_s = student_logits.astype(mx.float32) / T
    lse_full = mx.logsumexp(lg_s, axis=-1, keepdims=True)  # [B, T, 1] exact full-vocab partition function!
    s_top = mx.take_along_axis(lg_s, teacher_top_idx, axis=-1)
    log_p_s = s_top - lse_full

    t_top = teacher_top_logits.astype(mx.float32) / T
    p_t = mx.softmax(t_top, axis=-1)
    log_p_t = t_top - mx.logsumexp(t_top, axis=-1, keepdims=True)
    return (T * T) * mx.mean(mx.sum(p_t * (log_p_t - log_p_s), axis=-1))


def forward_student_with_taps(student, tokens: mx.array, tap_layers: tuple[int, ...]) -> tuple[mx.array, list[mx.array]]:
    """Run full pure HydraOmega student and return (logits, list of [B, T, D] hidden states at `tap_layers`)."""
    tap_set = set(tap_layers)
    x = student._embed_tokens(tokens)
    depth_hist = [x] if student.cfg.attn_res else None
    if student.use_mhc:
        x = mx.repeat(x[:, :, None, :], student.cfg.mhc_streams, axis=2)
    x0 = x if student.cfg.x0_residual else None
    v0 = None
    captured: dict[int, mx.array] = {}

    for step, layer in enumerate(student.layers):
        x = student._apply_depth_attn_res(x, depth_hist, step)
        if student.ple is not None and step == student.ple_layer:
            x, _ = student._apply_ple_streams(x, tokens, None)
        if student.cfg.value_residual and v0 is None:
            x, _, v0 = layer(x, None, loop_idx=0, x0=x0, return_v=True)
        else:
            x, _ = layer(x, None, loop_idx=0, v0=v0, x0=x0)
        student._record_depth(depth_hist, x)
        if step in tap_set:
            captured[step] = mx.mean(x, axis=2) if student.use_mhc else x

    h_final = mx.mean(x, axis=2) if student.use_mhc else x
    logits = student._project_logits(h_final)
    return logits, [captured[i] for i in tap_layers]


def forward_student_prefix(student, tokens: mx.array, n_student_layers: int) -> mx.array:
    """Run the first `n_student_layers` of a pure HydraOmega («Горыныч v8») model, returning [B, T, D]."""
    x = student._embed_tokens(tokens)
    depth_hist = [x] if student.cfg.attn_res else None
    if student.use_mhc:
        x = mx.repeat(x[:, :, None, :], student.cfg.mhc_streams, axis=2)
    x0 = x if student.cfg.x0_residual else None
    v0 = None

    for step in range(n_student_layers):
        layer = student.layers[step]
        x = student._apply_depth_attn_res(x, depth_hist, step)
        if student.ple is not None and step == student.ple_layer:
            x, _ = student._apply_ple_streams(x, tokens, None)
        if student.cfg.value_residual and v0 is None:
            x, _, v0 = layer(x, None, loop_idx=0, x0=x0, return_v=True)
        else:
            x, _ = layer(x, None, loop_idx=0, v0=v0, x0=x0)
        student._record_depth(depth_hist, x)

    return mx.mean(x, axis=2) if student.use_mhc else x


def forward_grafted_logits(
    student,
    teacher,
    tokens: mx.array,
    n_student_layers: int,
    teacher_start_layer: int,
) -> tuple[mx.array, mx.array]:
    """Hybrid Ship-of-Theseus forward pass:
      tokens -> student.layers[:n_student_layers] -> h_mid -> teacher.layers[teacher_start_layer:] -> logits.

    When `teacher_start_layer >= len(teacher.layers)` (100% replaced!), runs 100% pure autonomous student!
    Returns:
        (logits [B, T, V], h_mid [B, T, D])
    """
    h_mid = forward_student_prefix(student, tokens, n_student_layers)
    if teacher_start_layer >= len(teacher.layers):
        logits = student._project_logits(h_mid)
        return logits, h_mid

    x = h_mid.astype(teacher.tok_emb.weight.dtype)
    for blk in teacher.layers[teacher_start_layer:]:
        x, _ = blk(x, None)
    logits = teacher.tok_emb.as_linear(teacher.ln_f(x))
    return logits, h_mid


def graft_stage_loss(
    student,
    teacher,
    tokens: mx.array,
    targets: mx.array,
    n_student_layers: int,
    teacher_start_layer: int,
    h_teacher_target: mx.array | None = None,
    align_weight: float = 1.0,
    ce_weight: float = 1.0,
) -> mx.array:
    """Joint Hidden-State Alignment + End-to-End Hybrid CE loss for a progressive grafting stage."""
    logits, h_mid = forward_grafted_logits(student, teacher, tokens, n_student_layers, teacher_start_layer)
    loss = mx.array(0.0, dtype=mx.float32)
    if ce_weight > 0.0:
        loss = loss + ce_weight * mx.mean(nn.losses.cross_entropy(logits.astype(mx.float32), targets))
    if h_teacher_target is not None and align_weight > 0.0:
        loss = loss + align_weight * hidden_align_loss(h_mid, h_teacher_target)
    return loss
