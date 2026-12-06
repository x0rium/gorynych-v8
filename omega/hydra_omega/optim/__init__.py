"""Optimizers and Online Adaptation for «Горыныч v7»: MuonAdamW & TTT-Padé."""

from .grafting import (
    extract_teacher_checkpoints,
    forward_grafted_logits,
    forward_student_prefix,
    forward_student_with_taps,
    graft_stage_loss,
    hidden_align_loss,
    topk_logit_kl_loss,
)
from .muon import MuonAdamW, newton_schulz_5
from .ttt import count_ttt_params, restore_ttt_params, snapshot_ttt_params, ttt_adapt

__all__ = [
    "MuonAdamW",
    "newton_schulz_5",
    "ttt_adapt",
    "snapshot_ttt_params",
    "restore_ttt_params",
    "count_ttt_params",
    "hidden_align_loss",
    "extract_teacher_checkpoints",
    "forward_student_prefix",
    "forward_grafted_logits",
    "graft_stage_loss",
]
