"""Deterministic Verifiers (RLVR Rewards + Exact Eval Metrics) for «Горыныч v8-0.5B-Agent-1M»."""

from __future__ import annotations

import json
import re
import string

TC_BEG = "<｜tool▁call▁begin｜>"
TC_END = "<｜tool▁call▁end｜>"
EOS = "<｜end▁of▁sentence｜>"


def _norm_text(s: str) -> str:
    s = s.strip().lower()
    s = s.replace("`", "").strip()
    s = re.sub(r"\s+", " ", s)
    return s.strip(string.punctuation + " ")


def _norm_val(v):
    if isinstance(v, str):
        return _norm_text(v)
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return round(float(v), 4)
    if isinstance(v, list):
        return [_norm_val(x) for x in v]
    if isinstance(v, dict):
        return {str(k).strip().lower(): _norm_val(val) for k, val in v.items()}
    return v


def extract_tool_call_json(text: str) -> tuple[dict | None, bool]:
    """Return (parsed_dict_or_None, has_clean_tags)."""
    s = text.split(EOS)[0].strip()
    has_tags = (TC_BEG in s) and (TC_END in s)
    if has_tags:
        inner = s.split(TC_BEG, 1)[1].split(TC_END, 1)[0].strip()
        # Penalize trailing junk after TC_END
        trailing = s.split(TC_END, 1)[1].strip()
        clean_tags = (len(trailing) == 0) and (len(s.split(TC_BEG, 1)[0].strip()) == 0)
    else:
        m = re.search(r"\{.*\}", s, flags=re.DOTALL)
        inner = m.group(0).strip() if m else ""
        clean_tags = False
    if not inner:
        return None, False
    try:
        obj = json.loads(inner)
        if isinstance(obj, dict):
            return obj, clean_tags
    except Exception:
        pass
    return None, False


def verify_tool_call(pred_text: str, gold_tool: dict) -> tuple[float, dict]:
    """Graded RLVR verifier in [0.0, 1.0] for strict MCP/API tool calling."""
    obj, clean_tags = extract_tool_call_json(pred_text)
    if obj is None:
        return 0.0, {"valid_json": False, "name_match": False, "exact_match": False}

    reward = 0.15 + (0.10 if clean_tags else 0.0)
    pred_name = str(obj.get("name", "")).strip()
    gold_name = str(gold_tool.get("name", "")).strip()
    name_ok = (pred_name == gold_name)
    if name_ok:
        reward += 0.25

    pred_args = obj.get("arguments", {})
    if isinstance(pred_args, str):
        try:
            pred_args = json.loads(pred_args)
        except Exception:
            pred_args = {}
    gold_args = gold_tool.get("arguments", {})
    if not isinstance(pred_args, dict):
        return reward, {"valid_json": True, "name_match": name_ok, "exact_match": False}

    if len(gold_args) == 0:
        exact = name_ok and (len(pred_args) == 0)
        if len(pred_args) == 0:
            reward += 0.50
        return reward, {"valid_json": True, "name_match": name_ok, "exact_match": exact}

    gold_keys = set(gold_args.keys())
    pred_keys = set(pred_args.keys())
    key_f1 = (2.0 * len(gold_keys & pred_keys)) / max(1, len(gold_keys) + len(pred_keys))
    reward += 0.20 * key_f1

    n_val_match = 0
    for k, gv in gold_args.items():
        if k in pred_args and _norm_val(pred_args[k]) == _norm_val(gv):
            n_val_match += 1
    val_acc = n_val_match / len(gold_args)
    reward += 0.30 * val_acc

    exact = name_ok and (gold_keys == pred_keys) and (n_val_match == len(gold_args))
    return min(1.0, reward), {"valid_json": True, "name_match": name_ok, "exact_match": exact}


def verify_long_qa(pred_text: str, gold_answers: list[str], unanswerable: bool = False) -> tuple[float, dict]:
    """Graded RLVR verifier in [0.0, 1.0] for Long-Context Exact Retrieval / Multi-Needle / SQuAD-v2."""
    s = pred_text.split(EOS)[0].strip()
    if not s:
        return 0.0, {"exact_match": False, "contains_match": False}

    # Penalize hallucinated tool tags or markdown/RAG garbage
    if TC_BEG in s or "Document Id:" in s or "<h2>" in s:
        return 0.0, {"exact_match": False, "contains_match": False}

    pred_n = _norm_text(s)
    gold_ns = [_norm_text(g) for g in gold_answers if g]
    if not gold_ns:
        return 0.0, {"exact_match": False, "contains_match": False}

    if unanswerable:
        hit = ("not found" in pred_n) or ("not in the context" in pred_n) or ("cannot be answered" in pred_n)
        concise = len(s) <= 45
        r = (0.85 + (0.15 if concise else 0.0)) if hit else 0.0
        return r, {"exact_match": hit and concise, "contains_match": hit}

    # Exact match
    exact = any(pred_n == gn for gn in gold_ns)
    if exact:
        # Full 1.0 if crisp and clean (no backticks or long rambling)
        clean = ("`" not in s) and (len(s) <= max(len(g) for g in gold_answers) + 12)
        return (1.0 if clean else 0.90), {"exact_match": True, "contains_match": True}

    # Contains match (partial credit, scaled down if verbose rambling!)
    contains = any(gn and (gn in pred_n) for gn in gold_ns)
    if contains:
        gold_len = max(1, min(len(gn) for gn in gold_ns if gn))
        ratio = min(1.0, (gold_len + 16) / max(len(pred_n), 1))
        return 0.45 + 0.35 * ratio, {"exact_match": False, "contains_match": True}

    # Token overlap F1 (soft shaping signal for multi-needle / multi-word answers!)
    pred_toks = set(pred_n.split())
    best_f1 = 0.0
    for gn in gold_ns:
        gt = set(gn.split())
        if gt and pred_toks:
            ov = len(pred_toks & gt)
            f1 = 2.0 * ov / (len(pred_toks) + len(gt))
            best_f1 = max(best_f1, f1)
    return 0.30 * best_f1, {"exact_match": False, "contains_match": False}


def score_task(pred_text: str, task: dict) -> tuple[float, dict]:
    ttype = task.get("task_type")
    if ttype == "tool_call":
        return verify_tool_call(pred_text, task["gold_tool"])
    elif ttype == "long_qa":
        return verify_long_qa(pred_text, task["gold_answers"], unanswerable=bool(task.get("unanswerable", False)))
    else:
        # no_tool negative: reward NOT emitting tool_call tags and giving a non-empty concise answer
        s = pred_text.split(EOS)[0].strip()
        ok = (len(s) >= 5) and (TC_BEG not in s) and (TC_END not in s)
        return (1.0 if ok else 0.0), {"exact_match": ok}
