"""Detector-Blind Verifiable Capability + Discourse Rewards (`MDV-GRPO`) & Evaluation Scorers.

STRICT ANTI-GOODHART FIREWALL:
- ProseShield v2.2 is NEVER imported, loaded, or queried anywhere on unified-memory / multi-GPU accelerators!
- Rewards use ONLY deterministic factual/numerical/QA verifiers (`Gate-0 v2.2`),
  `DualScaleWMBE` psycholinguistic clarity & entity-DAG grounding, and anti-choppy human
  sentence-length IQR corridors.
"""
from collections import defaultdict
from functools import lru_cache
import math
from pathlib import Path
import re
import sys

import numpy as np

WMBE_BUNDLE_ROOT = Path(os.environ.get("WMBE_BUNDLE_ROOT", "wmbe_bundle"))
STAGE1_SRC_ROOT = Path(os.environ.get("STAGE1_SRC_ROOT", "stage1_src"))
P8_RELEASE_ROOT = Path(os.environ.get("SCIEDIT_RELEASE_ROOT", "sciedit_rlvr"))

WORD_RE = re.compile(r"[A-Za-z0-9]+")
SENT_RE = re.compile(r"(?<=[.!?])\s+")
ANSWER_RE = re.compile(r"(?im)^\s*(?:final(?:\s+answer)?|answer)\s*[:=]\s*[*([ ]*([A-D])\b")
NUM_RE = re.compile(r"(?<![A-Za-z0-9])[-−]?\d+(?:,\d{3})*(?:\.\d+)?%?")

STOCK_HOLLOW_PATTERNS = (
    "these findings collectively",
    "these results collectively",
    "overall, these findings underscore",
    "overall, these results highlight",
    "taken together, these findings",
    "in conclusion, this study underscores",
    "collectively underscore the importance",
    "collectively demonstrate that",
)


@lru_cache(maxsize=1)
def get_wmbe_and_stage1_scorers():
    import os
    import torch
    saved_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ.setdefault("WMBE_BUNDLE_ROOT", str(WMBE_BUNDLE_ROOT))
    for p in (str(STAGE1_SRC_ROOT), str(WMBE_BUNDLE_ROOT), str(P8_RELEASE_ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)
    try:
        import stage1_scoring
        op = stage1_scoring._operator()
        reader = op.reader
    finally:
        if saved_vis is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = saved_vis
    assert torch.cuda.is_available(), "CUDA visibility lost during scorer import"
    return reader, stage1_scoring


def has_degenerative_repetition(text: str) -> bool:
    sents = [s.strip() for s in SENT_RE.split(text.strip()) if len(s.strip()) >= 18]
    if len(sents) >= 3:
        counts = defaultdict(int)
        for s in sents:
            ns = " ".join(WORD_RE.findall(s.casefold()))
            if len(ns.split()) >= 6:
                counts[ns] += 1
        if any(c >= 3 for c in counts.values()):
            return True
    ws = WORD_RE.findall(text.casefold())
    if len(ws) >= 36:
        sh = defaultdict(int)
        for i in range(len(ws) - 7):
            sh[tuple(ws[i : i + 8])] += 1
        if any(c >= 4 for c in sh.values()):
            return True
    return False


def has_stock_hollow_cliche(text: str) -> bool:
    low = text.casefold()
    return any(pat in low for pat in STOCK_HOLLOW_PATTERNS)


def parse_mcq_prediction(text: str) -> str | None:
    clean = re.sub(r"<think>.*?(?:</think>|$)", "", text, flags=re.I | re.S).strip()
    hits = ANSWER_RE.findall(clean)
    if hits:
        return hits[-1].upper()
    single = re.fullmatch(r"\s*([A-D])[.)]?\s*", clean, re.I)
    return single.group(1).upper() if single else None


def anchor_recall_exact(text: str, anchors: list[str]) -> float:
    if not anchors:
        return 1.0
    low = text.casefold()
    matched = 0
    for a in anchors:
        ac = str(a).strip()
        if not ac:
            matched += 1
            continue
        # Numeric boundary awareness
        if re.fullmatch(r"[-−]?\d+(?:\.\d+)?%?", ac):
            pat = r"(?<![0-9.])" + re.escape(ac.casefold()) + r"(?![0-9])"
            if re.search(pat, low):
                matched += 1
        elif ac.casefold() in low:
            matched += 1
    return matched / len(anchors)


def grounded_numeric_precision(source_or_prompt: str, candidate: str) -> float:
    cand_nums = [n.replace("−", "-").replace(",", "") for n in NUM_RE.findall(candidate)]
    if not cand_nums:
        return 1.0
    src_nums = {n.replace("−", "-").replace(",", "") for n in NUM_RE.findall(source_or_prompt)}
    # Allow small ordinal integers 1..10 commonly spelled out or structural
    ok = 0
    for cn in cand_nums:
        if cn in src_nums or cn in {"1", "2", "3", "4", "5", "6", "7", "8", "9", "10"}:
            ok += 1
    return ok / len(cand_nums)


def discourse_and_cadence_components(text: str) -> dict:
    reader, _ = get_wmbe_and_stage1_scorers()
    sents = [s.strip() for s in SENT_RE.split(text.strip()) if len(WORD_RE.findall(s)) >= 3]
    words = WORD_RE.findall(text)
    if len(sents) < 3 or len(words) < 45:
        return {
            "valid": False,
            "wmbe_clarity": 0.0,
            "dag_sink": 0.0,
            "sent_len_iqr": 0.0,
            "staccato_burst": 1.0,
            "hollow_cliche": True,
            "r_wmbe": 0.0,
            "r_cad": 0.0,
        }
    ev = reader.evaluate(text)
    wmbe = float(ev.get("wmbe_v1_clarity_score", 0.0))
    sink = float(ev.get("dag_sink_grounding", 0.0))
    stacc = float(ev.get("micro_staccato_burst", 0.0))
    lengths = [len(WORD_RE.findall(s)) for s in sents]
    iqr = float(np.percentile(lengths, 75) - np.percentile(lengths, 25)) if len(lengths) >= 2 else 0.0
    flags_20_32 = [20 <= L <= 32 for L in lengths]
    triples = max(1, len(lengths) - 2)
    mono3 = sum(all(flags_20_32[j : j + 3]) for j in range(max(0, len(lengths) - 2))) / triples if len(lengths) >= 3 else 0.0

    hollow = bool(ev.get("hollow_tail", False)) or has_stock_hollow_cliche(text)

    # Human cadence corridor: peaks around IQR in [9.0, 16.0] words, penalizes monotone 20-32w runs and choppy splitting
    iqr_score = math.exp(-((max(0.0, 9.0 - iqr)) ** 2) / 20.0 - ((max(0.0, iqr - 20.0)) ** 2) / 50.0)
    r_cad = max(0.0, iqr_score * (1.0 - 0.70 * mono3) * (1.0 - 0.70 * stacc))
    r_wmbe = max(0.0, 0.70 * wmbe + 0.30 * sink)
    return {
        "valid": True,
        "wmbe_clarity": wmbe,
        "dag_sink": sink,
        "sent_len_iqr": iqr,
        "monotone_run3": mono3,
        "staccato_burst": stacc,
        "hollow_cliche": hollow,
        "r_wmbe": r_wmbe,
        "r_cad": r_cad,
    }


def compute_verifiable_grpo_reward(item: dict, raw_text: str, reward_mode: str = "mdv_full") -> float:
    """Compute detector-blind verifiable scalar reward in [0, 1] for GRPO rollouts."""
    clean = re.sub(r"<think>.*?(?:</think>|$)", "", raw_text, flags=re.I | re.S).strip()
    if not clean or has_degenerative_repetition(clean):
        return 0.0

    ttype = item["task_type"]
    if ttype == "quant_qa":
        pred = parse_mcq_prediction(clean)
        if pred is None:
            return 0.0
        is_corr = 1.0 if pred == item["answer"] else 0.0
        has_expl = 1.0 if len(WORD_RE.findall(clean)) >= 8 else 0.6
        return float(is_corr * has_expl)

    # Expository / synthesis tasks (f2d_prose or quad_summary)
    n_prec = grounded_numeric_precision(item["prompt"], clean)
    if n_prec < 0.65:
        return 0.0
    if "required_anchors" in item and item["required_anchors"]:
        rec = anchor_recall_exact(clean, item["required_anchors"])
    else:
        # Grounded content-entity coverage + numeric precision for open quad-domain summaries
        src_nums = list(dict.fromkeys(NUM_RE.findall(item["prompt"])))[:10]
        rec = 0.55 + 0.45 * anchor_recall_exact(clean, src_nums) if src_nums else 0.85

    r_cap = rec * (n_prec ** 2)
    if reward_mode == "cap_only":
        return float(r_cap)

    disc = discourse_and_cadence_components(clean)
    if not disc["valid"]:
        return 0.0
    cliche_mult = 0.25 if disc["hollow_cliche"] else 1.0
    return float((0.45 * r_cap + 0.32 * disc["r_wmbe"] + 0.23 * disc["r_cad"]) * cliche_mult)
