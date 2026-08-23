"""
Scoring for the transfer evaluation. Every answer key is a deterministic
artefact — the gate suite, the parser, or the merge kernel — so there is no LLM
judge anywhere in this file: no judging cost, no judge bias.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path


import families  # noqa: E402
import gates as G  # noqa: E402
# The reference parser and merge kernel ship at the repository root.
import sys as _sys
from pathlib import Path as _Path
for _p in (_Path(__file__).resolve().parents[3], _Path(__file__).resolve().parent):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

from wcy_parser import flatten, parse_wcy  # type: ignore # noqa: E402
from wcy_merge import document_from_lines, merge_documents  # type: ignore # noqa: E402

FAMILY_IDS = [f"F{i}" for i in range(1, 10)]
NAME_TO_ID = {v["name"]: k for k, v in families.FAMILY_META.items()}


# ── T1 ──────────────────────────────────────────────────────────────────────

def parse_inline_labels(text: str) -> dict[int, str]:
    """
    `{stripped_line_number: family_id}` from a model-produced annotated trace.

    A `~ fam=` meta line annotates the step ABOVE it, so the key is that step's
    line number in the trace with meta lines removed — which is the numbering
    `families.annotate` uses on the same document.
    """
    out: dict[int, str] = {}
    n = 0
    for raw in text.split("\n"):
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        m = re.match(r"~\s*fam=(\w+)", s)
        if m:
            fam = m.group(1).upper()
            fid = fam if fam in families.FAMILY_META else NAME_TO_ID.get(fam)
            if fid and n:
                out[n] = fid
            continue          # meta line does not advance stripped numbering
        n += 1
    return out


def macro_f1(pred: dict[int, str], gold: dict[int, str]) -> tuple[float, dict]:
    """Macro-F1 over the nine families, on lines either side labelled."""
    per = {}
    f1s = []
    for fid in FAMILY_IDS:
        tp = sum(1 for k, v in pred.items() if v == fid and gold.get(k) == fid)
        fp = sum(1 for k, v in pred.items() if v == fid and gold.get(k) != fid)
        fn = sum(1 for k, v in gold.items() if v == fid and pred.get(k) != fid)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        # A family absent from BOTH pred and gold is undefined, not zero;
        # averaging zeros over absent classes would understate the score.
        if tp + fp + fn:
            f1s.append(f1)
        per[fid] = {"tp": tp, "fp": fp, "fn": fn, "f1": round(f1, 3)}
    return (sum(f1s) / len(f1s) if f1s else 0.0), per


def score_t1(raw_trace: str, kind: str, condition: str) -> dict:
    """Gate pass on the model's trace, plus annotation F1 in the annotated arm."""
    stripped = families.strip_inline(raw_trace)
    res: dict = {}
    g = G.run_gates(stripped, kind)
    res["gate_pass"] = bool(g["all_pass"])
    res["gate_failed"] = g["failed"]
    res["n_lines"] = len(G.candidate_lines(stripped))

    if condition == "annotated":
        pred = parse_inline_labels(raw_trace)
        try:
            gold = {a["line"]: a["family_id"]
                    for a in families.annotate(stripped)}
        except Exception:  # noqa: BLE001
            gold = {}
        f1, per = macro_f1(pred, gold)
        res["annotation_f1"] = round(f1, 4)
        res["n_pred_labels"] = len(pred)
        res["n_gold_labels"] = len(gold)
        res["per_family"] = per
        res["exact_label_agreement"] = (
            round(sum(1 for k, v in pred.items() if gold.get(k) == v)
                  / max(len(pred), 1), 4))
    return res


# ── T2 ──────────────────────────────────────────────────────────────────────

def score_t2(answer: dict | None, gold_law: str) -> dict:
    if not isinstance(answer, dict):
        return {"correct": False, "parsed": False, "pred": None}
    pred = str(answer.get("violated_law") or "").strip()
    return {"correct": pred == gold_law, "parsed": True, "pred": pred}


# ── T4 ──────────────────────────────────────────────────────────────────────

def kernel_conflict_tags(src_a: str, src_b: str) -> set[str]:
    """Ground truth: the tags the merge kernel itself puts in CON."""
    doc_a = document_from_lines(flatten(parse_wcy(src_a)), label="A")
    doc_b = document_from_lines(flatten(parse_wcy(src_b)), label="B")
    merged = merge_documents(doc_a, doc_b)
    con = set()
    for t in merged.tags():
        st = merged.state(t)
        rail = getattr(st, "rail", None) or str(st)
        if str(rail).upper().endswith("C") or str(rail).upper() == "CON":
            con.add(t)
    return con


def score_t4(answer: dict | None, gold: set[str]) -> dict:
    if not isinstance(answer, dict):
        return {"exact": False, "jaccard": 0.0, "parsed": False}
    pred = {str(t).strip() for t in (answer.get("conflict_tags") or [])}
    inter = pred & gold
    union = pred | gold
    return {
        "exact": pred == gold,
        "jaccard": round(len(inter) / len(union), 4) if union else 1.0,
        "parsed": True,
        "pred": sorted(pred),
        "gold": sorted(gold),
    }
