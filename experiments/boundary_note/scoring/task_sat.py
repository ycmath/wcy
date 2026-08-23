"""
Task-satisfaction checks — the reward-hacking defence (VITL_DESIGN §1.2).

The nine gates are CONDITIONAL: with no conflict, no query and no merge, G3/G4/
G5/G8 pass vacuously. Measured directly, a one-line trace
(`. temperature=38  from=chart`) passes all nine. So gate-pass alone, used as a
training reward, has its optimum at a document that asserts nothing — and the
collapse would read as a perfect score.

These checks are ANDed with the gates. Every threshold was calibrated against
the 100-quad gold corpus: the first draft passed 0/100 of it, which would have
starved the loop; the calibrated set passes 87/100 while rejecting every
degenerate case tried.

S2b and S3 are the load-bearing ones: by requiring a real conflict and a real
query they turn the conditional gates into unconditional ones.
"""

from __future__ import annotations

import re
from typing import Any

# The reference parser and merge kernel ship at the repository root.
import sys as _sys
from pathlib import Path as _Path
for _p in (_Path(__file__).resolve().parents[3], _Path(__file__).resolve().parent):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

from wcy_parser import flatten, parse_wcy  # type: ignore
import families

TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")

# Calibrated on the gold corpus (see module docstring). Each is roughly the
# gold p10, so ~90% of reference traces clear each individual check.
TH = {
    "lines": 12,        # S1  gold: min 3, p10 15, median 19
    "records": 1,       # S2a resolve/obstruction records
    "conflict": 1,      # S2b of those, was=C resolves or obstructions
    "voids": 1,         # S3  `?` emitted (G4 forces closure)
    "F1": 3,            # S4  observations
    "F3F5": 1,          # S4  resolution or obstruction family
    "tags": 8,          # S6  distinct tags
    "fromfrac": 0.35,   # S7  fraction of lines carrying from= (refs OR labels)
}


def features(trace: str, source: str = "") -> dict[str, Any]:
    """Deterministic features. Never raises — a malformed trace scores zero."""
    try:
        lines = flatten(parse_wcy(trace))
    except Exception:  # noqa: BLE001
        return {"n": 0, "records": 0, "conflict": 0, "voids": 0, "F1": 0,
                "F3F5": 0, "tags": 0, "fromfrac": 0.0, "grounding": 0.0,
                "dupfree": False, "parse_error": True}
    n = len(lines)
    try:
        fam = families.family_distribution(families.annotate(trace))
    except Exception:  # noqa: BLE001
        fam = {}

    records = [l for l in lines
               if l.kind in ("resolve", "obstruction") and l.record is not None]
    conflict = sum(1 for l in records
                   if l.kind == "obstruction"
                   or (getattr(l.record, "was", "") or "").upper() == "C")
    voids = sum(1 for l in lines if getattr(l, "is_void", False))

    # Grounding is MONITORED, never filtered: gold traces rename source phrases
    # (`fever_over_38`), so their literal token reuse is only ~0.06 at the
    # median. A 40% threshold rejected 94% of the reference corpus.
    src = (source or "").lower()
    src_toks = {t.lower() for t in TOKEN.findall(src)}
    vals: set[str] = set()
    for l in lines:
        if l.phase not in (".", ":"):
            continue
        for slot in getattr(l, "slots", []):
            for t in TOKEN.findall(str(getattr(slot, "value", "") or "")):
                if len(t) >= 3:
                    vals.add(t.lower())
    grounding = (sum(1 for t in vals if t in src_toks or t in src) / len(vals)
                 if vals else 0.0)

    with_from = sum(1 for l in lines
                    if getattr(l, "from_refs", None) or getattr(l, "from_labels", None))
    tags = {s.key for l in lines for s in getattr(l, "slots", [])}
    raw = [x.strip() for x in trace.split("\n")
           if x.strip() and not x.strip().startswith("#")]

    return {"n": n, "records": len(records), "conflict": conflict,
            "voids": voids, "F1": fam.get("F1", 0),
            "F3F5": fam.get("F3", 0) + fam.get("F5", 0),
            "tags": len(tags), "fromfrac": (with_from / n) if n else 0.0,
            "grounding": grounding, "dupfree": len(raw) == len(set(raw)),
            "parse_error": False}


def check(trace: str, source: str = "") -> tuple[bool, list[str], dict]:
    """(passed, list of failed check ids, feature dict)."""
    f = features(trace, source)
    failed = []
    if f["n"] < TH["lines"]:
        failed.append("S1_lines")
    if f["records"] < TH["records"]:
        failed.append("S2a_records")
    if f["conflict"] < TH["conflict"]:
        failed.append("S2b_conflict")
    if f["voids"] < TH["voids"]:
        failed.append("S3_voids")
    if f["F1"] < TH["F1"] or f["F3F5"] < TH["F3F5"]:
        failed.append("S4_family_mix")
    if f["tags"] < TH["tags"] or not f["dupfree"]:
        failed.append("S6_diversity")
    if f["fromfrac"] < TH["fromfrac"]:
        failed.append("S7_citation")
    return (not failed), failed, f


def composition(feats: list[dict]) -> dict:
    """Distribution summary of accepted samples, for collapse monitoring."""
    def q(key, pct):
        v = sorted(f[key] for f in feats)
        return round(v[min(int(len(v) * pct / 100), len(v) - 1)], 3) if v else 0

    if not feats:
        return {"n_samples": 0}
    return {
        "n_samples": len(feats),
        "lines": {"p10": q("n", 10), "median": q("n", 50), "p90": q("n", 90)},
        "tags": {"p10": q("tags", 10), "median": q("tags", 50), "p90": q("tags", 90)},
        "grounding": {"p10": q("grounding", 10), "median": q("grounding", 50),
                      "p90": q("grounding", 90)},
        "with_conflict": round(sum(1 for f in feats if f["conflict"] >= 1)
                               / len(feats), 3),
        "voids_median": q("voids", 50),
    }


def collapse_flags(cur: dict, first: dict, accept_rate: float) -> list[str]:
    """
    Automatic stop conditions (VITL_DESIGN §1.3), compared against round 1.

    Thresholds are relative because the absolute levels differ per feature —
    grounding in particular sits near 0.06 even in the reference corpus.
    """
    flags = []
    if not cur.get("n_samples") or not first.get("n_samples"):
        return flags
    if cur["lines"]["median"] < first["lines"]["median"] * 0.80:
        flags.append(f"median lines fell {cur['lines']['median']} < 80% of "
                     f"round1 {first['lines']['median']}")
    if cur["tags"]["median"] < first["tags"]["median"] * 0.80:
        flags.append(f"median distinct tags fell {cur['tags']['median']} < 80% "
                     f"of round1 {first['tags']['median']}")
    if cur["grounding"]["median"] < first["grounding"]["median"] * 0.50:
        flags.append(f"median grounding fell {cur['grounding']['median']} < 50% "
                     f"of round1 {first['grounding']['median']}")
    if cur["with_conflict"] < 0.95:
        flags.append(f"conflict-bearing share {cur['with_conflict']} < 0.95 "
                     "(S2b is a filter, so this should be 1.0 — suspect a bug)")
    if accept_rate > 0.80:
        flags.append(f"accept rate {accept_rate:.2f} > 0.80 (too easy: collapse "
                     "or a loosened filter)")
    return flags
