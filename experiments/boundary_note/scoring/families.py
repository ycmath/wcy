"""
family-annotation Stage 0 — deterministic family extraction (the family specification 2, §3).

The whole point of this layer: **family labels are derived from the parser, not
from a model**. Cost per label is zero and the labels cannot be contaminated by
model error, which is what distinguishes this corpus from ordinary synthetic
annotation. An LLM may later enrich `theta` and add semantic notes, but it never
assigns the family.

Derivation (SPEC §2 table):
    .                 -> F1 OBS      : tag=v from=   -> F2 INF
    : resolve         -> F3 RES      tag!=v / ^F     -> F4 RET
    ! obstruction     -> F5 OBST     merged block    -> F6 MRG
    lvl=m cycle       -> F7 LVL      ~ schema[+]     -> F8 SCH
    ?tag              -> F9 QRY
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any


import gates as G  # noqa: E402
# The reference parser and merge kernel ship at the repository root.
import sys as _sys
from pathlib import Path as _Path
for _p in (_Path(__file__).resolve().parents[3], _Path(__file__).resolve().parent):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

from wcy_parser import WCYLine, flatten, parse_wcy  # type: ignore # noqa: E402

LENS = "epistemic-v0.1"

# SPEC §2: family -> (name, invariants it must preserve, defect gates)
FAMILY_META: dict[str, dict[str, Any]] = {
    "F1": {"name": "OBS", "invariants": ["rail_monotone"], "gates": ["G1", "G7"]},
    "F2": {"name": "INF", "invariants": ["provenance_sound"], "gates": ["G9"]},
    "F3": {"name": "RES", "invariants": ["audit_surface", "was_integrity"],
           "gates": ["G5", "G3"]},
    "F4": {"name": "RET", "invariants": ["monotone", "no_deletion"], "gates": ["G6"]},
    "F5": {"name": "OBST", "invariants": ["void_cycle_complete"], "gates": ["G4"]},
    "F6": {"name": "MRG", "invariants": ["join_laws", "conflict_surfaced"],
           "gates": ["G8"]},
    "F7": {"name": "LVL", "invariants": ["level_no_compression"], "gates": ["G5"]},
    "F8": {"name": "SCH", "invariants": ["conservative_extension"], "gates": ["B4"]},
    "F9": {"name": "QRY", "invariants": ["safe_fragment_discipline"], "gates": ["G4"]},
}


def _merged_line_numbers(text: str) -> set[int]:
    """Line numbers inside a `# --- merged ... ---` section (F6 territory)."""
    out: set[int] = set()
    n = 0
    in_merged = False
    for raw in text.split("\n"):
        s = raw.strip()
        if not s:
            continue
        if s.startswith("#"):
            m = G.SECTION_RE.match(raw)
            if m:
                in_merged = "merged" in m.group("name").lower()
            continue
        n += 1
        if in_merged:
            out.add(n)
    return out


def _is_refutation(line: WCYLine) -> bool:
    for slot in line.slots:
        if slot.is_void or slot.key in (None, "__backref__"):
            continue
        if slot.rail == "F":
            return True
    return False


def classify(line: WCYLine, merged_lines: set[int]) -> tuple[str | None, list[str]]:
    """
    (primary_family, secondary_families) for one line.

    Precedence is by specificity: a resolve record is F3 even though it is also
    an infer line, and a graded step additionally carries F7 because the level
    index is irreducible data (SPEC §2.7) rather than a formatting detail.
    """
    secondary: list[str] = []

    if line.lvl and line.lvl > 1:
        secondary.append("F7")
    if line.line_num in merged_lines:
        secondary.append("F6")

    if line.kind == "obstruction":
        return "F5", secondary
    if line.kind == "resolve":
        return "F3", secondary
    if line.void_tags:
        return "F9", secondary
    if line.phase == "~":
        first = next((s.value for s in line.slots if s.key is None), "")
        if str(first).startswith("schema"):
            return "F8", secondary
        return None, secondary          # other meta lines carry no family
    if _is_refutation(line):
        return "F4", secondary
    if line.phase == ".":
        return "F1", secondary
    if line.phase == ":":
        return "F2", secondary
    return None, secondary              # act lines: scaffolding, not a family


def theta_of(line: WCYLine, family: str) -> dict[str, Any]:
    """Θ parameters for the family (SPEC §2.1-2.9)."""
    tags = {k: v for k, v in line.tags.items()
            if k not in ("hint", "from", "conf", "conf_range")}
    th: dict[str, Any] = {}
    if family == "F3" and line.record:
        th = {"tag": line.record.target, "was": line.record.was,
              "now": line.record.now, "why": line.record.why}
    elif family == "F5" and line.record:
        th = {"tag": line.record.target, "note": line.record.note}
    elif family == "F9":
        th = {"tag": line.void_tags[0] if line.void_tags else None,
              "hint": line.tags.get("hint")}
    elif family == "F8":
        th = {"schema": next((s.value for s in line.slots if s.key is None), None),
              "fields": line.tags.get("fields")}
    elif family in ("F1", "F2", "F4"):
        tag = next(iter(tags), None)
        th = {"tag": tag, "value": tags.get(tag) if tag else None,
              "rail": next((s.rail for s in line.slots
                            if s.key == tag and not s.is_void), None)}
    if line.from_refs:
        th["from"] = list(line.from_refs)
    if line.from_labels:
        th["from_labels"] = list(line.from_labels)
    if line.lvl and line.lvl > 1:
        th["lvl"] = line.lvl
    if line.conf is not None:
        th["conf"] = line.conf
    return {k: v for k, v in th.items() if v is not None}


def annotate(trace: str) -> list[dict[str, Any]]:
    """Sidecar annotation (SPEC §3): one record per family-bearing line."""
    lines = flatten(parse_wcy(trace))
    merged = _merged_line_numbers(trace)
    out: list[dict[str, Any]] = []
    for line in lines:
        fam, secondary = classify(line, merged)
        if fam is None:
            continue
        meta = FAMILY_META[fam]
        inv = list(meta["invariants"])
        for s in secondary:
            inv += [i for i in FAMILY_META[s]["invariants"] if i not in inv]
        rec = {
            "line": line.line_num,
            "family": meta["name"],
            "family_id": fam,
            "theta": theta_of(line, fam),
            "invariants": inv,
            "defect": None,
            "lens": LENS,
        }
        if secondary:
            rec["secondary"] = secondary
        out.append(rec)
    return out


def _renumber_from(text: str, remap: dict[int, int]) -> str:
    """
    Rewrite numeric `from=` refs through `remap`, leaving non-numeric provenance
    labels untouched (a `from=` list may mix both, e.g. `from=3,ctx_note`).
    """
    def fix(m: re.Match) -> str:
        parts = []
        for p in m.group(1).split(","):
            p = p.strip()
            parts.append(str(remap.get(int(p), int(p))) if p.isdigit() else p)
        return "from=" + ",".join(parts)

    return re.sub(r"from=([\w,.\-]+)", fix, text)


def render_inline(trace: str, ann: list[dict[str, Any]] | None = None) -> str:
    """
    Inline training render (SPEC §3): a `~ fam=… inv=…` meta line after each
    annotated line, in v1-legal `~` slot form.

    NOTE — deviation from a literal reading of SPEC §3. The inserted `~` lines
    are themselves *parseable*, so they consume line numbers and shift every
    subsequent line. A naive insert therefore silently re-points every `from=N`
    citation in the trace: measured on 40 adopted v2 traces it broke G9 on 9 and
    G5 on 3. Citations are renumbered here so the rendered document is gate-clean
    and semantically identical to its source. The sidecar keeps ORIGINAL line
    numbers and stays canonical; `inline_line_map()` relates the two.
    """
    ann = ann or annotate(trace)
    by_line = {a["line"]: a for a in ann}
    remap = inline_line_map(trace, ann)

    out: list[str] = []
    n = 0
    for raw in trace.split("\n"):
        s = raw.strip()
        if not s or s.startswith("#"):
            out.append(raw)
            continue
        n += 1
        out.append(_renumber_from(raw, remap))
        a = by_line.get(n)
        if not a:
            continue
        indent = " " * (len(raw) - len(raw.lstrip(" ")))
        inv = ",".join(a["invariants"])
        out.append(f"{indent}~ fam={a['family']} inv={inv}")
    return "\n".join(out)


def inline_line_map(trace: str, ann: list[dict[str, Any]] | None = None) -> dict[int, int]:
    """original line number -> line number in the inline render."""
    ann = ann or annotate(trace)
    annotated = {a["line"] for a in ann}
    remap: dict[int, int] = {}
    old = new = 0
    for raw in trace.split("\n"):
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        old += 1
        new += 1
        remap[old] = new
        if old in annotated:
            new += 1                    # the meta line consumes a number too
    return remap


def strip_inline(text: str) -> str:
    """Remove `~ fam=` meta lines (annotation is strippable; SPEC §9 problem 3)."""
    return "\n".join(l for l in text.split("\n")
                     if not l.strip().startswith("~ fam="))


def family_distribution(ann: list[dict[str, Any]]) -> dict[str, int]:
    d: dict[str, int] = {}
    for a in ann:
        d[a["family_id"]] = d.get(a["family_id"], 0) + 1
        for s in a.get("secondary", []):
            d[s] = d.get(s, 0) + 1
    return dict(sorted(d.items()))
