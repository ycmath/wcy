"""
WCY-2 dataset pipeline — the eight local (free) quality gates.

Every gate is applied BEFORE any LLM audit call. Each returns
(pass: bool, detail: str). `run_gates(trace_text, kind)` aggregates.

Gate definitions (the local, no-cost gate set):

  G1 parse            wcy_parser parse_rate == 1.0 over every candidate line
  G2 laws             verify_laws() passes AND document build + merge raise
                      nothing on this document
  G3 con-discipline   every ^C atom is later resolved or obstructed
  G4 void-cycle       every ?tag terminates in resolve (:) / obstruction (!)
                      or is explicitly marked unresolved at the trace tail
                      with its hint= preserved
  G5 resolve-integrity  each resolve record's was= equals the target's state
                      immediately before it; now= is on the resolved face;
                      from= points at real lines / labels
  G6 retraction-form  no deletion expression anywhere; retraction only as
                      tag!=v (or an explicit ^F rail)
  G7 rail-sanity      no ^F / ^C atom without grounds (from= present, or an
                      earlier line carrying the same tag)
  G8 merge-replay     (merge kind only) the trace's merged block agrees
                      atom-for-atom with wcy_merge's own merge of the two
                      source sections

`kind` is one of: "semantize", "b1"/"merge", "b2", "b3", "b4".
G8 is skipped (reported as a pass with detail "n/a") for non-merge kinds.
"""

from __future__ import annotations

import re
from typing import Any, Callable


# The reference parser and merge kernel ship at the repository root.
import sys as _sys
from pathlib import Path as _Path
for _p in (_Path(__file__).resolve().parents[3], _Path(__file__).resolve().parent):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

from wcy_parser import (  # type: ignore  # noqa: E402
    WCYLine,
    flatten,
    parse_wcy,
    validate,
)
from wcy_merge import (  # type: ignore  # noqa: E402
    UNK,
    atom_for_rail,
    document_from_lines,
    merge,
    merge_documents,
    verify_laws,
)

GateResult = tuple[bool, str]

# Section markers used by the generators. Comment lines, so the parser skips
# them and document line numbering is unaffected.
SECTION_RE = re.compile(r"^\s*#\s*---\s*(?P<name>.+?)\s*---\s*$")

MERGE_KINDS = {"b1", "merge"}


# ── shared helpers ──────────────────────────────────────────────────────────

def candidate_lines(text: str) -> list[str]:
    """Lines the parser is expected to consume (non-blank, non-comment)."""
    out = []
    for raw in text.split("\n"):
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        out.append(raw)
    return out


def parsed_lines(text: str) -> list[WCYLine]:
    return flatten(parse_wcy(text))


def split_sections(text: str) -> dict[str, str]:
    """
    Split a trace on `# --- name ---` comment markers.

    Text before the first marker lands under the key "" (preamble).
    """
    sections: dict[str, list[str]] = {"": []}
    current = ""
    for raw in text.split("\n"):
        m = SECTION_RE.match(raw)
        if m:
            current = m.group("name").strip()
            sections.setdefault(current, [])
            continue
        sections[current].append(raw)
    return {k: "\n".join(v).strip("\n") for k, v in sections.items()}


def find_section(sections: dict[str, str], *needles: str) -> str | None:
    """First section whose name contains all needles (case-insensitive)."""
    for name, body in sections.items():
        low = name.lower()
        if all(n.lower() in low for n in needles):
            return body
    return None


def _record_lines(lines: list[WCYLine], kind: str) -> list[WCYLine]:
    return [l for l in lines if l.kind == kind and l.record is not None]


def _rail_slots(line: WCYLine) -> list[tuple[str, str]]:
    """(tag, rail) for every evidence-bearing slot on an observe/infer line."""
    if line.phase not in (".", ":"):
        return []
    out = []
    for slot in line.slots:
        if slot.key == "__backref__":
            continue
        if slot.is_void:
            out.append((slot.key or slot.value, "U"))
            continue
        tag = slot.key if slot.key is not None else slot.value
        if tag in ("lvl", "hint"):
            continue
        out.append((tag, slot.rail))
    return out


def state_before(
    lines: list[WCYLine], upto: int, exclude: set[int] | None = None
) -> tuple[dict[str, str], dict[tuple[str, int], str]]:
    """
    State as of just before line `upto`, ignoring the lines in `exclude`.

    Returns (joined, per_level):
      joined     tag -> rail, all levels joined together
      per_level  (tag, lvl) -> rail, the level-indexed family of SPEC 8

    Both are needed because SPEC leaves one thing open. SPEC 8 makes the level
    index irreducible data — a lvl=3 atom is NOT the lvl=1 atom — so a
    resolution at lvl=3 is lifting the lvl=3 atom, which may still be UNK even
    though lvl=1 resolved to TRU long before. But SPEC 7.1's record format
    (`was=U|C`) never says which level `was=` refers to, and a trace that
    reaches CON at lvl=2 and settles it at lvl=3 is naturally written
    `was=C`. G5 therefore accepts `was=` against either reading and reports
    both when neither matches.

    `exclude` is used with the resolve record's own `from=` refs: a resolution
    says "given THIS new evidence, the atom moves from `was` to `now`", so
    `was=` names the state the cited evidence is lifting FROM. A strict
    "state on the immediately preceding line" reading would make it impossible
    to both observe the resolving fact (`. tag=v from=N`) and then formalize
    the lift, which is the shape every real void cycle takes.
    """
    exclude = exclude or set()
    joined: dict[str, Any] = {}
    per_level: dict[tuple[str, int], Any] = {}
    for line in lines:
        if line.line_num >= upto or line.line_num in exclude:
            continue
        if line.kind == "resolve" and line.record is not None:
            tgt, now = line.record.target, (line.record.now or "").upper()
            if tgt and now in ("T", "F", "U", "C"):
                joined[tgt] = atom_for_rail(now)
                per_level[(tgt, line.lvl)] = atom_for_rail(now)
        elif line.kind == "normal":
            for tag, rail in _rail_slots(line):
                try:
                    incoming = atom_for_rail(rail)
                except ValueError:
                    continue
                joined[tag] = merge(joined.get(tag, UNK), incoming)
                key = (tag, line.lvl)
                per_level[key] = merge(per_level.get(key, UNK), incoming)
    return (
        {t: a.rail for t, a in joined.items()},
        {k: a.rail for k, a in per_level.items()},
    )


def replay_states(lines: list[WCYLine]) -> list[dict[str, Any]]:
    """
    Walk the document, tracking each tag's atom state as evidence accrues.

    Tag identity is document-global (not (block, tag)) because a v2 resolution
    cycle routinely spans blocks — see the ambiguity note in the dry-run report.

    Returns one event per line:
      {"line": WCYLine, "before": {tag: rail}, "after": {tag: rail}}
    """
    state: dict[str, Any] = {}
    events: list[dict[str, Any]] = []
    for line in lines:
        before = {t: a.rail for t, a in state.items()}
        if line.kind == "resolve" and line.record is not None:
            tgt, now = line.record.target, (line.record.now or "").upper()
            if tgt and now in ("T", "F", "U", "C"):
                state[tgt] = atom_for_rail(now)
        elif line.kind == "normal":
            for tag, rail in _rail_slots(line):
                try:
                    incoming = atom_for_rail(rail)
                except ValueError:
                    continue
                state[tag] = merge(state.get(tag, UNK), incoming)
        events.append({
            "line": line,
            "before": before,
            "after": {t: a.rail for t, a in state.items()},
        })
    return events


# ── G1 ──────────────────────────────────────────────────────────────────────

def g1_parse(text: str, kind: str) -> GateResult:
    cand = candidate_lines(text)
    if not cand:
        return False, "G1: no parseable lines in trace"
    got = parsed_lines(text)
    rate = len(got) / len(cand)
    if rate < 1.0:
        parsed_nums = {l.raw.strip() for l in got}
        dropped = [c.strip() for c in cand if c.strip() not in parsed_nums][:3]
        return False, (
            f"G1: parse_rate={rate:.3f} ({len(got)}/{len(cand)}); "
            f"first dropped: {dropped}"
        )
    return True, f"G1: parse_rate=1.000 ({len(got)} lines)"


# ── G2 ──────────────────────────────────────────────────────────────────────

def g2_laws(text: str, kind: str) -> GateResult:
    report = verify_laws()
    if not report.ok:
        return False, f"G2: verify_laws FAILED: {report.failures[:3]}"
    lines = parsed_lines(text)
    try:
        doc = document_from_lines(lines, label="doc")
        # Idempotence of the join must hold on this very document.
        merged = merge_documents(doc, doc)
        for idx, block in doc.blocks.items():
            for tag, rec in block.items():
                other = merged.blocks.get(idx, {}).get(tag)
                if other is None or other.state != rec.state:
                    return False, (
                        f"G2: idempotence broken for block {idx} tag {tag!r} "
                        f"({rec.state} vs {other.state if other else 'missing'})"
                    )
    except Exception as exc:  # noqa: BLE001 — any exception is a G2 failure
        return False, f"G2: merge pipeline raised {type(exc).__name__}: {exc}"
    return True, (
        f"G2: laws ok ({report.total_cases} cases), "
        f"document builds+merges clean ({len(doc.blocks)} blocks)"
    )


# ── G3 ──────────────────────────────────────────────────────────────────────

def g3_con_discipline(text: str, kind: str) -> GateResult:
    lines = parsed_lines(text)
    events = replay_states(lines)

    # A CON atom arises either from an explicit ^C rail or from a T⊔F join.
    con_first_seen: dict[str, int] = {}
    for ev in events:
        line = ev["line"]
        for tag, rail in con_first_seen_candidates(line):
            con_first_seen.setdefault(tag, line.line_num)
        for tag, rail in ev["after"].items():
            if rail == "C":
                con_first_seen.setdefault(tag, line.line_num)

    if not con_first_seen:
        return True, "G3: no ^C atoms"

    # Collect EVERY record line per target, not just the first: a tag that was
    # resolved at one level and later reaches CON at another is closed by the
    # LATER record, and keeping only the first would mask it.
    closures: dict[str, list[int]] = {}
    for line in lines:
        if line.kind in ("resolve", "obstruction") and line.record is not None:
            tgt = line.record.target
            if tgt:
                closures.setdefault(tgt, []).append(line.line_num)

    unclosed = [
        f"{tag}@{ln}" for tag, ln in sorted(con_first_seen.items())
        if not any(c > ln for c in closures.get(tag, []))
    ]
    if unclosed:
        return False, f"G3: CON atoms without a later resolve/obstruction: {unclosed[:5]}"
    return True, f"G3: {len(con_first_seen)} CON atom(s), all closed"


def con_first_seen_candidates(line: WCYLine) -> list[tuple[str, str]]:
    return [(t, r) for t, r in _rail_slots(line) if r == "C"]


# ── G4 ──────────────────────────────────────────────────────────────────────

def g4_void_cycle(text: str, kind: str) -> GateResult:
    lines = parsed_lines(text)
    voids: dict[str, WCYLine] = {}
    for line in lines:
        for tag in line.void_tags:
            voids.setdefault(tag, line)
    if not voids:
        return True, "G4: no ?tag voids"

    # Every record line per target (see the G3 note): a void re-opened or
    # re-examined later must be closable by any record that follows it.
    resolved: dict[str, list[int]] = {}
    obstructed: dict[str, list[int]] = {}
    for line in lines:
        if line.record is None:
            continue
        tgt = line.record.target
        if not tgt:
            continue
        if line.kind == "resolve":
            resolved.setdefault(tgt, []).append(line.line_num)
        elif line.kind == "obstruction":
            obstructed.setdefault(tgt, []).append(line.line_num)

    # Explicit tail marking: an exception (!) line in the last block that names
    # the tag, with the void line's hint= preserved.
    last_block = max((l.block_index for l in lines), default=0)
    tail_marked: set[str] = set()
    for line in lines:
        if line.phase != "!" or line.block_index != last_block:
            continue
        blob = line.raw.lower()
        for tag in voids:
            if tag.lower() in blob:
                tail_marked.add(tag)

    problems: list[str] = []
    for tag, vline in voids.items():
        ln = vline.line_num
        if any(r > ln for r in resolved.get(tag, [])):
            continue
        if any(o > ln for o in obstructed.get(tag, [])):
            continue
        if tag in tail_marked:
            if "hint" not in vline.tags:
                problems.append(f"{tag}: tail-marked unresolved but hint= not preserved")
            continue
        problems.append(f"{tag}@{ln}: never resolved, obstructed, or tail-marked")

    if problems:
        return False, f"G4: {len(problems)} open void(s): {problems[:5]}"
    return True, f"G4: {len(voids)} void(s), all terminated"


# ── G5 ──────────────────────────────────────────────────────────────────────

def g5_resolve_integrity(text: str, kind: str) -> GateResult:
    lines = parsed_lines(text)
    resolves = _record_lines(lines, "resolve")
    if not resolves:
        return True, "G5: no resolve records"

    line_nums = {l.line_num for l in lines}
    known_labels: set[str] = set()
    for line in lines:
        known_labels.update(line.from_labels)
        for slot in line.slots:
            if slot.key:
                known_labels.add(slot.key)
            if slot.value:
                known_labels.add(str(slot.value))

    problems: list[str] = []
    for line in resolves:
        rec = line.record
        assert rec is not None
        tgt = rec.target
        if not tgt:
            problems.append(f"line {line.line_num}: resolve without a target tag")
            continue
        was = (rec.was or "").upper()
        now = (rec.now or "").upper()
        if now not in ("T", "F"):
            problems.append(f"line {line.line_num}: now={rec.now!r} not on the resolved face")
        if was not in ("U", "C"):
            problems.append(f"line {line.line_num}: was={rec.was!r} not an unresolved state")
        # `was=` is checked against every defensible reading of "prior state",
        # because a resolve's `from=` legitimately cites BOTH the evidence that
        # established the prior state and the new evidence that lifts it:
        #     . behavior_preserving^C  lvl=2  from=4,7      <- prior state
        #     . fuzz_divergences=0     lvl=2  from=10       <- lifting evidence
        #     : resolve behavior_preserving was=C now=T from=8,11
        # Excluding all cited lines discards the CON that `was=C` names;
        # excluding none lets the lifting observation pre-empt `was=U`. So we
        # accept a match under either exclusion policy, at the record's own
        # level or joined across levels. The gate still rejects any `was=` the
        # atom never actually held; subtler misuse (a resolution the cited
        # lines do not support) is the semantic auditor's axis (iii).
        readings: set[str] = set()
        for exclude in (set(line.from_refs), set()):
            joined, per_level = state_before(lines, line.line_num, exclude=exclude)
            readings.add(per_level.get((tgt, line.lvl), "U"))
            readings.add(joined.get(tgt, "U"))
        if was and was not in readings:
            problems.append(
                f"line {line.line_num}: was={was} but {tgt!r} never held that "
                f"state before this record (readings: {sorted(readings)})"
            )
        if not line.from_refs and not line.from_labels:
            problems.append(f"line {line.line_num}: resolve carries no from= provenance")
        for ref in line.from_refs:
            if ref not in line_nums:
                problems.append(f"line {line.line_num}: from={ref} is not a real line")
            elif ref >= line.line_num:
                problems.append(f"line {line.line_num}: from={ref} is a forward reference")
        for lab in line.from_labels:
            if lab not in known_labels and not re.match(r"^[A-Za-z_][\w\-.]*\d*$", lab):
                problems.append(f"line {line.line_num}: from={lab!r} names nothing in the trace")

    vr = validate(lines)
    problems.extend(vr.errors[:3])

    if problems:
        return False, f"G5: {len(problems)} issue(s): {problems[:5]}"
    return True, f"G5: {len(resolves)} resolve record(s) consistent"


# ── G6 ──────────────────────────────────────────────────────────────────────

_DELETE_KEYWORD_RE = re.compile(
    r"^(delete|remove|unset|drop|erase|purge|retract|discard|"
    r"delete_[\w]+|remove_[\w]+|unset_[\w]+)$",
    re.IGNORECASE,
)
_NULLISH = {"null", "none", "nil", "undefined", "__deleted__", "deleted"}


def g6_retraction_form(text: str, kind: str) -> GateResult:
    lines = parsed_lines(text)
    problems: list[str] = []
    for line in lines:
        for slot in line.slots:
            if slot.is_void or slot.key == "__backref__":
                continue
            # A deletion verb used as a bare keyword, or as a tag key.
            if slot.key is None and _DELETE_KEYWORD_RE.match(str(slot.value)):
                problems.append(f"line {line.line_num}: deletion keyword {slot.value!r}")
            elif slot.key and _DELETE_KEYWORD_RE.match(slot.key):
                problems.append(f"line {line.line_num}: deletion tag {slot.key}=")
            # Value-removal by nulling.
            if slot.key and str(slot.value).strip().lower() in _NULLISH:
                problems.append(
                    f"line {line.line_num}: {slot.key}={slot.value!r} nulls a value "
                    f"(use {slot.key}!=v instead)"
                )
            if slot.key and str(slot.value).strip() == "":
                problems.append(f"line {line.line_num}: {slot.key}= empties a value")
    if problems:
        return False, f"G6: {len(problems)} deletion expression(s): {problems[:5]}"
    return True, "G6: no deletion form; retraction is refuting-rail only"


# ── G7 ──────────────────────────────────────────────────────────────────────

def g7_rail_sanity(text: str, kind: str) -> GateResult:
    lines = parsed_lines(text)
    seen_tags: dict[str, int] = {}
    problems: list[str] = []
    for line in lines:
        rails = _rail_slots(line)
        risky = [t for t, r in rails if r in ("F", "C")]
        if risky:
            grounded = bool(line.from_refs or line.from_labels)
            for tag in risky:
                if grounded:
                    continue
                if tag in seen_tags:      # an earlier line already carries this tag
                    continue
                problems.append(f"line {line.line_num}: ^{'F/C'} atom {tag!r} with no from= and no prior observation")
        for tag, _ in rails:
            seen_tags.setdefault(tag, line.line_num)
    if problems:
        return False, f"G7: {len(problems)} ungrounded rail(s): {problems[:5]}"
    return True, "G7: every ^F/^C atom is grounded"


# ── G8 ──────────────────────────────────────────────────────────────────────

def g8_merge_replay(text: str, kind: str) -> GateResult:
    if kind not in MERGE_KINDS:
        return True, "G8: n/a (not a merge-type trace)"
    sections = split_sections(text)
    src_a = find_section(sections, "source", " a") or find_section(sections, "source a")
    src_b = find_section(sections, "source", " b") or find_section(sections, "source b")
    merged = find_section(sections, "merged")
    if src_a is None or src_b is None or merged is None:
        return False, (
            "G8: could not locate source A / source B / merged sections "
            f"(saw {sorted(k for k in sections if k)})"
        )
    try:
        doc_a = document_from_lines(flatten(parse_wcy(src_a)), label="A")
        doc_b = document_from_lines(flatten(parse_wcy(src_b)), label="B")
        expected = merge_documents(doc_a, doc_b)
        actual = document_from_lines(flatten(parse_wcy(merged)), label="M")
    except Exception as exc:  # noqa: BLE001
        return False, f"G8: replay raised {type(exc).__name__}: {exc}"

    exp_states = {t: expected.state(t) for t in expected.tags()}
    act_states = {t: actual.state(t) for t in actual.tags()}
    mismatches = [
        f"{t}: merged={act_states.get(t)} but wcy_merge={exp_states[t]}"
        for t in exp_states
        if act_states.get(t) != exp_states[t]
    ]
    extra = [t for t in act_states if t not in exp_states]
    if mismatches or extra:
        detail = f"G8: {len(mismatches)} atom mismatch(es) {mismatches[:4]}"
        if extra:
            detail += f"; merged block invents tags {extra[:4]}"
        return False, detail
    return True, f"G8: merged block == wcy_merge over {len(exp_states)} atom(s)"


# ── G9: provenance ──────────────────────────────────────────────────────────
#
# The gap this closes: G5 checks `from=` only on resolve records, and the
# parser's validate() only checks that a cited line EXISTS and is not a forward
# reference. So `from=2` pointing at the demographics line instead of the vitals
# line on the next row is structurally valid and semantically wrong — it passed
# all eight gates and was caught only by a paid semantic auditor, on every trace.
#
# The check is deliberately conservative: it fires only where there is a
# machine-checkable anchor, i.e. the citing line carries a `tag=value` slot
# whose TAG also appears on some earlier line. If the tag appears nowhere
# earlier there is nothing to verify (the line is defining it), and lines
# carrying only positional prose values are skipped entirely — abstraction like
# `: infection_source_likely_urinary from=6` is legitimate and unverifiable.

def _anchor_tags(line: WCYLine) -> list[str]:
    """Tags on this line that could be checked against its citations."""
    out = []
    for slot in line.slots:
        if slot.is_void or slot.key in (None, "__backref__"):
            continue
        if slot.key in ("lvl", "hint", "conf", "conf_range", "was", "now",
                        "why", "note", "tag"):
            continue
        out.append(slot.key)
    return out


def _defining_lines(lines: list[WCYLine], tag: str, before: int) -> list[int]:
    """Earlier lines that carry `tag` as an evidence slot."""
    out = []
    for l in lines:
        if l.line_num >= before or l.phase not in (".", ":"):
            continue
        for slot in l.slots:
            if slot.key == tag and not slot.is_void:
                out.append(l.line_num)
                break
    return out


_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.]*")
_TOKEN_STOP = {
    "true", "false", "none", "null", "yes", "no", "and", "or", "not", "the",
    "of", "in", "at", "to", "is", "was", "now", "from", "conf", "lvl", "hint",
}


def _value_tokens(line: WCYLine) -> set[str]:
    """
    Distinctive tokens from this line's slot VALUES.

    These carry the evidence link where a tag name does not: an inference
    written `systolic=94_below_100` never repeats the tag `bp`, but the value
    still contains `94`, which appears in `bp=94/60` on the observation line.

    ONLY digit-bearing tokens qualify (`94`, `32GB`, `18400`, `3KB`). An
    earlier version accepted any word and produced 50 spurious repairs on 4
    traces — `exceeds`, `fever`, `for` each matched exactly one earlier line
    and were therefore treated as unique evidence. Uniqueness does NOT filter
    generic vocabulary; measurements are the tokens that actually carry a
    provenance link, and they are self-filtering.

    `from` is excluded because a citation INDEX is not evidence content. It was
    previously admitted, so a line citing `from=10,12` offered the token `10`,
    which could collide with a real measurement such as `counter=9_limit=10`
    and fabricate a provenance link. Re-gating all 379 adopted v2 traces before
    and after this exclusion gives identical results, so no shipped verdict
    depends on it; it only removes a false-link path.
    """
    toks: set[str] = set()
    for slot in line.slots:
        if slot.is_void or slot.key in (
            "lvl", "hint", "conf", "conf_range", "was", "now", "why", "note",
            "tag", "from", "__backref__",
        ):
            continue
        for raw in _TOKEN_RE.findall(str(slot.value or "")):
            t = raw.strip(".")
            if len(t) < 2 or t.lower() in _TOKEN_STOP:
                continue
            if not any(ch.isdigit() for ch in t):
                continue
            toks.add(t)
    return toks


_FROM_CLAUSE_RE = re.compile(r"\bfrom=[\w,.\-]*")


def _lines_containing(lines: list[WCYLine], token: str, before: int) -> list[int]:
    """
    Earlier evidence lines whose text contains `token`.

    The `from=` clause is stripped before matching: a citation INDEX is not
    evidence content, so a line that merely cites line 10 must not count as
    containing the measurement `10`. Without this, a line reading
    `counter=9_limit=10` could be "grounded" by any line citing `from=10,12`
    — a provenance link made of nothing but a line number.
    """
    out = []
    for l in lines:
        if l.line_num >= before or l.phase not in (".", ":"):
            continue
        if token in _FROM_CLAUSE_RE.sub("", l.raw):
            out.append(l.line_num)
    return out


def value_findings(lines: list[WCYLine]) -> list[dict[str, Any]]:
    """
    Value-token provenance analysis, one finding per citing line.

    A line is `ok` when at least one cited line contains at least one of its
    distinctive value tokens. Repair candidates are only those tokens resolving
    to exactly ONE earlier line.
    """
    findings: list[dict[str, Any]] = []
    for line in lines:
        if not line.from_refs or line.phase not in (".", ":"):
            continue
        toks = _value_tokens(line)
        if not toks:
            continue
        unique: dict[str, int] = {}
        any_candidate = False
        ok = False
        for t in toks:
            hits = _lines_containing(lines, t, line.line_num)
            if not hits:
                continue
            any_candidate = True
            if any(h in line.from_refs for h in hits):
                ok = True
            if len(hits) == 1:
                unique[t] = hits[0]
        if not any_candidate:
            continue                     # nothing anywhere to check against
        findings.append({
            "kind": "value", "line": line.line_num,
            "cited": list(line.from_refs), "ok": ok, "unique": unique,
        })
    return findings


def provenance_findings(lines: list[WCYLine]) -> list[dict[str, Any]]:
    """
    Per-line provenance analysis.

    Each finding: {line, tag, cited, candidates, ok}. `ok` is True when at
    least one cited line actually carries the anchor tag.
    """
    findings: list[dict[str, Any]] = []
    for line in lines:
        if not line.from_refs or line.phase not in (".", ":"):
            continue
        for tag in _anchor_tags(line):
            candidates = _defining_lines(lines, tag, line.line_num)
            if not candidates:
                continue                      # nothing to check against
            ok = any(c in line.from_refs for c in candidates)
            findings.append({
                "line": line.line_num, "tag": tag,
                "cited": list(line.from_refs), "candidates": candidates,
                "ok": ok,
            })
    return findings


def repair_provenance(text: str) -> tuple[str, list[str]]:
    """
    Deterministically remap wrong `from=` citations.

    For each violated anchor whose tag has EXACTLY ONE earlier defining line,
    that line is the citation the trace meant; ambiguous cases (several
    candidates) are left alone for G9 to fail. Repaired refs are unioned with
    any existing refs that were already correct, so genuine multi-source
    provenance survives. Candidates are always earlier than the citing line, so
    a repair can never introduce a forward reference.
    """
    lines = parsed_lines(text)
    tag_fs = provenance_findings(lines)
    val_fs = {f["line"]: f for f in value_findings(lines)}
    fixes: dict[int, set[int]] = {}
    notes: list[str] = []

    by_line: dict[int, list[dict]] = {}
    for f in tag_fs:
        by_line.setdefault(f["line"], []).append(f)
    for ln in val_fs:
        by_line.setdefault(ln, [])

    for line_num, fs in by_line.items():
        vf = val_fs.get(line_num)
        tag_bad = [f for f in fs if not f["ok"]]
        val_bad = vf is not None and not vf["ok"]
        if not tag_bad and not val_bad:
            continue

        cited = set(fs[0]["cited"]) if fs else set(vf["cited"])
        # Keep every existing ref that some anchor already justifies; a line may
        # legitimately cite several sources, and only the wrong one should move.
        justified = {c for f in fs if f["ok"] for c in f["candidates"]} & cited
        target = set(justified)

        for f in tag_bad:
            if len(f["candidates"]) == 1:
                target.add(f["candidates"][0])
                notes.append(f"line {line_num}: tag {f['tag']} cited "
                             f"{f['cited']} -> {f['candidates'][0]}")
        if val_bad:
            for tok, cand in sorted(vf["unique"].items()):
                target.add(cand)
                notes.append(f"line {line_num}: value {tok!r} cited "
                             f"{vf['cited']} -> {cand}")

        # Only rewrite when something was actually resolved; an unresolved
        # ambiguity is left for G9 to fail rather than guessed at.
        resolved = target - justified
        if resolved:
            fixes[line_num] = target

    if not fixes:
        return text, notes

    # Rewrite the raw text, replacing only the from= token on affected lines.
    out_lines = text.split("\n")
    num = 0
    for i, raw in enumerate(out_lines):
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        num += 1
        if num not in fixes:
            continue
        new_refs = ",".join(str(n) for n in sorted(fixes[num]))
        out_lines[i] = re.sub(r"from=[0-9,]+", f"from={new_refs}", raw, count=1)
    return "\n".join(out_lines), notes


def g9_provenance(text: str, kind: str) -> GateResult:
    lines = parsed_lines(text)
    tag_fs = provenance_findings(lines)
    val_fs = value_findings(lines)
    if not tag_fs and not val_fs:
        return True, "G9: no checkable from= anchors"

    detail: list[str] = []
    for f in tag_fs:
        if not f["ok"]:
            detail.append(
                f"line {f['line']}: tag {f['tag']} cited {f['cited']} but that "
                f"tag is defined on {f['candidates']}"
            )
    for f in val_fs:
        if not f["ok"]:
            detail.append(
                f"line {f['line']}: cited {f['cited']} contains none of this "
                f"line's evidence tokens (candidates: {sorted(set(f['unique'].values()))})"
            )
    if detail:
        return False, f"G9: {len(detail)} mis-cited provenance anchor(s): {detail[:4]}"
    return True, (f"G9: {len(tag_fs)} tag + {len(val_fs)} value anchor(s) verified")


# ── aggregation ─────────────────────────────────────────────────────────────

GATES: list[tuple[str, Callable[[str, str], GateResult]]] = [
    ("G1", g1_parse),
    ("G2", g2_laws),
    ("G3", g3_con_discipline),
    ("G4", g4_void_cycle),
    ("G5", g5_resolve_integrity),
    ("G6", g6_retraction_form),
    ("G7", g7_rail_sanity),
    ("G8", g8_merge_replay),
    ("G9", g9_provenance),
]


def run_gates(trace_text: str, kind: str) -> dict[str, Any]:
    """
    Apply G1..G8 to `trace_text`.

    Returns {"all_pass": bool, "results": {"G1": (pass, detail), ...},
             "failed": ["G3", ...]}
    """
    results: dict[str, GateResult] = {}
    for name, fn in GATES:
        try:
            results[name] = fn(trace_text, kind)
        except Exception as exc:  # noqa: BLE001 — a crashing gate is a failing gate
            results[name] = (False, f"{name}: gate crashed {type(exc).__name__}: {exc}")
    failed = [n for n, (ok, _) in results.items() if not ok]
    return {"all_pass": not failed, "results": results, "failed": failed}
