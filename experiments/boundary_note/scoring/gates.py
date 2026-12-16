"""
WCY-2 dataset pipeline — the nine local (free) quality gates (G1..G9).

Every gate is applied BEFORE any LLM audit call. Each returns
(pass: bool, detail: str). `run_gates(trace_text, kind)` aggregates.

Gate definitions (the local, no-cost gate set):

  G1 parse            wcy_parser parse_rate == 1.0 over every candidate line
  G2 laws             verify_laws() passes AND document build + merge raise
                      nothing on this document
  G3 con-discipline   every conflict episode ends in a strictly later resolve or obstruction (G3-RECONFLICT)
  G4 void-cycle       every ?tag terminates in resolve (:) / obstruction (!)
                      or is explicitly marked unresolved at the trace tail
                      with its hint= preserved
  G5 resolve-integrity  each resolve record's was= equals the target's state
                      immediately before it; now= is on the resolved face;
                      from= points at real lines / labels
  G6 retraction-form  no deletion expression anywhere; retraction only as
                      tag!=v (or an explicit ^F rail)
  G7 rail-sanity      every ^F / ^C atom has valid strictly prior/named from=
                      or (when from= is absent) an earlier line carrying the tag
  G8 merge-replay     (merge kinds or 3-section merge traces) the trace's merged
                      block has the exact tag set and per-tag coarsest-level
                      state(tag) of wcy_merge's merge of the two source sections

  G9 provenance       every from= line ref is valid and strictly prior and every
                      from= label is lexically valid; on evidence lines (`.` / `:`)
                      carrying numeric from= line refs, each primary anchor tag
                      with prior definitions cites at least one defining line, and
                      if any of the line's measurement tokens appear on earlier
                      evidence lines at least one appears on a cited line

`kind` is one of: "meta", "semantize", "b1"/"merge", "b2", "b3", "b4".
G8 is skipped (reported as a pass with detail "n/a") when `kind` is non-merge
and the trace does not declare all three `source A` / `source B` / `merged` section roles.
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

from dataclasses import replace as _dc_replace

# Section markers (SECTION_RE) and shared G6/G7/G8/G9 helpers from the authoring kernel.
from wcy_author import (  # type: ignore  # noqa: E402
    SECTION_HEADER_RE as SECTION_RE,
    _G9_BOOKKEEPING_KEYS,
    _clean_directive_word,
    _clean_ws,
    _gate_rail_slots as _rail_slots,
    _gate_seen_tags as _seen_tags,
    _is_parser_backref_at,
    _raw_conf_tokens,
    _raw_slot_tokens,
    _is_raw_intact,
    cached_or_compute_valid_closures as _cached_or_compute_valid_closures,
    canonical_evidence_line as _canonical_evidence_line,
    extract_merge_sections as _extract_merge_sections,
    find_from_token_spans as _find_from_token_spans,
    first_non_dual_slot_idx as _first_non_dual_slot_idx,
    from_token_status as _from_token_status,
    g6_problems as _g6_problems,
    has_contradictory_refute_rail as _has_contradictory_refute_rail,
    has_malformed_quotes as _has_malformed_quotes,
    has_malformed_reserved_key_token as _has_malformed_reserved_key_token,
    has_merge_section_roles as _has_merge_section_roles,
    has_valid_void_hint as _has_valid_void_hint,
    is_question_positional_slot as _is_question_positional_slot,
    is_valid_closure_record as _is_valid_closure_record,
    is_valid_conf_token as _is_valid_conf_token,
    is_valid_g4_tail_candidate as _is_valid_g4_tail_candidate,
    is_valid_provenance_label as _is_valid_provenance_label,
    line_anchor_tags as _line_anchor_tags,
    merge_source_bounds_by_line as _merge_source_bounds_by_line,
    normalize_cf_void_lines as _normalize_cf_void_lines,
    record_con_onset as _record_con_onset,
    resolve_verified_iso_bounds as _resolve_verified_iso_bounds,
    slot_is_dual_annotation as _slot_is_dual_annotation,
    stamp_parsed_lines as _stamp_parsed_lines,
    strip_dual_annotation_slots as _strip_dual_annotation_slots,
    _strip_cf_ws as _strip_cf_ws,
    void_hint_options as _void_hint_options,
)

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
    return _stamp_parsed_lines(text)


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


# _rail_slots is imported directly from wcy_author._gate_rail_slots.


def state_before(
    lines: list[WCYLine],
    upto: int,
    exclude: set[int] | None = None,
    iso_bounds: dict[int, tuple[int, int]] | None = None,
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
    if type(upto) is not int:
        raise ValueError("upto must be an exact int")
    if exclude is None:
        exclude = set()
    elif not isinstance(exclude, (set, frozenset)) or any(type(ex_i) is not int for ex_i in exclude):
        raise ValueError("exclude must be a set of exact int line numbers")
    resolved_iso = _resolve_verified_iso_bounds(lines, iso_bounds)
    vc_sb = _cached_or_compute_valid_closures(lines, iso_bounds=resolved_iso)
    lines = [_canonical_evidence_line(ln_sb, strict_raw=True) for ln_sb in lines]
    sec_b = resolved_iso.get(upto)
    sec_lo = sec_b[0] if sec_b is not None else 1
    joined: dict[str, Any] = {}
    per_level: dict[tuple[str, int], Any] = {}
    for line in lines:
        if line.line_num < sec_lo or line.line_num >= upto or line.line_num in exclude:
            continue
        if line.kind == "resolve" and line.line_num in vc_sb:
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


def replay_states(
    lines: list[WCYLine],
    iso_bounds: dict[int, tuple[int, int]] | None = None,
) -> list[dict[str, Any]]:
    """
    Walk the document, tracking each tag's atom state as evidence accrues.

    Tag identity is document-global (not (block, tag)) because a v2 resolution
    cycle routinely spans blocks — see the ambiguity note in the dry-run report.

    Returns one event per line:
      {"line": WCYLine, "before": {tag: rail}, "after": {tag: rail}}
    """
    resolved_iso = _resolve_verified_iso_bounds(lines, iso_bounds)
    vc_rs = _cached_or_compute_valid_closures(lines, iso_bounds=resolved_iso)
    lines = [_canonical_evidence_line(ln_rs, strict_raw=True) for ln_rs in lines]
    state: dict[str, Any] = {}
    events: list[dict[str, Any]] = []
    for line in lines:
        before = {t: a.rail for t, a in state.items()}
        if line.kind == "resolve" and line.line_num in vc_rs:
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
        doc = document_from_lines(_strip_dual_annotation_slots(lines), label="doc")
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
    vc_g3 = _cached_or_compute_valid_closures(lines, iso_bounds=_merge_source_bounds_by_line(text))

    # G3-RECONFLICT (v2.2): track each active conflict episode's onset so a
    # valid closure only settles prior conflicts; any explicit ^C slot or
    # normal-line T/F/C assertion whose joined state lands in CON re-opens G3
    # until a strictly later valid closure record (c > onset) closes it.
    con_onsets: dict[str, int] = {}
    last_closed: dict[str, int] = {}
    bad_quote_lines: list[int] = []
    for ev in events:
        line = ev["line"]
        lnum = line.line_num
        if line.phase in (".", ":") and _has_malformed_quotes(line):
            bad_quote_lines.append(lnum)
        if lnum in vc_g3 and line.record is not None and line.record.target:
            last_closed[line.record.target] = lnum
        for tag, _rail in con_first_seen_candidates(line):
            _record_con_onset(con_onsets, last_closed, tag, lnum)
        if line.kind == "normal":
            for tag, rail in _rail_slots(line):
                if rail in ("T", "F", "C") and ev["after"].get(tag) == "C":
                    _record_con_onset(con_onsets, last_closed, tag, lnum)

    unclosed = [
        f"{tag}@{ln}" for tag, ln in sorted(con_onsets.items())
        if (c := last_closed.get(tag)) is None or c <= ln
    ]
    if unclosed:
        return False, f"G3: CON atoms without a later resolve/obstruction: {unclosed[:5]}"
    if bad_quote_lines:
        return False, f"G3: malformed/unbalanced double quotes on evidence line(s): {bad_quote_lines[:5]}"
    if not con_onsets:
        return True, "G3: no ^C atoms"
    return True, f"G3: {len(con_onsets)} CON atom(s), all closed"


def con_first_seen_candidates(line: WCYLine) -> list[tuple[str, str]]:
    return [(t, r) for t, r in _rail_slots(_canonical_evidence_line(line, strict_raw=True)) if r == "C"]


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
    vc_g4 = _cached_or_compute_valid_closures(lines, iso_bounds=_merge_source_bounds_by_line(text))
    for line in lines:
        if line.record is None:
            continue
        tgt = line.record.target
        if not tgt:
            continue
        if line.line_num not in vc_g4:
            continue
        if line.kind == "resolve":
            resolved.setdefault(tgt, []).append(line.line_num)
        elif line.kind == "obstruction":
            obstructed.setdefault(tgt, []).append(line.line_num)

    # Explicit tail marking: an exception (!) line in the last block that names
    # the tag, with the void line's hint= preserved.
    last_block = max((l.block_index for l in lines), default=0)
    tail_marked: dict[str, list[int]] = {}
    g4_skip_keys = {
        "note", "why", "hint", "was", "now", "from", "lvl", "conf", "conf_range", "__backref__", "reason"
    }
    g4_wrapper_keys = {"target", "obstruction", "resolution"}
    g4_head_words = {"unresolved", "obstruction", "note", "warning", "exception"}
    g4_void_list_re = re.compile(r"^[\w]+(?:,[\w]+)*$")
    for line in lines:
        if line.phase != "!" or line.block_index != last_block:
            continue
        if line.kind == "obstruction" and line.record is not None and bool(line.record.target):
            continue
        if not _is_valid_g4_tail_candidate(line):
            continue
        raw_toks = _raw_slot_tokens(line)
        cand_slots = [
            (idx_s, sl)
            for idx_s, sl in enumerate(line.slots)
            if not sl.is_void
            and not _is_question_positional_slot(sl)
            and not _is_parser_backref_at(line, idx_s, sl, raw_toks)
            and sl.key not in g4_skip_keys
        ]
        if not cand_slots:
            continue
        first_pos_cand = next(((i_c, s_c) for i_c, s_c in cand_slots if s_c.key is None), None)
        if (
            first_pos_cand is not None
            and not (first_pos_cand[0] < len(raw_toks) and _clean_ws(raw_toks[first_pos_cand[0]]).startswith('"'))
            and _clean_directive_word(first_pos_cand[1].value).lower() == "schema_change_refused"
        ):
            continue
        head_idx, head_sl = cand_slots[0]
        head_is_quoted = head_idx < len(raw_toks) and _clean_ws(raw_toks[head_idx]).startswith('"')
        if head_sl.key is None and not head_is_quoted and head_sl.rail != "T":
            continue
        if any(sl.key is not None and sl.key not in g4_wrapper_keys and sl.rail != "T" for _, sl in cand_slots):
            continue
        head_word = _clean_directive_word(head_sl.value) if (head_sl.key is None and not head_is_quoted) else ""
        skip_head = head_word in g4_head_words
        first_subj_idx = 1 if skip_head else 0
        subj_tags: set[str] = set()
        allow_extra_pos = head_word == "unresolved"
        for c_i, (idx_s, sl) in enumerate(cand_slots):
            if c_i == 0 and skip_head:
                continue
            raw_tok_s = raw_toks[idx_s] if idx_s < len(raw_toks) else ""
            tok_quoted = _clean_ws(raw_tok_s).startswith('"')
            if sl.key in g4_wrapper_keys:
                allow_extra_pos = False
                val_s = _clean_ws(str(sl.value or ""))
                rhs_quoted = "=" in raw_tok_s and _clean_ws(raw_tok_s.split("=", 1)[1]).startswith('"')
                if sl.rail == "T" and not tok_quoted and not rhs_quoted and g4_void_list_re.fullmatch(val_s):
                    subj_tags.update(val_s.split(","))
            elif c_i == first_subj_idx:
                if sl.key is None:
                    val_s = _clean_ws(str(sl.value or ""))
                    if sl.rail == "T" and not tok_quoted and g4_void_list_re.fullmatch(val_s):
                        subj_tags.update(val_s.split(","))
                    else:
                        allow_extra_pos = False
                else:
                    allow_extra_pos = False
                    key_s = _clean_ws(sl.key)
                    if sl.rail == "T" and g4_void_list_re.fullmatch(key_s):
                        subj_tags.add(key_s)
            elif allow_extra_pos and sl.key is None and not tok_quoted:
                val_s = _clean_ws(str(sl.value or ""))
                if sl.rail == "T" and g4_void_list_re.fullmatch(val_s):
                    subj_tags.update(val_s.split(","))
                else:
                    allow_extra_pos = False
            else:
                allow_extra_pos = False
        for tag in (subj_tags & voids.keys()):
            tail_marked.setdefault(tag, []).append(line.line_num)

    problems: list[str] = []
    for tag, vline in voids.items():
        ln = vline.line_num
        if any(r > ln for r in resolved.get(tag, [])):
            continue
        if any(o > ln for o in obstructed.get(tag, [])):
            continue
        if any(t_ln > ln for t_ln in tail_marked.get(tag, [])):
            if not _has_valid_void_hint(vline):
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
    iso_bounds = _merge_source_bounds_by_line(text)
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
        sec_lo = iso_bounds.get(line.line_num, (1, 0))[0]
        if not _is_valid_closure_record(
            line, valid_line_nums=line_nums, sec_lo=sec_lo, check_prior_state=False
        ):
            problems.append(f"line {line.line_num}: malformed resolve record")
        for sl in line.slots:
            if not sl.is_void and sl.key not in ("why", "note") and sl.rail != "T":
                problems.append(
                    f"line {line.line_num}: resolve slot {sl.key or sl.value!r} carries non-asserting rail ^{sl.rail}"
                )
        valid_scope_refs = {r for r in line.from_refs if sec_lo <= r < line.line_num and r in line_nums}
        readings: set[str] = set()
        for exclude in (valid_scope_refs, set()):
            joined, per_level = state_before(
                lines, line.line_num, exclude=exclude, iso_bounds=iso_bounds
            )
            readings.add(per_level.get((tgt, line.lvl), "U"))
            readings.add(joined.get(tgt, "U"))
        if was and was not in readings:
            problems.append(
                f"line {line.line_num}: was={was} but {tgt!r} never held that "
                f"state before this record (readings: {sorted(readings)})"
            )
        if not line.from_refs and not line.from_labels:
            problems.append(f"line {line.line_num}: resolve carries no from= provenance")
        _, bad_raw_from_g5 = _from_token_status(line)
        if bad_raw_from_g5:
            problems.append(f"line {line.line_num}: malformed empty from= provenance item")
        for ref in line.from_refs:
            if ref not in line_nums:
                problems.append(f"line {line.line_num}: from={ref} is not a real line")
            elif ref >= line.line_num:
                problems.append(f"line {line.line_num}: from={ref} is a forward reference")
            elif ref < sec_lo:
                problems.append(f"line {line.line_num}: from={ref} crosses independent merge source boundary")
        for lab in line.from_labels:
            if not _is_valid_provenance_label(lab):
                problems.append(f"line {line.line_num}: from={lab!r} is not a valid provenance label")

    vr = validate(lines)
    problems.extend(vr.errors[:3])

    if problems:
        return False, f"G5: {len(problems)} issue(s): {problems[:5]}"
    return True, f"G5: {len(resolves)} resolve record(s) consistent"


# ── G6 (shared single-source predicate with wcy_author) ─────────────────────


def g6_retraction_form(text: str, kind: str) -> GateResult:
    lines = parsed_lines(text)
    problems = _g6_problems(lines)
    for ln_q in lines:
        if _has_malformed_quotes(ln_q):
            problems.append(f"line {ln_q.line_num}: unbalanced or malformed double quotes")
    if problems:
        return False, f"G6: {len(problems)} deletion expression(s): {problems[:5]}"
    return True, "G6: no deletion form; retraction is refuting-rail only"


# ── G7 ──────────────────────────────────────────────────────────────────────

def g7_rail_sanity(text: str, kind: str) -> GateResult:
    lines = parsed_lines(text)
    iso_bounds = _merge_source_bounds_by_line(text)
    line_nums = {l.line_num for l in lines}
    seen_tag_lines: dict[str, list[int]] = {}
    problems: list[str] = []
    for line in lines:
        sec_lo = iso_bounds.get(line.line_num, (1, 0))[0]
        if _has_contradictory_refute_rail(line):
            problems.append(f"line {line.line_num}: refutation '!=' contradicts explicit rail suffix")
        if _has_malformed_quotes(line):
            problems.append(f"line {line.line_num}: unbalanced or malformed double quotes")
        if _has_malformed_reserved_key_token(line, allow_refute_conf_slot=True):
            problems.append(f"line {line.line_num}: malformed reserved bookkeeping slot or literal __backref__")
        rails = _rail_slots(line)
        risky = [t for t, r in rails if r in ("F", "C")]
        if risky:
            has_raw_from, bad_raw_from = _from_token_status(line)
            refs_valid = (not bad_raw_from) and all(sec_lo <= r < line.line_num and r in line_nums for r in line.from_refs)
            labels_valid = all(_is_valid_provenance_label(lab) for lab in line.from_labels)
            has_from = bool(line.from_refs or line.from_labels)
            for tag in risky:
                prior_in_scope = any(ln_s >= sec_lo for ln_s in seen_tag_lines.get(tag, ()))
                if refs_valid and labels_valid and (has_from if has_raw_from else prior_in_scope):
                    continue
                problems.append(f"line {line.line_num}: ^{'F/C'} atom {tag!r} with no valid prior from= or prior observation")
        for ck_g7, cv_g7 in _raw_conf_tokens(line):
            cv_g7_s = _strip_cf_ws(cv_g7)
            if cv_g7_s.endswith(("^F", "^C")):
                problems.append(
                    f"line {line.line_num}: {ck_g7}={cv_g7!r} carries disallowed rail suffix"
                )
        for tag in _seen_tags(line):
            seen_tag_lines.setdefault(tag, []).append(line.line_num)
    if problems:
        return False, f"G7: {len(problems)} ungrounded rail(s): {problems[:5]}"
    return True, "G7: every ^F/^C atom is grounded"


# ── G8 ──────────────────────────────────────────────────────────────────────

def g8_merge_replay(text: str, kind: str) -> GateResult:
    if kind not in MERGE_KINDS and not _has_merge_section_roles(text):
        return True, "G8: n/a (not a merge-type trace)"
    extracted, seen_sec_names = _extract_merge_sections(text)
    if extracted is None:
        return False, (
            "G8: could not uniquely map pairwise-distinct source A / source B / merged sections "
            f"(saw {seen_sec_names})"
        )
    src_a, src_b, merged = extracted
    try:
        doc_a = document_from_lines(_strip_dual_annotation_slots(flatten(parse_wcy(src_a))), label="A")
        doc_b = document_from_lines(_strip_dual_annotation_slots(flatten(parse_wcy(src_b))), label="B")
        expected = merge_documents(doc_a, doc_b)
        actual = document_from_lines(_strip_dual_annotation_slots(flatten(parse_wcy(merged))), label="M")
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
    """
    Primary G9 tags on `line` checked against its citations (shared with `wcy_author.line_anchor_tags`).

    Bookkeeping keys (`lvl`, `hint`, `conf`, `conf_range`, `from`, `__backref__`)
    are always skipped. Dual-role keys (`was`, `now`, `why`, `note`, `tag`) are
    skipped as record metadata on non-`normal` lines (`resolve`, `obstruction`)
    and as trailing commentary on `normal` (`.` / `:`) lines iff they appear
    strictly after (`idx_s > first_primary_idx`) an earlier non-dual primary or
    `?tag` query slot (preserving the 29 `data_v2` traces with trailing
    `note=`/`why=` annotations), while leading or standalone occurrences (e.g.
    `. note=red`, `: conf=0.8 note=blue from=2`, `: note=blue x=ok from=2`)
    remain first-class checked G9 atoms.
    """
    return _line_anchor_tags(line)


def _defining_lines(lines: list[WCYLine], tag: str, before: int) -> list[int]:
    """Earlier evidence lines that carry `tag` as a primary G9 anchor slot."""
    if type(before) is not int:
        raise ValueError("before must be an exact int")
    return [
        l.line_num
        for l in (
            ln_dl if (_is_raw_intact(ln_dl) and getattr(ln_dl, "_parsed_doc_stamp", None) is None)
            else _canonical_evidence_line(ln_dl, strict_raw=True)
            for ln_dl in lines
        )
        if l.line_num < before and l.phase in (".", ":") and tag in _line_anchor_tags(l)
    ]


_UNICODE_SIGN_TRANS = str.maketrans({
    "\u2212": "-",
    "\ufe63": "-",
    "\uff0d": "-",
    "\u207b": "-",
    "\u208b": "-",
    "\ufe62": "+",
    "\uff0b": "+",
    "\u207a": "+",
    "\u208a": "+",
})
_SCI_TOKEN_RE = re.compile(
    r"[+-]?(?:(?<![0-9])(?<![0-9]\.)[0-9]+(?:\.[0-9]*)?|(?<![0-9])(?<![0-9]\.)\.[0-9]+)[eE][+-]?[0-9]+(?:[A-Za-z][A-Za-z0-9]*)?"
)
_SCI_CORE_RE = re.compile(
    r"[+-]?(?:(?<![0-9])(?<![0-9]\.)[0-9]+(?:\.[0-9]*)?|(?<![0-9])(?<![0-9]\.)\.[0-9]+)[eE][+-]?[0-9]+"
)
_RADIX_CORE_RE = re.compile(
    r"[+-]?0(?:[xX][0-9A-Fa-f]+(?:_[0-9A-Fa-f]+(?![0-9A-Za-z]))*|"
    r"[bB][01]+(?:_[01]+(?![0-9A-Za-z]))*|"
    r"[oO][0-7]+(?:_[0-7]+(?![0-9A-Za-z]))*)"
)
_RADIX_TOKEN_RE = re.compile(_RADIX_CORE_RE.pattern + r"[A-Za-z0-9]*")
_SIGNED_NUM_TOK_RE = re.compile(
    r"(?:[+-]?(?:[0-9]+(?:\.(?!\.)[0-9]*)?|\.[0-9]+)|[A-Za-z0-9])(?:[A-Za-z0-9]|\.(?!\.))*"
)


def _atom_boundary_ok(text: str, raw_st: int, clean_en: int, tok_s: str) -> bool:
    if not tok_s or not any(ch.isascii() and ch.isdigit() for ch in tok_s):
        return False
    has_alpha = any(ch.isalpha() for ch in tok_s)
    is_sci_core = _SCI_CORE_RE.fullmatch(tok_s) is not None
    if raw_st > 0 and tok_s[0] != "-":
        prev_ch = text[raw_st - 1]
        if has_alpha and prev_ch.isalnum():
            return False
        if not has_alpha and (prev_ch.isalnum() or prev_ch.isnumeric()):
            return False
    if clean_en < len(text):
        next_ch = text[clean_en]
        if has_alpha and not is_sci_core and next_ch.isalnum():
            return False
        if (not has_alpha or is_sci_core) and (next_ch.isdigit() or next_ch.isnumeric()):
            return False
        if tok_s[-1].isdigit() and next_ch == "." and clean_en + 1 < len(text) and (
            text[clean_en + 1].isdigit() or text[clean_en + 1].isnumeric()
        ):
            return False
    return True


def _count_prev_dots(val_s: str, idx: int) -> int:
    n = 0
    while idx - 1 - n >= 0 and val_s[idx - 1 - n] == ".":
        n += 1
    return n


def _dot_run_leaves_leading_decimal(val_s: str, d_st: int, d_en: int) -> bool:
    if (d_en - d_st) != 3 or d_st == 0 or not (val_s[d_st - 1].isascii() and val_s[d_st - 1].isalnum()):
        return False
    p_st = d_st - 1
    while p_st > 0 and (
        (val_s[p_st - 1].isascii() and val_s[p_st - 1].isalnum())
        or (val_s[p_st - 1] == "." and p_st >= 2 and val_s[p_st - 2] != ".")
    ):
        p_st -= 1
    if not any(ch.isascii() and ch.isdigit() for ch in val_s[p_st:d_st]):
        return False
    if d_en >= len(val_s) or not (val_s[d_en].isascii() and val_s[d_en].isdigit()):
        return False
    k_d = d_en
    while k_d < len(val_s) and val_s[k_d].isascii() and val_s[k_d].isdigit():
        k_d += 1
    if val_s[k_d : k_d + 2] == ".." or (
        k_d + 1 < len(val_s) and val_s[k_d] == "." and val_s[k_d + 1].isascii() and val_s[k_d + 1].isdigit()
    ):
        return False
    return True


def _is_unary_sign(val_s: str, idx: int) -> bool:
    if idx == 0:
        return True
    prev = val_s[idx - 1]
    if prev.isalnum() or prev in ")]":
        return False
    if prev == "." and _count_prev_dots(val_s, idx) == 1:
        return False
    return True


def _is_sci_start(val_s: str, ss: int) -> bool:
    if ss == 0:
        return True
    prev = val_s[ss - 1]
    if ss < len(val_s) and val_s[ss] == "." and prev == ".":
        return False
    if prev.isalnum():
        return False
    if prev == ".":
        nd = _count_prev_dots(val_s, ss)
        if nd == 1 or _dot_run_leaves_leading_decimal(val_s, ss - nd, ss):
            return False
    return True


def _collect_special_spans(
    val_s: str,
    pat: re.Pattern[str],
    extend_dotted_tail: bool = False,
    core_pat: re.Pattern[str] | None = None,
) -> list[tuple[int, int, set[tuple[int, int]]]]:
    if not val_s.isascii():
        val_s = val_s.translate(_UNICODE_SIGN_TRANS)
    spans: list[tuple[int, int, set[tuple[int, int]]]] = []
    max_en = 0
    for ms in pat.finditer(val_s):
        st0, en0 = ms.span()
        if st0 < max_en:
            continue
        eff_st: int | None = None
        allow_plus_strip = False
        if val_s[st0] in "+-":
            if _is_unary_sign(val_s, st0):
                eff_st = st0
                allow_plus_strip = val_s[st0] == "+"
            elif _is_sci_start(val_s, st0 + 1):
                eff_st = st0 + 1
            elif val_s[st0 + 1 : st0 + 2] == "." and st0 + 2 < en0 and _is_sci_start(val_s, st0 + 2):
                eff_st = st0 + 2
        elif _is_sci_start(val_s, st0):
            eff_st = st0
        elif val_s[st0] == "." and st0 + 1 < en0 and _is_sci_start(val_s, st0 + 1):
            eff_st = st0 + 1
        if eff_st is None:
            continue
        if (
            extend_dotted_tail
            and en0 < len(val_s)
            and val_s[en0] == "."
            and en0 + 1 < len(val_s)
            and (val_s[en0 + 1].isdigit() or val_s[en0 + 1].isnumeric())
        ):
            while en0 < len(val_s) and (
                (val_s[en0].isascii() and val_s[en0].isalnum())
                or (val_s[en0] == "." and en0 + 1 < len(val_s) and val_s[en0 + 1].isascii() and val_s[en0 + 1].isalnum())
            ):
                en0 += 1
        max_en = en0
        core_en = en0
        if core_pat is not None:
            mc = core_pat.match(val_s, eff_st, en0)
            if mc is not None:
                ce = mc.end()
                if ce == len(val_s) or (
                    not val_s[ce].isdigit()
                    and not val_s[ce].isnumeric()
                    and not (val_s[ce] == "." and ce + 1 < len(val_s) and (val_s[ce + 1].isdigit() or val_s[ce + 1].isnumeric()))
                ):
                    core_en = ce
        alw: set[tuple[int, int]] = {(eff_st, en0), (eff_st, core_en)}
        if allow_plus_strip:
            alw |= {(eff_st + 1, en0), (eff_st + 1, core_en)}
        spans.append((eff_st, en0, alw))
    return spans


def _scan_piece_atoms(piece: str, base_off: int) -> list[tuple[int, int, int, str]]:
    """Strictly linear-time O(|piece|) two-pointer scan of one `..`-free slice into digit-bearing atoms."""
    if not piece.isascii():
        piece = piece.translate(_UNICODE_SIGN_TRANS)
    rad_spans = [(ss, se) for ss, se, _ in _collect_special_spans(piece, _RADIX_TOKEN_RE, extend_dotted_tail=True)]
    n_rad = len(rad_spans)
    if "e" in piece or "E" in piece:
        sci_filtered: list[tuple[int, int]] = []
        r_i = 0
        for ss, se, _ in _collect_special_spans(piece, _SCI_TOKEN_RE, extend_dotted_tail=True):
            while r_i < n_rad and rad_spans[r_i][1] <= ss:
                r_i += 1
            if r_i < n_rad and rad_spans[r_i][0] < se:
                continue
            sci_filtered.append((ss, se))
        special: list[tuple[int, int]] = []
        i_r = 0
        i_s = 0
        n_sci = len(sci_filtered)
        while i_r < n_rad and i_s < n_sci:
            if rad_spans[i_r][0] <= sci_filtered[i_s][0]:
                special.append(rad_spans[i_r])
                i_r += 1
            else:
                special.append(sci_filtered[i_s])
                i_s += 1
        if i_r < n_rad:
            special.extend(rad_spans[i_r:])
        if i_s < n_sci:
            special.extend(sci_filtered[i_s:])
    else:
        special = rad_spans
    spec_atoms: list[tuple[int, int, int, str]] = []
    segs: list[tuple[int, int]] = []
    prev_i = 0
    for eff_st, eff_end in special:
        if eff_st > prev_i:
            segs.append((prev_i, eff_st))
        prev_i = max(prev_i, eff_end)
        clean_en = eff_end
        while clean_en > eff_st and piece[clean_en - 1] == ".":
            clean_en -= 1
        norm_st = eff_st + 1 if (eff_st < clean_en and piece[eff_st] == "+") else eff_st
        tok_s = piece[norm_st:clean_en]
        if _atom_boundary_ok(piece, eff_st, clean_en, tok_s):
            spec_atoms.append((base_off + eff_st, base_off + norm_st, base_off + clean_en, tok_s))
    if prev_i < len(piece):
        segs.append((prev_i, len(piece)))
    seg_atoms: list[tuple[int, int, int, str]] = []
    for seg_st, seg_en in segs:
        for mt in _SIGNED_NUM_TOK_RE.finditer(piece, seg_st, seg_en):
            r_st, r_en = mt.span()
            raw_st = r_st
            if piece[r_st] in "+-" and not _is_unary_sign(piece, r_st):
                r_st += 1
                raw_st = r_st
            norm_st = r_st + 1 if (r_st < r_en and piece[r_st] == "+") else r_st
            if norm_st < r_en and piece[norm_st] == "." and norm_st > 0:
                if piece[norm_st - 1].isalnum():
                    continue
                if _count_prev_dots(piece, norm_st) >= 1:
                    norm_st += 1
                    raw_st = norm_st
            clean_en = r_en
            while clean_en > norm_st and piece[clean_en - 1] == ".":
                clean_en -= 1
            tok_s = piece[norm_st:clean_en]
            if _atom_boundary_ok(piece, raw_st, clean_en, tok_s):
                seg_atoms.append((base_off + raw_st, base_off + norm_st, base_off + clean_en, tok_s))
    atoms: list[tuple[int, int, int, str]] = []
    ia = 0
    ib = 0
    na = len(spec_atoms)
    nb = len(seg_atoms)
    while ia < na and ib < nb:
        if spec_atoms[ia][0] <= seg_atoms[ib][0]:
            atoms.append(spec_atoms[ia])
            ia += 1
        else:
            atoms.append(seg_atoms[ib])
            ib += 1
    if ia < na:
        atoms.extend(spec_atoms[ia:])
    if ib < nb:
        atoms.extend(seg_atoms[ib:])
    return atoms


def _split_dot_run_pieces(
    val_s: str,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    raw_dd = [m.span() for m in re.finditer(r"\.{2,}", val_s)]
    if not raw_dd:
        return ([(0, len(val_s))], [])
    dd_spans = [
        (d_st, d_st + 2) if _dot_run_leaves_leading_decimal(val_s, d_st, d_en) else (d_st, d_en)
        for d_st, d_en in raw_dd
    ]
    pieces: list[tuple[int, int]] = []
    cur = 0
    for d_st, d_en in dd_spans:
        pieces.append((cur, d_st))
        cur = d_en
    pieces.append((cur, len(val_s)))
    return (pieces, dd_spans)


def _scan_value_intervals(
    val_s: str,
) -> tuple[list[list[tuple[int, int, int, str]]], list[str], set[tuple[int, int]]]:
    if not val_s.isascii():
        val_s = val_s.translate(_UNICODE_SIGN_TRANS)
    pieces, dd_spans = _split_dot_run_pieces(val_s)
    if not dd_spans:
        return ([_scan_piece_atoms(val_s, 0)], [], set())
    piece_atoms = [_scan_piece_atoms(val_s[p_st:p_en], p_st) for p_st, p_en in pieces]
    intervals: list[str] = []
    used: set[tuple[int, int]] = set()
    k = 0
    while k < len(dd_spans):
        if (dd_spans[k][1] - dd_spans[k][0]) != 2 or not piece_atoms[k] or not piece_atoms[k + 1]:
            k += 1
            continue
        left_atom = piece_atoms[k][-1]
        right_atom = piece_atoms[k + 1][0]
        if left_atom[2] == dd_spans[k][0] and right_atom[0] == dd_spans[k][1]:
            iv_parts = [left_atom[3], right_atom[3]]
            used.add((k, len(piece_atoms[k]) - 1))
            used.add((k + 1, 0))
            j = k + 1
            while (
                j < len(dd_spans)
                and (dd_spans[j][1] - dd_spans[j][0]) == 2
                and len(piece_atoms[j]) == 1
                and piece_atoms[j][0][2] == dd_spans[j][0]
                and piece_atoms[j + 1]
                and piece_atoms[j + 1][0][0] == dd_spans[j][1]
            ):
                iv_parts.append(piece_atoms[j + 1][0][3])
                used.add((j + 1, 0))
                j += 1
            intervals.append("..".join(iv_parts))
            k = j
        else:
            k += 1
    return (piece_atoms, intervals, used)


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

    Dual-role keys (`was`, `now`, `why`, `note`, `tag`) follow the shared
    `_slot_is_dual_annotation` rule: skipped on non-`normal` records and when
    appearing strictly after an earlier non-dual primary/query slot as trailing
    commentary (preserving the 29 `data_v2` traces with trailing `note=`/`why=`
    annotations), while retained when leading or acting as the line's primary
    data atom.

    Range intervals `lo..hi`: on `:` (`infer`) lines, `..` splits into separate
    endpoint atoms uniformly across decimal (`10..20`), unit (`38.4C..38.6C`),
    scientific (`10..2e1`), radix (`0x10..0x20`), and signed (`-10..-20`)
    notations, and every endpoint passing the standard non-stopword length filter
    (`len(tk.lstrip("-")) >= 2` and `tk.lower() not in _TOKEN_STOP`; e.g., both
    endpoints in `10..20` or `-10..-20`, and `"10"` in `10..-5` while 1-digit
    `5` / `-5` are skipped) enters the line's measurement-token set (checked at
    line level by `value_findings`, so whenever at least one retained endpoint
    appears in prior in-scope evidence, an inferred range with no other matched
    measurement tokens on the line must cite at least one such prior line; when
    none of the line's measurement tokens appear in prior in-scope evidence,
    `value_findings` skips the line); on `.`
    (`observe`) lines, `lo..hi` intervals are retained uniformly across all
    notations as whole interval tokens (`11..14`, `10..2e1`, `0x10..0x20`, with
    unary `+` normalized consistently across endpoints), preserving `379/379`
    `data_v2` pass invariance on observed intervals such as `b1_0005` line 30
    (`. payback_quarters=11..14  from=28,29`, tracked for follow-up alongside
    `a_0170_v1_020_2`).
    """
    toks: set[str] = set()
    raw_toks = _raw_slot_tokens(line)
    first_p_idx = _first_non_dual_slot_idx(line, raw_toks)
    keep_intervals = line.phase == "."
    for idx_s, slot in enumerate(line.slots):
        if (
            slot.is_void
            or (slot.key is None and (line.kind != "normal" or _is_question_positional_slot(slot)))
            or _is_parser_backref_at(line, idx_s, slot, raw_toks)
            or slot.key in _G9_BOOKKEEPING_KEYS
            or _slot_is_dual_annotation(line, idx_s, slot, first_p_idx)
        ):
            continue
        val_s = str(slot.value or "")
        if not val_s:
            continue
        piece_atoms, intervals, used = _scan_value_intervals(val_s)
        if not keep_intervals or not intervals:
            for p_list in piece_atoms:
                for _rst, _nst, _cen, tk in p_list:
                    if len(tk.lstrip("-")) >= 2 and tk.lower() not in _TOKEN_STOP:
                        toks.add(tk)
            continue
        for iv_tok in intervals:
            if len(iv_tok.lstrip("-")) >= 2 and iv_tok.lower() not in _TOKEN_STOP:
                toks.add(iv_tok)
        for p_idx, p_list in enumerate(piece_atoms):
            for a_idx, (_rst, _nst, _cen, tk) in enumerate(p_list):
                if (p_idx, a_idx) in used:
                    continue
                if len(tk.lstrip("-")) >= 2 and tk.lower() not in _TOKEN_STOP:
                    toks.add(tk)
    return toks


def _text_has_token_boundary(
    val_s: str, tok: str, at_start: bool = False
) -> bool:
    """
    Check whether `val_s` carries `tok` on a non-concatenated measurement boundary
    (using shared `_split_dot_run_pieces` dot-span splitting, two-pointer O(|rad| + |sci|)
    span filtering, overlapping `val_s.find` scanning, and monotonic O(1)-amortized
    span/dot-run cursors per candidate match, with zero quadratic span-pair loops).
    """
    if not val_s or not tok:
        return False
    if not val_s.isascii():
        val_s = val_s.translate(_UNICODE_SIGN_TRANS)
    if not tok.isascii():
        tok = tok.translate(_UNICODE_SIGN_TRANS)
    if ".." in tok:
        if ".." not in val_s:
            return False
        raw_parts = tok.split("..")
        if len(raw_parts) < 2 or any(not p for p in raw_parts):
            return False
        tok_parts = [p[1:] if p.startswith("+") and len(p) > 1 else p for p in raw_parts]
        norm_tok = "..".join(tok_parts)
        p_atoms, iv_cands, _ = _scan_value_intervals(val_s)
        if at_start:
            _, dd_s = _split_dot_run_pieces(val_s)
            if not (
                iv_cands
                and dd_s
                and (dd_s[0][1] - dd_s[0][0]) == 2
                and p_atoms
                and p_atoms[0]
                and p_atoms[0][-1][0] == 0
                and p_atoms[0][-1][2] == dd_s[0][0]
                and len(p_atoms) > 1
                and p_atoms[1]
                and p_atoms[1][0][0] == dd_s[0][1]
            ):
                return False
            iv_cands = iv_cands[:1]
        for cand_iv in iv_cands:
            if cand_iv == norm_tok:
                return True
            cand_parts = cand_iv.split("..")
            if (
                len(cand_parts) == len(tok_parts)
                and cand_parts[:-1] == tok_parts[:-1]
                and cand_parts[-1].startswith(tok_parts[-1])
                and _text_has_token_boundary(cand_parts[-1], tok_parts[-1], at_start=True)
            ):
                return True
        return False
    if tok not in val_s:
        return False
    if ".." in val_s:
        pieces_s, _ = _split_dot_run_pieces(val_s)
        for p_st, p_en in pieces_s:
            if at_start and p_st != 0:
                break
            if p_en > p_st and _text_has_token_boundary(
                val_s[p_st:p_en], tok, at_start=(at_start and p_st == 0)
            ):
                return True
        return False
    if at_start and not val_s.startswith(tok):
        return False
    radix_spans = _collect_special_spans(
        val_s, _RADIX_TOKEN_RE, extend_dotted_tail=True, core_pat=_RADIX_CORE_RE
    )
    n_rad = len(radix_spans)
    sci_spans: list[tuple[int, int, set[tuple[int, int]]]] = []
    if "e" in val_s or "E" in val_s:
        r_idx = 0
        for ss, se, alw in _collect_special_spans(
            val_s, _SCI_TOKEN_RE, extend_dotted_tail=True, core_pat=_SCI_CORE_RE
        ):
            while r_idx < n_rad and radix_spans[r_idx][1] <= ss:
                r_idx += 1
            if r_idx < n_rad and radix_spans[r_idx][0] < se:
                continue
            sci_spans.append((ss, se, alw))
    n_sci = len(sci_spans)
    si = 0
    si_hi = 0
    ri = 0
    ri_hi = 0
    cur_dot_st = -1
    cur_dot_en = -1
    tok_len = len(tok)
    pos_cur = 0
    while True:
        s = val_s.find(tok, pos_cur)
        if s < 0 or (at_start and s != 0):
            break
        pos_cur = s + 1
        e = s + tok_len
        while si < n_sci and sci_spans[si][1] <= s:
            si += 1
        if si < n_sci and sci_spans[si][0] < e:
            if si_hi < si:
                si_hi = si
            while si_hi + 1 < n_sci and sci_spans[si_hi + 1][0] < e:
                si_hi += 1
            ss0, se0, alw0 = sci_spans[si]
            if (max(s, ss0), min(e, se0)) not in alw0:
                continue
            if si_hi > si:
                ss1, se1, alw1 = sci_spans[si_hi]
                if (max(s, ss1), min(e, se1)) not in alw1:
                    continue
        while ri < n_rad and radix_spans[ri][1] <= s:
            ri += 1
        if ri < n_rad and radix_spans[ri][0] < e:
            if ri_hi < ri:
                ri_hi = ri
            while ri_hi + 1 < n_rad and radix_spans[ri_hi + 1][0] < e:
                ri_hi += 1
            rs0, re0, ralw0 = radix_spans[ri]
            if (max(s, rs0), min(e, re0)) not in ralw0:
                continue
            if ri_hi > ri:
                rs1, re1, ralw1 = radix_spans[ri_hi]
                if (max(s, rs1), min(e, re1)) not in ralw1:
                    continue
        if tok[0] == "-":
            if not _is_unary_sign(val_s, s):
                continue
        else:
            if (tok[0].isdigit() or tok[0] == ".") and s > 0 and val_s[s - 1] == "-" and _is_unary_sign(val_s, s - 1):
                continue
        if s > 0 and e < len(val_s) and val_s[s - 1].isalpha() and val_s[e].isalpha():
            continue
        if s > 0 and tok[0] != "-":
            prev_ch = val_s[s - 1]
            if prev_ch == ".":
                if s - 1 >= cur_dot_en:
                    st_d = s - 1
                    while st_d > 0 and val_s[st_d - 1] == ".":
                        st_d -= 1
                    en_d = s
                    while en_d < len(val_s) and val_s[en_d] == ".":
                        en_d += 1
                    cur_dot_st = st_d
                    cur_dot_en = en_d
                n_prev_dots = s - cur_dot_st
            else:
                n_prev_dots = 0
            if tok[0].isdigit():
                if prev_ch.isalnum() or prev_ch.isnumeric():
                    continue
                if n_prev_dots == 1 or (
                    n_prev_dots == 3 and _dot_run_leaves_leading_decimal(val_s, cur_dot_st, s)
                ):
                    continue
                if s >= 2 and prev_ch in ("e", "E") and val_s[s - 2].isdigit():
                    continue
            elif tok[0] == "." and (
                prev_ch.isalnum()
                or prev_ch.isnumeric()
                or (
                    n_prev_dots >= 1
                    and not (n_prev_dots == 2 and _dot_run_leaves_leading_decimal(val_s, cur_dot_st, s + 1))
                )
            ):
                continue
            elif tok[0].isalpha() and prev_ch.isalnum():
                continue
            left_atom = tok.split("..", 1)[0] if ".." in tok else tok
            if left_atom and any(ch.isalpha() for ch in left_atom) and prev_ch.isalnum():
                continue
        if e < len(val_s):
            next_ch = val_s[e]
            right_atom = tok.rsplit("..", 1)[-1] if ".." in tok else tok
            if (
                right_atom
                and any(ch.isalpha() for ch in right_atom)
                and _SCI_CORE_RE.fullmatch(right_atom) is None
                and next_ch.isalnum()
            ):
                continue
            if tok[-1].isdigit():
                if next_ch.isdigit() or next_ch.isnumeric():
                    continue
                if next_ch == "." and e + 1 < len(val_s) and (
                    val_s[e + 1].isdigit() or val_s[e + 1].isnumeric()
                ):
                    continue
            elif tok[-1] == "." and (next_ch.isdigit() or next_ch.isnumeric()):
                continue
            elif tok[-1].isalpha() and next_ch.isalnum():
                continue
        return True
    return False


def _line_has_measurement_token(
    line: WCYLine,
    tok: str,
    skip_resolve_why: bool = False,
) -> bool:
    """Canonical measurement-token carrier predicate shared by `value_findings` and `repair_provenance`."""
    if line.phase not in (".", ":") or not tok:
        return False
    allow_slot_key = (
        any(ch.isalpha() for ch in tok)
        and (".." not in tok)
        and (_SCI_TOKEN_RE.fullmatch(tok) is None)
        and (_RADIX_TOKEN_RE.fullmatch(tok) is None)
    )
    raw_toks = _raw_slot_tokens(line)
    first_p_idx = _first_non_dual_slot_idx(line, raw_toks)
    rec_target = line.record.target if (line.kind == "resolve" and line.record is not None) else None
    if (
        rec_target
        and re.fullmatch(r"lvl[1-9][0-9]*", tok) is not None
        and _text_has_token_boundary(rec_target, tok)
    ):
        return True
    for idx_s, slot in enumerate(line.slots):
        if (
            slot.is_void
            or _is_question_positional_slot(slot)
            or _is_parser_backref_at(line, idx_s, slot, raw_toks)
            or slot.key in _G9_BOOKKEEPING_KEYS
            or (line.kind == "normal" and _slot_is_dual_annotation(line, idx_s, slot, first_p_idx))
        ):
            continue
        if line.kind != "normal":
            if slot.key is None or slot.key in ("was", "now", "note", "tag") or (skip_resolve_why and slot.key == "why"):
                continue
        if _text_has_token_boundary(str(slot.value or ""), tok):
            return True
        if (
            allow_slot_key
            and slot.key is not None
            and slot.key not in _G9_BOOKKEEPING_KEYS
            and not _slot_is_dual_annotation(line, idx_s, slot, first_p_idx)
        ):
            if _text_has_token_boundary(slot.key, tok):
                return True
    eff_conf_s: str | None = None
    eff_cr_s: str | None = None
    for _ck, cval in _raw_conf_tokens(line):
        cval_st = _clean_ws(cval)
        if _ck == "conf":
            try:
                float(cval_st)
                eff_conf_s = cval_st
            except ValueError:
                pass
        elif _ck == "conf_range":
            m_ecr = re.match(r"^([\d.]+)\.\.([\d.]+)$", cval_st)
            if m_ecr is not None:
                try:
                    float(m_ecr.group(1))
                    float(m_ecr.group(2))
                    eff_cr_s = cval_st
                except ValueError:
                    pass
    for ck_eff, cv_eff in (("conf", eff_conf_s), ("conf_range", eff_cr_s)):
        if cv_eff is not None and _is_valid_conf_token(ck_eff, cv_eff) and _text_has_token_boundary(cv_eff, tok):
            return True
    return False


def _is_companion_resolve_for_citing_line(
    cand_line: WCYLine,
    citing_line: WCYLine | None,
    citing_tags: set[str],
    token: str,
    by_num: dict[int, WCYLine] | None = None,
    valid_closures: set[int] | frozenset[int] | None = None,
) -> bool:
    """True when `cand_line` is a valid uncited companion `: resolve <tag>` record for a tag on
    `citing_line` whose own numeric `from=` refs are already cited by `citing_line` and whose
    cited `?tag` void query enumerated alpha-headed option `token` as a whole comma-separated item in a valid `T`-rail `hint=` (`a_0465_v1_027_8`)."""
    if (
        not token
        or not token[0].isalpha()
        or citing_line is None
        or cand_line.kind != "resolve"
        or cand_line.record is None
        or not cand_line.record.target
        or cand_line.line_num in citing_line.from_refs
        or (valid_closures is not None and cand_line.line_num not in valid_closures)
    ):
        return False
    tgt = cand_line.record.target
    if (
        tgt not in citing_tags
        or not cand_line.from_refs
        or by_num is None
        or any(r < 1 or r >= cand_line.line_num or r not in by_num for r in cand_line.from_refs)
        or not (set(cand_line.from_refs) <= set(citing_line.from_refs))
        or not _is_valid_closure_record(cand_line, valid_line_nums=set(by_num), check_prior_state=False)
    ):
        return False
    tok_cmp = token if token.isascii() else token.translate(_UNICODE_SIGN_TRANS)
    for ref_n in cand_line.from_refs:
        v_ln = by_num.get(ref_n)
        if v_ln is None or tgt not in v_ln.void_tags or not _has_valid_void_hint(v_ln):
            continue
        for opt_h in _void_hint_options(v_ln):
            opt_cmp = opt_h if opt_h.isascii() else opt_h.translate(_UNICODE_SIGN_TRANS)
            if opt_cmp == tok_cmp:
                return True
    return False


def _lines_containing(
    lines: list[WCYLine],
    token: str,
    before: int,
    citing_line: WCYLine | None = None,
    citing_tags: set[str] | None = None,
    by_num: dict[int, WCYLine] | None = None,
    valid_closures: set[int] | frozenset[int] | None = None,
    iso_bounds: dict[int, tuple[int, int]] | None = None,
) -> list[int]:
    """
    Earlier evidence lines (`.` or `:`) carrying `token` on a measurement boundary.

    Delegates directly to `_line_has_measurement_token` so `value_findings`,
    `g9_provenance`, and `repair_provenance` share one canonical evidence-token
    boundary predicate: `from=`, `lvl=`, `hint=`, `{N}` backrefs, and `?`-prefixed void/query
    tokens are excluded, decimal/scientific/radix/identifier substring collisions (`42` inside
    `1420`, `SKU42`, `.42`, `0.42`, `1e-42`, `0xFF42`, `-42`, or `sensor42=ok`) are rejected,
    while compound unit/range tokens (`32` in `32GB`, `10` in `10..20`), quoted
    slot values (`metric="from=42"`), and alphanumeric domain slot keys (`10k` in
    `10k_tier=active`) retain their evidence links (on `resolve` records, `was`/`now`/`note`/`tag`,
    non-`lvlN` target names such as `sensor42` or `sensor_32GB`, and alpha-headed option tokens in `why=` prose on an
    uncited companion `resolve <tag>` record sharing `from=` with its cited `?tag` query and
    sibling `<tag>=...` line in `a_0465_v1_027_8` L19..L23 are excluded, while
    cited/independent `resolve.why` rationales and `lvl[1-9][0-9]*` tower target tokens in
    `b2_0013` L27 `basis=lvl2` -> L19 `resolve demand_49_lvl2_admissible` plus `conf=`/`conf_range=`
    tokens in `a_0170_v1_020_2` remain checked to preserve `379/379` `data_v2`
    and the locked `356/901` regression vector, tracked for follow-up alongside `b1_0005` L30).
    """
    if type(before) is not int:
        raise ValueError("before must be an exact int")
    vc_lc = (
        valid_closures
        if valid_closures is not None
        else (_cached_or_compute_valid_closures(lines, iso_bounds=iso_bounds) if citing_line is not None else None)
    )
    lines = [
        ln_lc if (_is_raw_intact(ln_lc) and getattr(ln_lc, "_parsed_doc_stamp", None) is None)
        else _canonical_evidence_line(ln_lc, strict_raw=True)
        for ln_lc in lines
    ]
    if citing_line is not None and not (_is_raw_intact(citing_line) and getattr(citing_line, "_parsed_doc_stamp", None) is None):
        citing_line = _canonical_evidence_line(citing_line, strict_raw=True)
    ctags = (
        citing_tags
        if citing_tags is not None
        else (set(_anchor_tags(citing_line)) if citing_line is not None else set())
    )
    lmap = by_num if by_num is not None else ({l.line_num: l for l in lines} if citing_line is not None else None)
    return [
        l.line_num
        for l in lines
        if l.line_num < before
        and l.phase in (".", ":")
        and _line_has_measurement_token(
            l,
            token,
            skip_resolve_why=_is_companion_resolve_for_citing_line(l, citing_line, ctags, token, lmap, vc_lc),
        )
    ]


def value_findings(
    lines: list[WCYLine],
    iso_bounds: dict[int, tuple[int, int]] | None = None,
) -> list[dict[str, Any]]:
    """
    Value-token provenance analysis over evidence lines (`.` / `:`) carrying numeric `from=` refs (`line.from_refs`).

    When `lines` comes from `parsed_lines(text)` on a valid 3-section merge trace
    (or when `iso_bounds` is supplied via `_merge_source_bounds_by_line(text)`),
    candidate search for lines inside `source A` or `source B` is scoped to that
    independent source section, matching `g9_provenance` and `repair_provenance`.
    A line is `ok` when at least one cited line contains at least one of its
    distinctive value tokens. `candidates` lists all matching earlier lines in
    scope, while `unique` retains only tokens resolving to a single earlier line
    in scope (auto-repairable by `repair_provenance`).
    """
    resolved_iso = _resolve_verified_iso_bounds(lines, iso_bounds)
    vc_vf = _cached_or_compute_valid_closures(lines, iso_bounds=resolved_iso)
    lines = [_canonical_evidence_line(ln_vf, strict_raw=True) for ln_vf in lines]
    vtoks_by_num: dict[int, set[str]] = {
        l.line_num: _value_tokens(l) for l in lines if l.phase in (".", ":")
    }
    by_num: dict[int, WCYLine] = {l.line_num: l for l in lines}
    scope_cache: dict[tuple[int, int], tuple[list[WCYLine], dict[int, WCYLine]]] = {}
    findings: list[dict[str, Any]] = []
    for line in lines:
        if not line.from_refs or line.phase not in (".", ":"):
            continue
        toks = vtoks_by_num.get(line.line_num, set())
        if not toks:
            continue
        sec_b = resolved_iso.get(line.line_num)
        if sec_b is not None:
            cached_sc = scope_cache.get(sec_b)
            if cached_sc is None:
                st_ln, en_ln = sec_b
                sc_lns = [l for l in lines if st_ln <= l.line_num <= en_ln]
                cached_sc = (sc_lns, {l.line_num: l for l in sc_lns})
                scope_cache[sec_b] = cached_sc
            sc_lines, sc_by_num = cached_sc
        else:
            sc_lines, sc_by_num = lines, by_num
        ctags = set(_anchor_tags(line))
        all_cands: set[int] = set()
        unique: dict[str, int] = {}
        any_candidate = False
        ok = False
        for t in toks:
            hits = _lines_containing(
                sc_lines,
                t,
                line.line_num,
                citing_line=line,
                citing_tags=ctags,
                by_num=sc_by_num,
                valid_closures=vc_vf,
                iso_bounds=resolved_iso,
            )
            if not hits:
                continue
            any_candidate = True
            all_cands.update(hits)
            if any(h in line.from_refs for h in hits):
                ok = True
            if len(hits) == 1:
                unique[t] = hits[0]
        if not any_candidate:
            continue                     # nothing anywhere to check against
        findings.append({
            "kind": "value", "line": line.line_num,
            "cited": list(line.from_refs), "ok": ok,
            "candidates": sorted(all_cands), "unique": unique,
        })
    return findings


def provenance_findings(
    lines: list[WCYLine],
    iso_bounds: dict[int, tuple[int, int]] | None = None,
) -> list[dict[str, Any]]:
    """
    Per-line primary-tag provenance analysis over evidence lines (`.` / `:`) carrying numeric `from=` refs (`line.from_refs`).

    When `lines` comes from `parsed_lines(text)` on a valid 3-section merge trace
    (or when `iso_bounds` is supplied via `_merge_source_bounds_by_line(text)`),
    defining-line search for lines inside `source A` or `source B` is scoped to
    that independent source section, matching `g9_provenance` and `Session`.
    Lines carrying only named external labels (`from=lab`) have no numeric line index to resolve against
    and produce no findings here (their label syntax is checked by `g9_provenance` via `_is_valid_provenance_label`).
    Each finding: {line, tag, cited, candidates, ok}. `ok` is True when at
    least one cited line actually carries the anchor tag.
    """
    resolved_iso = _resolve_verified_iso_bounds(lines, iso_bounds)
    lines = [_canonical_evidence_line(ln_pf, strict_raw=True) for ln_pf in lines]
    scope_cache: dict[tuple[int, int], list[WCYLine]] = {}
    findings: list[dict[str, Any]] = []
    for line in lines:
        if not line.from_refs or line.phase not in (".", ":"):
            continue
        sec_b = resolved_iso.get(line.line_num)
        if sec_b is not None:
            sc_lns = scope_cache.get(sec_b)
            if sc_lns is None:
                st_ln, en_ln = sec_b
                sc_lns = [l for l in lines if st_ln <= l.line_num <= en_ln]
                scope_cache[sec_b] = sc_lns
        else:
            sc_lns = lines
        for tag in _anchor_tags(line):
            candidates = _defining_lines(sc_lns, tag, line.line_num)
            if not candidates:
                continue                      # nothing to check against
            ok = any(c in line.from_refs for c in candidates)
            findings.append({
                "line": line.line_num, "tag": tag,
                "cited": list(line.from_refs), "candidates": candidates,
                "ok": ok,
            })
    return findings


_RP_AFTER_PIPE_RE = re.compile(r" *\| *")
_RP_AFTER_SP_RE = re.compile(r" +")
_RP_HEADER_ONLY_RE = re.compile(r"[ \t]*[.:>~!][ \t]+")


def _rewrite_from_clause(raw_ln: str, fixed_nums: set[int]) -> str:
    trailing_cr = "\r" if raw_ln.endswith("\r") else ""
    core_ln = raw_ln[:-1] if trailing_cr else raw_ln
    spans = _find_from_token_spans(core_ln)
    num_indices = {
        idx_s
        for idx_s, (_ts, _te, pay) in enumerate(spans)
        if any(p.strip().isascii() and p.strip().isdigit() for p in pay.split(",") if p.strip())
    }
    if not num_indices:
        return raw_ln
    last_non_sep = len(core_ln)
    while last_non_sep > 0 and core_ln[last_non_sep - 1] in (" ", "|"):
        last_non_sep -= 1
    sorted_num_strs = [str(x) for x in sorted(fixed_nums)]
    first_num_idx = min(num_indices)
    out_parts: list[str] = []
    prev = 0
    at_header = True
    for idx_s, (ts, te, pay) in enumerate(spans):
        if idx_s not in num_indices:
            out_parts.append(core_ln[prev:te])
            prev = te
            at_header = False
            continue
        raw_parts = pay.split(",")
        if idx_s == first_num_idx:
            emitted_nums = False
            new_items: list[str] = []
            for p in raw_parts:
                ps = p.strip()
                if ps.isascii() and ps.isdigit():
                    if not emitted_nums:
                        new_items.extend(sorted_num_strs)
                        emitted_nums = True
                else:
                    new_items.append(p)
            if new_items:
                out_parts.append(core_ln[prev:ts])
                out_parts.append("from=" + ",".join(new_items))
                prev = te
                at_header = False
                continue
        else:
            kept_local_labels = [
                p.strip() if p.strip() else p
                for p in raw_parts
                if not (p.strip().isascii() and p.strip().isdigit())
            ]
            if kept_local_labels:
                out_parts.append(core_ln[prev:ts])
                out_parts.append("from=" + ",".join(kept_local_labels))
                prev = te
                at_header = False
                continue
        cs = ts
        while cs > prev and core_ln[cs - 1] not in (" ", "|") and core_ln[cs - 1].isspace():
            cs -= 1
        ce = te
        while ce < len(core_ln) and core_ln[ce] not in (" ", "|") and core_ln[ce].isspace():
            ce += 1
        if at_header:
            if prev == 0:
                at_header = _RP_HEADER_ONLY_RE.fullmatch(core_ln, 0, cs) is not None
            else:
                for k_i in range(prev, cs):
                    if core_ln[k_i] not in (" ", "\t"):
                        at_header = False
                        break
        if cs > prev:
            out_parts.append(core_ln[prev:cs])
        m_after_pipe = _RP_AFTER_PIPE_RE.match(core_ln, ce)
        if m_after_pipe is not None and m_after_pipe.end() < last_non_sep:
            prev = m_after_pipe.end()
            continue
        if at_header:
            m_after_sp = _RP_AFTER_SP_RE.match(core_ln, ce)
            if m_after_sp is not None and m_after_sp.end() < last_non_sep:
                prev = m_after_sp.end()
                continue
        while out_parts:
            tail_s = out_parts[-1]
            end_i = len(tail_s)
            while end_i > 0 and tail_s[end_i - 1] in (" ", "|"):
                end_i -= 1
            if end_i == 0:
                out_parts.pop()
            else:
                if end_i < len(tail_s):
                    out_parts[-1] = tail_s[:end_i]
                break
        prev = len(core_ln) if ce >= last_non_sep else ce
    if prev < len(core_ln):
        out_parts.append(core_ln[prev:])
    return "".join(out_parts) + trailing_cr


def _repair_provenance_once(text: str) -> tuple[str, list[str]]:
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

    if _extract_merge_sections(text)[0] is None:
        if _has_merge_section_roles(text):
            return text, []
        sec_hdr_lows = [
            m_rp.group("name").strip().lower()
            for raw_rp in text.split("\n")
            if (m_rp := SECTION_RE.match(raw_rp)) is not None
        ]
        if any(re.search(r"\bsource\s+a\b", h_rp) for h_rp in sec_hdr_lows) and any(
            re.search(r"\bsource\s+b\b", h_rp) for h_rp in sec_hdr_lows
        ):
            return text, []
    iso_bounds_by_line = _merge_source_bounds_by_line(text)
    init_vc_rp = _cached_or_compute_valid_closures(lines, iso_bounds=iso_bounds_by_line)

    vtoks_by_num: dict[int, set[str]] = {
        l.line_num: _value_tokens(l) for l in lines if l.phase in (".", ":")
    }
    by_num: dict[int, WCYLine] = {l.line_num: l for l in lines}

    if iso_bounds_by_line:
        scope_for_line: dict[int, tuple[list[WCYLine], dict[int, WCYLine]]] = {}
        for st_ln, en_ln in sorted(set(iso_bounds_by_line.values())):
            sc_lns = [l for l in lines if st_ln <= l.line_num <= en_ln]
            sc_map = {l.line_num: l for l in sc_lns}
            for k_ln in range(st_ln, en_ln + 1):
                scope_for_line[k_ln] = (sc_lns, sc_map)
    else:
        scope_for_line = {}

    def _g5_readings_ok(ln_cur: WCYLine, refs_set: set[int], _sc_lns: list[WCYLine]) -> bool:
        if ln_cur.kind != "resolve" or ln_cur.record is None or not ln_cur.record.target:
            return True
        was_u = (ln_cur.record.was or "").upper()
        if not was_u:
            return True
        tgt_r = ln_cur.record.target
        s_lo = iso_bounds_by_line.get(ln_cur.line_num, (1, 0))[0]
        scoped_refs = {r for r in refs_set if s_lo <= r < ln_cur.line_num and r in by_num}
        rds: set[str] = set()
        for ex_s in (scoped_refs, set()):
            j_st, pl_st = state_before(lines, ln_cur.line_num, exclude=ex_s, iso_bounds=iso_bounds_by_line)
            rds.add(pl_st.get((tgt_r, ln_cur.lvl), "U"))
            rds.add(j_st.get(tgt_r, "U"))
        return was_u in rds

    def _preserves_g5_was(ln_cur: WCYLine | None, new_refs: set[int], sc_lns: list[WCYLine]) -> bool:
        if ln_cur is None or ln_cur.kind != "resolve":
            return True
        if _g5_readings_ok(ln_cur, set(ln_cur.from_refs), sc_lns) and not _g5_readings_ok(ln_cur, new_refs, sc_lns):
            return False
        return True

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

        sc_lines, sc_by_num = scope_for_line.get(line_num, (lines, by_num))
        sec_min = iso_bounds_by_line.get(line_num, (1, 0))[0]
        cited = set(fs[0]["cited"]) if fs else set(vf["cited"])
        ln_obj = by_num.get(line_num)
        ln_ctags = set(_anchor_tags(ln_obj)) if ln_obj is not None else set()
        ln_vtoks = vtoks_by_num.get(line_num, set())
        meas_union = {
            h
            for tok in ln_vtoks
            for h in _lines_containing(
                sc_lines,
                tok,
                line_num,
                citing_line=ln_obj,
                citing_tags=ln_ctags,
                by_num=sc_by_num,
                valid_closures=init_vc_rp,
                iso_bounds=iso_bounds_by_line,
            )
        }
        # Keep every existing ref that some tag, measurement-token, or G5 `was=`
        # lifting exclusion already justifies within the line's section scope;
        # on `normal` lines where measurement tokens are already grounded (`not val_bad`)
        # or a non-measurement primary slot is also present, preserve valid in-scope
        # non-void prior citations that are not substring decoys of `ln_vtoks` (so causal
        # premises on other tags such as `. permit=revoked` on `: shipment=blocked from=1`,
        # `: delay_hours=24 from=1`, or `: shipment=blocked weight=42 from=1,3` -> `from=1,2,3`
        # are never deleted, while substring decoys like `1420` or `SKU42` are pruned).
        justified = {c for f in fs if f["ok"] for c in f["candidates"]} & cited
        if vf is not None and vf["ok"] and ln_vtoks:
            justified |= meas_union & cited
        valid_prior_cited = {r for r in cited if sec_min <= r < line_num and r in sc_by_num}

        def _slot_has_meas_token(val_p: str, keep_iv: bool) -> bool:
            if not val_p:
                return False
            p_atoms, ivs, used_p = _scan_value_intervals(val_p)
            if keep_iv and ivs:
                if any(len(iv.lstrip("-")) >= 2 and iv.lower() not in _TOKEN_STOP for iv in ivs):
                    return True
                return any(
                    (pi, ai) not in used_p and len(tk.lstrip("-")) >= 2 and tk.lower() not in _TOKEN_STOP
                    for pi, pl in enumerate(p_atoms)
                    for ai, (_r, _n, _c, tk) in enumerate(pl)
                )
            return any(
                len(tk.lstrip("-")) >= 2 and tk.lower() not in _TOKEN_STOP
                for pl in p_atoms
                for _r, _n, _c, tk in pl
            )

        word_run_re = re.compile(r"[^\W_]+")

        def _non_special_word_runs(s_in: str) -> list[str]:
            if not s_in:
                return []
            s_norm = s_in if s_in.isascii() else s_in.translate(_UNICODE_SIGN_TRANS)
            sp_spans = [
                (ss, se)
                for ss, se, _ in (
                    _collect_special_spans(s_norm, _RADIX_TOKEN_RE, extend_dotted_tail=True)
                    + _collect_special_spans(s_norm, _SCI_TOKEN_RE, core_pat=_SCI_CORE_RE)
                )
            ]
            return [
                m_w.group(0)
                for m_w in word_run_re.finditer(s_norm)
                if not any(rs <= m_w.start() and m_w.end() <= re_ for rs, re_ in sp_spans)
            ]

        def _has_non_meas_primary_slot(ln_cur: WCYLine) -> tuple[bool, set[str]]:
            rtoks_p = _raw_slot_tokens(ln_cur)
            fp_p = _first_non_dual_slot_idx(ln_cur, rtoks_p)
            keep_iv_p = ln_cur.phase == "."
            found_non_meas = False
            single_pos_words: set[str] = set()
            for i_p, sl_p in enumerate(ln_cur.slots):
                if (
                    sl_p.is_void
                    or _is_question_positional_slot(sl_p)
                    or _is_parser_backref_at(ln_cur, i_p, sl_p, rtoks_p)
                    or sl_p.key in _G9_BOOKKEEPING_KEYS
                    or _slot_is_dual_annotation(ln_cur, i_p, sl_p, fp_p)
                ):
                    continue
                val_p_s = str(sl_p.value or "")
                slot_lex: list[str] = []
                for w_s in _non_special_word_runs(val_p_s):
                    if not all(ch.isalpha() for ch in w_s):
                        continue
                    if (len(w_s) >= 2 or not w_s.isascii()) and w_s.lower() not in _TOKEN_STOP:
                        slot_lex.append(w_s.lower())
                    elif len(w_s) == 1:
                        single_pos_words.add(w_s.lower())
                if not _slot_has_meas_token(val_p_s, keep_iv_p):
                    found_non_meas = True
                elif sl_p.key is not None:
                    if len(slot_lex) >= 1:
                        found_non_meas = True
                else:
                    if len(slot_lex) >= 2:
                        found_non_meas = True
                    elif len(slot_lex) == 1:
                        single_pos_words.add(slot_lex[0])
            return (found_non_meas, single_pos_words)

        def _line_has_pos_lex_word(ln_cand: WCYLine, pwords: set[str]) -> bool:
            if not pwords:
                return False
            rtoks_pw = _raw_slot_tokens(ln_cand)
            fp_pw = _first_non_dual_slot_idx(ln_cand, rtoks_pw)
            for i_pw, sl_pw in enumerate(ln_cand.slots):
                if (
                    sl_pw.is_void
                    or _is_question_positional_slot(sl_pw)
                    or _is_parser_backref_at(ln_cand, i_pw, sl_pw, rtoks_pw)
                    or sl_pw.key in _G9_BOOKKEEPING_KEYS
                    or (ln_cand.kind == "normal" and _slot_is_dual_annotation(ln_cand, i_pw, sl_pw, fp_pw))
                ):
                    continue
                for piece_pw in (sl_pw.key, sl_pw.value):
                    if not piece_pw:
                        continue
                    for w_pw in _non_special_word_runs(str(piece_pw)):
                        if w_pw.lower() in pwords:
                            return True
            return False

        has_non_meas, pos_lex_words = (
            _has_non_meas_primary_slot(ln_obj)
            if (ln_obj is not None and ln_obj.kind == "normal")
            else (False, set())
        )
        if ln_obj is not None and ln_obj.kind == "normal" and (not val_bad or has_non_meas or bool(pos_lex_words)):
            decoy_subs = {
                sub
                for tk in ln_vtoks
                for p in tk.split("..")
                for sub in (p, p.lstrip("+-"))
                if len(sub) >= 2
            }
            rtoks_o = _raw_slot_tokens(ln_obj)
            fp_o = _first_non_dual_slot_idx(ln_obj, rtoks_o)
            citing_vals_low = " ".join(
                str(sl_o.value or "")
                for i_o, sl_o in enumerate(ln_obj.slots)
                if not sl_o.is_void
                and not _is_question_positional_slot(sl_o)
                and not _is_parser_backref_at(ln_obj, i_o, sl_o, rtoks_o)
                and sl_o.key not in _G9_BOOKKEEPING_KEYS
                and not _slot_is_dual_annotation(ln_obj, i_o, sl_o, fp_o)
            ).lower()

            def _is_clean_word_seg(sg: str, dsubs: set[str]) -> bool:
                return (
                    (len(sg) >= 2 or not sg.isascii() or sg.lower() in pos_lex_words)
                    and any(ch.isalpha() for ch in sg)
                    and not any(ch.isdigit() or ch.isnumeric() for ch in sg)
                    and not any(sub in sg for sub in dsubs)
                )

            def _line_has_decoy_substr(ln_cand: WCYLine, dsubs: set[str]) -> bool:
                if not dsubs:
                    return False
                decoy_hits = 0
                for _ck_c, cv_c in _raw_conf_tokens(ln_cand):
                    cv_norm = cv_c if cv_c.isascii() else cv_c.translate(_UNICODE_SIGN_TRANS)
                    if any(sub in cv_norm for sub in dsubs):
                        decoy_hits += 1
                rtoks_c = _raw_slot_tokens(ln_cand)
                fp_c = _first_non_dual_slot_idx(ln_cand, rtoks_c)
                clean_primary = 0
                for i_c, sl_c in enumerate(ln_cand.slots):
                    if sl_c.key in ("conf", "conf_range"):
                        cv_sl = str(sl_c.value or "")
                        cv_sl_n = cv_sl if cv_sl.isascii() else cv_sl.translate(_UNICODE_SIGN_TRANS)
                        if any(sub in cv_sl_n for sub in dsubs):
                            decoy_hits += 1
                        continue
                    if (
                        sl_c.is_void
                        or _is_question_positional_slot(sl_c)
                        or _is_parser_backref_at(ln_cand, i_c, sl_c, rtoks_c)
                        or sl_c.key in _G9_BOOKKEEPING_KEYS
                        or (ln_cand.kind == "normal" and _slot_is_dual_annotation(ln_cand, i_c, sl_c, fp_c))
                    ):
                        continue
                    key_c_s = str(sl_c.key or "")
                    val_raw_c = str(sl_c.value or "")
                    val_c_s = val_raw_c if val_raw_c.isascii() else val_raw_c.translate(_UNICODE_SIGN_TRANS)
                    key_segs = _non_special_word_runs(key_c_s)
                    key_hit = any(sub in key_c_s for sub in dsubs)
                    val_segs = _non_special_word_runs(val_c_s)
                    val_hit = any(sub in val_c_s for sub in dsubs)
                    if not key_hit and not val_hit:
                        clean_primary += 1
                    else:
                        decoy_hits += 1
                        if (
                            bool(key_c_s)
                            and re.search(
                                rf"(?<![^\W_]){re.escape(key_c_s.lower())}(?![^\W_])",
                                citing_vals_low,
                            )
                            is not None
                        ):
                            clean_primary += 1
                        elif (
                            (not key_hit or any(_is_clean_word_seg(sg, dsubs) for sg in key_segs))
                            and (not val_hit or any(_is_clean_word_seg(sg, dsubs) for sg in val_segs))
                        ):
                            clean_primary += 1
                return decoy_hits > 0 and clean_primary == 0

            justified |= {
                r
                for r in valid_prior_cited
                if not sc_by_num[r].is_void
                and not _line_has_decoy_substr(sc_by_num[r], decoy_subs)
                and (
                    not val_bad
                    or has_non_meas
                    or _line_has_pos_lex_word(sc_by_num[r], pos_lex_words)
                )
            }
        if not _preserves_g5_was(ln_obj, justified, sc_lines):
            tgt_r = ln_obj.record.target if ln_obj is not None and ln_obj.record is not None else None
            if tgt_r:
                justified |= {
                    r
                    for r in valid_prior_cited
                    if (
                        sc_by_num[r].kind == "resolve"
                        and _is_valid_closure_record(
                            sc_by_num[r], valid_line_nums=set(by_num), sec_lo=iso_bounds_by_line.get(r, (1, 0))[0]
                        )
                        and sc_by_num[r].record.target == tgt_r
                    )
                    or (
                        sc_by_num[r].kind == "normal"
                        and any(t_sl == tgt_r for t_sl, _ in _rail_slots(sc_by_num[r]))
                    )
                }
        target = set(justified)
        line_notes: list[str] = []

        for f in tag_bad:
            if len(f["candidates"]) == 1:
                target.add(f["candidates"][0])
                line_notes.append(
                    f"line {line_num}: tag {f['tag']} cited {f['cited']} -> {f['candidates'][0]}"
                )

        if vf is not None and ln_vtoks and not bool(target & meas_union):
            for tok, cand in sorted(vf["unique"].items()):
                target.add(cand)
                line_notes.append(
                    f"line {line_num}: value {tok!r} cited {vf['cited']} -> {cand}"
                )
        if target and ln_obj is not None and ln_vtoks:
            raw_after = _rewrite_from_clause(ln_obj.raw, target)
            rep_after = _normalize_cf_void_lines(flatten(parse_wcy(raw_after)))
            ln_after = (
                _dc_replace(rep_after[0], line_num=ln_obj.line_num, block_index=ln_obj.block_index)
                if len(rep_after) == 1
                else _dc_replace(ln_obj, from_refs=sorted(target))
            )
            after_hits = {
                tok: _lines_containing(
                    sc_lines,
                    tok,
                    line_num,
                    citing_line=ln_after,
                    citing_tags=ln_ctags,
                    by_num=sc_by_num,
                    valid_closures=init_vc_rp,
                    iso_bounds=iso_bounds_by_line,
                )
                for tok in ln_vtoks
            }
            nonempty_after = [hs for hs in after_hits.values() if hs]
            if nonempty_after and not any(t_r in hs for hs in nonempty_after for t_r in target):
                cited_orig = list(fs[0]["cited"]) if fs else list(vf["cited"])
                for tok, hs in sorted(after_hits.items()):
                    if len(hs) == 1 and hs[0] not in target:
                        target.add(hs[0])
                        line_notes.append(
                            f"line {line_num}: value {tok!r} cited {cited_orig} -> {hs[0]}"
                        )

        if not _preserves_g5_was(ln_obj, target, sc_lines):
            continue

        # Only rewrite when something was actually resolved; an unresolved
        # ambiguity is left for G9 to fail rather than guessed at.
        resolved = target - justified
        if resolved:
            fixes[line_num] = target
            notes.extend(line_notes)

    unresolved_g9_lines = {
        ln_u
        for ln_u, fs_u in by_line.items()
        if any(not f_u["ok"] for f_u in fs_u)
        or (ln_u in val_fs and not val_fs[ln_u]["ok"])
    }
    for line in lines:
        if line.line_num in fixes or not line.from_refs:
            continue
        sec_min_l = iso_bounds_by_line.get(line.line_num, (1, 0))[0]
        valid_prior = [r for r in line.from_refs if sec_min_l <= r < line.line_num and r in by_num]
        bad_refs = [r for r in line.from_refs if r < sec_min_l or r >= line.line_num or r not in by_num]
        if not bad_refs:
            continue
        if not valid_prior and line.line_num in unresolved_g9_lines:
            continue
        valid_labels = [lb for lb in line.from_labels if _is_valid_provenance_label(lb)]
        sc_lns_tail = scope_for_line.get(line.line_num, (lines, by_num))[0]
        if (valid_prior or valid_labels) and _preserves_g5_was(line, set(valid_prior), sc_lns_tail):
            fixes[line.line_num] = set(valid_prior)
            notes.append(
                f"line {line.line_num}: dropped invalid from={bad_refs} -> "
                f"{sorted(set(valid_prior)) if valid_prior else valid_labels}"
            )

    if not fixes:
        return text, notes

    def _was_ok_set_for_doc(pl_seq: list[WCYLine], iso_map: dict[int, tuple[int, int]]) -> set[int]:
        nums_s = {l_x.line_num for l_x in pl_seq}
        ok_s: set[int] = set()
        for l_x in pl_seq:
            if l_x.kind != "resolve" or l_x.record is None or not l_x.record.target:
                continue
            wu_x = (l_x.record.was or "").upper()
            if not wu_x:
                continue
            s_lo_x = iso_map.get(l_x.line_num, (1, 0))[0]
            ex_x = {r for r in l_x.from_refs if s_lo_x <= r < l_x.line_num and r in nums_s}
            rds_x: set[str] = set()
            for es_x in (ex_x, set()):
                j_x, pl_x = state_before(pl_seq, l_x.line_num, exclude=es_x, iso_bounds=iso_map)
                rds_x.add(pl_x.get((l_x.record.target, l_x.lvl), "U"))
                rds_x.add(j_x.get(l_x.record.target, "U"))
            if wu_x in rds_x:
                ok_s.add(l_x.line_num)
        return ok_s

    # Rewrite the raw text, replacing only parser-recognized numeric from= tokens while preserving
    # named labels, per-line G6 verdicts, valid closures, downstream resolve `was=` states, and passing gates.
    out_lines = text.split("\n")
    cur_work_text = text
    cur_vc = set(_cached_or_compute_valid_closures(lines, iso_bounds=iso_bounds_by_line))
    cur_was_ok = _was_ok_set_for_doc(lines, iso_bounds_by_line)
    cur_g3 = g3_con_discipline(cur_work_text, "meta")[0]
    cur_g4 = g4_void_cycle(cur_work_text, "meta")[0]
    cur_g5 = g5_resolve_integrity(cur_work_text, "meta")[0]
    cur_g7 = g7_rail_sanity(cur_work_text, "meta")[0]
    cur_is_m = _has_merge_section_roles(cur_work_text)
    cur_g8 = g8_merge_replay(cur_work_text, "b1")[0] if cur_is_m else True
    applied_nums: set[int] = set()
    num = 0
    for i, raw in enumerate(out_lines):
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        num += 1
        if num not in fixes:
            continue
        cand_raw = _rewrite_from_clause(raw, fixes[num])
        if cand_raw == raw:
            continue
        orig_ln = by_num.get(num)
        cand_lns = _normalize_cf_void_lines(flatten(parse_wcy(cand_raw)))
        if (
            orig_ln is None
            or len(cand_lns) != 1
            or bool(_g6_problems(cand_lns)) != bool(_g6_problems([orig_ln]))
        ):
            continue
        trial_lines = list(out_lines)
        trial_lines[i] = cand_raw
        trial_text = "\n".join(trial_lines)
        trial_pl = parsed_lines(trial_text)
        trial_iso = _merge_source_bounds_by_line(trial_text)
        trial_vc = set(_cached_or_compute_valid_closures(trial_pl, iso_bounds=trial_iso))
        trial_was_ok = _was_ok_set_for_doc(trial_pl, trial_iso)
        if not (cur_vc <= trial_vc and cur_was_ok <= trial_was_ok):
            continue
        trial_g3 = g3_con_discipline(trial_text, "meta")[0]
        trial_g4 = g4_void_cycle(trial_text, "meta")[0]
        trial_g5 = g5_resolve_integrity(trial_text, "meta")[0]
        trial_g7 = g7_rail_sanity(trial_text, "meta")[0]
        trial_is_m = _has_merge_section_roles(trial_text)
        trial_g8 = g8_merge_replay(trial_text, "b1")[0] if trial_is_m else True
        if (
            (cur_g3 and not trial_g3)
            or (cur_g4 and not trial_g4)
            or (cur_g5 and not trial_g5)
            or (cur_g7 and not trial_g7)
            or (cur_is_m and cur_g8 and not trial_g8)
        ):
            continue
        out_lines[i] = cand_raw
        cur_work_text = trial_text
        cur_vc = trial_vc
        cur_was_ok = trial_was_ok
        cur_g3, cur_g4, cur_g5, cur_g7, cur_is_m, cur_g8 = (
            trial_g3, trial_g4, trial_g5, trial_g7, trial_is_m, trial_g8
        )
        applied_nums.add(num)
    if not applied_nums:
        return text, []
    if len(applied_nums) != len(fixes):
        notes = [
            nt for nt in notes
            if nt.startswith("line ") and ":" in nt and int(nt[5 : nt.index(":")]) in applied_nums
        ]
    return "\n".join(out_lines), notes


def repair_provenance(text: str) -> tuple[str, list[str]]:
    '''
    Deterministically remap wrong `from=` citations to fixed-point convergence.

    Iterates `_repair_provenance_once` while repairs occur so that changing an
    earlier line's `from=` citations (for example pruning an invalid forward ref
    on a companion `resolve` record) re-evaluates all downstream lines that
    depend on those citations.
    '''
    cur_text = text
    all_notes: list[str] = []
    seen_texts: set[str] = {cur_text}
    max_passes = max(1, len(parsed_lines(cur_text)) + 1)
    for _ in range(max_passes):
        next_text, pass_notes = _repair_provenance_once(cur_text)
        if not pass_notes or next_text == cur_text or next_text in seen_texts:
            break
        all_notes.extend(pass_notes)
        seen_texts.add(next_text)
        cur_text = next_text
    return cur_text, all_notes


def g9_provenance(text: str, kind: str) -> GateResult:
    lines = parsed_lines(text)
    iso_bounds = _merge_source_bounds_by_line(text)
    line_nums = {l.line_num for l in lines}
    detail: list[str] = []
    for line in lines:
        sec_lo = iso_bounds.get(line.line_num, (1, 0))[0]
        _, bad_raw_from_g9 = _from_token_status(line)
        if bad_raw_from_g9:
            detail.append(f"line {line.line_num}: malformed empty from= provenance item")
        for ref in line.from_refs:
            if ref < 1 or ref not in line_nums:
                detail.append(f"line {line.line_num}: from={ref} is not a real line")
            elif ref >= line.line_num:
                detail.append(f"line {line.line_num}: from={ref} is not a strictly prior line")
            elif ref < sec_lo:
                detail.append(f"line {line.line_num}: from={ref} crosses independent merge source boundary")
        for lab in line.from_labels:
            if not _is_valid_provenance_label(lab):
                detail.append(f"line {line.line_num}: from={lab!r} is not a valid provenance label")
    tag_fs = provenance_findings(lines)
    val_fs = value_findings(lines)
    if not detail and not tag_fs and not val_fs:
        return True, "G9: no checkable from= anchors"
    for f in tag_fs:
        if not f["ok"]:
            detail.append(
                f"line {f['line']}: tag {f['tag']} cited {f['cited']} but that "
                f"tag is defined on {f['candidates']}"
            )
    for f in val_fs:
        if not f["ok"]:
            u_cands = sorted(set(f["unique"].values()))
            all_cands_f = f.get("candidates")
            c_cands = list(all_cands_f) if all_cands_f is not None else u_cands
            detail.append(
                f"line {f['line']}: cited {f['cited']} contains none of this "
                f"line's evidence tokens (candidates: {c_cands}, unique: {u_cands})"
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
    Apply G1..G9 to `trace_text`.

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
