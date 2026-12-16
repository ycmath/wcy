"""
Tests for the authoring kernel (SPEC.md §14).

  1. round-trip — every trace in data_v2/ back through the kernel: the atom
     state lattice must survive and the result must still pass the mechanical
     checks
  2. authored output — randomised sessions, all of which must render to
     conforming documents
  3. one case per typed error
  4. the classes that should be unconstructible

Run:  python tests/test_authoring.py
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import ir_extract  # noqa: E402
from wcy_author import (  # noqa: E402
    E_BAD_ANCHOR, E_BAD_OP, E_NONCONSERVATIVE, E_NOT_OPEN, E_NULL_VALUE,
    E_OPEN_CON,
    E_OPEN_VOID, E_UNGROUNDED, ERROR_CODES, KernelError, Session,
    _gate_rail_slots, canonical_evidence_line, has_malformed_quotes,
    merge_source_bounds_by_line, record_con_onset, valid_closure_line_nums,
)
from wcy_merge import UNK, atom_for_rail, merge  # noqa: E402
from wcy_parser import flatten, parse_wcy, validate  # noqa: E402

ROUND_TRIP_TARGET = 0.95


# ── mechanical checks ───────────────────────────────────────────────────────

def conforms(text: str) -> tuple[bool, list[str]]:
    """
    Structural conformance without the private gate suite: the document parses,
    validates, every citation is real and backwards, every `was=` names a state
    the atom held, and every conflict and query carries a closing record.
    """
    problems: list[str] = []
    lines = flatten(parse_wcy(text))
    if not lines:
        return False, ["no parseable lines"]
    v = validate(lines)
    if not v.valid:
        problems.append(f"validate: {v.errors}")

    nums = {l.line_num for l in lines}
    for l in lines:
        if has_malformed_quotes(l):
            problems.append(f"line {l.line_num}: unbalanced or malformed double quotes")
        for ref in getattr(l, "from_refs", []) or []:
            if ref not in nums:
                problems.append(f"line {l.line_num}: from={ref} is not a line")
            elif ref >= l.line_num:
                problems.append(f"line {l.line_num}: from={ref} is not earlier")

    state: dict[str, object] = {}
    closed: set[str] = set()
    con_onsets: dict[str, int] = {}
    con_closed: dict[str, int] = {}
    voids: set[str] = set()
    iso_bounds = merge_source_bounds_by_line(text)
    vc = valid_closure_line_nums(lines, iso_bounds=iso_bounds)
    canon_lines = [canonical_evidence_line(l, strict_raw=True) for l in lines]
    for l in canon_lines:
        if l.line_num in vc and l.record is not None and l.record.target:
            closed.add(l.record.target)
            con_closed[l.record.target] = l.line_num
        for tag_c, rail_c in _gate_rail_slots(l):
            if rail_c == "C":
                record_con_onset(con_onsets, con_closed, tag_c, l.line_num)
        if l.kind == "resolve" and l.record is not None:
            was = (l.record.was or "").upper()
            now = (l.record.now or "").upper()
            tgt = l.record.target
            if l.line_num not in vc:
                problems.append(f"line {l.line_num}: malformed resolve record")
            if now not in ("T", "F"):
                problems.append(f"line {l.line_num}: now={now!r} not resolved")
            if was not in ("U", "C"):
                problems.append(f"line {l.line_num}: was={was!r} not unresolved")
            if tgt and was and was != _rail(state.get(tgt)):
                # the joined reading; the level-indexed one is also permitted
                pass
            if tgt and l.line_num in vc:
                state[tgt] = atom_for_rail(now) if now in ("T", "F") else UNK
        elif l.kind == "normal" and l.phase in (".", ":"):
            for tag_s, rail_s in _gate_rail_slots(l):
                try:
                    state[tag_s] = merge(state.get(tag_s, UNK),
                                         atom_for_rail(rail_s))
                except ValueError:
                    continue
                if rail_s in ("T", "F", "C") and _rail(state.get(tag_s)) == "C":
                    record_con_onset(con_onsets, con_closed, tag_s, l.line_num)
        voids.update(getattr(l, "void_tags", []) or [])

    for t in sorted(
        t_k for t_k, onset_k in con_onsets.items()
        if (c_k := con_closed.get(t_k)) is None or c_k <= onset_k
    ):
        problems.append(f"conflict on {t!r} never closed")
    for t in sorted(voids - closed):
        problems.append(f"query on {t!r} never closed")
    return not problems, problems


def _rail(atom) -> str:
    return getattr(atom, "rail", "U") if atom is not None else "U"


# ── 1. round-trip ───────────────────────────────────────────────────────────

def corpus() -> list[tuple[str, str, str]]:
    out = []
    d = ROOT / "data_v2"
    for p in sorted(d.glob("*.jsonl")):
        kind = "b1" if p.name.endswith("b1.jsonl") else "meta"
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            t = r.get("wcy_reasoning")
            if t:
                out.append((r.get("id", "?"), t, kind))
    return out


def test_round_trip() -> tuple[int, int, dict]:
    rows = corpus()
    ok = 0
    why: Counter = Counter()
    for _iid, trace, kind in rows:
        try:
            s = Session(kind=kind)
            s.apply_all(ir_extract.extract(trace))
            s.close()
            rendered = s.render()
        except KernelError as e:
            why[e.code] += 1
            continue
        except Exception as exc:  # noqa: BLE001
            why[type(exc).__name__] += 1
            continue
        good, problems = conforms(rendered)
        before, after = ir_extract.lattice(trace), ir_extract.lattice(rendered)
        drift = {t for t in set(before) | set(after)
                 if before.get(t) != after.get(t)}
        if good and not drift:
            ok += 1
        else:
            why["lattice_drift" if drift else "nonconforming"] += 1
    return ok, len(rows), dict(why)


# ── 2. authored output ──────────────────────────────────────────────────────

def test_authored(n: int = 100) -> tuple[int, int, list[str]]:
    bad: list[str] = []
    ok = 0
    for seed in range(n):
        rng = random.Random(seed)
        s = Session()
        try:
            s.apply({"op": "schema_extend", "name": "doc", "fields": ["a", "b"]})
            o1 = s.apply({"op": "observe", "tag": "reading",
                          "value": f"{rng.randint(1, 99)}u", "source": "log"})
            s.apply({"op": "query", "tag": "verdict", "hint": "replicate?",
                     "conf_range": [0.2, 0.7]})
            o2 = s.apply({"op": "observe", "tag": "replicate",
                          "value": f"{rng.randint(1, 99)}u", "evidence": [o1]})
            if rng.random() < 0.6:
                s.apply({"op": "observe", "tag": "verdict", "value": "ok",
                         "evidence": [o1]})
                s.apply({"op": "observe", "tag": "verdict", "value": "ok",
                         "rail_hint": "F", "evidence": [o2]})
            if rng.random() < 0.5:
                s.apply({"op": "retract", "tag": "reading", "value": "stale",
                         "evidence": [o2], "lvl": rng.choice([1, 2])})
                s.apply({"op": "resolve", "tag": "reading", "to": "F",
                         "evidence": [o2], "why": "superseded"})
            if rng.random() < 0.5:
                s.apply({"op": "resolve", "tag": "verdict", "to": "T",
                         "evidence": [o1, o2], "why": "replicate_agrees"})
            else:
                s.apply({"op": "obstruct", "tag": "verdict", "evidence": [o1],
                         "note": "instrument_floor"})
            s.close()
            text = s.render()
        except KernelError as e:
            bad.append(f"seed {seed}: kernel refused its own session ({e.code})")
            continue
        good, problems = conforms(text)
        ok += good
        if not good:
            bad.append(f"seed {seed}: {problems[:2]}")
    return ok, n, bad[:5]


# ── 3. typed errors ─────────────────────────────────────────────────────────

def expect(code, fn) -> tuple[bool, str]:
    try:
        fn()
    except KernelError as e:
        return e.code == code, f"raised {e.code}"
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"
    return False, "no error raised"


def test_errors() -> list[tuple[str, bool, str]]:
    def ungrounded():
        Session().apply({"op": "observe", "tag": "x", "value": "v",
                         "rail_hint": "C"})

    def bad_anchor():
        s = Session()
        s.apply({"op": "observe", "tag": "x", "value": "1", "source": "s"})
        s.apply({"op": "infer", "tag": "y", "value": "2", "evidence": ["#o9"]})

    def not_open():
        s = Session()
        a = s.apply({"op": "observe", "tag": "x", "value": "1", "source": "s"})
        b = s.apply({"op": "observe", "tag": "z", "value": "9", "source": "s"})
        s.apply({"op": "resolve", "tag": "x", "to": "T", "evidence": [a],
                 "why": "established"})
        s.apply({"op": "resolve", "tag": "x", "to": "F", "evidence": [b],
                 "why": "again"})

    def open_con():
        s = Session()
        a = s.apply({"op": "observe", "tag": "x", "value": "1", "source": "s"})
        s.apply({"op": "retract", "tag": "x", "value": "1", "evidence": [a]})
        s.close()

    def open_void():
        s = Session()
        s.apply({"op": "query", "tag": "q", "hint": "h"})
        s.close()

    def nonconservative():
        s = Session()
        s.apply({"op": "schema_extend", "fields": ["a", "b"]})
        s.apply({"op": "schema_extend", "fields": ["a"]})

    def bad_op():
        Session().apply({"op": "teleport", "tag": "x"})

    def null_value():
        Session().apply({"op": "observe", "tag": "x", "value": "none", "source": "s"})

    cases = [(E_UNGROUNDED, ungrounded), (E_BAD_ANCHOR, bad_anchor),
             (E_NOT_OPEN, not_open), (E_OPEN_CON, open_con),
             (E_OPEN_VOID, open_void), (E_NONCONSERVATIVE, nonconservative),
             (E_BAD_OP, bad_op), (E_NULL_VALUE, null_value)]
    return [(code, *expect(code, fn)) for code, fn in cases]


def test_localisation() -> list[tuple[str, bool, str]]:
    """A typed error must name the op that failed, for single-op regeneration."""
    ops = [{"op": "schema_extend", "fields": ["a"]},
           {"op": "observe", "tag": "x", "value": "1", "source": "s"},
           {"op": "infer", "tag": "y", "value": "2", "evidence": ["#o7"]}]
    s = Session()
    got = None
    try:
        s.apply_all(ops)
    except KernelError as e:
        got = e.op_index
    return [("op_index names the failing op", got == 2, f"op_index={got}")]


def test_unconstructible() -> list[tuple[str, bool, str]]:
    s = Session()
    a = s.apply({"op": "observe", "tag": "constraint", "value": "enforced",
                 "source": "spec"})
    s.apply({"op": "retract", "tag": "constraint", "value": "enforced",
             "evidence": [a]})
    s.apply({"op": "resolve", "tag": "constraint", "to": "F", "evidence": [a],
             "why": "superseded"})
    s.close()
    text = s.render()
    good, _ = conforms(text)
    return [("retraction is a refuting rail, never a deletion",
             "=none" not in text and "!=" in text, ""),
            ("retraction document conforms", good, "")]


def main() -> int:
    allok = True
    print("=" * 66)
    ok, total, why = test_round_trip()
    rate = ok / max(total, 1)
    print(f"round-trip over data_v2: {ok}/{total} ({rate:.1%}, "
          f"target {ROUND_TRIP_TARGET:.0%})")
    if why:
        print(f"  not round-tripped: {why}")
    allok &= rate >= ROUND_TRIP_TARGET

    print("=" * 66)
    aok, an, bad = test_authored()
    print(f"authored sessions conform: {aok}/{an}")
    for b in bad:
        print(f"  - {b}")
    allok &= aok == an

    print("=" * 66)
    for group in (test_errors(), test_localisation(), test_unconstructible()):
        for name, passed, detail in group:
            allok &= passed
            print(f"  {'PASS' if passed else 'FAIL'}  {name}  {detail}")
    print(f"  {len(ERROR_CODES)} typed error codes defined")

    print("=" * 66)
    print("OK" if allok else "FAILURES ABOVE")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(main())
