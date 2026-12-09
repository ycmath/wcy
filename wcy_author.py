"""
wcy_author.py — WCY authoring kernel, reference implementation (SPEC.md §14).

The division of labour this file exists to enforce:

    the model authors intent and meaning; the kernel computes the relations.

Language models reliably reproduce the regularity visible WITHIN a line
and unreliably satisfy the constraints that hold BETWEEN lines. This kernel removes that class of error
by construction rather than by after-the-fact checking:

  * the author never writes a line number — citations are anchors the kernel
    issues, compiled to numbers at render time, so the `from=` offset class
    (the single largest failure mode across every experiment) cannot occur;
  * the author never writes `was=` — a resolution states only its intent and
    the kernel computes the prior state from its own lattice, so the G5 class
    cannot occur;
  * there is no deletion op in the IR at all, so G6 cannot occur;
  * merges are delegated to the verified merge kernel, so G8 cannot occur.

What remains is checked at write time and reported as a typed error, which is
the same information a gate would have produced but delivered while the author
can still act on it.

Dependencies: wcy_parser and wcy_merge only. Pure Python, deterministic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable


from wcy_merge import (  # type: ignore  # noqa: E402
    UNK, Atom, atom_for_rail, document_from_lines, merge, merge_documents,
)
from wcy_parser import flatten, parse_wcy  # type: ignore  # noqa: E402


# ── typed errors (SPEC.md §14) ──────────────────────────────────────────────────

E_UNGROUNDED = "E_UNGROUNDED"            # G7  — refuting/conflicting rail, no ground
E_BAD_ANCHOR = "E_BAD_ANCHOR"            # G9  — anchor absent or not prior
E_NOT_OPEN = "E_NOT_OPEN"                # G5  — resolve on an already-settled atom
E_OPEN_CON = "E_OPEN_CON"                # G3  — close() with an unclosed conflict
E_OPEN_VOID = "E_OPEN_VOID"              # G4  — close() with an unclosed query
E_NONCONSERVATIVE = "E_NONCONSERVATIVE"  # B4  — schema change that breaks old docs
E_BAD_OP = "E_BAD_OP"                    # —   — malformed IR (shape/domain)
E_NULL_VALUE = "E_NULL_VALUE"            # G6  — a value nulled/emptied on the asserting rail

ERROR_CODES = (E_UNGROUNDED, E_BAD_ANCHOR, E_NOT_OPEN, E_OPEN_CON,
               E_OPEN_VOID, E_NONCONSERVATIVE, E_BAD_OP, E_NULL_VALUE)

OPS = ("observe", "infer", "act", "query", "resolve", "obstruct",
       "retract", "schema_extend", "merge")

# op type is the META-WCY family (SPEC.md §14): annotation becomes the native
# language of authoring rather than something recovered afterwards.
OP_FAMILY = {"observe": "F1", "infer": "F2", "query": "F9", "resolve": "F3",
             "retract": "F4", "obstruct": "F5", "merge": "F6",
             "schema_extend": "F8", "act": None}

_ANCHOR_PREFIX = {"observe": "o", "infer": "i", "act": "a", "query": "q",
                  "resolve": "r", "obstruct": "b", "retract": "t",
                  "schema_extend": "s", "merge": "m"}

# Matches what the parser accepts, including digit-leading tags like
# `10k_to_100k` — rejecting those made the kernel stricter than the format.
_TAG_RE = re.compile(r"^[\w][\w\-.]*$")


class KernelError(Exception):
    """A typed write-time rejection — the gate's verdict, delivered early."""

    def __init__(self, code: str, message: str, op_index: int | None = None):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.op_index = op_index

    def to_dict(self) -> dict[str, Any]:
        return {"error": self.code, "message": self.message,
                "op_index": self.op_index}


@dataclass
class _Emitted:
    """One applied op, with everything render() needs."""
    kind: str
    anchor: str
    fields: dict[str, Any]
    lvl: int = 1
    line_num: int | None = None      # assigned at render


@dataclass
class Session:
    """
    One document. Append-only: ops are applied in order and never rewritten.

    `kind` is the gate kind for the rendered document; a session that applies a
    `merge` op renders in the three-section merge form and reports kind "b1".
    """
    doc_id: str = "doc"
    kind: str = "meta"
    schema_name: str = "doc"
    ops: list[_Emitted] = field(default_factory=list)

    # state lattice — mirrors gates.state_before so the computed was= is the
    # one G5 will check against
    _joined: dict[str, Atom] = field(default_factory=dict)
    _per_level: dict[tuple[str, int], Atom] = field(default_factory=dict)

    _counters: dict[str, int] = field(default_factory=dict)
    _anchors: dict[str, int] = field(default_factory=dict)   # anchor -> op idx
    _tag_seen: dict[str, int] = field(default_factory=dict)  # tag -> op idx
    _con_since: dict[str, int] = field(default_factory=dict)
    _void_since: dict[str, int] = field(default_factory=dict)
    _closed_at: dict[str, int] = field(default_factory=dict)
    _con_first: dict[str, int] = field(default_factory=dict)   # first-ever CON onset per tag (G3 anchor)
    # (op_index, tag, lvl, rail, "accrue"|"set") — replayable evidence log
    _events: list[tuple[int, str, int, str, str]] = field(default_factory=list)
    _defining: dict[str, list[str]] = field(default_factory=dict)   # tag -> anchors
    _schema_fields: list[str] = field(default_factory=list)
    _merge_sections: tuple[str, str, str] | None = None
    _closed: bool = False

    # ── public API ─────────────────────────────────────────────────────────

    def apply(self, op: dict[str, Any]) -> str:
        """Apply one IR op. Returns its anchor id, or raises KernelError."""
        if self._closed:
            raise KernelError(E_BAD_OP, "session is closed", len(self.ops))
        if not isinstance(op, dict):
            raise KernelError(E_BAD_OP, f"op must be a dict, got {type(op).__name__}",
                              len(self.ops))
        kind = op.get("op")
        if kind not in OPS:
            raise KernelError(E_BAD_OP, f"unknown op {kind!r}; expected one of "
                              f"{', '.join(OPS)}", len(self.ops))
        # Stamp the op index centrally. Most raise sites are deep in helpers
        # (anchor checks, rail checks) that have no reason to know it, and a
        # missing index silently reads as "op 0" downstream — which made batch
        # mode regenerate the FIRST op every time instead of the failing one.
        try:
            return getattr(self, f"_op_{kind}")(op)
        except KernelError as e:
            if e.op_index is None:
                e.op_index = len(self.ops)
            raise

    def apply_all(self, ops: Iterable[dict[str, Any]]) -> list[str]:
        """
        Batch mode (SPEC.md §14). Applies in order; the first failure raises with
        its op_index so the caller can regenerate ONLY that op.
        """
        return [self.apply(o) for o in ops]

    def close(self) -> None:
        """
        Discharge the closure obligations (SPEC.md §14).

        This is where G3 and G4 stop being after-the-fact checks and become a
        conversational obligation: a conflict raised and never settled, or a
        query asked and never answered, refuses to close and names the tag.
        """
        # Discharge means "this tag carries a closure record", not "a record
        # follows the most recent mention". The corpus legitimately records an
        # obstruction and then re-states the open question — "still unsettled,
        # here is what would settle it" — and G3/G4 accept that, collecting
        # every record per target without requiring one after the last mention.
        # An ordering rule here would reject documents the format allows.
        #
        # Alignment with G3 (2026-10): G3 requires a closure record AFTER the
        # tag's FIRST conflict onset. "Any record discharges" agreed with that
        # everywhere except one case: the only record PRECEDES the first onset
        # (resolve to F, then assert the tag on the asserting rail -> F|T = C).
        # The kernel used to close such a document and G3 rejected it. The rule
        # below is G3's own rule, so re-statements after a record still close.
        open_cons = self._open_cons()
        if open_cons:
            raise KernelError(
                E_OPEN_CON,
                f"conflict left open on {open_cons}; resolve or obstruct each "
                f"before closing")
        open_voids = sorted(t for t in self._void_since if t not in self._closed_at)
        if open_voids:
            raise KernelError(
                E_OPEN_VOID,
                f"query left open on {open_voids}; resolve or obstruct each "
                f"before closing")
        self._closed = True

    def state(self, tag: str) -> str:
        return self._joined.get(tag, UNK).rail

    def _open_cons(self) -> list[str]:
        """Tags whose first conflict onset has no closure record after it (= G3)."""
        return sorted(t for t, onset in self._con_first.items()
                      if self._closed_at.get(t, -1) < onset)

    def open_obligations(self) -> dict[str, list[str]]:
        """What close() would currently complain about — for tool-call mode."""
        return {
            "open_con": self._open_cons(),
            "open_void": sorted(t for t in self._void_since if t not in self._closed_at),
        }

    def annotation(self) -> list[dict[str, Any]]:
        """Family annotation, native rather than recovered (SPEC.md §14)."""
        out = []
        for e in self.ops:
            fam = OP_FAMILY.get(e.kind)
            if fam and e.line_num:
                out.append({"line": e.line_num, "family": fam,
                            "anchor": e.anchor, "op": e.kind})
        return out

    # ── ops ────────────────────────────────────────────────────────────────

    def _op_observe(self, op) -> str:
        tag = self._need_tag(op)
        value = self._need(op, "value")
        self._check_g6("observe", tag, {"value": value})
        rail = str(op.get("rail_hint") or "T").upper()
        if rail not in ("T", "F", "U", "C"):
            raise KernelError(E_BAD_OP, f"rail_hint {rail!r} not in T/F/U/C",
                              len(self.ops))
        source = op.get("source")
        evidence = self._check_anchors(op.get("evidence") or [])
        # G7 at write time: a refuting or conflicting rail must be grounded,
        # either by a stated source, cited evidence, or a prior mention.
        if rail in ("F", "C") and not source and not evidence \
                and tag not in self._tag_seen:
            raise KernelError(
                E_UNGROUNDED,
                f"observe {tag!r} with rail ^{rail} needs a source or evidence "
                f"(nothing grounds it and the tag has no earlier mention)")
        lvl = self._lvl(op)
        if evidence:
            evidence = self._ground(tag, evidence)
        e = self._emit("observe", {"tag": tag, "value": value, "rail": rail,
                                   "source": source, "evidence": evidence}, lvl)
        self._defining.setdefault(tag, []).append(e.anchor)
        self._accrue(tag, rail, lvl)
        return e.anchor

    def _op_infer(self, op) -> str:
        tag = self._need_tag(op)
        value = self._need(op, "value")
        self._check_g6("infer", tag, {"value": value})
        evidence = self._check_anchors(op.get("evidence") or [],
                                       required=True, what="infer")
        # An inference can carry a refuting or conflicting rail — `: tag!=v` is
        # a real and common line. Hard-coding T here silently turned every such
        # line into an assertion, and F ⊔ T = C manufactured conflicts that the
        # source document never had.
        rail = str(op.get("rail_hint") or "T").upper()
        if rail not in ("T", "F", "U", "C"):
            raise KernelError(E_BAD_OP, f"rail_hint {rail!r} not in T/F/U/C",
                              len(self.ops))
        lvl = self._lvl(op)
        evidence = self._ground(tag, evidence)
        e = self._emit("infer", {"tag": tag, "value": value, "rail": rail,
                                 "evidence": evidence,
                                 "conf": op.get("conf"),
                                 "source": op.get("source")}, lvl)
        self._defining.setdefault(tag, []).append(e.anchor)
        self._accrue(tag, rail, lvl)
        return e.anchor

    def _op_act(self, op) -> str:
        verb = self._need(op, "verb")
        params = op.get("params") or {}
        if not isinstance(params, dict):
            raise KernelError(E_BAD_OP, "act params must be a dict", len(self.ops))
        return self._emit("act", {"verb": verb, "params": params,
                                  "reason": op.get("reason")}).anchor

    def _op_query(self, op) -> str:
        tag = self._need_tag(op)
        self._check_g6("query", tag, {"hint": op.get("hint")})
        cr = op.get("conf_range")
        if cr is not None and not (isinstance(cr, (list, tuple)) and len(cr) == 2):
            raise KernelError(E_BAD_OP, "conf_range must be [lo, hi]", len(self.ops))
        e = self._emit("query", {"tag": tag, "hint": op.get("hint"),
                                 "conf_range": tuple(cr) if cr else None})
        self._void_since[tag] = len(self.ops) - 1
        return e.anchor

    def _op_resolve(self, op) -> str:
        tag = self._need_tag(op)
        to = str(op.get("to") or "").upper()
        if to not in ("T", "F"):
            raise KernelError(E_BAD_OP, f"resolve to={op.get('to')!r} must be "
                              f"T or F (the resolved face)", len(self.ops))
        evidence = self._check_anchors(op.get("evidence") or [],
                                       required=True, what="resolve")
        why = op.get("why")
        if not why:
            raise KernelError(E_BAD_OP, "resolve requires why=", len(self.ops))
        lvl = self._lvl(op)

        # THE POINT: was= is computed, never accepted from the author.
        #
        # A resolution says "given THIS evidence, the atom moves from `was` to
        # `now`", so `was` names the state the cited evidence is lifting FROM —
        # the cited ops are excluded from the computation. Without that, the
        # observation that settles a question pre-empts the record formalising
        # it, and every real void cycle becomes unwritable. The no-exclusion
        # reading is kept as a fallback because G5 accepts either.
        cited = {self._anchors[a] for a in evidence
                 if a.startswith("#") and a in self._anchors}
        # G5 accepts `was=` against FOUR readings — level-indexed and joined,
        # each with and without the cited evidence excluded. The kernel offers
        # the same set and writes one that is actually unresolved; collapsing
        # to a single reading made it stricter than the gate it must satisfy.
        readings: set[str] = set()
        for exclude in (cited, set()):
            readings |= self._replay_readings(tag, lvl, exclude)
        was = "C" if "C" in readings else ("U" if "U" in readings else None)
        if was is None:
            raise KernelError(
                E_NOT_OPEN,
                f"resolve {tag!r}: the atom is already "
                f"{sorted(readings) or ['U']} under every reading — only an "
                f"unresolved atom (U or C) can be resolved")

        e = self._emit("resolve", {"tag": tag, "was": was, "now": to,
                                   "evidence": self._ground(tag, evidence),
                                   "why": why}, lvl)
        settled = atom_for_rail(to)
        self._events.append((len(self.ops) - 1, tag, lvl, to, "set"))
        self._joined[tag] = settled
        self._per_level[(tag, lvl)] = settled
        self._closed_at[tag] = len(self.ops) - 1
        self._con_since.pop(tag, None)
        return e.anchor

    def _op_obstruct(self, op) -> str:
        tag = self._need_tag(op)
        evidence = self._check_anchors(op.get("evidence") or [],
                                       required=True, what="obstruct")
        e = self._emit("obstruct", {"tag": tag,
                                    "evidence": self._ground(tag, evidence),
                                    "note": op.get("note")})
        self._closed_at[tag] = len(self.ops) - 1
        return e.anchor

    def _op_retract(self, op) -> str:
        tag = self._need_tag(op)
        value = self._need(op, "value")
        evidence = self._check_anchors(op.get("evidence") or [])
        source = op.get("source")
        if not evidence and not source and tag not in self._tag_seen:
            raise KernelError(
                E_UNGROUNDED,
                f"retract {tag!r} needs evidence or a source: a retraction is "
                f"a refuting rail and must be grounded")
        lvl = self._lvl(op)
        # There is no way to express a deletion in this IR — a retraction is
        # always `tag!=value`, a refuting rail. With _check_g6 on observe/infer/query
        # (nulling or emptying a value is refused), G6 is unconstructible.
        e = self._emit("retract", {"tag": tag, "value": value,
                                   "evidence": self._ground(tag, evidence),
                                   "source": source}, lvl)
        self._defining.setdefault(tag, []).append(e.anchor)
        self._accrue(tag, "F", lvl)
        return e.anchor

    def _op_schema_extend(self, op) -> str:
        fields = op.get("fields")
        if not isinstance(fields, (list, tuple)) or not fields:
            raise KernelError(E_BAD_OP, "schema_extend needs a non-empty "
                              "fields list", len(self.ops))
        fields = [str(f) for f in fields]
        # Conservative extension: previously declared fields must all survive.
        # Anything else would invalidate documents already written.
        dropped = [f for f in self._schema_fields if f not in fields]
        if dropped:
            raise KernelError(
                E_NONCONSERVATIVE,
                f"schema change drops {dropped}; existing documents would stop "
                f"being valid — extend with new fields instead")
        self._schema_fields = list(dict.fromkeys(self._schema_fields + fields))
        name = op.get("name") or self.schema_name
        self.schema_name = name
        return self._emit("schema_extend",
                          {"name": name, "fields": list(self._schema_fields),
                           "refused": op.get("refused")}).anchor

    def _op_merge(self, op) -> str:
        a, b = op.get("doc_a"), op.get("doc_b")
        if not a or not b:
            raise KernelError(E_BAD_OP, "merge needs doc_a and doc_b (WCY text)",
                              len(self.ops))
        try:
            da = document_from_lines(flatten(parse_wcy(a)), label="A")
            db = document_from_lines(flatten(parse_wcy(b)), label="B")
            merged = merge_documents(da, db)
        except Exception as exc:  # noqa: BLE001
            raise KernelError(E_BAD_OP, f"merge inputs did not parse: "
                              f"{type(exc).__name__}: {exc}", len(self.ops)) from None

        # The join is computed by the verified kernel and rendered from its
        # result, so the merged section cannot disagree with it. G8 is
        # unconstructible.
        lines = []
        for tag in sorted(merged.tags()):
            st = merged.state(tag)
            rail = {"UNK": "U", "TRU": "T", "FAL": "F", "CON": "C"}.get(str(st), "U")
            lines.append(f". {tag}={self._merged_value(da, db, tag)}^{rail}")
            self._joined[tag] = atom_for_rail(rail)
            self._per_level[(tag, 1)] = atom_for_rail(rail)
            self._tag_seen.setdefault(tag, len(self.ops))
            # The merged atoms must enter the replay log too, or a later
            # resolve computes was=U for a tag the rendered document plainly
            # shows at ^C — and G5 rejects the mismatch.
            self._events.append((len(self.ops), tag, 1, rail, "accrue"))
            if rail == "C":
                self._con_since[tag] = len(self.ops)
                self._con_first.setdefault(tag, len(self.ops))
        self._merge_sections = (a.strip(), b.strip(), "\n".join(lines))
        self.kind = "b1"
        return self._emit("merge", {"n_tags": len(lines)}).anchor

    # ── internals ──────────────────────────────────────────────────────────

    _NULLISH = {"null", "none", "nil", "undefined", "__deleted__", "deleted"}
    _DELETE_RE = re.compile(r"^(delete|remove|unset|drop|erase|purge|retract|discard|"
                            r"delete_[\w]+|remove_[\w]+|unset_[\w]+)$", re.IGNORECASE)

    def _check_g6(self, op_kind: str, tag: str, fields: dict) -> None:
        """G6 alignment: absence is said on the refuting rail (`tag!=v`), never by
        nulling or emptying a value on the asserting rail (`tag=none`)."""
        if tag and self._DELETE_RE.match(str(tag)):
            raise KernelError(E_NULL_VALUE, f"tag {tag!r} is a deletion verb; use retract (tag!=v)")
        for key, val in fields.items():
            if val is None: continue
            sv = str(val).strip()
            if sv == "" or sv.lower() in self._NULLISH:
                raise KernelError(E_NULL_VALUE, f"{op_kind} {tag}: {key}={val!r} nulls a value; "
                                                f"say absence on the refuting rail ({tag}!=v) instead")

    @staticmethod
    def _merged_value(da, db, tag) -> str:
        for doc in (da, db):
            try:
                rec = doc.record(tag) if hasattr(doc, "record") else None
            except Exception:  # noqa: BLE001
                rec = None
            if rec is not None and getattr(rec, "value", None):
                return str(rec.value)
        return "merged"

    def _need(self, op, key):
        v = op.get(key)
        if v in (None, ""):
            raise KernelError(E_BAD_OP, f"{op.get('op')} requires {key}=",
                              len(self.ops))
        return v

    def _need_tag(self, op) -> str:
        tag = str(self._need(op, "tag"))
        if not _TAG_RE.match(tag):
            raise KernelError(E_BAD_OP, f"tag {tag!r} is not a valid identifier",
                              len(self.ops))
        return tag

    def _lvl(self, op) -> int:
        lvl = op.get("lvl", 1)
        if not isinstance(lvl, int) or lvl < 1:
            raise KernelError(E_BAD_OP, f"lvl must be a positive int, got {lvl!r}",
                              len(self.ops))
        return lvl

    def _check_anchors(self, evidence, required=False, what="op") -> list[str]:
        """
        Anchors must exist and be strictly prior. Non-anchor strings are source
        labels and pass through — the lexical half of G9 is enforced here; the
        semantic half (does the cited line actually support the claim) is out of
        scope and stays with the auditor (SPEC.md §8).
        """
        if isinstance(evidence, str):
            evidence = [evidence]
        if not isinstance(evidence, (list, tuple)):
            raise KernelError(E_BAD_OP, "evidence must be a list", len(self.ops))
        ev = [str(x) for x in evidence]
        if required and not ev:
            raise KernelError(E_BAD_OP, f"{what} requires evidence=[...]",
                              len(self.ops))
        here = len(self.ops)
        for a in ev:
            if not a.startswith("#"):
                continue                      # a source label, not an anchor
            if a not in self._anchors:
                raise KernelError(
                    E_BAD_ANCHOR,
                    f"anchor {a} does not exist; anchors are issued by the "
                    f"kernel when an op is applied")
            if self._anchors[a] >= here:
                raise KernelError(
                    E_BAD_ANCHOR,
                    f"anchor {a} is not prior to this op — a citation may only "
                    f"point backwards")
        return ev

    def _ground(self, tag: str, evidence: list[str]) -> list[str]:
        """
        Ensure the citation includes a line that DEFINES this tag.

        G9 requires that a line naming tag X cite somewhere X was defined, and
        an author working in anchors has no reliable way to know which op that
        was — it is a fact about the state lattice, which is the kernel's side
        of the split. So the kernel supplies it rather than rejecting the
        author for not knowing it. Without this, 168 of 200 authored sessions
        failed G9 on citations that were otherwise perfectly well-formed.
        """
        defs = self._defining.get(tag)
        if not defs:
            return evidence
        if any(a in defs for a in evidence):
            return evidence
        return evidence + [defs[-1]]

    def _emit(self, kind, fields, lvl=1) -> _Emitted:
        n = self._counters.get(kind, 0) + 1
        self._counters[kind] = n
        anchor = f"#{_ANCHOR_PREFIX[kind]}{n}"
        e = _Emitted(kind=kind, anchor=anchor, fields=fields, lvl=lvl)
        self._anchors[anchor] = len(self.ops)
        self.ops.append(e)
        return e

    def _replay_readings(self, tag: str, lvl: int, exclude: set[int]) -> set[str]:
        """Both defensible readings of the prior state: level-indexed and joined."""
        joined, at_level = self._replay_pair(tag, lvl, exclude)
        return {at_level, joined}

    def _replay_state(self, tag: str, lvl: int, exclude: set[int]) -> str:
        """
        Recompute one tag's state from the event log, skipping `exclude`.

        The running lattice cannot answer this: excluding an op means undoing a
        join, and join has no inverse. Replaying the log is the only correct
        way to ask "what would the state be without this evidence".
        """
        joined = UNK
        at_level = UNK
        for idx, etag, elvl, erail, kind in self._events:
            if etag != tag or idx in exclude:
                continue
            a = atom_for_rail(erail)
            if kind == "set":
                joined = a
                if elvl == lvl:
                    at_level = a
            else:
                joined = merge(joined, a)
                if elvl == lvl:
                    at_level = merge(at_level, a)
        # Prefer the level-indexed reading (SPEC.md §8 makes the level irreducible)
        # and fall back to the joined one, which is the pair G5 checks against.
        return at_level.rail if at_level.rail != "U" else joined.rail

    def _replay_pair(self, tag: str, lvl: int, exclude: set[int]) -> tuple[str, str]:
        """(joined rail, level-indexed rail) — the two readings, unmerged."""
        joined = UNK
        at_level = UNK
        for idx, etag, elvl, erail, kind in self._events:
            if etag != tag or idx in exclude:
                continue
            a = atom_for_rail(erail)
            if kind == "set":
                joined = a
                if elvl == lvl:
                    at_level = a
            else:
                joined = merge(joined, a)
                if elvl == lvl:
                    at_level = merge(at_level, a)
        return joined.rail, at_level.rail

    def _accrue(self, tag: str, rail: str, lvl: int) -> None:
        """Lattice update, matching gates.state_before exactly."""
        self._tag_seen.setdefault(tag, len(self.ops) - 1)
        self._events.append((len(self.ops) - 1, tag, lvl, rail, "accrue"))
        incoming = atom_for_rail(rail)
        self._joined[tag] = merge(self._joined.get(tag, UNK), incoming)
        key = (tag, lvl)
        self._per_level[key] = merge(self._per_level.get(key, UNK), incoming)
        if self._joined[tag].rail == "C":
            self._con_since.setdefault(tag, len(self.ops) - 1)
            self._con_first.setdefault(tag, len(self.ops) - 1)

    # ── render ─────────────────────────────────────────────────────────────

    def render(self) -> str:
        """
        Compile the session to a WCY-2 surface document.

        Anchors become line numbers here and nowhere else: the author never saw
        a number, so a citation cannot be off by one.
        """
        if self._merge_sections:
            return self._render_merge()
        body, _ = self._render_ops(self.ops, start=1)
        return "\n".join(body)

    def _render_merge(self) -> str:
        a, b, merged = self._merge_sections
        post = [e for e in self.ops if e.kind != "merge"]
        out = ["# --- source A ---", a, "", "# --- source B ---", b, "",
               "# --- merged ---", merged]
        if post:
            n0 = 1 + _count_lines(a) + _count_lines(b) + _count_lines(merged)
            body, _ = self._render_ops(post, start=n0)
            out += ["", "# --- resolution ---"] + body
        return "\n".join(out)

    def _render_ops(self, ops: list[_Emitted], start: int) -> tuple[list[str], int]:
        n = start
        for e in ops:                      # pass 1: assign numbers
            e.line_num = n
            n += 1
        num = {e.anchor: e.line_num for e in ops}
        return [self._render_one(e, num) for e in ops], n

    def _render_one(self, e: _Emitted, num: dict[str, int]) -> str:
        f = e.fields
        lvl = f" lvl={e.lvl}" if e.lvl > 1 else ""

        if e.kind == "observe":
            rail = "" if f["rail"] == "T" else f"^{f['rail']}"
            return (f". {f['tag']}={_v(f['value'])}{rail}"
                    f"{self._from(f.get('evidence'), f.get('source'), num)}{lvl}")
        if e.kind == "infer":
            conf = f"  conf={f['conf']}" if f.get("conf") is not None else ""
            rail = "" if f.get("rail", "T") == "T" else f"^{f['rail']}"
            return (f": {f['tag']}={_v(f['value'])}{rail}{conf}"
                    f"{self._from(f.get('evidence'), f.get('source'), num)}{lvl}")
        if e.kind == "act":
            ps = "".join(f"  {k}={_v(v)}" for k, v in (f.get("params") or {}).items())
            rs = f"  reason={_v(f['reason'])}" if f.get("reason") else ""
            return f"> {f['verb']}{ps}{rs}"
        if e.kind == "query":
            hint = f"  hint={_v(f['hint'])}" if f.get("hint") else ""
            cr = (f"  conf_range={f['conf_range'][0]}..{f['conf_range'][1]}"
                  if f.get("conf_range") else "")
            return f": ?{f['tag']}{hint}{cr}"
        if e.kind == "resolve":
            return (f": resolve {f['tag']}  was={f['was']}  now={f['now']}"
                    f"{self._from(f.get('evidence'), None, num)}"
                    f"  why={_v(f['why'])}{lvl}")
        if e.kind == "obstruct":
            note = f"  note={_v(f['note'])}" if f.get("note") else ""
            return (f"! obstruction {f['tag']}"
                    f"{self._from(f.get('evidence'), None, num)}{note}")
        if e.kind == "retract":
            return (f". {f['tag']}!={_v(f['value'])}"
                    f"{self._from(f.get('evidence'), f.get('source'), num)}{lvl}")
        if e.kind == "schema_extend":
            ref = (f"\n! schema_change_refused  field={f['refused']}"
                   if f.get("refused") else "")
            return (f"~ schema {f['name']}  fields={','.join(f['fields'])}"
                    f"  lvl=1{ref}")
        if e.kind == "merge":
            return f"~ merged  tags={f['n_tags']}"
        raise KernelError(E_BAD_OP, f"cannot render op {e.kind!r}")

    @staticmethod
    def _from(evidence, source, num) -> str:
        parts: list[str] = []
        for a in (evidence or []):
            if a.startswith("#"):
                if a in num:
                    parts.append(str(num[a]))
            else:
                parts.append(a)
        if source:
            parts.append(str(source))
        return f"  from={','.join(parts)}" if parts else ""


def _v(value: Any) -> str:
    """Surface-safe value: the parser splits on whitespace and `|`."""
    s = str(value)
    s = s.replace("|", "/")
    return "_".join(s.split()) if " " in s or "\t" in s else s


def _count_lines(text: str) -> int:
    return len([l for l in text.split("\n")
                if l.strip() and not l.strip().startswith("#")])
