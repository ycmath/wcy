"""
ir_extract.py — recover an Intent IR from an existing WCY-2 trace.

Used for the gold round-trip : take the 379 adopted traces, strip
them back to intent, recompile through the kernel, and check that the atom
state lattice is unchanged and the result still passes every gate.

The extractor deliberately throws away exactly what the kernel is supposed to
own — line numbers become anchors, and `was=` is dropped entirely rather than
carried across, because a round-trip that fed `was=` back in would prove
nothing about whether the kernel can compute it.

A line carrying several tag slots expands into several ops. Citations to that
line map to the first op's anchor, so provenance survives the expansion.
"""

from __future__ import annotations

from typing import Any


from wcy_parser import flatten, parse_wcy  # type: ignore  # noqa: E402

SKIP_KEYS = {"lvl", "conf", "conf_range", "from", "was", "now", "why", "note",
             "tag", "hint", "__backref__"}


def _rail_slots(line) -> list[tuple[str, str, str]]:
    """(tag, value, rail) for evidence-bearing slots on an observe/infer line."""
    out = []
    for s in line.slots:
        if s.is_void or not s.key or s.key in SKIP_KEYS:
            continue
        out.append((s.key, str(s.value or ""), (s.rail or "T").upper()))
    return out


_SECTION_RE = __import__("re").compile(r"^\s*#\s*---\s*(?P<name>.+?)\s*---\s*$")


def split_sections(text: str) -> dict[str, str]:
    out: dict[str, list[str]] = {"": []}
    cur = ""
    for raw in text.split("\n"):
        m = _SECTION_RE.match(raw)
        if m:
            cur = m.group("name").strip().lower()
            out.setdefault(cur, [])
            continue
        out[cur].append(raw)
    return {k: "\n".join(v).strip("\n") for k, v in out.items()}


def extract(text: str) -> list[dict[str, Any]]:
    """
    Recover the op sequence. Pure; does not touch the kernel.

    A merge-structured document is recovered as a `merge` op over its two
    source sections plus the ops of whatever follows — reconstructing the
    merged section line by line would re-derive the join by hand, which is
    exactly what delegating to the verified kernel is supposed to avoid.
    """
    sections = split_sections(text)

    def find(*needles) -> str | None:
        # Section headers in the corpus are descriptive, not canonical —
        # "source a: ward_intake", "merged store (wcy_merge, do not modify)".
        # Exact-key lookup silently fell through to flat extraction, which lost
        # the merge structure and failed G8 on all 17 merge traces.
        for k, v in sections.items():
            if k and all(n in k for n in needles):
                return v
        return None

    src_a, src_b = find("source", "a"), find("source", "b")
    if src_a and src_b and find("merged") is not None:
        ops: list[dict[str, Any]] = [
            {"op": "merge", "doc_a": src_a, "doc_b": src_b}]
        tail = find("resolution") or ""
        if tail.strip():
            ops.extend(extract(tail))
        return ops

    lines = flatten(parse_wcy(text))
    void_tags_all = {t for l in lines for t in (getattr(l, "void_tags", []) or [])}
    ops: list[dict[str, Any]] = []
    anchor_of: dict[int, list[str]] = {}   # original line number -> its anchors
    schema_fields: list[str] = []
    n_by_kind: dict[str, int] = {}
    prefix = {"observe": "o", "infer": "i", "act": "a", "query": "q",
              "resolve": "r", "obstruct": "b", "retract": "t",
              "schema_extend": "s"}

    def anchor(kind: str) -> str:
        n_by_kind[kind] = n_by_kind.get(kind, 0) + 1
        return f"#{prefix[kind]}{n_by_kind[kind]}"

    def evidence_for(line) -> list[str]:
        # Cite EVERY anchor the original line expanded into, not just the first.
        # A multi-slot line becomes several ops, and citing only the first drops
        # the token that actually grounds the claim — which G9 then reports as
        # mis-cited provenance (24 such failures before this change).
        ev: list[str] = []
        for ref in getattr(line, "from_refs", []) or []:
            ev.extend(anchor_of.get(ref, []))   # forward/dangling refs vanish;
        ev.extend(getattr(line, "from_labels", []) or [])   # the kernel would
        return ev                                           # reject them anyway

    for line in lines:
        emitted: list[str] = []
        lvl = getattr(line, "lvl", 1) or 1
        ev = evidence_for(line)
        raw = getattr(line, "raw", "") or ""

        if line.kind == "resolve" and line.record is not None:
            now = (line.record.now or "T").upper()
            ops.append({"op": "resolve", "tag": line.record.target,
                        "to": now if now in ("T", "F") else "T",
                        "evidence": ev or ["prior"],
                        "why": line.record.why or "recovered_from_source",
                        "lvl": lvl})
            emitted.append(anchor("resolve"))

        elif line.kind == "obstruction" and line.record is not None:
            ops.append({"op": "obstruct", "tag": line.record.target,
                        "evidence": ev or ["prior"],
                        "note": line.record.note})
            emitted.append(anchor("obstruct"))

        elif line.phase == ">":
            positional = [s.value for s in line.slots if not s.key and not s.is_void]
            params = {s.key: s.value for s in line.slots
                      if s.key and s.key not in SKIP_KEYS}
            ops.append({"op": "act",
                        "verb": positional[0] if positional else "act",
                        "params": params,
                        "reason": line.tags.get("reason")})
            emitted.append(anchor("act"))

        elif line.phase == "~":
            fields = [f for f in (line.tags.get("fields") or "").split(",") if f]
            if fields:
                # Accumulate: a trace may carry several `~ schema` lines whose
                # field lists differ. Replaying them as-is looks like a series
                # of non-conservative changes (19 false E_NONCONSERVATIVE in the
                # first run), when what the document means is the union.
                for f_ in fields:
                    if f_ not in schema_fields:
                        schema_fields.append(f_)
                ops.append({"op": "schema_extend", "fields": list(schema_fields),
                            "name": next((s.value for s in line.slots
                                          if not s.key and not s.is_void), "doc")})
                emitted.append(anchor("schema_extend"))

        else:
            # voids first: a `?tag` on the line is a query op
            for tag in getattr(line, "void_tags", []) or []:
                cr = getattr(line, "conf_range", None)
                ops.append({"op": "query", "tag": tag,
                            "hint": line.tags.get("hint"),
                            "conf_range": list(cr) if cr else None})
                emitted.append(anchor("query"))

            for tag, value, rail in _rail_slots(line):
                if line.phase == "." and rail == "F" and f"{tag}!=" in raw:
                    ops.append({"op": "retract", "tag": tag, "value": value,
                                "evidence": ev, "source": None if ev else "source",
                                "lvl": lvl})
                    emitted.append(anchor("retract"))
                elif line.phase == ".":
                    ops.append({"op": "observe", "tag": tag, "value": value,
                                "rail_hint": rail, "evidence": ev,
                                "source": None if ev else "source", "lvl": lvl})
                    emitted.append(anchor("observe"))
                elif line.phase == ":":
                    ops.append({"op": "infer", "tag": tag, "value": value,
                                "rail_hint": rail,
                                "evidence": ev or ["prior"],
                                "conf": getattr(line, "conf", None), "lvl": lvl})
                    emitted.append(anchor("infer"))
                elif tag in void_tags_all:
                    # A tail `!` line naming a tag that was queried is how the
                    # corpus marks "asked, could not settle" — G4 accepts it as
                    # a closure. In the IR that intent IS an obstruction, so
                    # recover it as one; mapping it to `act` silently dropped
                    # the closure and left the void open.
                    ops.append({"op": "obstruct", "tag": tag,
                                "evidence": ev or ["prior"], "note": value})
                    emitted.append(anchor("obstruct"))
                else:
                    # Other `!` exception lines. gates.state_before ignores
                    # them, so mapping them to infer would ADD tags the original
                    # lattice never had; `act` keeps the content with no
                    # lattice effect.
                    ops.append({"op": "act", "verb": tag,
                                "params": {"value": value}, "reason": None})
                    emitted.append(anchor("act"))

        if emitted:
            anchor_of[line.line_num] = emitted

    return ops


def lattice(text: str) -> dict[str, str]:
    """Final atom state per tag — the round-trip's equality criterion."""
    from wcy_merge import UNK, atom_for_rail, merge  # type: ignore
    state: dict[str, Any] = {}
    for line in flatten(parse_wcy(text)):
        if line.kind == "resolve" and line.record is not None:
            tgt = line.record.target
            now = (line.record.now or "").upper()
            if tgt and now in ("T", "F", "U", "C"):
                state[tgt] = atom_for_rail(now)
        elif line.kind == "normal" and line.phase in (".", ":"):
            # Phase restriction matters: gates.state_before only accrues from
            # observe and infer lines, so counting rails on `>` and `~` lines
            # here would compare the render against a lattice the gates never
            # computed. That mismatch accounted for 316 of the first run's
            # failures — all of them phantom.
            for tag, _v, rail in _rail_slots(line):
                try:
                    state[tag] = merge(state.get(tag, UNK), atom_for_rail(rail))
                except ValueError:
                    continue
    return {t: a.rail for t, a in state.items()}
