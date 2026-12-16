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
  * there is no deletion op in the IR, and every rendered op passes a single
    write-time G6 retraction-form chokepoint shared with `gates.py`, so G6
    cannot occur in kernel-accepted output;
  * merges are delegated to the verified merge kernel, so G8 cannot occur.

What remains is checked at write time and reported as a typed error, which is
the same information a gate would have produced but delivered while the author
can still act on it.

Dependencies: wcy_parser and wcy_merge only. Pure Python, deterministic.
"""

from __future__ import annotations

import copyreg
from decimal import Decimal
import math
import re
import sys
import unicodedata
from dataclasses import InitVar, dataclass, field, replace as _dc_replace
from types import MappingProxyType, MemberDescriptorType
from typing import Any, Iterable, final
from weakref import WeakKeyDictionary

if sys.version_info < (3, 11, 4):
    raise RuntimeError("wcy_author requires Python >= 3.11.4")


from wcy_merge import (  # type: ignore  # noqa: E402
    UNK, Atom, atom_for_rail, document_from_lines, merge, merge_documents,
)
from wcy_parser import PHASE_MARKERS, WCYLine, WCYRecord, WCYSlot, _parse_line, _parse_record, flatten, parse_wcy, validate as validate_wcy  # type: ignore  # noqa: E402

__version__ = "2.2.0"


# ── typed errors (SPEC.md §14) ──────────────────────────────────────────────────

E_UNGROUNDED = "E_UNGROUNDED"            # G7  — refuting/conflicting rail, no ground
E_BAD_ANCHOR = "E_BAD_ANCHOR"            # G9  — anchor absent or not prior
E_NOT_OPEN = "E_NOT_OPEN"                # G5  — resolve on an already-settled atom
E_OPEN_CON = "E_OPEN_CON"                # G3  — close() with an unclosed conflict
E_OPEN_VOID = "E_OPEN_VOID"              # G4  — close() with an unclosed query
E_NONCONSERVATIVE = "E_NONCONSERVATIVE"  # B4  — schema change that breaks old docs
E_BAD_OP = "E_BAD_OP"                    # —   — malformed IR (shape/domain)
E_NULL_VALUE = "E_NULL_VALUE"            # G6  — nulling/emptying a slot or deletion verb/tag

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
_VOID_TAG_RE = re.compile(r"^[\w]+$")
_SCHEMA_NAME_RE = re.compile(r"^[\w][\w\-+.]*$")

# Canonical G6 token sets & line predicate (shared single source with gates.py).
G6_BARE_DELETE_VERBS: frozenset[str] = frozenset(
    {"delete", "remove", "unset", "drop", "erase", "purge", "retract", "discard"}
)
G6_DELETE_KEYWORD_RE = re.compile(
    r"^(delete|remove|unset|drop|erase|purge|retract|discard|"
    r"(?:delete|remove|unset)[_\-+.][\w\-+.]*)$",
    re.IGNORECASE,
)
G6_ACT_VERB_DELETE_RE = re.compile(
    r"^(?:delete|remove|unset|drop|erase|purge|retract|discard)(?:[_\-+.].+)?$",
    re.IGNORECASE,
)
G6_NULLISH: frozenset[str] = frozenset(
    {"null", "none", "nil", "undefined", "__deleted__", "deleted"}
)
_MAX_INT_BITS = 512
_QUOTED_SURFACE_RE = re.compile(r'^"([^"]*)"$')
_NUMERIC_LITERAL_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$")


def _ends_with_raw_rail_suffix(s: str) -> bool:
    """O(1) suffix check for unquoted trailing `^T` / `^F` / `^U` / `^C` rail markers."""
    return len(s) >= 2 and s[-2] == "^" and s[-1] in "TFUC"
SECTION_HEADER_RE = re.compile(r"^\s*#\s*---\s*(?P<name>.+?)\s*---\s*$")
_RESERVED_SLOT_KEYS: frozenset[str] = frozenset({"from", "conf", "conf_range", "lvl", "hint", "__backref__"})
_NON_MERGE_SESSION_KINDS: frozenset[str] = frozenset({"meta", "semantize", "b2", "b3", "b4"})
_MERGE_SESSION_KINDS: frozenset[str] = frozenset({"b1", "merge"})
_VALID_SESSION_KINDS: frozenset[str] = _NON_MERGE_SESSION_KINDS | _MERGE_SESSION_KINDS
_G9_BOOKKEEPING_KEYS: frozenset[str] = frozenset(
    {"__backref__", "lvl", "hint", "conf", "conf_range", "from"}
)
_G9_DUAL_META_KEYS: frozenset[str] = frozenset({"was", "now", "why", "note", "tag"})
_EMITTED_STATE_KEYS: frozenset[str] = frozenset({"kind", "anchor", "fields", "lvl", "line_num"})
_ALLOWED_OP_INPUT_KEYS: dict[str, frozenset[str]] = {
    "observe": frozenset({"op", "tag", "value", "rail_hint", "source", "evidence", "lvl"}),
    "infer": frozenset({"op", "tag", "value", "rail_hint", "evidence", "conf", "source", "lvl"}),
    "act": frozenset({"op", "verb", "params", "reason", "lvl"}),
    "query": frozenset({"op", "tag", "hint", "conf_range", "lvl"}),
    "resolve": frozenset({"op", "tag", "to", "evidence", "why", "lvl"}),
    "obstruct": frozenset({"op", "tag", "evidence", "note", "lvl"}),
    "retract": frozenset({"op", "tag", "value", "evidence", "source", "lvl"}),
    "schema_extend": frozenset({"op", "name", "fields", "refused", "lvl"}),
    "merge": frozenset({"op", "doc_a", "doc_b", "lvl"}),
}


_TYPE_NAME_GETTER = type.__dict__["__name__"].__get__


def _safe_type_name(val: Any) -> str:
    """Return class name via C `tp_name` descriptor without invoking custom metaclass or `__class__` properties."""
    t_v = type(val)
    cls = val if issubclass(t_v, type) else t_v
    try:
        nm = _TYPE_NAME_GETTER(cls, type)
        return nm if type(nm) is str else "<type>"
    except Exception:  # noqa: BLE001
        return "<type>"


def _safe_repr(value: Any, _depth: int = 0) -> str:
    """Bounded, cycle-safe, subclass-proof repr immune to ValueError/TypeError/RecursionError."""
    if type(value) is bool or value is None:
        return repr(value)
    if type(value) is int:
        if int.bit_length(value) > _MAX_INT_BITS:
            return f"<int of {int.bit_length(value)} bits>"
        return int.__repr__(value)
    if type(value) is float:
        return float.__repr__(value)
    if type(value) is str:
        s = str.__repr__(value)
        return s if len(s) <= 256 else s[:253] + "...'"
    if _depth >= 2:
        return f"<{_safe_type_name(value)}>"
    if type(value) is list:
        body = ", ".join(_safe_repr(x, _depth + 1) for x in value[:6])
        return "[" + body + (", ..." if len(value) > 6 else "") + "]"
    if type(value) is tuple:
        body = ", ".join(_safe_repr(x, _depth + 1) for x in value[:6])
        if len(value) > 6:
            return "(" + body + ", ...)"
        return "(" + body + ("," if len(value) == 1 else "") + ")"
    if type(value) is dict:
        items = list(value.items())[:6]
        body = ", ".join(f"{_safe_repr(k, _depth + 1)}: {_safe_repr(v, _depth + 1)}" for k, v in items)
        return "{" + body + (", ..." if len(value) > 6 else "") + "}"
    return f"<{_safe_type_name(value)}>"


def _strip_cf_only(s: str) -> str:
    """Strip only Unicode `Cf` format characters, preserving whitespace, quotes, and all other characters."""
    if s.isascii():
        return s
    return "".join(ch for ch in s if unicodedata.category(ch) != "Cf")


def _strip_cf_ws(s: str) -> str:
    """Strip Unicode `Cf` format characters and outer whitespace for special-token prefix checks."""
    return s.strip() if s.isascii() else _strip_cf_only(s).strip()


def _strip_cf_lstrip(s: str) -> str:
    """Strip Unicode `Cf` format characters and leading whitespace, preserving trailing intra-token whitespace."""
    return s.lstrip() if s.isascii() else _strip_cf_only(s).lstrip()


def find_from_token_spans(raw_ln: str) -> list[tuple[int, int, str]]:
    """Locate exact `(start, end, payload)` character spans of genuine `from=` tokens in `raw_ln`,
    matching `wcy_parser._parse_line` + `_parse_slots` / `normalize_cf_void_lines` (unquoted `' '` and `'|'` boundaries only)."""
    n = len(raw_ln)
    l_idx = 0
    while l_idx < n and raw_ln[l_idx].isspace():
        l_idx += 1
    r_idx = n
    while r_idx > l_idx and raw_ln[r_idx - 1].isspace():
        r_idx -= 1
    if r_idx - l_idx < 2 or raw_ln[l_idx] == "#":
        return []
    if raw_ln[l_idx] not in PHASE_MARKERS or raw_ln[l_idx + 1] != " ":
        return []
    rest_start = l_idx + 2
    while rest_start < r_idx and raw_ln[rest_start].isspace():
        rest_start += 1
    spans: list[tuple[int, int, str]] = []
    chunk_start = rest_start
    in_quote = False
    for idx in range(rest_start, r_idx + 1):
        is_end = idx == r_idx
        ch = "" if is_end else raw_ln[idx]
        if not is_end and ch == '"':
            in_quote = not in_quote
            continue
        if is_end or (not in_quote and ch in (" ", "|")):
            ts = chunk_start
            te = idx
            while ts < te and raw_ln[ts].isspace():
                ts += 1
            while te > ts and raw_ln[te - 1].isspace():
                te -= 1
            if te - ts >= 5:
                tok_slice = raw_ln[ts:te]
                tok_s = _strip_cf_ws(tok_slice)
                if tok_s.startswith("from="):
                    eq_i = raw_ln.find("=", ts, te)
                    spans.append((ts, te, raw_ln[eq_i + 1 : te]))
            chunk_start = idx + 1
    return spans


_SLOT_KEY_PREFIX_RE = re.compile(r"^(\w[\w\-.]*)\s*!?=\s*")
_VOID_SLOT_TOK_RE = re.compile(r"^\?[\w\-.]+$")


def strip_from_clauses(raw_ln: str, strip_slot_keys: bool = False) -> str:
    """Excise parser-recognized `from=` clauses, `lvl=` grade tags, `{N}` backrefs,
    and (when `strip_slot_keys=True`) `?`-prefixed void/query tokens (`?[A-Za-z0-9_.-]+`)
    and unquoted `key=`/`key!=` slot-key prefixes (excluding `conf=`/`conf_range=`)
    from `raw_ln` while preserving quoted/tabbed slot values."""
    n = len(raw_ln)
    l_idx = 0
    while l_idx < n and raw_ln[l_idx].isspace():
        l_idx += 1
    r_idx = n
    while r_idx > l_idx and raw_ln[r_idx - 1].isspace():
        r_idx -= 1
    if r_idx - l_idx < 2 or raw_ln[l_idx] == "#":
        return raw_ln
    if raw_ln[l_idx] not in PHASE_MARKERS or raw_ln[l_idx + 1] != " ":
        return raw_ln
    rest_start = l_idx + 2
    while rest_start < r_idx and raw_ln[rest_start].isspace():
        rest_start += 1
    edits: list[tuple[int, int, str]] = []
    chunk_start = rest_start
    in_quote = False
    for idx in range(rest_start, r_idx + 1):
        is_end = idx == r_idx
        ch = "" if is_end else raw_ln[idx]
        if not is_end and ch == '"':
            in_quote = not in_quote
            continue
        if is_end or (not in_quote and ch in (" ", "|")):
            ts = chunk_start
            te = idx
            while ts < te and raw_ln[ts].isspace():
                ts += 1
            while te > ts and raw_ln[te - 1].isspace():
                te -= 1
            tok = raw_ln[ts:te]
            tok_s = _strip_cf_ws(tok)
            if tok_s.startswith("from=") or re.match(r"^lvl\s*=\s*", tok_s) or _PARSER_BACKREF_TOK_RE.match(tok_s):
                edits.append((ts, te, " "))
            elif strip_slot_keys and _VOID_SLOT_TOK_RE.match(tok_s):
                edits.append((ts, te, " "))
            elif strip_slot_keys and not tok_s.startswith(("conf=", "conf_range=")):
                m_key = _SLOT_KEY_PREFIX_RE.match(tok_s)
                if m_key is not None and m_key.end() < len(tok_s) and "=" in tok:
                    eq_rel = tok.index("=") + 1
                    while eq_rel < len(tok) and tok[eq_rel].isspace():
                        eq_rel += 1
                    edits.append((ts, ts + eq_rel, " "))
            chunk_start = idx + 1
    if not edits:
        return raw_ln
    out: list[str] = []
    prev = 0
    for ts, te, rep in edits:
        out.append(raw_ln[prev:ts])
        out.append(rep)
        prev = te
    out.append(raw_ln[prev:])
    return "".join(out)


def _rebase_doc_b_from_refs(text_b: str, offset: int) -> str:
    """Shift parser-recognized digit `from=` line references in `doc_b` by `offset`,
    preserving intra-token horizontal tabs and non-digit provenance items verbatim."""
    if offset == 0:
        return text_b
    out_lines: list[str] = []
    for raw_ln in text_b.split("\n"):
        spans = find_from_token_spans(raw_ln)
        if not spans:
            out_lines.append(raw_ln)
            continue
        rebuilt: list[str] = []
        prev = 0
        for ts, te, payload in spans:
            rebuilt.append(raw_ln[prev:ts])
            shifted_parts: list[str] = []
            for part in payload.split(","):
                lead_len = len(part) - len(part.lstrip())
                trail_len = len(part) - len(part.rstrip())
                ps = part[lead_len : len(part) - trail_len]
                if ps.isascii() and ps.isdigit():
                    trail_ws = part[len(part) - trail_len :] if trail_len else ""
                    shifted_parts.append(f"{part[:lead_len]}{int(ps) + offset}{trail_ws}")
                else:
                    shifted_parts.append(part)
            rebuilt.append("from=" + ",".join(shifted_parts))
            prev = te
        rebuilt.append(raw_ln[prev:])
        out_lines.append("".join(rebuilt))
    return "\n".join(out_lines)


def _check_bounded_int(value: Any, what: str, op_index: int) -> None:
    if type(value) is int and int.bit_length(value) > _MAX_INT_BITS:
        raise KernelError(
            E_BAD_OP,
            f"{what} integer exceeds {_MAX_INT_BITS}-bit scalar bound ({_safe_repr(value)})",
            op_index,
        )


def _fmt_conf_bound(value: int | float) -> str:
    if type(value) is int:
        return int.__repr__(value)
    v = 0.0 if value == 0 else value
    if v >= 9007199254740992.0:
        return int.__repr__(int(v))
    s = float.__repr__(v)
    if "e" not in s.lower():
        return s
    return format(Decimal(s), "f")


_PARSER_BACKREF_TOK_RE = re.compile(r"^\{\d+\}$")


def _raw_unquoted_tokens(line: WCYLine) -> list[str]:
    """Tokenize `line.raw` after the phase marker identically to `wcy_parser._parse_slots`."""
    stripped = line.raw.strip()
    rest = stripped[2:].strip() if len(stripped) >= 2 else ""
    tokens: list[str] = []
    cur: list[str] = []
    in_q = False
    for ch in rest:
        if ch == '"':
            in_q = not in_q
            cur.append(ch)
        elif ch in (" ", "|") and not in_q:
            tok = "".join(cur).strip()
            if tok:
                tokens.append(tok)
            cur = []
        else:
            cur.append(ch)
    tok = "".join(cur).strip()
    if tok:
        tokens.append(tok)
    return tokens


def _raw_slot_tokens(line: WCYLine) -> list[str]:
    """Tokenize `line.raw` identically to `wcy_parser._parse_slots`, yielding 1 token per `line.slots` entry."""
    toks_all = _raw_unquoted_tokens(line)
    if line.raw.isascii():
        return [t for t in toks_all if not t.startswith(("from=", "conf_range=", "conf="))]
    norm_toks = [t for t in toks_all if not _strip_cf_ws(t).startswith(("from=", "conf_range=", "conf="))]
    if len(norm_toks) == len(line.slots):
        return norm_toks
    return [t for t in toks_all if not t.startswith(("from=", "conf_range=", "conf="))]


def _raw_untrimmed_tokens(line: WCYLine) -> list[str]:
    """Tokenize `line.raw` after the phase marker on unquoted `' '` and `'|'` boundaries,
    calling `.lstrip()` only so trailing intra-token whitespace (`\t`, `U+00A0`, etc.) is preserved."""
    stripped = line.raw.strip(" \r\n")
    if len(stripped) < 2:
        return []
    l_idx = 0
    while l_idx < len(stripped) and stripped[l_idx].isspace():
        l_idx += 1
    if len(stripped) - l_idx < 2:
        return []
    rest = stripped[l_idx + 2 :].lstrip(" ")
    tokens: list[str] = []
    cur: list[str] = []
    in_q = False
    for ch in rest:
        if ch == '"':
            in_q = not in_q
            cur.append(ch)
        elif ch in (" ", "|") and not in_q:
            tok = "".join(cur).lstrip()
            if tok:
                tokens.append(tok)
            cur = []
        else:
            cur.append(ch)
    tok = "".join(cur).lstrip()
    if tok:
        tokens.append(tok)
    return tokens


def _raw_conf_tokens(line: WCYLine) -> list[tuple[str, str]]:
    """Extract `(key, raw_value)` for parser-consumed and whitespace-split `conf=` / `conf_range=` tokens,
    preserving intra-token whitespace/Cf characters so only genuinely bare `conf=` / `conf_range=`
    (zero characters after `=`) has `raw_value == ''`."""
    out: list[tuple[str, str]] = []
    for tok in _raw_untrimmed_tokens(line):
        tok_s = _strip_cf_lstrip(tok)
        m_cf = re.match(r"^(conf_range|conf)\s*=", tok_s)
        if m_cf is not None:
            out.append((m_cf.group(1), tok[tok.index("=") + 1 :]))
    return out


def _is_parser_backref_at(line: WCYLine, slot_idx: int, slot: Any, raw_toks: list[str] | None = None) -> bool:
    """True iff `line.slots[slot_idx]` came from a genuine `{N}` token rather than literal `__backref__=...`."""
    if slot.key != "__backref__" or slot.rail != "T":
        return False
    toks = raw_toks if raw_toks is not None else _raw_slot_tokens(line)
    if len(toks) != len(line.slots) or slot_idx < 0 or slot_idx >= len(toks):
        return False
    return _PARSER_BACKREF_TOK_RE.match(_strip_cf_only(toks[slot_idx]).strip()) is not None


_RESERVED_KEY_WS_RE = re.compile(r"^(?:from|conf|conf_range)(?:\s+!?=|!=)")
_RESERVED_KEY_WS_STRICT_FROM_RE = re.compile(r"^(?:from(?:\s+!?=|!=)|(?:conf|conf_range)\s+!?=)")
_QUOTED_OPT_RAIL_RE = re.compile(r'^"[^"]*"(?:\^[TFUC])?$', re.DOTALL)
_QUOTED_PROSE_SUFFIX_RE = re.compile(r'^"[^"]*"[^\s=|^"]*$', re.DOTALL)
_CONTRADICTORY_REFUTE_RE = re.compile(r"^\w[\w\-\.]*\s*!=\s*(.+)$", re.DOTALL)


def _single_unquoted_rail_split(cleaned_s: str, is_quoted: bool = False) -> tuple[str, str | None]:
    """Strip at most ONE trailing `^T/^F/^U/^C` rail suffix matching `wcy_parser._split_rail`."""
    if is_quoted or _QUOTED_SURFACE_RE.match(cleaned_s) is not None:
        return cleaned_s, None
    if len(cleaned_s) >= 2 and cleaned_s[-2] == "^" and cleaned_s[-1] in "TFUC":
        return cleaned_s[:-2], cleaned_s[-1]
    return cleaned_s, None


def has_malformed_quotes(line: WCYLine) -> bool:
    """True iff `line.raw` has unbalanced `\"` or mid-token/scalar-field quote smuggling."""
    if line.raw.count('"') % 2 != 0:
        return True
    if '"' not in line.raw:
        return False
    for tok in _raw_unquoted_tokens(line):
        if '"' not in tok or not any(ch.isspace() or ch == "|" for ch in tok):
            continue
        tok_s = _strip_cf_ws(tok)
        m_kv = re.match(r"^(\w[\w\-\.]*)\s*(!?=)\s*(.+)$", tok_s, re.DOTALL)
        if m_kv is not None:
            rhs = m_kv.group(3).strip()
            if '"' in rhs and _QUOTED_OPT_RAIL_RE.match(rhs) is None:
                return True
        elif _QUOTED_OPT_RAIL_RE.match(tok_s) is None and _QUOTED_PROSE_SUFFIX_RE.match(tok_s) is None:
            return True
    return False


def has_contradictory_refute_rail(line: WCYLine) -> bool:
    """True iff any `tag!=val` token carries an unquoted contradictory `^T`/`^U`/`^C` suffix."""
    for tok in _raw_unquoted_tokens(line):
        tok_s = _strip_cf_ws(tok)
        m_ref = _CONTRADICTORY_REFUTE_RE.match(tok_s)
        if m_ref is None:
            continue
        rhs = m_ref.group(1).strip()
        _, suf = _single_unquoted_rail_split(rhs)
        if suf in ("T", "U", "C"):
            return True
    return False


def has_malformed_reserved_key_token(
    line: WCYLine,
    raw_toks: list[str] | None = None,
    *,
    allow_refute_conf_slot: bool = False,
) -> bool:
    """True iff `line` carries `from`/`conf`/`conf_range` with ws/`!=` before `=` or non-void reserved/literal `__backref__` slots."""
    tok_re = _RESERVED_KEY_WS_STRICT_FROM_RE if allow_refute_conf_slot else _RESERVED_KEY_WS_RE
    for ut in _raw_untrimmed_tokens(line):
        if tok_re.match(_strip_cf_lstrip(ut)) is not None:
            return True
    toks = raw_toks if raw_toks is not None else _raw_slot_tokens(line)
    for idx_s, sl in enumerate(line.slots):
        if not sl.is_void:
            if sl.key == "from":
                return True
            if not allow_refute_conf_slot and sl.key in ("conf", "conf_range"):
                return True
        if sl.key == "__backref__" and not _is_parser_backref_at(line, idx_s, sl, toks):
            return True
    return False


def _has_valid_lvl_and_ukv(line: WCYLine, raw_toks: list[str]) -> bool:
    """Validate `lvl=`/`tag=`/`was=`/`now=`/`why=`/`note=` non-empty/operator/quoted/bounds rules on closure & hint lines."""
    for ut in _raw_untrimmed_tokens(line):
        ut_ncf = _strip_cf_lstrip(ut)
        m_ukv = re.match(r"^(lvl|tag|was|now|why|note)\s*(!?=)(.*)$", ut_ncf, re.DOTALL)
        if m_ukv is not None:
            if _clean_ws(m_ukv.group(3)) == "":
                return False
            if m_ukv.group(1) in ("lvl", "tag", "was", "now") and m_ukv.group(2) != "=":
                return False
    seen_lvl: int | None = None
    for idx_s, sl in enumerate(line.slots):
        if sl.is_void or sl.key != "lvl":
            continue
        if sl.rail != "T":
            return False
        rv = str(sl.value)
        rt = raw_toks[idx_s] if idx_s < len(raw_toks) else ""
        rhs = _strip_cf_ws(rt[rt.index("=") + 1 :]) if "=" in rt else rv
        if (
            rhs.startswith('"')
            or not re.match(r"^[1-9][0-9]*$", rv)
            or len(rv) > 160
            or int.bit_length(int(rv)) > _MAX_INT_BITS
        ):
            return False
        lv_i = int(rv)
        if seen_lvl is not None and lv_i != seen_lvl:
            return False
        seen_lvl = lv_i
    return True


def is_valid_g4_tail_candidate(line: WCYLine) -> bool:
    """Shared structural validity check for non-targeted `!` G4 tail discharge lines (B5–B13)."""
    if has_malformed_quotes(line) or has_contradictory_refute_rail(line):
        return False
    if any(not is_valid_conf_token(ck, cv) for ck, cv in _raw_conf_tokens(line)):
        return False
    _, bad_from = _from_token_status_core(line)
    if bad_from or any(not is_valid_provenance_label(lb) for lb in line.from_labels):
        return False
    raw_toks = _raw_slot_tokens(line)
    if len(raw_toks) != len(line.slots):
        return False
    if has_malformed_reserved_key_token(line, raw_toks):
        return False
    if any(sl.is_void or is_question_positional_slot(sl) or sl.rail != "T" for sl in line.slots):
        return False
    return _has_valid_lvl_and_ukv(line, raw_toks)


def _gate_rail_slots(line: WCYLine) -> list[tuple[str, str]]:
    """
    Exact mirror of `gates._rail_slots` over `normal` (observe/infer) and `resolve` lines.

    On `resolve` records, only the resolved target (`line.record.target`), any extra
    non-metadata slots, and any slot carrying a smuggled non-`T` rail are returned;
    the `resolve` head keyword and `T`-rail record metadata (`was`, `now`, `why`,
    `note`, `tag`) are excluded so `G7` / `Session._tag_seen` never treat metadata
    keys as prior observations.
    """
    if line.phase not in (".", ":"):
        return []
    out: list[tuple[str, str]] = []
    raw_toks = _raw_slot_tokens(line)
    if line.kind == "resolve":
        rec_target = line.record.target if line.record is not None else None
        saw_kw = False
        saw_pos_target = False
        emitted_target = False
        for idx_s, slot in enumerate(line.slots):
            if _is_parser_backref_at(line, idx_s, slot, raw_toks):
                continue
            if slot.is_void:
                out.append((slot.key or slot.value, "U"))
                continue
            if slot.key is None:
                val_s = str(slot.value or "")
                if not saw_kw and val_s == "resolve":
                    saw_kw = True
                    if slot.rail != "T":
                        out.append(("resolve", slot.rail))
                    continue
                if not saw_pos_target:
                    saw_pos_target = True
                    if val_s:
                        out.append((val_s, slot.rail))
                        if val_s == rec_target:
                            emitted_target = True
                    continue
                if val_s in ("lvl", "hint"):
                    continue
                out.append((val_s, slot.rail))
                continue
            if slot.key in ("lvl", "hint"):
                continue
            if slot.key == "tag" and rec_target and not saw_pos_target and not emitted_target:
                out.append((rec_target, slot.rail))
                emitted_target = True
                if slot.rail != "T":
                    out.append(("tag", slot.rail))
                continue
            if slot.key in ("was", "now", "why", "note", "tag"):
                if slot.rail != "T":
                    out.append((slot.key, slot.rail))
                continue
            out.append((slot.key, slot.rail))
        if rec_target and not emitted_target:
            out.insert(0, (rec_target, "T"))
        return out
    if line.kind != "normal":
        return []
    first_p_idx = first_non_dual_slot_idx(line, raw_toks)
    for idx_s, slot in enumerate(line.slots):
        if _is_parser_backref_at(line, idx_s, slot, raw_toks):
            continue
        if slot.is_void:
            out.append((slot.key or slot.value, "U"))
            continue
        if slot_is_dual_annotation(line, idx_s, slot, first_p_idx):
            if slot.rail != "T":
                out.append((slot.key, slot.rail))
            continue
        tag = slot.key if slot.key is not None else slot.value
        if tag in ("lvl", "hint"):
            continue
        out.append((tag, slot.rail))
    return out


def _gate_seen_tags(line: WCYLine) -> list[str]:
    """
    Tags introduced as prior mentions for G7 / `Session._tag_seen` on later lines.

    On `resolve` lines, record metadata keys (`was`, `now`, `why`, `note`, `tag`) and
    the `resolve` keyword NEVER register as prior observations even if they carried a
    smuggled non-`T` rail (which `_gate_rail_slots` checks on the `resolve` line itself).
    """
    if line.phase not in (".", ":"):
        return []
    if line.kind == "resolve":
        out: list[str] = []
        raw_toks = _raw_slot_tokens(line)
        rec_target = line.record.target if line.record is not None else None
        saw_kw = False
        saw_pos_target = False
        emitted_target = False
        for idx_s, slot in enumerate(line.slots):
            if _is_parser_backref_at(line, idx_s, slot, raw_toks):
                continue
            if slot.is_void:
                out.append(slot.key or slot.value)
                continue
            if slot.key is None:
                val_s = str(slot.value or "")
                if not saw_kw and val_s == "resolve":
                    saw_kw = True
                    continue
                if not saw_pos_target:
                    saw_pos_target = True
                    if val_s:
                        out.append(val_s)
                        if val_s == rec_target:
                            emitted_target = True
                    continue
                if val_s in ("lvl", "hint"):
                    continue
                out.append(val_s)
                continue
            if slot.key in ("lvl", "hint"):
                continue
            if slot.key == "tag" and rec_target and not saw_pos_target and not emitted_target:
                out.append(rec_target)
                emitted_target = True
                continue
            if slot.key in ("was", "now", "why", "note", "tag"):
                continue
            out.append(slot.key)
        if rec_target and not emitted_target:
            out.insert(0, rec_target)
        return out
    if line.kind != "normal":
        return []
    raw_toks_n = _raw_slot_tokens(line)
    first_p_n = first_non_dual_slot_idx(line, raw_toks_n)
    out_n: list[str] = []
    for idx_s, slot in enumerate(line.slots):
        if _is_parser_backref_at(line, idx_s, slot, raw_toks_n):
            continue
        if slot.is_void:
            out_n.append(slot.key or slot.value)
            continue
        if slot_is_dual_annotation(line, idx_s, slot, first_p_n):
            continue
        tag = slot.key if slot.key is not None else slot.value
        if tag in ("lvl", "hint"):
            continue
        out_n.append(tag)
    return out_n


def is_question_positional_slot(slot: Any) -> bool:
    """True iff `slot` is an unkeyed non-void slot whose `Cf`/whitespace-normalized text begins with `?`."""
    return bool(
        slot.key is None
        and not slot.is_void
        and _clean_ws(str(slot.value or "")).startswith("?")
    )


def _strip_unquoted_rail_tail(cleaned_s: str, is_quoted: bool = False) -> str:
    """Linear O(|s|) fixed-point backward strip of trailing unquoted `^T/^F/^U/^C` rail suffixes and intervening whitespace."""
    if is_quoted:
        return cleaned_s
    end = len(cleaned_s)
    changed_tail = False
    while end >= 2 and cleaned_s[end - 2] == "^" and cleaned_s[end - 1] in "TFUC":
        end -= 2
        changed_tail = True
        while end > 0 and cleaned_s[end - 1].isspace():
            end -= 1
    return _clean_ws(cleaned_s[:end]) if changed_tail else cleaned_s


def _clean_directive_word(val: Any) -> str:
    """Canonical `Cf`/whitespace + rail-tail normalized surface directive word."""
    raw_c = _clean_ws(str(val or ""))
    return _strip_unquoted_rail_tail(raw_c, is_quoted=(_QUOTED_SURFACE_RE.match(raw_c) is not None))


def _typed_atom(val: Any) -> Any:
    if val is None:
        return None
    t = type(val)
    if t is float:
        is_n = math.isnan(val)
        return (float, is_n, 0.0 if is_n else val, 0.0 if is_n else math.copysign(1.0, val))
    if t is tuple:
        return (tuple, tuple(_typed_atom(x) for x in val))
    if t is list:
        return (list, tuple(_typed_atom(x) for x in val))
    if t is dict:
        return (dict, tuple((_typed_atom(k), _typed_atom(v)) for k, v in val.items()))
    return (t, val)


def _line_semantic_sig(ln: WCYLine) -> tuple[Any, ...]:
    rec = ln.record
    return (
        (type(ln.phase), ln.phase),
        (type(ln.kind), ln.kind),
        (type(ln.lvl), ln.lvl),
        tuple(
            (
                None if s.key is None else (type(s.key), s.key),
                None if s.value is None else (type(s.value), s.value),
                (type(s.is_void), s.is_void),
                None if s.rail is None else (type(s.rail), s.rail),
            )
            for s in ln.slots
        ),
        (dict, tuple(((type(k), k), None if v is None else (type(v), v)) for k, v in ln.tags.items()))
        if type(ln.tags) is dict
        else _typed_atom(ln.tags),
        (list, tuple((type(vt), vt) for vt in ln.void_tags))
        if type(ln.void_tags) is list
        else _typed_atom(ln.void_tags),
        (list, tuple((type(fr), fr) for fr in ln.from_refs))
        if type(ln.from_refs) is list
        else _typed_atom(ln.from_refs),
        (list, tuple((type(fl), fl) for fl in ln.from_labels))
        if type(ln.from_labels) is list
        else _typed_atom(ln.from_labels),
        _typed_atom(ln.conf),
        _typed_atom(ln.conf_range),
        None
        if rec is None
        else (
            type(rec),
            None if rec.kind is None else (type(rec.kind), rec.kind),
            None if rec.target is None else (type(rec.target), rec.target),
            None if rec.was is None else (type(rec.was), rec.was),
            None if rec.now is None else (type(rec.now), rec.now),
            None if rec.why is None else (type(rec.why), rec.why),
            None if rec.note is None else (type(rec.note), rec.note),
        ),
    )


def _check_wcyline_types(
    ln: Any,
    _visiting: set[int] | None = None,
    _checked: set[int] | None = None,
) -> None:
    checked = set() if _checked is None else _checked
    lid = id(ln)
    if lid in checked:
        return
    visiting = set() if _visiting is None else _visiting
    if lid in visiting:
        raise ValueError("cyclic WCYLine.children structure")
    if type(ln) is not WCYLine:
        raise ValueError("expected exact WCYLine instance")
    if (
        type(ln.line_num) is not int
        or ln.line_num < 1
        or type(ln.block_index) is not int
        or ln.block_index < 0
        or type(ln.depth) is not int
        or ln.depth < 0
        or type(ln.lvl) is not int
        or ln.lvl < 1
        or type(ln.raw) is not str
        or type(ln.phase) is not str
        or type(ln.kind) is not str
        or not isinstance(ln.slots, list)
        or not isinstance(ln.tags, dict)
        or not isinstance(ln.void_tags, list)
        or not isinstance(ln.from_refs, list)
        or any(type(r) is not int for r in ln.from_refs)
        or not isinstance(ln.from_labels, list)
        or any(type(lb) is not str for lb in ln.from_labels)
        or not isinstance(ln.children, list)
    ):
        raise ValueError("WCYLine carries invalid field types")
    for sl_t in ln.slots:
        if (
            type(sl_t) is not WCYSlot
            or (sl_t.key is not None and type(sl_t.key) is not str)
            or type(sl_t.value) is not str
            or type(sl_t.is_void) is not bool
            or type(sl_t.position) is not int
            or type(sl_t.rail) is not str
        ):
            raise ValueError("WCYLine carries invalid WCYSlot field types")
    if ln.record is not None:
        rec_t = ln.record
        if (
            type(rec_t) is not WCYRecord
            or type(rec_t.kind) is not str
            or (rec_t.target is not None and type(rec_t.target) is not str)
            or (rec_t.was is not None and type(rec_t.was) is not str)
            or (rec_t.now is not None and type(rec_t.now) is not str)
            or (rec_t.why is not None and type(rec_t.why) is not str)
            or (rec_t.note is not None and type(rec_t.note) is not str)
        ):
            raise ValueError("WCYLine carries invalid WCYRecord field types")
    visiting.add(lid)
    try:
        for ch_t in ln.children:
            _check_wcyline_types(ch_t, _visiting=visiting, _checked=checked)
    finally:
        visiting.discard(lid)
    checked.add(lid)


def _line_full_sig(ln: WCYLine, _seen: set[int] | None = None) -> tuple[Any, ...]:
    seen_ids = set() if _seen is None else _seen
    lid = id(ln)
    if lid in seen_ids:
        raise ValueError("cyclic WCYLine.children structure")
    seen_ids.add(lid)
    try:
        return (
            type(ln),
            _typed_atom(ln.line_num),
            _typed_atom(ln.raw),
            _typed_atom(ln.phase_name),
            _typed_atom(ln.depth),
            _typed_atom(ln.block_index),
            tuple(_typed_atom(s.position) for s in ln.slots),
            _line_semantic_sig(ln),
            tuple(_line_full_sig(ch, seen_ids) for ch in ln.children),
        )
    finally:
        seen_ids.discard(lid)


def _make_cf_stamper() -> tuple[Any, Any]:
    _cf_reg: WeakKeyDictionary[Any, tuple[Any, ...]] = WeakKeyDictionary()

    class _CfNormToken:
        __slots__ = ("__weakref__",)

        def __copy__(self) -> Any:
            return self

        def __deepcopy__(self, memo: dict[int, Any]) -> Any:
            return self

        def __reduce__(self) -> tuple[Any, ...]:
            return (type(None), ())

    def _mark_cf(ln: WCYLine, pre_sig: tuple[Any, ...] | None = None) -> None:
        tok = _CfNormToken()
        _cf_reg[tok] = pre_sig if pre_sig is not None else _line_full_sig(ln)
        setattr(ln, "_cf_norm_stamp", tok)

    def _is_cf(ln: WCYLine) -> bool:
        tok = getattr(ln, "_cf_norm_stamp", None)
        if type(tok) is not _CfNormToken:
            return False
        sig = _cf_reg.get(tok)
        return sig is not None and sig == _line_full_sig(ln)

    return _mark_cf, _is_cf


_mark_cf_normalized, _is_cf_normalized = _make_cf_stamper()
del _make_cf_stamper


def normalize_cf_void_lines(lines: list[WCYLine]) -> list[WCYLine]:
    r"""
    Canonicalize `Cf`-split unquoted WCY surface tokens across raw untrusted WCY text:
    - `?tag` void slots (`: ?n​one` -> `?none`, `: ?q​` -> `?q`),
    - `<key>=<rhs>` / `<key>!=<rhs>` keyed slots (`~ schema s fi​elds=x,none` -> `fields=x,none`),
    - unquoted positional atoms, directive keywords, and `^T/^F/^U/^C` rail suffixes
      (`. x^​F` -> `value="x", rail="F"`, `. flag^​F` -> `value="flag", rail="F"`),
    preserving quoted `"..."` interiors and `Cf`-emptied slots for `g6_problems`, and
    recomputing `tags`, `void_tags`, `lvl`, and `WCYRecord`.
    """
    memo_cf: dict[int, WCYLine] = {}
    visiting_cf: set[int] = set()
    post_nodes: list[WCYLine] = []

    def _collect_cf_post(node: WCYLine) -> None:
        nid = id(node)
        if nid in memo_cf:
            return
        if _is_cf_normalized(node):
            memo_cf[nid] = node
            return
        if nid in visiting_cf:
            raise ValueError("cyclic WCYLine.children structure")
        visiting_cf.add(nid)
        try:
            for ch_n in node.children:
                _collect_cf_post(ch_n)
        finally:
            visiting_cf.discard(nid)
        memo_cf[nid] = node
        post_nodes.append(node)

    for top_ln in lines:
        _collect_cf_post(top_ln)
    if not post_nodes:
        return list(lines)

    for ln in post_nodes:
        norm_children = [memo_cf.get(id(ch), ch) for ch in ln.children] if ln.children else []
        children_changed = any(nc is not oc for nc, oc in zip(norm_children, ln.children))
        has_q = any(
            sl.key is None and not sl.is_void and "?" in str(sl.value or "")
            for sl in ln.slots
        )
        has_cf = (not ln.raw.isascii()) and any(unicodedata.category(ch) == "Cf" for ch in ln.raw)
        if not has_q and not has_cf:
            res_ln0 = _dc_replace(ln, children=norm_children) if children_changed else ln
            _mark_cf_normalized(res_ln0)
            memo_cf[id(ln)] = res_ln0
            continue
        raw_toks = _raw_slot_tokens(ln)
        changed = False
        saw_nonvoid_pos = False
        saw_cf_from = False
        saw_cf_conf = has_cf and any(
            (not cv_r.isascii()) and any(unicodedata.category(ch_r) == "Cf" for ch_r in cv_r)
            for _, cv_r in _raw_conf_tokens(ln)
        )
        if saw_cf_conf:
            changed = True
        new_slots: list[Any] = []
        new_from_refs = list(ln.from_refs)
        new_from_labels = list(ln.from_labels)
        new_conf = ln.conf
        new_conf_range = ln.conf_range
        for idx_s, sl in enumerate(ln.slots):
            if _is_parser_backref_at(ln, idx_s, sl, raw_toks):
                new_slots.append(sl)
                continue
            if sl.is_void:
                new_slots.append(sl)
                continue
            raw_t = raw_toks[idx_s] if idx_s < len(raw_toks) else ""
            tok_has_cf = has_cf and (not raw_t.isascii()) and any(unicodedata.category(ch) == "Cf" for ch in raw_t)
            if not tok_has_cf:
                if sl.key is None and not raw_t.startswith('"'):
                    rt_c = _clean_ws(raw_t)
                    m_v0 = re.match(r"^\?(\w+)$", rt_c)
                    if m_v0 is not None:
                        new_slots.append(
                            _dc_replace(sl, key=m_v0.group(1), value="", is_void=True, rail="U")
                        )
                        changed = True
                        continue
                if sl.key is None:
                    saw_nonvoid_pos = True
                new_slots.append(sl)
                continue
            tok_ncf = _strip_cf_only(raw_t).strip()
            if not raw_t.startswith(("from=", "conf_range=", "conf=")):
                if tok_ncf.startswith("from="):
                    saw_cf_from = True
                    changed = True
                    continue
                if tok_ncf.startswith(("conf_range=", "conf=")):
                    saw_cf_conf = True
                    changed = True
                    continue
            if sl.key is None and _QUOTED_SURFACE_RE.match(tok_ncf) is not None and raw_t.count('"') >= 2:
                saw_nonvoid_pos = True
                inner_q_pos = raw_t[raw_t.index('"') + 1 : raw_t.rindex('"')]
                if sl.value != inner_q_pos:
                    new_slots.append(_dc_replace(sl, value=inner_q_pos))
                    changed = True
                else:
                    new_slots.append(sl)
                continue
            if tok_ncf == "":
                saw_nonvoid_pos = True
                new_slots.append(sl)
                continue
            m_v = re.match(r"^\?(\w+)$", tok_ncf)
            if m_v is not None:
                new_slots.append(
                    _dc_replace(sl, key=m_v.group(1), value="", is_void=True, rail="U")
                )
                changed = True
                continue
            m_br = re.match(r"^\{(\d+)\}$", tok_ncf)
            if m_br is not None:
                new_br = _dc_replace(sl, key="__backref__", value=m_br.group(1), is_void=False, rail="T")
                if sl != new_br:
                    changed = True
                new_slots.append(new_br)
                continue
            m_ref = re.match(r"^(\w[\w\-\.]*)\s*!=\s*(.*)$", tok_ncf)
            m_tv = re.match(r"^(\w[\w\-\.]*)\s*=\s*(.*)$", tok_ncf) if m_ref is None else None
            m_kv = m_ref if m_ref is not None else m_tv
            if m_kv is not None and "=" in raw_t:
                raw_rhs = raw_t[raw_t.index("=") + 1 :].strip()
                k_m = m_kv.group(1)
                rhs_ncf = m_kv.group(2).strip()
                def_rail = "F" if m_ref is not None else "T"
                base_rhs, suf_rhs = _single_unquoted_rail_split(rhs_ncf)
                if suf_rhs is not None:
                    rail_out = "F" if (m_ref is not None and suf_rhs in ("T", "U", "C")) else suf_rhs
                    if _QUOTED_SURFACE_RE.match(base_rhs) is not None and raw_rhs.count('"') >= 2:
                        val_out = raw_rhs[raw_rhs.index('"') + 1 : raw_rhs.rindex('"')]
                    else:
                        val_out = base_rhs
                elif _QUOTED_SURFACE_RE.match(rhs_ncf) is not None and raw_rhs.count('"') >= 2:
                    val_out = raw_rhs[raw_rhs.index('"') + 1 : raw_rhs.rindex('"')]
                    rail_out = def_rail
                else:
                    val_out = rhs_ncf
                    rail_out = def_rail
                new_sl = _dc_replace(sl, key=k_m, value=val_out, is_void=False, rail=rail_out)
                if new_sl != sl:
                    changed = True
                new_slots.append(new_sl)
                continue
            is_first_pos = not saw_nonvoid_pos
            saw_nonvoid_pos = True
            rt_base, suf_pos = _single_unquoted_rail_split(tok_ncf)
            eff_rail = suf_pos if suf_pos is not None else sl.rail
            if _QUOTED_SURFACE_RE.match(rt_base) is not None and raw_t.count('"') >= 2:
                canon_val = raw_t[raw_t.index('"') + 1 : raw_t.rindex('"')]
            else:
                canon_val = (
                    "schema_change_refused"
                    if (is_first_pos and ln.phase == "!" and rt_base.lower() == "schema_change_refused")
                    else rt_base
                )
            if sl.key is not None or sl.value != canon_val or sl.rail != eff_rail:
                new_slots.append(_dc_replace(sl, key=None, value=canon_val, is_void=False, rail=eff_rail))
                changed = True
                continue
            new_slots.append(sl)
        if not changed:
            res_ln1 = _dc_replace(ln, children=norm_children) if children_changed else ln
            _mark_cf_normalized(res_ln1)
            memo_cf[id(ln)] = res_ln1
            continue
        if saw_cf_from or saw_cf_conf:
            if saw_cf_from:
                new_from_refs = []
                new_from_labels = []
            if saw_cf_conf:
                new_conf = None
                new_conf_range = None
            for utok_ord in _raw_unquoted_tokens(ln):
                utok_ncf = _strip_cf_ws(utok_ord)
                if saw_cf_from and utok_ncf.startswith("from="):
                    raw_pay_o = utok_ord[utok_ord.index("=") + 1 :]
                    added_fo = False
                    for part_fo in raw_pay_o.split(","):
                        p_sto = part_fo.strip()
                        if p_sto.isascii() and p_sto.isdigit() and len(p_sto) <= 4000:
                            new_from_refs.append(int(p_sto))
                            added_fo = True
                        elif p_sto:
                            new_from_labels.append(p_sto)
                            added_fo = True
                    if not added_fo and raw_pay_o.strip():
                        new_from_labels.append(raw_pay_o.strip())
                elif saw_cf_conf and utok_ncf.startswith("conf_range="):
                    m_cro = re.match(r"^([\d.]+)\.\.([\d.]+)$", utok_ncf[11:].strip())
                    if m_cro is not None:
                        try:
                            new_conf_range = (float(m_cro.group(1)), float(m_cro.group(2)))
                        except ValueError:
                            pass
                elif saw_cf_conf and utok_ncf.startswith("conf="):
                    try:
                        new_conf = float(utok_ncf[5:].strip())
                    except ValueError:
                        pass
        new_slots = [
            s if s.position == i_pos else _dc_replace(s, position=i_pos)
            for i_pos, s in enumerate(new_slots)
        ]
        new_tags = {
            s.key: s.value
            for s in new_slots
            if s.key and not s.is_void and s.key != "__backref__"
        }
        new_voids = [s.key for s in new_slots if s.is_void and s.key]
        raw_lv_t = new_tags.get("lvl")
        new_lvl = 1 if ("lvl" in new_tags or "lvl" in ln.tags) else ln.lvl
        if raw_lv_t is not None and raw_lv_t.isascii() and raw_lv_t.isdigit() and len(raw_lv_t) <= 4000:
            lv_i = int(raw_lv_t)
            if lv_i >= 1:
                new_lvl = lv_i
        new_rec = _parse_record(ln.phase, new_slots, new_tags)
        new_ln = _dc_replace(
            ln,
            slots=new_slots,
            tags=new_tags,
            void_tags=new_voids,
            from_refs=new_from_refs,
            from_labels=new_from_labels,
            conf=new_conf,
            conf_range=new_conf_range,
            children=norm_children,
            lvl=new_lvl,
            kind=(new_rec.kind if new_rec is not None else "normal"),
            record=new_rec,
        )
        _mark_cf_normalized(new_ln)
        memo_cf[id(ln)] = new_ln
    return [memo_cf[id(top_ln)] for top_ln in lines]


def _make_raw_intact_stamper() -> tuple[Any, Any]:
    _ri_reg: WeakKeyDictionary[Any, tuple[Any, ...]] = WeakKeyDictionary()

    class _RawIntactToken:
        __slots__ = ("__weakref__",)

        def __copy__(self) -> Any:
            return self

        def __deepcopy__(self, memo: dict[int, Any]) -> Any:
            return self

        def __reduce__(self) -> tuple[Any, ...]:
            return (type(None), ())

    def _mark_ri(ln: WCYLine, pre_sig: tuple[Any, ...] | None = None) -> None:
        tok = _RawIntactToken()
        _ri_reg[tok] = pre_sig if pre_sig is not None else _line_full_sig(ln)
        setattr(ln, "_raw_intact_stamp", tok)

    def _is_ri(ln: WCYLine) -> bool:
        tok = getattr(ln, "_raw_intact_stamp", None)
        if type(tok) is not _RawIntactToken:
            return False
        sig = _ri_reg.get(tok)
        return sig is not None and sig == _line_full_sig(ln)

    return _mark_ri, _is_ri


_mark_raw_intact, _is_raw_intact = _make_raw_intact_stamper()
del _make_raw_intact_stamper


def _parse_flat_wcy(text: str) -> list[WCYLine]:
    """Flatten `parse_wcy(text)` with `Cf`-normalized `?tag` void slot canonicalization."""
    out = normalize_cf_void_lines(flatten(parse_wcy(text)))
    for ln_p in out:
        _mark_raw_intact(ln_p)
    return out


def first_non_dual_slot_idx(line: WCYLine, raw_toks: list[str] | None = None) -> int | None:
    """
    Smallest slot index on a `normal` line carrying a non-dual primary or `?tag` query slot,
    or `None` when no such slot exists (`-1` on non-`normal` records).
    """
    if line.kind != "normal":
        return -1
    toks = raw_toks if raw_toks is not None else _raw_slot_tokens(line)
    for idx_s, s in enumerate(line.slots):
        if _is_parser_backref_at(line, idx_s, s, toks):
            continue
        if s.is_void or is_question_positional_slot(s):
            return idx_s
        if s.key is None or s.key not in (_G9_BOOKKEEPING_KEYS | _G9_DUAL_META_KEYS):
            return idx_s
    return None


def slot_is_dual_annotation(
    line: WCYLine, idx_s: int, slot: Any, first_p_idx: int | None
) -> bool:
    """
    True iff `slot` (`was`/`now`/`why`/`note`/`tag`) acts as record metadata (on
    non-`normal` records `resolve`/`obstruction`) or as a trailing commentary slot
    appearing strictly after (`idx_s > first_p_idx`) an earlier non-dual primary or
    `?tag` query slot on a `normal` (`.` / `:`) line. Leading or standalone
    `was`/`now`/`why`/`note`/`tag` slots (`first_p_idx is None` or `idx_s < first_p_idx`)
    are primary data atoms.
    """
    if slot.key not in _G9_DUAL_META_KEYS:
        return False
    if line.kind != "normal":
        return True
    return first_p_idx is not None and idx_s > first_p_idx


def _clone_wcyline(
    ln: WCYLine,
    _memo: dict[int, WCYLine] | None = None,
    _visiting: set[int] | None = None,
    _children: list[WCYLine] | None = None,
) -> WCYLine:
    lid = id(ln)
    if _children is None and _memo is not None and lid in _memo:
        return _memo[lid]
    if _children is not None:
        cloned_children = list(_children)
    else:
        visiting = set() if _visiting is None else _visiting
        if lid in visiting:
            raise ValueError("cyclic WCYLine.children structure")
        visiting.add(lid)
        try:
            cloned_children = [_clone_wcyline(ch, _memo=_memo, _visiting=visiting) for ch in ln.children]
        finally:
            visiting.discard(lid)
    rec = ln.record
    cp = WCYLine(
        line_num=ln.line_num,
        raw=ln.raw,
        phase=ln.phase,
        phase_name=ln.phase_name,
        depth=ln.depth,
        slots=[
            WCYSlot(key=s.key, value=s.value, is_void=s.is_void, position=s.position, rail=s.rail)
            for s in ln.slots
        ],
        tags=dict(ln.tags),
        void_tags=list(ln.void_tags),
        from_refs=list(ln.from_refs),
        conf=ln.conf,
        conf_range=None if ln.conf_range is None else (ln.conf_range[0], ln.conf_range[1]),
        block_index=ln.block_index,
        children=cloned_children,
        lvl=ln.lvl,
        kind=ln.kind,
        record=None
        if rec is None
        else WCYRecord(kind=rec.kind, target=rec.target, was=rec.was, now=rec.now, why=rec.why, note=rec.note),
        from_labels=list(ln.from_labels),
    )
    was_cf = _is_cf_normalized(ln) and (_children is None or all(_is_cf_normalized(ch) for ch in cloned_children))
    was_ri = _is_raw_intact(ln) and (_children is None or all(_is_raw_intact(ch) for ch in cloned_children))
    if was_cf or was_ri:
        sig_cp = _line_full_sig(cp)
        if was_cf:
            _mark_cf_normalized(cp, pre_sig=sig_cp)
        if was_ri:
            _mark_raw_intact(cp, pre_sig=sig_cp)
    if _children is None and _memo is not None:
        _memo[lid] = cp
    return cp


def _strip_dual_single_line(ln: WCYLine, children: list[WCYLine] | None = None) -> WCYLine:
    if ln.kind != "normal" or ln.phase not in (".", ":"):
        return _clone_wcyline(ln, _children=children)
    raw_toks = _raw_slot_tokens(ln)
    fp = first_non_dual_slot_idx(ln, raw_toks)
    if fp is None or not any(
        sl.rail == "T" and slot_is_dual_annotation(ln, idx_s, sl, fp)
        for idx_s, sl in enumerate(ln.slots)
    ):
        return _clone_wcyline(ln, _children=children)
    kept_slots = [
        WCYSlot(key=sl.key, value=sl.value, is_void=sl.is_void, position=sl.position, rail=sl.rail)
        for idx_s, sl in enumerate(ln.slots)
        if not (sl.rail == "T" and slot_is_dual_annotation(ln, idx_s, sl, fp))
    ]
    kept_tags = {
        sl.key: sl.value
        for sl in kept_slots
        if sl.key is not None and not sl.is_void and sl.key != "__backref__"
    }
    new_children = list(children) if children is not None else [_clone_wcyline(ch) for ch in ln.children]
    rec = ln.record
    new_ln = WCYLine(
        line_num=ln.line_num,
        raw=ln.raw,
        phase=ln.phase,
        phase_name=ln.phase_name,
        depth=ln.depth,
        slots=kept_slots,
        tags=kept_tags,
        void_tags=list(ln.void_tags),
        from_refs=list(ln.from_refs),
        conf=ln.conf,
        conf_range=None if ln.conf_range is None else (ln.conf_range[0], ln.conf_range[1]),
        block_index=ln.block_index,
        children=new_children,
        lvl=ln.lvl,
        kind=ln.kind,
        record=None
        if rec is None
        else WCYRecord(kind=rec.kind, target=rec.target, was=rec.was, now=rec.now, why=rec.why, note=rec.note),
        from_labels=list(ln.from_labels),
    )
    if all(_is_cf_normalized(ch) for ch in new_children):
        _mark_cf_normalized(new_ln)
    return new_ln


def strip_dual_annotation_slots(lines: list[WCYLine]) -> list[WCYLine]:
    """
    Return `WCYLine` copies with `Cf`-normalized `?tag` void slots canonicalized and
    trailing `T`-rail dual-annotation commentary slots removed on `normal` evidence
    lines before `wcy_merge.document_from_lines` so `G2`, `G8`, and `Session` merge
    agree identically with `_gate_rail_slots` (`G3`, `G5`, `G7`) and `line_anchor_tags` (`G9`).
    """
    orig_lines = list(lines)
    visiting_sd: set[int] = set()
    seen_sd: set[int] = set()
    post_nodes: list[WCYLine] = []

    def _collect_sd_post(node: WCYLine) -> None:
        _check_wcyline_types(node)
        nid = id(node)
        if nid in seen_sd:
            return
        if nid in visiting_sd:
            raise ValueError("cyclic WCYLine.children structure")
        visiting_sd.add(nid)
        try:
            for ch_n in node.children:
                _collect_sd_post(ch_n)
        finally:
            visiting_sd.discard(nid)
        seen_sd.add(nid)
        post_nodes.append(node)

    for top_ln in orig_lines:
        _collect_sd_post(top_ln)

    canon_memo: dict[int, tuple[WCYLine, bool]] = {}
    clone_memo: dict[int, WCYLine] = {}
    stripped_memo: dict[int, WCYLine] = {}
    for orig_nd in post_nodes:
        canon_nd, ok_nd = _canonicalize_with_raw_ok(
            orig_nd,
            strict_raw=True,
            detach=True,
            _memo=canon_memo,
            _clone_memo=clone_memo,
        )
        if not (ok_nd or _is_raw_intact(canon_nd)):
            raise ValueError("WCYLine in lines has empty or unparseable raw text")
        stripped_children = [stripped_memo[id(ch_o)] for ch_o in orig_nd.children]
        stripped_memo[id(orig_nd)] = _strip_dual_single_line(canon_nd, children=stripped_children)

    out = [stripped_memo[id(ln_sd)] for ln_sd in orig_lines]
    _restamp_stripped_doc(orig_lines, out)
    return out


def line_anchor_tags(line: WCYLine, raw_toks: list[str] | None = None) -> list[str]:
    """Canonical G9 primary anchor tags on an evidence line (shared by `wcy_author` and `gates.py`)."""
    if raw_toks is None:
        line = canonical_evidence_line(line, strict_raw=True)
    if line.phase not in (".", ":"):
        return []
    toks = raw_toks if raw_toks is not None else _raw_slot_tokens(line)
    first_p_idx = first_non_dual_slot_idx(line, toks)
    out: list[str] = []
    for idx_s, s in enumerate(line.slots):
        if (
            s.is_void
            or s.key is None
            or _is_parser_backref_at(line, idx_s, s, toks)
            or s.key in _G9_BOOKKEEPING_KEYS
            or slot_is_dual_annotation(line, idx_s, s, first_p_idx)
        ):
            continue
        if s.key not in out:
            out.append(s.key)
    return out


def _pre_state_before(
    lines: list[WCYLine],
    upto: int,
    exclude: set[int],
    valid_closures: set[int] | frozenset[int] | None = None,
    iso_bounds: dict[int, tuple[int, int]] | None = None,
) -> tuple[dict[str, str], dict[tuple[str, int], str]]:
    """Exact mirror of gates.state_before over parsed lines."""
    resolved_pre = resolve_verified_iso_bounds(lines, iso_bounds)
    lines = [canonical_evidence_line(ln_p) for ln_p in lines]
    vc_pre = (
        valid_closures
        if valid_closures is not None
        else cached_or_compute_valid_closures(lines, iso_bounds=resolved_pre)
    )
    sec_b_pre = resolved_pre.get(upto)
    sec_lo_pre = sec_b_pre[0] if sec_b_pre is not None else 1
    joined: dict[str, Atom] = {}
    per_level: dict[tuple[str, int], Atom] = {}
    for line in lines:
        if line.line_num < sec_lo_pre or line.line_num >= upto or line.line_num in exclude:
            continue
        if line.kind == "resolve" and line.line_num in vc_pre:
            tgt, now = line.record.target, (line.record.now or "").upper()
            if tgt and now in ("T", "F", "U", "C"):
                a_now = atom_for_rail(now)
                joined[tgt] = a_now
                per_level[(tgt, line.lvl)] = a_now
        elif line.kind == "normal":
            for tag, rail in _gate_rail_slots(line):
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


def _clean_ws(value: Any) -> str:
    """Strip standard whitespace and all Unicode format (Cf / zero-width) characters."""
    s = "".join(ch for ch in str(value) if unicodedata.category(ch) != "Cf")
    return s.strip()


def _unwrap_quoted_clean(value: Any) -> str:
    """Strip outer WCY double quotes (if balanced) and surrounding whitespace/Cf characters."""
    c = _clean_ws(value)
    m_q = _QUOTED_SURFACE_RE.match(c)
    return _clean_ws(m_q.group(1)) if m_q is not None else c


def _has_deletion_verb_head(cleaned: str) -> bool:
    """Detect deletion verbs before or after whitespace-to-underscore normalization."""
    if not cleaned:
        return False
    parts = cleaned.split()
    if parts[0].lower() in G6_BARE_DELETE_VERBS:
        return True
    kw = "_".join(parts)
    return bool(G6_DELETE_KEYWORD_RE.match(cleaned) or G6_DELETE_KEYWORD_RE.match(kw))


def is_valid_provenance_label(val: Any) -> bool:
    """Shared lexical validity predicate for non-numeric provenance labels (wcy_author & gates.G5)."""
    if type(val) is not str:
        return False
    if any(unicodedata.category(ch) in ("Cc", "Zl", "Zp") for ch in val):
        return False
    cleaned = _clean_ws(val)
    inner_c = _unwrap_quoted_clean(val)
    if (
        cleaned == ""
        or inner_c == ""
        or cleaned.lower() in G6_NULLISH
        or inner_c.lower() in G6_NULLISH
        or _has_deletion_verb_head(cleaned)
        or _has_deletion_verb_head(inner_c)
    ):
        return False
    return not (
        not _TAG_RE.match(val)
        or val in _RESERVED_SLOT_KEYS
        or _NUMERIC_LITERAL_RE.match(cleaned)
        or cleaned.isdigit()
        or cleaned.isnumeric()
    )


def is_valid_conf_token(ckey: str, cval: str) -> bool:
    """Exact `Decimal` validity check for raw `conf=` and `conf_range=` tokens (shared with `gates.py`)."""
    cval_s = cval.strip()
    if ckey == "conf":
        if len(cval_s) > 1024 or not re.match(r"^(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)$", cval_s):
            return False
        dec_cf = Decimal(cval_s)
        return math.isfinite(float(cval_s)) and (Decimal(0) <= dec_cf <= Decimal(1))
    if ckey == "conf_range":
        if len(cval_s) > 2048 or "..." in cval_s:
            return False
        m_cr = re.match(r"^([0-9]+(?:\.[0-9]*)?|\.[0-9]+)\.\.([0-9]+(?:\.[0-9]*)?|\.[0-9]+)$", cval_s)
        if m_cr is None:
            return False
        lo_dec = Decimal(m_cr.group(1))
        hi_dec = Decimal(m_cr.group(2))
        max_dec = Decimal(1 << _MAX_INT_BITS)
        return (
            math.isfinite(float(lo_dec))
            and math.isfinite(float(hi_dec))
            and (Decimal(0) <= lo_dec <= hi_dec < max_dec)
        )
    return False


def _g6_clean_and_inner(raw_surface: Any) -> tuple[str, str, bool]:
    """
    Canonical G6 surface unpacker: strip `Cf`/outer whitespace, strip outer
    unquoted `^T/^F/^U/^C` rail suffix(es) BEFORE testing `_QUOTED_SURFACE_RE`,
    and return `(val_clean, val_inner, is_quoted)`.
    """
    raw_c = _clean_ws(raw_surface)
    base_c = _strip_unquoted_rail_tail(raw_c, is_quoted=False)
    m_q = _QUOTED_SURFACE_RE.match(base_c)
    if m_q is not None:
        inner = _clean_ws(m_q.group(1))
        return inner, inner, True
    return base_c, base_c, False


def _g6_comma_items(raw_rhs: str, allow_trailing_bare_empty: bool = False) -> list[tuple[str, str, str]]:
    """
    Unpack comma-separated surface items for `fields=` and `from=` G6 checks.
    Splits outside balanced `"..."` quotes first, unwraps each item via
    `_g6_clean_and_inner`, and when a quoted item itself wraps a comma-separated
    list (`fields="a,none"` or `fields="a,none",b`), inspects every comma-separated
    sub-item inside those quotes while preserving inner `^T/^F/^U/^C` literals.
    """
    if '"' in raw_rhs and raw_rhs.count('"') % 2 == 0:
        top_parts: list[str] = []
        cur_p: list[str] = []
        in_q = False
        for ch in raw_rhs:
            if ch == '"':
                in_q = not in_q
                cur_p.append(ch)
            elif ch == "," and not in_q:
                top_parts.append("".join(cur_p))
                cur_p = []
            else:
                cur_p.append(ch)
        top_parts.append("".join(cur_p))
    else:
        top_parts = raw_rhs.split(",")
    out: list[tuple[str, str, str]] = []
    for idx_p, part in enumerate(top_parts):
        if allow_trailing_bare_empty and part == "" and idx_p == len(top_parts) - 1:
            continue
        c_val, in_val, is_q = _g6_clean_and_inner(part)
        if is_q and "," in in_val:
            for sub_p in in_val.split(","):
                sub_c = _clean_ws(sub_p)
                out.append((sub_p, sub_c, sub_c))
        else:
            out.append((part, c_val, in_val))
    return out


def _from_token_status_core(line: WCYLine) -> tuple[bool, bool]:
    has_tok = bool(line.from_refs or line.from_labels)
    has_empty = any(not sl.is_void and sl.key == "from" for sl in line.slots)
    if has_empty:
        has_tok = True
    for utok_f in _raw_untrimmed_tokens(line):
        utok_ncf_f = _strip_cf_lstrip(utok_f)
        if utok_ncf_f.startswith("from="):
            has_tok = True
            pay_f = utok_f[utok_f.index("=") + 1 :]
            if _clean_ws(pay_f) == "" or any(
                c_it == "" for _, c_it, _ in _g6_comma_items(pay_f, allow_trailing_bare_empty=False)
            ):
                has_empty = True
        elif re.match(r"^from(?:\s+!?=|!=)", utok_ncf_f) is not None:
            has_tok = True
            has_empty = True
    return has_tok, has_empty


def from_token_status(line: WCYLine) -> tuple[bool, bool]:
    """Return `(has_any_from_tok, has_empty_from_item)` across raw `from=`/`fr\u200bom=` tokens on `line`."""
    return _from_token_status_core(canonical_evidence_line(line, strict_raw=True))


def g6_problems(lines: list[WCYLine]) -> list[str]:
    """Canonical G6 retraction-form predicate over parsed WCY lines (shared with gates.py)."""
    def _g6_single_line_tagged(
        line: WCYLine,
        *,
        quoted_first_pos: bool = False,
    ) -> list[tuple[tuple[Any, ...], str]]:
        tagged: list[tuple[tuple[Any, ...], str]] = []
        raw_toks = _raw_slot_tokens(line)
        act_pos_indices = [
            i_a
            for i_a, s_a in enumerate(line.slots)
            if s_a.key is None and not s_a.is_void
        ]
        act_verb_idx = act_pos_indices[0] if act_pos_indices else None
        pos_slot_indices = [
            i_p
            for i_p in act_pos_indices
            if not is_question_positional_slot(line.slots[i_p])
        ]
        first_pos_idx = pos_slot_indices[0] if pos_slot_indices else None
        second_pos_idx = pos_slot_indices[1] if len(pos_slot_indices) >= 2 else None
        first_pos_quoted = quoted_first_pos or (
            first_pos_idx is not None
            and first_pos_idx < len(raw_toks)
            and _clean_ws(raw_toks[first_pos_idx]).startswith('"')
        )
        first_dir = (
            _clean_directive_word(line.slots[first_pos_idx].value)
            if (first_pos_idx is not None and not first_pos_quoted)
            else ""
        )
        is_schema_refusal = (
            line.phase == "!" and first_dir.lower() == "schema_change_refused"
        )
        is_schema_decl = line.phase == "~" and first_dir in ("schema", "schema+")
        if line.record is not None and line.record.target is not None:
            rec_pos_idxs = [i_r for i_r, s_r in enumerate(line.slots) if s_r.key is None and not s_r.is_void]
            rec_tag_idxs = [i_r for i_r, s_r in enumerate(line.slots) if s_r.key == "tag" and not s_r.is_void]
            if len(rec_pos_idxs) <= 1 and not rec_tag_idxs:
                rt_clean, rt_inner, _ = _g6_clean_and_inner(line.record.target)
                if (
                    rt_clean == ""
                    or rt_inner == ""
                    or _has_deletion_verb_head(rt_clean)
                    or _has_deletion_verb_head(rt_inner)
                ):
                    tagged.append(
                        (
                            ("rec",),
                            f"line {line.line_num}: deletion/empty {line.record.kind} target {line.record.target!r}",
                        )
                    )
        flagged_slot_idxs: set[int] = set()
        for idx_s, slot in enumerate(line.slots):
            if slot.is_void:
                vt_clean = _clean_ws(slot.key or slot.value)
                vt_inner = _unwrap_quoted_clean(slot.key or slot.value)
                if (
                    vt_clean == ""
                    or vt_inner == ""
                    or vt_clean.lower() in G6_NULLISH
                    or vt_inner.lower() in G6_NULLISH
                    or _has_deletion_verb_head(vt_clean)
                    or _has_deletion_verb_head(vt_inner)
                ):
                    tagged.append(
                        (
                            ("slot", idx_s, 0),
                            f"line {line.line_num}: deletion/nullish/empty void tag ?{slot.key or slot.value}",
                        )
                    )
                    flagged_slot_idxs.add(idx_s)
                continue
            if _is_parser_backref_at(line, idx_s, slot, raw_toks):
                continue
            raw_tok_g6 = raw_toks[idx_s] if idx_s < len(raw_toks) else ""
            if raw_tok_g6:
                raw_surf_g6 = (
                    raw_tok_g6
                    if slot.key is None
                    else (raw_tok_g6[raw_tok_g6.index("=") + 1 :] if "=" in raw_tok_g6 else str(slot.value))
                )
                val_clean, val_inner, slot_is_quoted = _g6_clean_and_inner(raw_surf_g6)
            else:
                raw_surf_g6 = str(slot.value)
                val_clean, val_inner, slot_is_quoted = _g6_clean_and_inner(slot.value)
            val_kw = "_".join(val_inner.split())
            if slot.key is None:
                is_act_verb = line.phase == ">" and idx_s == act_verb_idx
                if val_clean.startswith("?") or val_inner.startswith("?"):
                    q_clean = _clean_ws(val_clean[1:]) if val_clean.startswith("?") else val_clean
                    q_inner = _unwrap_quoted_clean(val_inner[1:]) if val_inner.startswith("?") else val_inner
                    q_kw = "_".join(q_inner.split())
                    if (
                        q_clean == ""
                        or q_inner == ""
                        or q_clean.lower() in G6_NULLISH
                        or q_inner.lower() in G6_NULLISH
                        or _has_deletion_verb_head(q_clean)
                        or _has_deletion_verb_head(q_inner)
                        or (
                            is_act_verb
                            and (
                                G6_ACT_VERB_DELETE_RE.match(q_clean)
                                or G6_ACT_VERB_DELETE_RE.match(q_inner)
                                or G6_ACT_VERB_DELETE_RE.match(q_kw)
                            )
                        )
                    ):
                        tagged.append(
                            (
                                ("slot", idx_s, 0),
                                f"line {line.line_num}: deletion/nullish/empty void tag {slot.value!r}",
                            )
                        )
                        flagged_slot_idxs.add(idx_s)
                        continue
                if is_schema_decl and idx_s == second_pos_idx and (
                    val_clean == ""
                    or val_inner == ""
                    or val_clean.lower() in G6_NULLISH
                    or val_inner.lower() in G6_NULLISH
                    or _has_deletion_verb_head(val_clean)
                    or _has_deletion_verb_head(val_inner)
                ):
                    tagged.append(
                        (
                            ("slot", idx_s, 0),
                            f"line {line.line_num}: invalid/deletion schema name {slot.value!r}",
                        )
                    )
                    flagged_slot_idxs.add(idx_s)
                elif is_schema_refusal and idx_s == second_pos_idx and (
                    val_clean == ""
                    or val_inner == ""
                    or val_clean.lower() in G6_NULLISH
                    or val_inner.lower() in G6_NULLISH
                    or _has_deletion_verb_head(val_clean)
                    or _has_deletion_verb_head(val_inner)
                ):
                    tagged.append(
                        (
                            ("slot", idx_s, 0),
                            f"line {line.line_num}: deletion/nullish field {slot.value!r} in schema_change_refused",
                        )
                    )
                    flagged_slot_idxs.add(idx_s)
                elif val_clean == "" or val_inner == "":
                    tagged.append((("slot", idx_s, 0), f"line {line.line_num}: empty positional slot {slot.value!r}"))
                    flagged_slot_idxs.add(idx_s)
                elif (
                    _has_deletion_verb_head(val_clean)
                    or _has_deletion_verb_head(val_inner)
                    or (
                        is_act_verb
                        and (
                            G6_ACT_VERB_DELETE_RE.match(val_clean)
                            or G6_ACT_VERB_DELETE_RE.match(val_inner)
                            or G6_ACT_VERB_DELETE_RE.match(val_kw)
                        )
                    )
                ):
                    tagged.append((("slot", idx_s, 0), f"line {line.line_num}: deletion keyword {slot.value!r}"))
                    flagged_slot_idxs.add(idx_s)
                elif is_act_verb and (val_clean.lower() in G6_NULLISH or val_inner.lower() in G6_NULLISH):
                    tagged.append((("slot", idx_s, 0), f"line {line.line_num}: nullish action verb {slot.value!r}"))
                    flagged_slot_idxs.add(idx_s)
                continue
            if G6_DELETE_KEYWORD_RE.match(_strip_unquoted_rail_tail(_clean_ws(slot.key))):
                tagged.append((("slot", idx_s, 0), f"line {line.line_num}: deletion tag {slot.key}="))
                flagged_slot_idxs.add(idx_s)
                continue
            if is_schema_decl and slot.key == "fields":
                for ci_f, (f_part, fc, fc_in) in enumerate(_g6_comma_items(raw_surf_g6)):
                    if (
                        fc == ""
                        or fc_in == ""
                        or fc.lower() in G6_NULLISH
                        or fc_in.lower() in G6_NULLISH
                        or _has_deletion_verb_head(fc)
                        or _has_deletion_verb_head(fc_in)
                    ):
                        tagged.append(
                            (
                                ("slot", idx_s, ci_f),
                                f"line {line.line_num}: invalid/deletion schema field {f_part!r} in fields=",
                            )
                        )
                        flagged_slot_idxs.add(idx_s)
                continue
            if slot.key == "from":
                for ci_fr, (fp_raw, fpc, fpc_in) in enumerate(_g6_comma_items(raw_surf_g6)):
                    if (
                        fpc == ""
                        or fpc_in == ""
                        or fpc.lower() in G6_NULLISH
                        or fpc_in.lower() in G6_NULLISH
                        or _has_deletion_verb_head(fpc)
                        or _has_deletion_verb_head(fpc_in)
                    ):
                        tagged.append(
                            (
                                ("slot", idx_s, ci_fr),
                                f"line {line.line_num}: from={fp_raw!r} uses a nullish or deletion provenance label",
                            )
                        )
                        flagged_slot_idxs.add(idx_s)
                continue
            if line.record is not None and slot.key == "tag" and (
                _has_deletion_verb_head(val_clean) or _has_deletion_verb_head(val_inner)
            ):
                tagged.append(
                    (
                        ("slot", idx_s, 0),
                        f"line {line.line_num}: deletion {line.record.kind} tag={slot.value!r}",
                    )
                )
                flagged_slot_idxs.add(idx_s)
            elif is_schema_refusal and slot.key in ("field", "tag") and (
                _has_deletion_verb_head(val_clean) or _has_deletion_verb_head(val_inner)
            ):
                tagged.append(
                    (
                        ("slot", idx_s, 0),
                        f"line {line.line_num}: deletion/nullish field {slot.value!r} in schema_change_refused",
                    )
                )
                flagged_slot_idxs.add(idx_s)
            elif is_schema_decl and slot.key == "name" and (
                val_clean == ""
                or val_inner == ""
                or val_clean.lower() in G6_NULLISH
                or val_inner.lower() in G6_NULLISH
                or _has_deletion_verb_head(val_clean)
                or _has_deletion_verb_head(val_inner)
            ):
                tagged.append(
                    (
                        ("slot", idx_s, 0),
                        f"line {line.line_num}: invalid/deletion schema name {slot.value!r}",
                    )
                )
                flagged_slot_idxs.add(idx_s)
            elif slot.key in ("conf", "conf_range") and (
                _has_deletion_verb_head(val_clean) or _has_deletion_verb_head(val_inner)
            ):
                tagged.append(
                    (
                        ("slot", idx_s, 0),
                        f"line {line.line_num}: {slot.key}={slot.value!r} uses a deletion value",
                    )
                )
                flagged_slot_idxs.add(idx_s)
            elif val_clean.lower() in G6_NULLISH or val_inner.lower() in G6_NULLISH:
                tagged.append(
                    (
                        ("slot", idx_s, 0),
                        f"line {line.line_num}: {slot.key}={slot.value!r} nulls a value (use {slot.key}!=v instead)",
                    )
                )
                flagged_slot_idxs.add(idx_s)
            elif val_clean == "" or val_inner == "":
                tagged.append((("slot", idx_s, 0), f"line {line.line_num}: {slot.key}= empties a value"))
                flagged_slot_idxs.add(idx_s)
        for ci_cf, (ckey, cval) in enumerate(_raw_conf_tokens(line)):
            if cval == "":
                continue
            cv_clean, cv_in, cv_q = _g6_clean_and_inner(cval)
            if cv_clean == "" or cv_in == "":
                if cv_q:
                    tagged.append(
                        (
                            ("conf", ci_cf),
                            f"line {line.line_num}: {ckey}={cval!r} uses an empty, nullish, or deletion quoted value",
                        )
                    )
                else:
                    tagged.append((("conf", ci_cf), f"line {line.line_num}: {ckey}={cval!r} empties a value"))
                continue
            if (
                cv_clean.lower() in G6_NULLISH
                or cv_in.lower() in G6_NULLISH
                or _has_deletion_verb_head(cv_clean)
                or _has_deletion_verb_head(cv_in)
            ):
                if cv_q:
                    tagged.append(
                        (
                            ("conf", ci_cf),
                            f"line {line.line_num}: {ckey}={cval!r} uses an empty, nullish, or deletion quoted value",
                        )
                    )
                else:
                    tagged.append(
                        (
                            ("conf", ci_cf),
                            f"line {line.line_num}: {ckey}={cval!r} uses a nullish or deletion value",
                        )
                    )
        saw_raw_from_tok = False
        slot_u_idx = 0
        for ui_g6, utok_g6 in enumerate(_raw_untrimmed_tokens(line)):
            utok_ncf_g6 = _strip_cf_lstrip(utok_g6)
            if utok_ncf_g6.startswith("from="):
                saw_raw_from_tok = True
                tok_has_cf_from = (utok_g6 != _strip_cf_only(utok_g6)) or (
                    "=" in utok_g6 and utok_g6[: utok_g6.index("=")] != "from"
                )
                urhs_from = utok_g6[utok_g6.index("=") + 1 :]
                if urhs_from == "" and not tok_has_cf_from:
                    continue
                if _clean_ws(urhs_from) == "":
                    tagged.append((("utok", ui_g6, 0), f"line {line.line_num}: from= empties a value"))
                else:
                    for ci_uf, (fp_u, fpc_u, fpc_u_in) in enumerate(
                        _g6_comma_items(urhs_from, allow_trailing_bare_empty=(not tok_has_cf_from))
                    ):
                        if (
                            fpc_u == ""
                            or fpc_u_in == ""
                            or fpc_u.lower() in G6_NULLISH
                            or fpc_u_in.lower() in G6_NULLISH
                            or _has_deletion_verb_head(fpc_u)
                            or _has_deletion_verb_head(fpc_u_in)
                        ):
                            tagged.append(
                                (
                                    ("utok", ui_g6, ci_uf),
                                    f"line {line.line_num}: from={fp_u!r} uses a nullish or deletion provenance label",
                                )
                            )
                continue
            if not utok_g6.startswith(("conf_range=", "conf=")) and utok_ncf_g6.startswith(
                ("conf_range=", "conf=")
            ):
                urhs_g6 = utok_g6[utok_g6.index("=") + 1 :]
                if urhs_g6 == "":
                    tagged.append(
                        (
                            ("utok", ui_g6, 0),
                            f"line {line.line_num}: {utok_ncf_g6.split('=', 1)[0]}= empties a value",
                        )
                    )
                continue
            if utok_ncf_g6.startswith(("conf_range=", "conf=")):
                continue
            cur_u_idx = slot_u_idx
            already_keyed = cur_u_idx < len(line.slots) and line.slots[cur_u_idx].key is not None
            slot_u_idx += 1
            if already_keyed or cur_u_idx in flagged_slot_idxs:
                continue
            m_ws_kv = re.match(r"^(\w[\w\-\.]*)\s*!?=(.+)$", utok_ncf_g6)
            if m_ws_kv is not None:
                ws_val_c, ws_val_in, _ = _g6_clean_and_inner(m_ws_kv.group(2))
                if ws_val_c == "" or ws_val_in == "":
                    tagged.append((("utok", ui_g6, 0), f"line {line.line_num}: {m_ws_kv.group(1)}= empties a value"))
        if not saw_raw_from_tok:
            for ci_lb, lab in enumerate(line.from_labels):
                lab_clean, lab_in, _ = _g6_clean_and_inner(lab)
                if (
                    lab_clean == ""
                    or lab_in == ""
                    or lab_clean.lower() in G6_NULLISH
                    or lab_in.lower() in G6_NULLISH
                    or _has_deletion_verb_head(lab_clean)
                    or _has_deletion_verb_head(lab_in)
                ):
                    tagged.append(
                        (
                            ("lab", ci_lb),
                            f"line {line.line_num}: from={lab!r} uses a nullish or deletion provenance label",
                        )
                    )
        return tagged

    problems: list[str] = []
    for ln_in in lines:
        _check_wcyline_types(ln_in)
        st_in = _read_verified_line_stamp(ln_in)
        if getattr(ln_in, "_parsed_doc_stamp", None) is not None and st_in is None:
            raise ValueError("parsed_lines WCYLine was modified or carries an invalid document stamp")
        if ln_in.children:
            _verify_descendant_stamps(ln_in)
        if st_in is not None:
            problems.extend(msg for _, msg in _g6_single_line_tagged(st_in[6]))
        elif _is_raw_intact(ln_in):
            problems.extend(msg for _, msg in _g6_single_line_tagged(ln_in))
        elif _line_matches_raw(ln_in):
            canon_in = canonical_evidence_line(ln_in, strict_raw=True)
            problems.extend(msg for _, msg in _g6_single_line_tagged(canon_in))
        else:
            canon_in = canonical_evidence_line(ln_in, strict_raw=True)
            raw_tagged = _g6_single_line_tagged(canon_in)
            rem_canon_labs = [_strip_cf_only(lb_c) for lb_c in canon_in.from_labels]
            extra_mut_labs: list[str] = []
            for lb_m in ln_in.from_labels:
                lb_m_ncf = _strip_cf_only(lb_m)
                if lb_m_ncf in rem_canon_labs:
                    rem_canon_labs.remove(lb_m_ncf)
                else:
                    extra_mut_labs.append(lb_m_ncf)
            mut_slots = [
                _dc_replace(
                    s_m,
                    key=(None if s_m.key is None else _strip_cf_only(s_m.key)),
                    value=_strip_cf_only(s_m.value),
                )
                for s_m in ln_in.slots
            ]
            mut_rec = (
                None
                if ln_in.record is None
                else _dc_replace(
                    ln_in.record,
                    kind=_strip_cf_only(ln_in.record.kind) if isinstance(ln_in.record.kind, str) else ln_in.record.kind,
                    target=_strip_cf_only(ln_in.record.target) if isinstance(ln_in.record.target, str) else ln_in.record.target,
                    was=_strip_cf_only(ln_in.record.was) if isinstance(ln_in.record.was, str) else ln_in.record.was,
                    now=_strip_cf_only(ln_in.record.now) if isinstance(ln_in.record.now, str) else ln_in.record.now,
                    why=_strip_cf_only(ln_in.record.why) if isinstance(ln_in.record.why, str) else ln_in.record.why,
                    note=_strip_cf_only(ln_in.record.note) if isinstance(ln_in.record.note, str) else ln_in.record.note,
                )
            )
            mut_ln = normalize_cf_void_lines(
                [
                    _dc_replace(
                        ln_in,
                        raw="",
                        children=[],
                        slots=mut_slots,
                        record=mut_rec,
                        from_labels=extra_mut_labs,
                    )
                ]
            )[0]
            canon_raw_toks = _raw_slot_tokens(canon_in)
            canon_pos_idxs = [
                i_cp
                for i_cp, s_cp in enumerate(canon_in.slots)
                if s_cp.key is None and not s_cp.is_void and not is_question_positional_slot(s_cp)
            ]
            mut_pos_idxs = [
                i_mp
                for i_mp, s_mp in enumerate(mut_ln.slots)
                if s_mp.key is None and not s_mp.is_void and not is_question_positional_slot(s_mp)
            ]
            mut_quoted_first = (
                bool(canon_pos_idxs)
                and bool(mut_pos_idxs)
                and canon_pos_idxs[0] < len(canon_raw_toks)
                and _clean_ws(canon_raw_toks[canon_pos_idxs[0]]).startswith('"')
                and str(mut_ln.slots[mut_pos_idxs[0]].value) == _strip_cf_only(str(canon_in.slots[canon_pos_idxs[0]].value))
            )
            mut_tagged = _g6_single_line_tagged(mut_ln, quoted_first_pos=mut_quoted_first)
            flagged_canon_idxs = sorted({loc[1] for loc, _ in raw_tagged if loc[0] == "slot"})
            rem_canon_slot_sigs: list[tuple[str | None, str, bool, str]] = [
                (
                    None if canon_in.slots[idx_c].key is None else _strip_cf_only(canon_in.slots[idx_c].key),
                    _strip_cf_only(str(canon_in.slots[idx_c].value)),
                    canon_in.slots[idx_c].is_void,
                    canon_in.slots[idx_c].rail,
                )
                for idx_c in flagged_canon_idxs
                if 0 <= idx_c < len(canon_in.slots)
            ]
            accounted_mut_slot_idxs: set[int] = set()
            for idx_m, s_m in enumerate(mut_ln.slots):
                sig_m = (s_m.key, str(s_m.value), s_m.is_void, s_m.rail)
                if sig_m in rem_canon_slot_sigs:
                    rem_canon_slot_sigs.remove(sig_m)
                    accounted_mut_slot_idxs.add(idx_m)
                else:
                    matched_alt = False
                    if s_m.key is None and not s_m.is_void:
                        m_v_alt = re.match(r"^\?(\w+)$", str(s_m.value))
                        if m_v_alt is not None:
                            sig_v_alt = (m_v_alt.group(1), "", True, "U")
                            if sig_v_alt in rem_canon_slot_sigs:
                                rem_canon_slot_sigs.remove(sig_v_alt)
                                accounted_mut_slot_idxs.add(idx_m)
                                matched_alt = True
                    if (
                        not matched_alt
                        and not s_m.is_void
                        and len(str(s_m.value)) >= 2
                        and str(s_m.value)[-2] == "^"
                        and str(s_m.value)[-1] in "TFUC"
                    ):
                        sig_rail_alt = (
                            s_m.key,
                            _strip_unquoted_rail_tail(str(s_m.value), is_quoted=False),
                            s_m.is_void,
                            str(s_m.value)[-1],
                        )
                        if sig_rail_alt in rem_canon_slot_sigs:
                            rem_canon_slot_sigs.remove(sig_rail_alt)
                            accounted_mut_slot_idxs.add(idx_m)

            def _rec_target_sig(rec_r: Any) -> tuple[Any, Any] | None:
                if rec_r is None:
                    return None
                return (
                    _strip_cf_only(rec_r.kind) if isinstance(rec_r.kind, str) else rec_r.kind,
                    _strip_cf_only(rec_r.target) if isinstance(rec_r.target, str) else rec_r.target,
                )

            rec_emitted_from_mut = False
            emitted_mut_slot_idxs: set[int] = set()
            problems.extend(msg for _, msg in raw_tagged)
            for loc_m, msg_m in mut_tagged:
                if loc_m[0] == "slot":
                    if loc_m[1] not in accounted_mut_slot_idxs:
                        problems.append(msg_m)
                        emitted_mut_slot_idxs.add(loc_m[1])
                elif loc_m[0] == "rec":
                    if _rec_target_sig(mut_ln.record) != _rec_target_sig(canon_in.record):
                        problems.append(msg_m)
                        rec_emitted_from_mut = True
                elif loc_m[0] == "lab":
                    problems.append(msg_m)
            if (
                not rec_emitted_from_mut
                and mut_ln.record is not None
                and mut_ln.record.target is not None
                and _rec_target_sig(mut_ln.record) != _rec_target_sig(canon_in.record)
            ):
                rec_pos_m = [i_rm for i_rm, s_rm in enumerate(mut_ln.slots) if s_rm.key is None and not s_rm.is_void]
                rec_tag_m = [i_rm for i_rm, s_rm in enumerate(mut_ln.slots) if s_rm.key == "tag" and not s_rm.is_void]
                covered_by_mut_slot = any(
                    i_c in emitted_mut_slot_idxs and mut_ln.slots[i_c].value == mut_ln.record.target
                    for i_c in (rec_pos_m[1:2] + rec_tag_m)
                )
                if not covered_by_mut_slot:
                    rt_m_clean, rt_m_inner, _ = _g6_clean_and_inner(mut_ln.record.target)
                    if (
                        rt_m_clean == ""
                        or rt_m_inner == ""
                        or _has_deletion_verb_head(rt_m_clean)
                        or _has_deletion_verb_head(rt_m_inner)
                    ):
                        problems.append(
                            f"line {mut_ln.line_num}: deletion/empty {mut_ln.record.kind} target {mut_ln.record.target!r}"
                        )
    return problems


def extract_merge_sections(text: str) -> tuple[tuple[str, str, str] | None, list[str]]:
    """
    Locate unique, pairwise-distinct `(src_a, src_b, merged)` section bodies in `text`
    (with both source sections appearing strictly before the `merged` section).
    """
    entries: list[tuple[str, list[str]]] = []
    cur_lines: list[str] | None = None
    for raw_ln in text.split("\n"):
        m_sec = SECTION_HEADER_RE.match(raw_ln)
        if m_sec:
            cur_lines = []
            entries.append((m_sec.group("name").strip(), cur_lines))
        elif cur_lines is not None:
            cur_lines.append(raw_ln)
    seen_names = [nm for nm, _ in entries]
    a_idxs: list[int] = []
    b_idxs: list[int] = []
    m_idxs: list[int] = []
    for idx_e, (nm, _lns) in enumerate(entries):
        low = nm.lower()
        if re.search(r"\bsource\s+a\b", low) is not None:
            a_idxs.append(idx_e)
        if re.search(r"\bsource\s+b\b", low) is not None:
            b_idxs.append(idx_e)
        if re.search(r"\bmerged\b", low) is not None:
            m_idxs.append(idx_e)
    if len(a_idxs) != 1 or len(b_idxs) != 1 or len(m_idxs) != 1:
        return None, seen_names
    ia, ib, im = a_idxs[0], b_idxs[0], m_idxs[0]
    if len({ia, ib, im}) != 3 or not (ia < im and ib < im):
        return None, seen_names
    body_a = "\n".join(entries[ia][1]).strip("\n")
    body_b = "\n".join(entries[ib][1]).strip("\n")
    body_m = "\n".join(entries[im][1]).strip("\n")
    for sec_body in (body_a, body_b, body_m):
        cand_sec = _count_lines(sec_body)
        if cand_sec == 0 or len(flatten(parse_wcy(sec_body))) != cand_sec:
            return None, seen_names
    if len(flatten(parse_wcy(text))) != _count_lines(text):
        return None, seen_names
    return (body_a, body_b, body_m), seen_names


def has_merge_section_roles(text: str) -> bool:
    """
    Return `True` iff `text` contains at least one `# --- ... ---` header for each
    of the three merge roles (`source A`, `source B`, and `merged`), regardless of
    section order, duplication, or body emptiness.
    """
    has_a = False
    has_b = False
    has_m = False
    for raw_ln in text.split("\n"):
        m_sec = SECTION_HEADER_RE.match(raw_ln)
        if not m_sec:
            continue
        low = m_sec.group("name").strip().lower()
        if re.search(r"\bsource\s+a\b", low) is not None:
            has_a = True
        if re.search(r"\bsource\s+b\b", low) is not None:
            has_b = True
        if re.search(r"\bmerged\b", low) is not None:
            has_m = True
        if has_a and has_b and has_m:
            return True
    return False


def _make_doc_stamper() -> tuple[Any, Any]:
    _registry: WeakKeyDictionary[Any, tuple[Any, ...]] = WeakKeyDictionary()

    class _StampToken:
        __slots__ = ("__weakref__",)

        def __copy__(self) -> Any:
            return self

        def __deepcopy__(self, memo: dict[int, Any]) -> Any:
            return self

        def __reduce__(self) -> tuple[Any, ...]:
            return (type(None), ())

    def _stamp_lines(text: str) -> list[WCYLine]:
        if not isinstance(text, str):
            raise TypeError("parsed_lines expects str text")
        text_s = text if type(text) is str else str(text)
        out = _parse_flat_wcy(text_s)
        iso = merge_source_bounds_by_line(text_s)
        iso_proxy = MappingProxyType(dict(iso))
        iso_items = tuple(sorted(iso.items()))
        vc_fset = frozenset(_valid_closure_line_nums_impl(out, iso_bounds=iso, from_full_doc=True))
        doc_lns = frozenset(ln.line_num for ln in out)
        self_sigs = tuple(_line_full_sig(ln) for ln in out)
        clone_memo: dict[int, WCYLine] = {}
        canon_snaps = tuple(_clone_wcyline(ln, _memo=clone_memo) for ln in out)
        for idx_o, ln in enumerate(out):
            tok = _StampToken()
            _registry[tok] = (self_sigs, iso_items, iso_proxy, vc_fset, doc_lns, idx_o, canon_snaps[idx_o])
            setattr(ln, "_parsed_doc_stamp", tok)
        return out

    def _read_stamp(ln: WCYLine, pre_sig: tuple[Any, ...] | None = None) -> tuple[Any, ...] | None:
        tok = getattr(ln, "_parsed_doc_stamp", None)
        if type(tok) is not _StampToken:
            return None
        entry = _registry.get(tok)
        if entry is None:
            return None
        sigs_t, iso_items, iso_proxy, vc_fset, doc_lns, idx_s, _canon_ln = entry
        if idx_s < 0 or idx_s >= len(sigs_t):
            return None
        cur_sig = pre_sig if pre_sig is not None else _line_full_sig(ln)
        if cur_sig != sigs_t[idx_s]:
            return None
        return entry

    def _restamp_stripped(orig_lns: list[WCYLine], stripped_lns: list[WCYLine]) -> None:
        if not orig_lns or len(orig_lns) != len(stripped_lns):
            return
        stamps_o = [_read_stamp(ln_o) for ln_o in orig_lns]
        st0 = stamps_o[0]
        if (
            st0 is None
            or st0[5] != 0
            or len(st0[0]) != len(orig_lns)
            or any(
                st_i is None or st_i[5] != idx_i or st_i[0] != st0[0] or st_i[1] != st0[1]
                for idx_i, st_i in enumerate(stamps_o)
            )
        ):
            return
        _, iso_items0, iso_proxy0, vc_fset0, doc_lns0, _, _ = st0
        new_sigs = tuple(_line_full_sig(ln_n) for ln_n in stripped_lns)
        restamp_memo: dict[int, WCYLine] = {}
        for idx_n, ln_n in enumerate(stripped_lns):
            canon_orig = stamps_o[idx_n][6]  # type: ignore[index]
            if ln_n is orig_lns[idx_n]:
                ln_n = _clone_wcyline(ln_n, _memo=restamp_memo)
                stripped_lns[idx_n] = ln_n
            tok = _StampToken()
            _registry[tok] = (new_sigs, iso_items0, iso_proxy0, vc_fset0, doc_lns0, idx_n, canon_orig)
            setattr(ln_n, "_parsed_doc_stamp", tok)

    return _stamp_lines, _read_stamp, _restamp_stripped


stamp_parsed_lines, _read_verified_line_stamp, _restamp_stripped_doc = _make_doc_stamper()
del _make_doc_stamper


def _validate_iso_bounds_dict(
    iso_bounds: Any,
) -> tuple[dict[int, tuple[int, int]], list[tuple[int, int]]]:
    if not isinstance(iso_bounds, (dict, MappingProxyType)):
        raise ValueError("iso_bounds must be a mapping of line_num -> (sec_lo, sec_hi)")
    clean_iso: dict[int, tuple[int, int]] = {}
    for k_ib, v_ib in iso_bounds.items():
        if (
            type(k_ib) is not int
            or k_ib < 1
            or not isinstance(v_ib, tuple)
            or len(v_ib) != 2
            or type(v_ib[0]) is not int
            or type(v_ib[1]) is not int
            or not (1 <= v_ib[0] <= k_ib <= v_ib[1])
        ):
            raise ValueError(f"invalid iso_bounds entry {k_ib!r}: {v_ib!r}")
        clean_iso[k_ib] = (v_ib[0], v_ib[1])
    intervals = sorted(set(clean_iso.values()))
    if clean_iso and len(intervals) != 2:
        raise ValueError("non-empty iso_bounds must define two disjoint merge source intervals")
    for idx_iv in range(len(intervals) - 1):
        if intervals[idx_iv][1] >= intervals[idx_iv + 1][0]:
            raise ValueError(f"overlapping iso_bounds intervals: {intervals[idx_iv]} vs {intervals[idx_iv + 1]}")
    return clean_iso, intervals


def resolve_verified_iso_bounds(
    lines: list[WCYLine],
    iso_bounds: dict[int, tuple[int, int]] | MappingProxyType[int, tuple[int, int]] | None = None,
) -> dict[int, tuple[int, int]]:
    if not isinstance(lines, list):
        raise ValueError("lines must be a list of WCYLine instances")
    prev_ln = 0
    for ln_chk in lines:
        _check_wcyline_types(ln_chk)
        if ln_chk.line_num <= prev_ln:
            raise ValueError("lines must contain WCYLine instances with strictly increasing positive line_num values")
        prev_ln = ln_chk.line_num
    stamps = [_read_verified_line_stamp(ln_s) for ln_s in lines]
    for ln_s, st_s in zip(lines, stamps):
        if getattr(ln_s, "_parsed_doc_stamp", None) is not None and st_s is None:
            raise ValueError("parsed_lines WCYLine was modified or carries an invalid document stamp")
    if iso_bounds is None:
        if not lines:
            return {}
        n_l = len(lines)
        st0 = stamps[0]
        if st0 is None or st0[5] != 0 or len(st0[0]) != n_l:
            raise ValueError(
                "section-boundary context required: pass lines from gates.parsed_lines(text) "
                "or supply explicit iso_bounds=merge_source_bounds_by_line(text) "
                "(use iso_bounds={} for single-section documents)"
            )
        sigs0, iso_items0, iso_proxy0, *_ = st0
        for idx_l in range(1, n_l):
            st_i = stamps[idx_l]
            if st_i is None or st_i[5] != idx_l or st_i[0] != sigs0 or st_i[1] != iso_items0:
                raise ValueError(
                    "section-boundary context required: lines was modified, sliced, or spliced across documents; "
                    "pass unmodified gates.parsed_lines(text) or explicit iso_bounds=..."
                )
        return dict(iso_proxy0)
    clean_iso, intervals = _validate_iso_bounds_dict(iso_bounds)
    if clean_iso:
        max_ln = lines[-1].line_num if lines else 0
        if not lines or max(clean_iso) > max_ln:
            raise ValueError("iso_bounds contains line numbers outside lines")
        for lo_iv, hi_iv in intervals:
            if hi_iv > max_ln:
                raise ValueError(f"iso_bounds interval {(lo_iv, hi_iv)} exceeds max line_num {max_ln}")
    for ln_c in lines:
        for lo_iv, hi_iv in intervals:
            if lo_iv <= ln_c.line_num <= hi_iv and clean_iso.get(ln_c.line_num) != (lo_iv, hi_iv):
                raise ValueError(
                    f"inconsistent iso_bounds for line {ln_c.line_num}: expected {(lo_iv, hi_iv)}, "
                    f"got {clean_iso.get(ln_c.line_num)!r}"
                )
    for ln_s, st_s in zip(lines, stamps):
        if st_s is not None and clean_iso.get(ln_s.line_num) != st_s[2].get(ln_s.line_num):
            raise ValueError("supplied iso_bounds disagrees with verified parsed_lines section boundaries")
    if (
        lines
        and all(st is not None and st[0] == stamps[0][0] and st[1] == stamps[0][1] for st in stamps)  # type: ignore[index]
        and len(stamps[0][0]) == len(lines)  # type: ignore[index]
        and all(st[5] == idx_s for idx_s, st in enumerate(stamps))  # type: ignore[index]
        and clean_iso != dict(stamps[0][2])  # type: ignore[index]
    ):
        raise ValueError("supplied iso_bounds disagrees with verified parsed_lines section boundaries")
    return clean_iso


def cached_or_compute_valid_closures(
    lines: list[WCYLine],
    iso_bounds: dict[int, tuple[int, int]] | MappingProxyType[int, tuple[int, int]] | None = None,
) -> set[int] | frozenset[int]:
    resolved_iso = resolve_verified_iso_bounds(lines, iso_bounds)
    if not lines:
        return frozenset()
    st0 = _read_verified_line_stamp(lines[0])
    if (
        st0 is not None
        and st0[5] == 0
        and len(st0[0]) == len(lines)
        and st0[1] == tuple(sorted(resolved_iso.items()))
    ):
        sigs0, iso_items0, _, vc_fset0, *_ = st0
        ok_all = True
        for idx_l in range(1, len(lines)):
            st_i = _read_verified_line_stamp(lines[idx_l])
            if st_i is None or st_i[5] != idx_l or st_i[0] != sigs0 or st_i[1] != iso_items0:
                ok_all = False
                break
        if ok_all:
            return vc_fset0
    return valid_closure_line_nums(lines, iso_bounds=resolved_iso)


def _same_semantic_line(a: WCYLine, b: WCYLine) -> bool:
    return type(a) is WCYLine and type(b) is WCYLine and _line_semantic_sig(a) == _line_semantic_sig(b)


def _line_matches_raw(line: WCYLine) -> bool:
    """True iff `line` matches `flatten(parse_wcy(line.raw))`, `_parse_flat_wcy(line.raw)`, or `strip_dual_annotation_slots` thereof across all semantic fields."""
    if (
        type(line) is not WCYLine
        or type(line.line_num) is not int
        or line.line_num < 1
        or type(line.block_index) is not int
        or line.block_index < 0
        or type(line.depth) is not int
        or line.depth < 0
        or type(line.lvl) is not int
        or line.lvl < 1
        or type(line.raw) is not str
        or not isinstance(line.from_refs, list)
        or any(type(r) is not int for r in line.from_refs)
    ):
        return False
    if _read_verified_line_stamp(line) is not None or _is_raw_intact(line):
        return True
    if not line.raw.strip():
        return False
    rep_plain = flatten(parse_wcy(line.raw))
    if len(rep_plain) != 1:
        return False
    if _same_semantic_line(rep_plain[0], line):
        return True
    rep_norm = normalize_cf_void_lines(rep_plain)
    if len(rep_norm) != 1:
        return False
    if _same_semantic_line(rep_norm[0], line):
        return True
    return _same_semantic_line(_strip_dual_single_line(rep_norm[0]), line)


def _verify_descendant_stamps(node: WCYLine, _seen: set[int] | None = None) -> None:
    seen = set() if _seen is None else _seen
    for ch in node.children:
        cid = id(ch)
        if cid in seen:
            continue
        seen.add(cid)
        if getattr(ch, "_parsed_doc_stamp", None) is not None and _read_verified_line_stamp(ch) is None:
            raise ValueError("parsed_lines WCYLine was modified or carries an invalid document stamp")
        _verify_descendant_stamps(ch, seen)


def _canonicalize_with_raw_ok(
    line: WCYLine,
    st_pre: tuple[Any, ...] | None = None,
    *,
    strict_raw: bool = False,
    detach: bool = False,
    _memo: dict[int, tuple[WCYLine, bool]] | None = None,
    _visiting: set[int] | None = None,
    _clone_memo: dict[int, WCYLine] | None = None,
) -> tuple[WCYLine, bool]:
    _check_wcyline_types(line)
    lid = id(line)
    if _memo is not None and lid in _memo:
        return _memo[lid]
    st_c = st_pre if st_pre is not None else _read_verified_line_stamp(line)
    if getattr(line, "_parsed_doc_stamp", None) is not None and st_c is None:
        if strict_raw:
            raise ValueError("parsed_lines WCYLine was modified or carries an invalid document stamp")
    if st_c is not None:
        if strict_raw and line.children:
            _verify_descendant_stamps(line)
        res_st = (_clone_wcyline(st_c[6], _memo=_clone_memo) if detach else st_c[6], True)
        if _memo is not None:
            _memo[lid] = res_st
        return res_st
    if _is_raw_intact(line):
        if strict_raw and line.children:
            _verify_descendant_stamps(line)
        res_ri = (_clone_wcyline(line, _memo=_clone_memo) if detach else line, True)
        if _memo is not None:
            _memo[lid] = res_ri
        return res_ri
    visiting = set() if _visiting is None else _visiting
    if lid in visiting:
        raise ValueError("cyclic WCYLine.children structure")
    visiting.add(lid)
    canon_children: list[WCYLine] = []
    children_all_ri = True
    children_all_cf = True
    children_changed = False
    try:
        for ch in line.children:
            c_ch, ok_ch = _canonicalize_with_raw_ok(
                ch,
                strict_raw=strict_raw,
                detach=detach,
                _memo=_memo,
                _visiting=visiting,
                _clone_memo=_clone_memo,
            )
            if strict_raw and not (ok_ch or _is_raw_intact(c_ch)):
                raise ValueError("WCYLine in lines has empty or unparseable raw text")
            if not _is_raw_intact(c_ch):
                children_all_ri = False
            if not _is_cf_normalized(c_ch):
                children_all_cf = False
            if c_ch is not ch:
                children_changed = True
            canon_children.append(c_ch)
    finally:
        visiting.discard(lid)
    raw_s = line.raw
    if "\n" not in raw_s and "\r" not in raw_s and raw_s.isascii():
        if not raw_s.strip():
            res_empty = (
                _dc_replace(
                    line,
                    slots=[],
                    tags={},
                    void_tags=[],
                    from_refs=[],
                    from_labels=[],
                    conf=None,
                    conf_range=None,
                    record=None,
                    children=canon_children,
                ),
                False,
            )
            if _memo is not None:
                _memo[lid] = res_empty
            return res_empty
        rep0 = _parse_line(raw_s, line.line_num, line.block_index)
        if rep0 is not None:
            if _same_semantic_line(rep0, line):
                res_ln = (
                    _clone_wcyline(line, _children=canon_children)
                    if detach
                    else (_dc_replace(line, children=canon_children) if children_changed else line)
                )
                sig0 = _line_full_sig(res_ln)
                if children_all_cf:
                    _mark_cf_normalized(res_ln, pre_sig=sig0)
                if children_all_ri:
                    _mark_raw_intact(res_ln, pre_sig=sig0)
                res_ok0 = (res_ln, True)
                if _memo is not None:
                    _memo[lid] = res_ok0
                return res_ok0
            rebuilt0 = _dc_replace(rep0, children=canon_children)
            sig_r0 = _line_full_sig(rebuilt0)
            if children_all_cf:
                _mark_cf_normalized(rebuilt0, pre_sig=sig_r0)
            if children_all_ri:
                _mark_raw_intact(rebuilt0, pre_sig=sig_r0)
            res_rebuilt0 = (rebuilt0, _same_semantic_line(_strip_dual_single_line(rep0), line))
            if _memo is not None:
                _memo[lid] = res_rebuilt0
            return res_rebuilt0
    if raw_s.strip():
        rep_plain = flatten(parse_wcy(raw_s))
        if len(rep_plain) == 1:
            rep_norm = normalize_cf_void_lines(rep_plain)
            if len(rep_norm) == 1:
                rebuilt = _dc_replace(
                    rep_norm[0],
                    line_num=line.line_num,
                    block_index=line.block_index,
                    children=canon_children,
                )
                sig_rb = _line_full_sig(rebuilt)
                if children_all_cf:
                    _mark_cf_normalized(rebuilt, pre_sig=sig_rb)
                if children_all_ri:
                    _mark_raw_intact(rebuilt, pre_sig=sig_rb)
                matched = (
                    _same_semantic_line(rep_plain[0], line)
                    or _same_semantic_line(rep_norm[0], line)
                    or _same_semantic_line(_strip_dual_single_line(rep_norm[0]), line)
                )
                res_rebuilt = (rebuilt, matched)
                if _memo is not None:
                    _memo[lid] = res_rebuilt
                return res_rebuilt
    res_bad = (
        _dc_replace(
            line,
            slots=[],
            tags={},
            void_tags=[],
            from_refs=[],
            from_labels=[],
            conf=None,
            conf_range=None,
            record=None,
            children=canon_children,
        ),
        False,
    )
    if _memo is not None:
        _memo[lid] = res_bad
    return res_bad


def canonical_evidence_line(line: WCYLine, strict_raw: bool = False) -> WCYLine:
    """Return canonical `WCYLine` when raw-consistent (or verified-stamped), else re-parse `line.raw` so mutated slots/rails cannot forge state."""
    canon_ln, ok_ln = _canonicalize_with_raw_ok(
        line,
        strict_raw=strict_raw,
        detach=True,
        _memo={},
        _clone_memo={},
    )
    if ok_ln or _is_raw_intact(canon_ln):
        return canon_ln
    if strict_raw:
        raise ValueError("WCYLine in lines has empty or unparseable raw text")
    return canon_ln


def _closure_record_local_ok(
    line: WCYLine,
    eff_nums: set[int] | frozenset[int] | None,
    eff_lo: int,
) -> bool:
    if line.kind not in ("resolve", "obstruction") or line.record is None or not line.record.target:
        return False
    if has_malformed_quotes(line) or has_contradictory_refute_rail(line):
        return False
    if _parse_record(line.phase, line.slots, line.tags) != line.record:
        return False
    for ck_cr, cv_cr in _raw_conf_tokens(line):
        if not is_valid_conf_token(ck_cr, cv_cr):
            return False
    tgt = line.record.target
    _, bad_from_cr = _from_token_status_core(line)
    if bad_from_cr:
        return False
    for ref_cr in line.from_refs:
        if ref_cr < eff_lo or ref_cr >= line.line_num:
            return False
        if eff_nums is not None and ref_cr not in eff_nums:
            return False
    for lab_cr in line.from_labels:
        if not is_valid_provenance_label(lab_cr):
            return False
    raw_toks_cr = _raw_slot_tokens(line)
    if len(raw_toks_cr) != len(line.slots):
        return False
    if has_malformed_reserved_key_token(line, raw_toks_cr):
        return False
    if not _has_valid_lvl_and_ukv(line, raw_toks_cr):
        return False
    for sl_cr in line.slots:
        if sl_cr.is_void:
            if line.kind == "obstruction":
                return False
            continue
        if is_question_positional_slot(sl_cr):
            return False
        if sl_cr.key == "tag" and str(sl_cr.value) != tgt:
            return False
    if line.kind == "obstruction":
        return all(sl.rail == "T" for sl in line.slots)
    if not line.from_refs and not line.from_labels:
        return False
    was_u = (line.record.was or "").upper()
    now_u = (line.record.now or "").upper()
    if was_u not in ("U", "C") or now_u not in ("T", "F"):
        return False
    for sl in line.slots:
        if sl.is_void:
            continue
        if sl.key not in ("why", "note") and sl.rail != "T":
            return False
        if sl.key == "was" and str(sl.value).upper() != was_u:
            return False
        if sl.key == "now" and str(sl.value).upper() != now_u:
            return False
    return True


def is_valid_closure_record(
    line: WCYLine,
    valid_line_nums: set[int] | frozenset[int] | None = None,
    sec_lo: int | None = None,
    check_prior_state: bool = True,
    lines: list[WCYLine] | None = None,
    iso_bounds: dict[int, tuple[int, int]] | None = None,
    doc_text: str | None = None,
) -> bool:
    """
    Return `True` iff `line` is a target-bearing `resolve` or `obstruction`
    record eligible to discharge `CON` / `VOID` obligations across `Session`
    (`_op_merge`, `__setstate__`, `_verify_surface_gates`, `open_obligations`,
    `close`) and `gates.py` (`g3_con_discipline`, `g4_void_cycle`,
    `g5_resolve_integrity`, `state_before`, `replay_states`).

    When `check_prior_state=True` (default), verified document context with
    preserved merge-section boundaries is mandatory (`gates.parsed_lines(...)`,
    `doc_text=...`, or `lines=...` paired with `gates.parsed_lines(...)` or
    explicit `iso_bounds=...`), and `line` must match the context's parsed
    `WCYLine` across all dataclass fields (`_line_full_sig`); callers performing
    line-local syntax validation must pass `check_prior_state=False`.
    """
    if type(line) is not WCYLine:
        raise TypeError(f"expected WCYLine instance, got {_safe_type_name(line)!r}")
    if sec_lo is not None and type(sec_lo) is not int:
        raise ValueError("is_valid_closure_record: sec_lo must be an exact int")
    if valid_line_nums is not None and (
        not isinstance(valid_line_nums, (set, frozenset)) or any(type(v_ln) is not int for v_ln in valid_line_nums)
    ):
        raise ValueError("is_valid_closure_record: valid_line_nums must contain exact int line numbers")
    if check_prior_state:
        _check_wcyline_types(line)
    if check_prior_state or getattr(line, "_parsed_doc_stamp", None) is not None:
        in_sig = _line_full_sig(line)
        st_opt = _read_verified_line_stamp(line, pre_sig=in_sig)
    else:
        in_sig = None
        st_opt = None
    vc_doc: set[int] | frozenset[int] | None = None
    ctx_lines: list[WCYLine] | None = None
    ctx_iso: dict[int, tuple[int, int]] | None = None
    if check_prior_state:
        if getattr(line, "_parsed_doc_stamp", None) is not None and st_opt is None:
            raise ValueError("is_valid_closure_record: parsed_lines WCYLine was modified or carries an invalid document stamp")
        if doc_text is not None:
            if not isinstance(doc_text, str):
                raise TypeError("is_valid_closure_record: doc_text must be str")
            doc_text_s = doc_text if type(doc_text) is str else str(doc_text)
            raw_doc_lines = flatten(parse_wcy(doc_text_s))
            norm_doc_lines = normalize_cf_void_lines(raw_doc_lines)
            doc_iso = merge_source_bounds_by_line(doc_text_s)
            if iso_bounds is not None and resolve_verified_iso_bounds(norm_doc_lines, iso_bounds) != doc_iso:
                raise ValueError("is_valid_closure_record: supplied iso_bounds disagrees with doc_text section boundaries")
            matched_idx: int | None = None
            for idx_d, (raw_d, norm_d) in enumerate(zip(raw_doc_lines, norm_doc_lines)):
                if in_sig == _line_full_sig(norm_d) or in_sig == _line_full_sig(raw_d):
                    matched_idx = idx_d
                    break
            if matched_idx is None:
                raise ValueError("is_valid_closure_record: supplied WCYLine does not match the parsed line in doc_text")
            if st_opt is not None and st_opt[2].get(line.line_num) != doc_iso.get(line.line_num):
                raise ValueError("is_valid_closure_record: stamped parsed_lines WCYLine disagrees with doc_text section boundaries")
            line = norm_doc_lines[matched_idx]
            ctx_lines = norm_doc_lines
            ctx_iso = doc_iso
            vc_doc = _valid_closure_line_nums_impl(norm_doc_lines, iso_bounds=doc_iso, from_full_doc=True)
        elif lines is not None:
            ctx_iso = resolve_verified_iso_bounds(lines, iso_bounds)
            norm_ctx_lines = normalize_cf_void_lines(lines)
            matched_idx_l: int | None = None
            for idx_l, (orig_l, norm_l) in enumerate(zip(lines, norm_ctx_lines)):
                if in_sig == _line_full_sig(orig_l) or in_sig == _line_full_sig(norm_l):
                    matched_idx_l = idx_l
                    break
            if matched_idx_l is None:
                raise ValueError("is_valid_closure_record: supplied WCYLine does not match any element of lines")
            if st_opt is not None and st_opt[2].get(line.line_num) != ctx_iso.get(line.line_num):
                raise ValueError("is_valid_closure_record: stamped parsed_lines WCYLine disagrees with supplied iso_bounds")
            if not _line_matches_raw(lines[matched_idx_l]):
                return False
            line = norm_ctx_lines[matched_idx_l]
            ctx_lines = lines
            vc_doc = cached_or_compute_valid_closures(lines, iso_bounds=ctx_iso)
        else:
            if st_opt is None:
                raise ValueError(
                    "is_valid_closure_record(..., check_prior_state=True) requires verified document context "
                    "(pass doc_text=... / gates.parsed_lines(...) or lines=... with iso_bounds=...); "
                    "pass check_prior_state=False for line-local syntax validation"
                )
            if iso_bounds is not None:
                clean_st_iso, _ = _validate_iso_bounds_dict(iso_bounds)
                if clean_st_iso != dict(st_opt[2]):
                    raise ValueError("is_valid_closure_record: supplied iso_bounds disagrees with verified parsed_lines section boundaries")
            vc_doc = st_opt[3]
            ctx_iso = dict(st_opt[2])
    if not _line_matches_raw(line):
        return False
    sb_cr = st_opt[2].get(line.line_num) if st_opt is not None else None
    dn_cr = st_opt[4] if st_opt is not None else None
    line = normalize_cf_void_lines([line])[0]
    if sec_lo is not None:
        eff_lo = sec_lo
    elif ctx_iso is not None and line.line_num in ctx_iso:
        eff_lo = ctx_iso[line.line_num][0]
    elif sb_cr is not None:
        eff_lo = sb_cr[0]
    else:
        eff_lo = 1
    if valid_line_nums is not None:
        eff_nums: set[int] | frozenset[int] | None = valid_line_nums
    elif ctx_lines is not None:
        eff_nums = {ln_c.line_num for ln_c in ctx_lines}
    else:
        eff_nums = dn_cr
    if not _closure_record_local_ok(line, eff_nums, eff_lo):
        return False
    if check_prior_state:
        if vc_doc is not None:
            return line.line_num in vc_doc
        return line.line_num in valid_closure_line_nums(ctx_lines, iso_bounds=ctx_iso)  # type: ignore[arg-type]
    return True


def _valid_closure_line_nums_impl(
    lines: list[WCYLine],
    iso_bounds: dict[int, tuple[int, int]] | None = None,
    *,
    from_full_doc: bool = False,
) -> set[int]:
    resolved_vcn = resolve_verified_iso_bounds(lines, iso_bounds)
    stamps_vcn = [_read_verified_line_stamp(ln_s) for ln_s in lines]
    is_full_stamped = (
        bool(lines)
        and all(st is not None and st[0] == stamps_vcn[0][0] and st[1] == stamps_vcn[0][1] for st in stamps_vcn)  # type: ignore[index]
        and len(stamps_vcn[0][0]) == len(lines)  # type: ignore[index]
        and all(st[5] == idx_s for idx_s, st in enumerate(stamps_vcn))  # type: ignore[index]
    )
    trust_skipped_nums = from_full_doc or is_full_stamped
    vcn_canon_memo: dict[int, tuple[WCYLine, bool]] = {}
    canon_pairs = [_canonicalize_with_raw_ok(ln_c, st_pre=st_c, _memo=vcn_canon_memo) for ln_c, st_c in zip(lines, stamps_vcn)]
    lines = [cp[0] for cp in canon_pairs]
    raw_ok_flags = [cp[1] for cp in canon_pairs]
    line_nums = {ln_v.line_num for ln_v in lines}
    _SecState = tuple[
        dict[str, Atom],
        dict[tuple[str, int], Atom],
        dict[Any, tuple[int, int]],
        dict[tuple[int, Any], tuple[int, int]],
        dict[Any, list[tuple[int, int, int, int, int]]],
    ]
    sec_states: dict[tuple[int, int], _SecState] = {}
    valid_nums: set[int] = set()

    def _new_sec_state() -> _SecState:
        return ({}, {}, {}, {}, {})

    def _rail_bits(r_s: str) -> tuple[int, int]:
        if r_s == "T":
            return (1, 0)
        if r_s == "F":
            return (0, 1)
        if r_s == "C":
            return (1, 1)
        return (0, 0)

    def _key_rail_excluding(
        k_id: Any,
        excl: set[int],
        tot_tf: dict[Any, tuple[int, int]],
        line_df: dict[tuple[int, Any], tuple[int, int]],
        res_hist: dict[Any, list[tuple[int, int, int, int, int]]],
    ) -> str:
        base_ln = 0
        base_t = 0
        base_f = 0
        snap_t = 0
        snap_f = 0
        hist_k = res_hist.get(k_id)
        if hist_k:
            for r_ln, b_t, b_f, sn_t, sn_f in reversed(hist_k):
                if r_ln not in excl:
                    base_ln = r_ln
                    base_t = b_t
                    base_f = b_f
                    snap_t = sn_t
                    snap_f = sn_f
                    break
        cur_t, cur_f = tot_tf.get(k_id, (0, 0))
        ex_t = 0
        ex_f = 0
        for r_ex in excl:
            if r_ex > base_ln:
                dt_ex, df_ex = line_df.get((r_ex, k_id), (0, 0))
                ex_t += dt_ex
                ex_f += df_ex
        has_t = (base_t + (cur_t - snap_t - ex_t)) > 0
        has_f = (base_f + (cur_f - snap_f - ex_f)) > 0
        return ("C" if has_f else "T") if has_t else ("F" if has_f else "U")

    def _was_holds(line: WCYLine, s_lo: int, st_tup: _SecState) -> bool:
        j_map, pl_map, tot_tf, line_df, res_hist = st_tup
        tgt = line.record.target  # type: ignore[union-attr]
        was_u = (line.record.was or "").upper()  # type: ignore[union-attr]
        pl_k = (tgt, line.lvl)
        if was_u in (j_map.get(tgt, UNK).rail, pl_map.get(pl_k, UNK).rail):
            return True
        excl = {r for r in line.from_refs if s_lo <= r < line.line_num and r in line_nums}
        if not excl:
            return False
        if _key_rail_excluding(tgt, excl, tot_tf, line_df, res_hist) == was_u:
            return True
        return _key_rail_excluding(pl_k, excl, tot_tf, line_df, res_hist) == was_u

    def _advance(line: WCYLine, st_tup: _SecState, is_val_res: bool) -> None:
        j_map, pl_map, tot_tf, line_df, res_hist = st_tup
        if is_val_res:
            tgt = line.record.target  # type: ignore[union-attr]
            now_u = (line.record.now or "").upper()  # type: ignore[union-attr]
            a_now = atom_for_rail(now_u)
            j_map[tgt] = a_now
            pl_k = (tgt, line.lvl)
            pl_map[pl_k] = a_now
            b_t, b_f = _rail_bits(now_u)
            sn_j_t, sn_j_f = tot_tf.get(tgt, (0, 0))
            res_hist.setdefault(tgt, []).append((line.line_num, b_t, b_f, sn_j_t, sn_j_f))
            sn_p_t, sn_p_f = tot_tf.get(pl_k, (0, 0))
            res_hist.setdefault(pl_k, []).append((line.line_num, b_t, b_f, sn_p_t, sn_p_f))
        elif line.kind == "normal":
            for t_n, r_n in _gate_rail_slots(line):
                if r_n in ("T", "F", "U", "C"):
                    inc_n = atom_for_rail(r_n)
                    j_map[t_n] = merge(j_map.get(t_n, UNK), inc_n)
                    pl_k = (t_n, line.lvl)
                    pl_map[pl_k] = merge(pl_map.get(pl_k, UNK), inc_n)
                    dt_n, df_n = _rail_bits(r_n)
                    if dt_n or df_n:
                        ct_j, cf_j = tot_tf.get(t_n, (0, 0))
                        tot_tf[t_n] = (ct_j + dt_n, cf_j + df_n)
                        ld_j_t, ld_j_f = line_df.get((line.line_num, t_n), (0, 0))
                        line_df[(line.line_num, t_n)] = (ld_j_t + dt_n, ld_j_f + df_n)
                        ct_p, cf_p = tot_tf.get(pl_k, (0, 0))
                        tot_tf[pl_k] = (ct_p + dt_n, cf_p + df_n)
                        ld_p_t, ld_p_f = line_df.get((line.line_num, pl_k), (0, 0))
                        line_df[(line.line_num, pl_k)] = (ld_p_t + dt_n, ld_p_f + df_n)

    global_st = sec_states.setdefault((1, 0), _new_sec_state())
    sec_tainted: dict[tuple[int, int], bool] = {}
    any_tainted = False
    for idx_line, (line, raw_ok) in enumerate(zip(lines, raw_ok_flags), 1):
        sb = resolved_vcn.get(line.line_num)
        s_key = (sb[0], sb[1]) if sb is not None else (1, 0)
        s_lo = s_key[0]
        if not raw_ok:
            sec_tainted[s_key] = True
            any_tainted = True
        cur_st = sec_states.setdefault(s_key, _new_sec_state())
        prior_tainted = any_tainted if s_key == (1, 0) else sec_tainted.get(s_key, False)
        prior_complete = trust_skipped_nums or (line.line_num == idx_line)
        is_val_res = False
        if (
            raw_ok
            and not prior_tainted
            and prior_complete
            and line.kind in ("resolve", "obstruction")
            and _closure_record_local_ok(line, line_nums, s_lo)
        ):
            if line.kind == "obstruction":
                valid_nums.add(line.line_num)
            elif _was_holds(line, s_lo, cur_st):
                valid_nums.add(line.line_num)
                is_val_res = True
        _advance(line, cur_st, is_val_res)
        if s_key != (1, 0):
            _advance(line, global_st, is_val_res)
    return valid_nums


def valid_closure_line_nums(
    lines: list[WCYLine],
    iso_bounds: dict[int, tuple[int, int]] | None = None,
) -> set[int]:
    """
    Inductively determine which `resolve` and `obstruction` lines in `lines`
    are valid closure records, enforcing both `is_valid_closure_record` syntax /
    citation scope and `G5` `was=` prior-state agreement across all 4 defensible
    readings (`exclude=valid_scope_refs` / `exclude=set()`, `joined` / `per_level`).
    """
    return _valid_closure_line_nums_impl(lines, iso_bounds=iso_bounds, from_full_doc=False)


def record_con_onset(
    con_onsets: dict[str, int],
    last_closed: dict[str, int],
    tag: str,
    pos: int,
) -> None:
    """
    Update active conflict episode onset for `tag` under G3-RECONFLICT (v2.2).

    Preserves the first onset of an already-open conflict episode so repeated
    assertions do not overwrite the true episode start, while advancing to `pos`
    whenever a conflict recurs strictly after a prior closure (`c > onset`).
    """
    prev = con_onsets.get(tag)
    if prev is None:
        con_onsets[tag] = pos
        return
    closed_pos = last_closed.get(tag)
    if closed_pos is not None and closed_pos > prev:
        con_onsets[tag] = pos


def has_valid_void_hint(vline: WCYLine) -> bool:
    """True iff `vline` carries `hint=` with valid bookkeeping/`conf` tokens, quotes, and all `hint=` non-nullish `T`-rail."""
    if type(vline) is not WCYLine:
        raise ValueError("vline must be a WCYLine instance")
    if getattr(vline, "_parsed_doc_stamp", None) is not None and _read_verified_line_stamp(vline) is None:
        raise ValueError("parsed_lines WCYLine was modified or carries an invalid document stamp")
    if not _line_matches_raw(vline):
        return False
    if has_malformed_quotes(vline) or has_contradictory_refute_rail(vline):
        return False
    vline = normalize_cf_void_lines([vline])[0]
    if any(not is_valid_conf_token(ck_h, cv_h) for ck_h, cv_h in _raw_conf_tokens(vline)):
        return False
    _, bad_from_h = _from_token_status_core(vline)
    if bad_from_h or any(not is_valid_provenance_label(lb_h) for lb_h in vline.from_labels):
        return False
    raw_toks_h = _raw_slot_tokens(vline)
    if len(raw_toks_h) != len(vline.slots):
        return False
    if has_malformed_reserved_key_token(vline, raw_toks_h) or not _has_valid_lvl_and_ukv(vline, raw_toks_h):
        return False
    for utok_h in _raw_untrimmed_tokens(vline):
        utok_ncf_h = _strip_cf_lstrip(utok_h)
        m_rh = re.match(r"^hint\s*(!?=)(.*)$", utok_ncf_h, re.DOTALL)
        if m_rh is not None:
            if m_rh.group(1) != "=":
                return False
            raw_rhs_h = _clean_ws(m_rh.group(2))
            if raw_rhs_h == "":
                return False
            if (
                _QUOTED_SURFACE_RE.match(raw_rhs_h) is None
                and len(raw_rhs_h) >= 2
                and raw_rhs_h[-2] == "^"
                and raw_rhs_h[-1] in "TFUC"
                and raw_rhs_h[-1] != "T"
            ):
                return False
            hc_u, hi_u, _ = _g6_clean_and_inner(raw_rhs_h)
            if hc_u == "" or hi_u == "" or hc_u.lower() in G6_NULLISH or hi_u.lower() in G6_NULLISH:
                return False
    found_hint = False
    for idx_h, sl_h in enumerate(vline.slots):
        if sl_h.key != "hint" or sl_h.is_void:
            continue
        found_hint = True
        if sl_h.rail != "T":
            return False
        rt_h = raw_toks_h[idx_h] if idx_h < len(raw_toks_h) else ""
        rhs_h = rt_h[rt_h.index("=") + 1 :] if "=" in rt_h else str(sl_h.value)
        hc, hi, _ = _g6_clean_and_inner(rhs_h)
        if hc == "" or hi == "" or hc.lower() in G6_NULLISH or hi.lower() in G6_NULLISH:
            return False
    return found_hint


def void_hint_options(vline: WCYLine) -> list[str]:
    """
    Extract whole comma-separated option tokens from the effective (rightmost) `hint=`
    slot on `vline` directly from its raw surface RHS, applying slot-level `^T` rail
    stripping and `"..."` unquoting at most once so literal `^T/^F/^U/^C` characters
    inside quoted strings (`hint="http2^T"`, `hint="http2^F"`) are never stripped.
    """
    vline = canonical_evidence_line(vline, strict_raw=True)
    raw_toks = _raw_slot_tokens(vline)
    last_hint_idx: int | None = None
    for idx_h, sl_h in enumerate(vline.slots):
        if sl_h.key == "hint" and not sl_h.is_void:
            last_hint_idx = idx_h
    if last_hint_idx is None:
        return []
    if last_hint_idx < len(raw_toks) and "=" in raw_toks[last_hint_idx]:
        raw_t = raw_toks[last_hint_idx]
        raw_rhs = raw_t[raw_t.index("=") + 1 :]
        rhs_ncf = raw_rhs.strip() if raw_rhs.isascii() else _strip_cf_only(raw_rhs).strip()
        if _QUOTED_SURFACE_RE.match(rhs_ncf) is not None and raw_rhs.count('"') >= 2:
            inner_q = raw_rhs[raw_rhs.index('"') + 1 : raw_rhs.rindex('"')]
            return [_clean_ws(p) for p in inner_q.split(",") if _clean_ws(p)]
        if len(rhs_ncf) >= 2 and rhs_ncf[-2] == "^" and rhs_ncf[-1] in "TFUC":
            rhs_body = rhs_ncf[:-2].rstrip()
        else:
            rhs_body = rhs_ncf
        m_qb = _QUOTED_SURFACE_RE.match(rhs_body)
        if m_qb is not None:
            return [_clean_ws(p) for p in m_qb.group(1).split(",") if _clean_ws(p)]
        if '"' in rhs_body and rhs_body.count('"') % 2 == 0:
            parts: list[str] = []
            cur_p: list[str] = []
            in_q = False
            for ch in rhs_body:
                if ch == '"':
                    in_q = not in_q
                    cur_p.append(ch)
                elif ch == "," and not in_q:
                    parts.append("".join(cur_p))
                    cur_p = []
                else:
                    cur_p.append(ch)
            parts.append("".join(cur_p))
        else:
            parts = rhs_body.split(",")
        opts: list[str] = []
        for part in parts:
            p_c = _clean_ws(part)
            m_qp = _QUOTED_SURFACE_RE.match(p_c)
            opt_s = _clean_ws(m_qp.group(1)) if m_qp is not None else p_c
            if opt_s:
                opts.append(opt_s)
        return opts
    raw_fb = str(vline.tags.get("hint") or "")
    return [_clean_ws(p) for p in raw_fb.split(",") if _clean_ws(p)]


def merge_source_bounds_by_line(text: str) -> dict[int, tuple[int, int]]:
    """
    For valid 3-section merge traces (`extract_merge_sections(text)[0] is not None`),
    map each parsed line number inside the unique `source A` and `source B` sections
    to its section's inclusive `(start_line_num, end_line_num)` bounds.
    Returns `{}` on non-merge traces so incidental `# --- source A ---` comments
    without a full merge structure never trigger isolation.
    """
    if extract_merge_sections(text)[0] is None:
        return {}
    sec_entries: list[tuple[str, int, int]] = []
    cur_sec_nm: str | None = None
    cur_sec_st: int | None = None
    cur_sec_en: int = 0
    ln_counter = 0
    for raw_l in text.split("\n"):
        m_sh = SECTION_HEADER_RE.match(raw_l)
        if m_sh:
            if cur_sec_nm is not None and cur_sec_st is not None:
                sec_entries.append((cur_sec_nm, cur_sec_st, cur_sec_en))
            cur_sec_nm = m_sh.group("name").strip().lower()
            cur_sec_st = None
            continue
        s_l = raw_l.strip()
        if not s_l or s_l.startswith("#"):
            continue
        ln_counter += 1
        if cur_sec_nm is not None:
            if cur_sec_st is None:
                cur_sec_st = ln_counter
            cur_sec_en = ln_counter
    if cur_sec_nm is not None and cur_sec_st is not None:
        sec_entries.append((cur_sec_nm, cur_sec_st, cur_sec_en))
    iso_bounds: dict[int, tuple[int, int]] = {}
    for sec_nm, st_ln, en_ln in sec_entries:
        if re.search(r"\bsource\s+a\b", sec_nm) is not None or re.search(r"\bsource\s+b\b", sec_nm) is not None:
            for k_ln in range(st_ln, en_ln + 1):
                iso_bounds[k_ln] = (st_ln, en_ln)
    return iso_bounds


class KernelError(Exception):
    """A typed write-time rejection — the gate's verdict, delivered early."""

    def __init__(self, code: str, message: str, op_index: int | None = None):
        Exception.__init__(self, f"{code}: {message}")
        self.code = code
        self.message = message
        self.op_index = op_index

    def to_dict(self) -> dict[str, Any]:
        return {"error": self.code, "message": self.message,
                "op_index": self.op_index}


def _is_exact_scalar_type(val: Any) -> bool:
    t = type(val)
    return t is str or t is int or t is float or t is bool


def _is_exact_seq_type(val: Any) -> bool:
    t = type(val)
    return t is list or t is tuple


def _is_exact_num_type(val: Any) -> bool:
    t = type(val)
    return t is int or t is float


def _freeze_value(
    val: Any, op_index: int = 0, _depth: int = 0, _seen: set[int] | None = None
) -> Any:
    if val is None or _is_exact_scalar_type(val):
        if type(val) is int and int.bit_length(val) > _MAX_INT_BITS:
            raise KernelError(
                E_BAD_OP,
                f"op field integer exceeds {_MAX_INT_BITS}-bit scalar bound ({_safe_repr(val)})",
                op_index,
            )
        if type(val) is float and not math.isfinite(val):
            raise KernelError(E_BAD_OP, f"op field float must be finite, got {val!r}", op_index)
        return val
    if _depth >= 4:
        raise KernelError(E_BAD_OP, "op field container exceeds maximum nesting depth", op_index)
    active = set() if _seen is None else _seen
    obj_id = id(val)
    if obj_id in active:
        raise KernelError(E_BAD_OP, "cyclic container in op fields", op_index)
    next_seen = active | {obj_id}
    if _is_exact_seq_type(val):
        return tuple(_freeze_value(x, op_index=op_index, _depth=_depth + 1, _seen=next_seen) for x in val)
    if type(val) is dict or type(val) is MappingProxyType:
        frozen_d: dict[str, Any] = {}
        for dk, dv in val.items():
            if type(dk) is not str:
                raise KernelError(E_BAD_OP, "nested op field dict key must be str", op_index)
            frozen_d[dk] = _freeze_value(dv, op_index=op_index, _depth=_depth + 1, _seen=next_seen)
        return MappingProxyType(frozen_d)
    raise KernelError(
        E_BAD_OP,
        f"unsupported non-scalar or mutable op field value of type {_safe_type_name(val)}",
        op_index,
    )


def _freeze_fields(
    fields: MappingProxyType[str, Any] | dict[str, Any], op_index: int = 0
) -> MappingProxyType[str, Any]:
    if not (type(fields) is dict or type(fields) is MappingProxyType):
        raise KernelError(E_BAD_OP, "op fields must be a dict", op_index)
    frozen: dict[str, Any] = {}
    for k, v in fields.items():
        if type(k) is not str:
            raise KernelError(E_BAD_OP, "op field key must be str", op_index)
        frozen[k] = _freeze_value(v, op_index=op_index)
    return MappingProxyType(frozen)


def _thaw_value(val: Any) -> Any:
    if type(val) is MappingProxyType or type(val) is dict:
        return {k: _thaw_value(v) for k, v in val.items()}
    if _is_exact_seq_type(val):
        return [_thaw_value(x) for x in val]
    return val


def _thaw_fields_dict(fields: MappingProxyType[str, Any] | dict[str, Any]) -> dict[str, Any]:
    return {k: _thaw_value(v) for k, v in fields.items()}


def _hash_frozen_value(val: Any) -> Any:
    if type(val) is MappingProxyType or type(val) is dict:
        return frozenset((k, _hash_frozen_value(v)) for k, v in val.items())
    if type(val) is tuple:
        return tuple(_hash_frozen_value(x) for x in val)
    return val


def _validate_emitted_parts(
    kind: Any,
    anchor: Any,
    raw_fields: Any,
    lvl: Any = 1,
    line_num: Any = None,
    op_index: int = 0,
) -> MappingProxyType[str, Any]:
    if (
        type(kind) is not str
        or kind not in OPS
        or type(anchor) is not str
        or not anchor.startswith("#")
        or any(unicodedata.category(ch) in ("Cc", "Zl", "Zp") for ch in anchor)
        or not (type(raw_fields) is dict or type(raw_fields) is MappingProxyType)
        or type(lvl) is not int
        or lvl < 1
        or (line_num is not None and (type(line_num) is not int or line_num < 1))
    ):
        raise KernelError(E_BAD_OP, "malformed _Emitted state", op_index)
    _check_bounded_int(lvl, "_Emitted lvl", op_index)
    if line_num is not None:
        _check_bounded_int(line_num, "_Emitted line_num", op_index)
    return _freeze_fields(raw_fields, op_index=op_index)


def _rebuild_emitted(
    kind: Any, anchor: Any, raw_fields: Any, lvl: Any = 1, line_num: Any = None
) -> _Emitted:
    frozen_f = _validate_emitted_parts(kind, anchor, raw_fields, lvl, line_num, 0)
    return _Emitted(kind=kind, anchor=anchor, fields=frozen_f, lvl=lvl, line_num=line_num)


_FINAL_KERNEL_READY: bool = False

_SESSION_STATE_KEYS: frozenset[str] = frozenset({
    "doc_id",
    "kind",
    "schema_name",
    "ops",
    "_ops",
    "_joined",
    "_per_level",
    "_counters",
    "_anchors",
    "_tag_seen",
    "_con_since",
    "_void_since",
    "_closed_at",
    "_con_first",
    "_events",
    "_defining",
    "_schema_fields",
    "_merge_sections",
    "_b_from_rebased",
    "_merge_tag_lines",
    "_temp_anchor_lines",
    "_next_surface_line",
    "_closed_render",
    "_closed",
})


class _FinalMetaGuard(type):
    def __new__(
        mcls,
        name: str,
        bases: tuple[type, ...],
        namespace: dict[str, Any],
        **kwargs: Any,
    ) -> Any:
        if _FINAL_KERNEL_READY:
            raise TypeError("type '_FinalKernelMeta' is not an acceptable base type")
        return type.__new__(mcls, name, bases, namespace, **kwargs)

    def __setattr__(cls, name: str, value: Any) -> None:
        if _FINAL_KERNEL_READY:
            raise TypeError(f"cannot set attribute {name!r} on final metaclass {_safe_type_name(cls)!r}")
        type.__setattr__(cls, name, value)

    def __delattr__(cls, name: str) -> None:
        if _FINAL_KERNEL_READY:
            raise TypeError(f"cannot delete attribute {name!r} on final metaclass {_safe_type_name(cls)!r}")
        type.__delattr__(cls, name)


class _FinalKernelMeta(type, metaclass=_FinalMetaGuard):
    def __init_subclass__(mcls, **kwargs: Any) -> None:
        raise TypeError("_FinalKernelMeta cannot be subclassed")

    def __new__(
        mcls,
        name: str,
        bases: tuple[type, ...],
        namespace: dict[str, Any],
        **kwargs: Any,
    ) -> Any:
        if _FINAL_KERNEL_READY:
            for b_cls in bases:
                if b_cls is Session or b_cls is _Emitted:
                    raise TypeError(f"type {_safe_type_name(b_cls)!r} is not an acceptable base type")
            raise TypeError(f"cannot create _FinalKernelMeta class {name!r} after kernel initialization")
        return type.__new__(mcls, name, bases, namespace, **kwargs)

    def __setattr__(cls, name: str, value: Any) -> None:
        if _FINAL_KERNEL_READY:
            raise TypeError(f"cannot set attribute {name!r} on final kernel type {_safe_type_name(cls)!r}")
        type.__setattr__(cls, name, value)

    def __delattr__(cls, name: str) -> None:
        if _FINAL_KERNEL_READY:
            raise TypeError(f"cannot delete attribute {name!r} on final kernel type {_safe_type_name(cls)!r}")
        type.__delattr__(cls, name)


@final
@dataclass(frozen=True, init=False, repr=False, eq=False, slots=True)
class _Emitted(metaclass=_FinalKernelMeta):
    """One applied op, final, slot-backed (no __dict__), and deeply immutable."""
    kind: str
    anchor: str
    fields: MappingProxyType[str, Any]
    lvl: int = 1
    line_num: int | None = None

    def __new__(cls, *args: Any, **kwargs: Any) -> _Emitted:
        if cls is not _Emitted:
            raise TypeError(f"type {_safe_type_name(cls)!r} is not an acceptable _Emitted type")
        return object.__new__(cls)

    def __init__(
        self,
        kind: str,
        anchor: str,
        fields: MappingProxyType[str, Any] | dict[str, Any],
        lvl: int = 1,
        line_num: int | None = None,
    ) -> None:
        if type(self) is not _Emitted:
            raise TypeError(f"expected exact _Emitted instance, got {_safe_type_name(self)!r}")
        if any(_emitted_slot_is_populated(self, sd) for sd in _EMITTED_SLOT_DESCRIPTORS.values()):
            raise KernelError(E_BAD_OP, "cannot re-initialize an _Emitted record", 0)
        frozen_f = _validate_emitted_parts(kind, anchor, fields, lvl, line_num, 0)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "anchor", anchor)
        object.__setattr__(self, "fields", frozen_f)
        object.__setattr__(self, "lvl", lvl)
        object.__setattr__(self, "line_num", line_num)

    def __repr__(self) -> str:
        _check_emitted_initialized(self, 0)
        return (
            f"_Emitted(kind={self.kind!r}, anchor={self.anchor!r}, "
            f"fields={self.fields!r}, lvl={self.lvl!r}, line_num={self.line_num!r})"
        )

    def __eq__(self, other: object) -> bool:
        _check_emitted_initialized(self, 0)
        if type(other) is not _Emitted:
            return NotImplemented
        _check_emitted_initialized(other, 0)
        return (
            self.kind == other.kind
            and self.anchor == other.anchor
            and self.fields == other.fields
            and self.lvl == other.lvl
            and self.line_num == other.line_num
        )

    def __hash__(self) -> int:
        _check_emitted_initialized(self, 0)
        return hash((self.kind, self.anchor, _hash_frozen_value(self.fields), self.lvl, self.line_num))

    def _detached_copy(self) -> _Emitted:
        _check_emitted_initialized(self, 0)
        return _Emitted(
            kind=self.kind,
            anchor=self.anchor,
            fields=_freeze_fields(self.fields),
            lvl=self.lvl,
            line_num=self.line_num,
        )

    def __copy__(self) -> _Emitted:
        return self._detached_copy()

    def __deepcopy__(self, memo: dict[int, Any]) -> _Emitted:
        cp = self._detached_copy()
        memo[id(self)] = cp
        return cp

    def __getstate__(self) -> dict[str, Any]:
        _check_emitted_initialized(self, 0)
        return {
            "kind": self.kind,
            "anchor": self.anchor,
            "fields": _thaw_fields_dict(self.fields),
            "lvl": self.lvl,
            "line_num": self.line_num,
        }

    def __reduce_ex__(self, protocol: int) -> tuple[Any, ...]:
        _check_emitted_initialized(self, 0)
        return (_rebuild_emitted, (self.kind, self.anchor, _thaw_fields_dict(self.fields), self.lvl, self.line_num))

    def __reduce__(self) -> tuple[Any, ...]:
        return self.__reduce_ex__(4)

    def __setstate__(self, state: dict[str, Any]) -> None:
        if type(self) is not _Emitted:
            raise TypeError(f"expected exact _Emitted instance, got {_safe_type_name(self)!r}")
        if any(_emitted_slot_is_populated(self, sd) for sd in _EMITTED_SLOT_DESCRIPTORS.values()):
            raise KernelError(E_BAD_OP, "cannot overwrite an initialized _Emitted record", 0)
        if (
            type(state) is not dict
            or any(type(k) is not str for k in state)
            or bool(set(state.keys()) - _EMITTED_STATE_KEYS)
        ):
            raise KernelError(E_BAD_OP, "invalid _Emitted state", 0)
        kind = state.get("kind")
        anchor = state.get("anchor")
        raw_fields = state.get("fields")
        lvl = state["lvl"] if "lvl" in state else 1
        line_num = state.get("line_num")
        frozen_f = _validate_emitted_parts(kind, anchor, raw_fields, lvl, line_num, 0)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "anchor", anchor)
        object.__setattr__(self, "fields", frozen_f)
        object.__setattr__(self, "lvl", lvl)
        object.__setattr__(self, "line_num", line_num)


def _check_emitted_initialized(e_item: _Emitted, op_idx: int = 0) -> None:
    if type(e_item) is not _Emitted:
        raise TypeError(f"expected exact _Emitted instance, got {_safe_type_name(e_item)!r}")
    for slot_nm, slot_d in _EMITTED_SLOT_DESCRIPTORS.items():
        if not _emitted_slot_is_populated(e_item, slot_d):
            raise KernelError(
                E_BAD_OP,
                f"uninitialized _Emitted slot {slot_nm!r}",
                op_idx,
            )
    if e_item.line_num is not None and (type(e_item.line_num) is not int or e_item.line_num < 1):
        raise KernelError(E_BAD_OP, "invalid _Emitted line_num", op_idx)
    if e_item.line_num is not None:
        _check_bounded_int(e_item.line_num, "_Emitted line_num", op_idx)


_SESSION_REPLACE_UNSET = object()


class _SessionReplaceBox:
    __slots__ = ("state",)

    def __init__(self, state: dict[str, Any]) -> None:
        self.state = state


@final
@dataclass(init=False, repr=False, eq=False, slots=True)
class Session(metaclass=_FinalKernelMeta):
    """
    One document. Final, slot-backed, and append-only: ops are applied in order and never rewritten.

    `kind` is the gate kind for the rendered document; a session that applies a
    `merge` op renders in the three-section merge form and reports kind "b1".
    """
    doc_id: str = "doc"
    kind: str = "meta"
    schema_name: str = "doc"
    _ops: list[_Emitted] = field(default_factory=list, init=False)

    # state lattice — mirrors gates.state_before so the computed was= is the
    # one G5 will check against
    _joined: dict[str, Atom] = field(default_factory=dict, init=False)
    _per_level: dict[tuple[str, int], Atom] = field(default_factory=dict, init=False)

    _counters: dict[str, int] = field(default_factory=dict, init=False)
    _anchors: dict[str, int] = field(default_factory=dict, init=False)   # anchor -> op idx
    _tag_seen: dict[str, int] = field(default_factory=dict, init=False)  # tag -> op idx
    _void_since: dict[str, int] = field(default_factory=dict, init=False)
    _closed_at: dict[str, int] = field(default_factory=dict, init=False)
    _con_first: dict[str, int] = field(default_factory=dict, init=False)   # active CON episode onset per tag (G3-RECONFLICT anchor)
    # (op_index, tag, lvl, rail, "accrue"|"set") — replayable evidence log
    _events: list[tuple[int, str, int, str, str]] = field(default_factory=list, init=False)
    _defining: dict[str, list[str]] = field(default_factory=dict, init=False)   # tag -> anchors
    _schema_fields: list[str] = field(default_factory=list, init=False)
    _merge_sections: tuple[str, str, str] | None = field(default=None, init=False)
    _merge_tag_lines: dict[str, int] = field(default_factory=dict, init=False)
    _temp_anchor_lines: dict[str, int] = field(default_factory=dict, init=False)
    _next_surface_line: int = field(default=1, init=False)
    _closed_render: str | None = field(default=None, init=False)
    _closed: bool = field(default=False, init=False)
    _replace_state: InitVar[Any] = _SESSION_REPLACE_UNSET

    @property
    def _replace_state(self) -> _SessionReplaceBox:
        _require_session_initialized(self)
        return _SessionReplaceBox(self._detached_state_dict())

    def __new__(cls, *args: Any, **kwargs: Any) -> Session:
        if cls is not Session:
            raise TypeError(f"type {_safe_type_name(cls)!r} is not an acceptable Session type")
        return object.__new__(cls)

    def _require_initialized(self) -> None:
        _require_session_initialized(self)

    def __init__(
        self,
        doc_id: str = "doc",
        kind: str = "meta",
        schema_name: str = "doc",
        *,
        _replace_state: Any = _SESSION_REPLACE_UNSET,
    ) -> None:
        if type(self) is not Session:
            raise TypeError(f"expected exact Session instance, got {_safe_type_name(self)!r}")
        if any(_slot_is_populated(self, sd) for sd in _SESSION_SLOT_DESCRIPTORS.values()):
            ops_cur = _SESSION_SLOT_DESCRIPTORS["_ops"].__get__(self, Session) if _slot_is_populated(self, _SESSION_SLOT_DESCRIPTORS["_ops"]) else ()
            raise KernelError(
                E_BAD_OP,
                "Session is already initialized",
                len(ops_cur),
            )
        if _replace_state is not _SESSION_REPLACE_UNSET:
            if type(_replace_state) is not _SessionReplaceBox:
                raise TypeError("Session.__init__() got an unexpected keyword argument '_replace_state'")
            st_rep = dict(_replace_state.state)
            n_rep_ops = len(st_rep.get("_ops", ()))
            if type(doc_id) is not str:
                raise KernelError(
                    E_BAD_OP,
                    f"invalid Session doc_id {_safe_repr(doc_id)}; expected str",
                    n_rep_ops,
                )
            if type(schema_name) is not str:
                raise KernelError(
                    E_BAD_OP,
                    f"invalid Session schema_name {_safe_repr(schema_name)}; expected str",
                    n_rep_ops,
                )
            if type(kind) is not str or kind not in _VALID_SESSION_KINDS:
                raise KernelError(
                    E_BAD_OP,
                    f"invalid Session kind {_safe_repr(kind)}; expected one of {sorted(_VALID_SESSION_KINDS)}",
                    n_rep_ops,
                )
            if n_rep_ops > 0 and kind != st_rep["kind"]:
                raise KernelError(
                    E_BAD_OP,
                    "cannot reassign Session.kind after ops have been applied",
                    n_rep_ops,
                )
            st_rep["doc_id"] = doc_id
            st_rep["kind"] = kind
            st_rep["schema_name"] = schema_name
            self.__setstate__(st_rep)
            return
        if type(doc_id) is not str:
            raise KernelError(
                E_BAD_OP,
                f"invalid Session doc_id {_safe_repr(doc_id)}; expected str",
                0,
            )
        if type(schema_name) is not str:
            raise KernelError(
                E_BAD_OP,
                f"invalid Session schema_name {_safe_repr(schema_name)}; expected str",
                0,
            )
        if type(kind) is not str or kind not in _VALID_SESSION_KINDS:
            raise KernelError(
                E_BAD_OP,
                f"invalid Session kind {_safe_repr(kind)}; expected one of {sorted(_VALID_SESSION_KINDS)}",
                0,
            )
        _set_session_slot(self, "doc_id", doc_id)
        _set_session_slot(self, "kind", kind)
        _set_session_slot(self, "schema_name", schema_name)
        _set_session_slot(self, "_ops", [])
        _set_session_slot(self, "_joined", {})
        _set_session_slot(self, "_per_level", {})
        _set_session_slot(self, "_counters", {})
        _set_session_slot(self, "_anchors", {})
        _set_session_slot(self, "_tag_seen", {})
        _set_session_slot(self, "_void_since", {})
        _set_session_slot(self, "_closed_at", {})
        _set_session_slot(self, "_con_first", {})
        _set_session_slot(self, "_events", [])
        _set_session_slot(self, "_defining", {})
        _set_session_slot(self, "_schema_fields", [])
        _set_session_slot(self, "_merge_sections", None)
        _set_session_slot(self, "_merge_tag_lines", {})
        _set_session_slot(self, "_temp_anchor_lines", {})
        _set_session_slot(self, "_next_surface_line", 1)
        _set_session_slot(self, "_closed_render", None)
        _set_session_slot(self, "_closed", False)

    @property
    def ops(self) -> tuple[_Emitted, ...]:
        """Detached read-only snapshot of applied ops (isolated from internal _ops storage)."""
        _require_session_initialized(self)
        return tuple(e._detached_copy() for e in self._ops)

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        _require_session_initialized(self)
        return (
            f"Session(doc_id={self.doc_id!r}, kind={self.kind!r}, "
            f"schema_name={self.schema_name!r}, ops={len(self._ops)}, closed={self._closed})"
        )

    def __eq__(self, other: object) -> bool:
        _require_session_initialized(self)
        if type(other) is not Session:
            return NotImplemented
        _require_session_initialized(other)
        return all(
            _SESSION_SLOT_DESCRIPTORS[k].__get__(self, Session)
            == _SESSION_SLOT_DESCRIPTORS[k].__get__(other, Session)
            for k in _SESSION_SLOT_DESCRIPTORS
        )

    def __setattr__(self, name: str, value: Any) -> None:
        _require_session_initialized(self)
        ops_cur = self._ops
        if self._closed:
            raise KernelError(
                E_BAD_OP,
                "session is closed and immutable",
                len(ops_cur),
            )
        if type(name) is not str or name.startswith("_") or name not in ("doc_id", "kind", "schema_name"):
            raise KernelError(
                E_BAD_OP,
                f"cannot assign private or read-only Session attribute {_safe_repr(name)}",
                len(ops_cur),
            )
        if name == "kind":
            if type(value) is not str or value not in _VALID_SESSION_KINDS:
                raise KernelError(
                    E_BAD_OP,
                    f"invalid Session kind {_safe_repr(value)}; expected one of {sorted(_VALID_SESSION_KINDS)}",
                    len(ops_cur),
                )
            if ops_cur and value != self.kind:
                raise KernelError(
                    E_BAD_OP,
                    "cannot reassign Session.kind after ops have been applied",
                    len(ops_cur),
                )
        elif name == "doc_id":
            if type(value) is not str:
                raise KernelError(
                    E_BAD_OP,
                    f"invalid Session doc_id {_safe_repr(value)}; expected str",
                    len(ops_cur),
                )
        elif name == "schema_name":
            if type(value) is not str:
                raise KernelError(
                    E_BAD_OP,
                    f"invalid Session schema_name {_safe_repr(value)}; expected str",
                    len(ops_cur),
                )
        _set_session_slot(self, name, value)

    def __delattr__(self, name: str) -> None:
        _require_session_initialized(self)
        ops_cur = self._ops
        if self._closed:
            raise KernelError(
                E_BAD_OP,
                "session is closed and immutable",
                len(ops_cur),
            )
        raise KernelError(
            E_BAD_OP,
            f"cannot delete Session attribute {_safe_repr(name)}",
            len(ops_cur),
        )

    def _detached_state_dict(self) -> dict[str, Any]:
        _require_session_initialized(self)
        return {
            "doc_id": self.doc_id,
            "kind": self.kind,
            "schema_name": self.schema_name,
            "_ops": [e._detached_copy() for e in self._ops],
            "_joined": dict(self._joined),
            "_per_level": dict(self._per_level),
            "_counters": dict(self._counters),
            "_anchors": dict(self._anchors),
            "_tag_seen": dict(self._tag_seen),
            "_void_since": dict(self._void_since),
            "_closed_at": dict(self._closed_at),
            "_con_first": dict(self._con_first),
            "_events": list(self._events),
            "_defining": {k: list(v) for k, v in self._defining.items()},
            "_schema_fields": list(self._schema_fields),
            "_merge_sections": tuple(self._merge_sections) if self._merge_sections is not None else None,
            "_b_from_rebased": self._merge_sections is not None,
            "_merge_tag_lines": dict(self._merge_tag_lines),
            "_temp_anchor_lines": dict(self._temp_anchor_lines),
            "_next_surface_line": self._next_surface_line,
            "_closed": self._closed,
        }

    def __copy__(self) -> Session:
        _require_session_initialized(self)
        cp = Session.__new__(Session)
        cp.__setstate__(self._detached_state_dict())
        return cp

    def __deepcopy__(self, memo: dict[int, Any]) -> Session:
        _require_session_initialized(self)
        cp = Session.__new__(Session)
        memo[id(self)] = cp
        cp.__setstate__(self._detached_state_dict())
        return cp

    def __getstate__(self) -> dict[str, Any]:
        _require_session_initialized(self)
        return self._detached_state_dict()

    def __reduce_ex__(self, protocol: int) -> tuple[Any, ...]:
        _require_session_initialized(self)
        return (copyreg.__newobj__, (Session,), self._detached_state_dict())

    def __reduce__(self) -> tuple[Any, ...]:
        return self.__reduce_ex__(4)

    def __setstate__(self, state: dict[str, Any]) -> None:
        if type(self) is not Session:
            raise TypeError(f"expected exact Session instance, got {_safe_type_name(self)!r}")
        if any(_slot_is_populated(self, sd) for sd in _SESSION_SLOT_DESCRIPTORS.values()):
            ops_cur_ss = (
                _SESSION_SLOT_DESCRIPTORS["_ops"].__get__(self, Session)
                if _slot_is_populated(self, _SESSION_SLOT_DESCRIPTORS["_ops"])
                else ()
            )
            raise KernelError(
                E_BAD_OP,
                "cannot overwrite an initialized Session via __setstate__",
                len(ops_cur_ss),
            )
        if (
            type(state) is not dict
            or any(type(k) is not str for k in state)
            or bool(set(state.keys()) - _SESSION_STATE_KEYS)
        ):
            raise KernelError(E_BAD_OP, "invalid Session state in __setstate__", 0)
        if "_closed" in state and type(state["_closed"]) is not bool:
            raise KernelError(E_BAD_OP, "invalid Session _closed flag in __setstate__", 0)
        doc_id = state.get("doc_id", "doc")
        kind = state.get("kind", "meta")
        has_explicit_schema_name = "schema_name" in state
        explicit_schema_name = state.get("schema_name", "doc")
        inferred_schema_name = "doc"
        if type(doc_id) is not str:
            raise KernelError(E_BAD_OP, f"invalid Session doc_id {_safe_repr(doc_id)}", 0)
        if type(explicit_schema_name) is not str:
            raise KernelError(E_BAD_OP, f"invalid Session schema_name {_safe_repr(explicit_schema_name)}", 0)
        if type(kind) is not str or kind not in _VALID_SESSION_KINDS:
            raise KernelError(E_BAD_OP, f"invalid Session kind {_safe_repr(kind)}", 0)
        if "_ops" in state and "ops" in state:
            raise KernelError(E_BAD_OP, "ambiguous Session state keys '_ops' and 'ops'", 0)
        raw_ops = state["_ops"] if "_ops" in state else state.get("ops", ())
        if not _is_exact_seq_type(raw_ops) or any(type(e) is not _Emitted for e in raw_ops):
            raise KernelError(E_BAD_OP, "invalid Session ops in __setstate__", 0)
        for idx_init, e_init in enumerate(raw_ops):
            _check_emitted_initialized(e_init, idx_init)
        raw_ms = state.get("_merge_sections")
        if raw_ms is not None and (
            not _is_exact_seq_type(raw_ms)
            or len(raw_ms) != 3
            or any(type(part) is not str for part in raw_ms)
        ):
            raise KernelError(E_BAD_OP, "invalid Session _merge_sections in __setstate__", 0)
        if "_b_from_rebased" in state and type(state["_b_from_rebased"]) is not bool:
            raise KernelError(E_BAD_OP, "invalid Session _b_from_rebased flag in __setstate__", 0)
        rebased_flag = bool(state.get("_b_from_rebased", False))
        if raw_ms is not None:
            kind = "b1"

        chk_tmp = Session.__new__(Session)
        object.__setattr__(chk_tmp, "_closed", False)
        object.__setattr__(chk_tmp, "_closed_render", None)
        object.__setattr__(chk_tmp, "doc_id", doc_id)
        object.__setattr__(chk_tmp, "kind", kind)
        object.__setattr__(chk_tmp, "schema_name", explicit_schema_name)
        object.__setattr__(chk_tmp, "_ops", [])

        rebuilt_ops: list[_Emitted] = []
        rebuilt_temp_lines: dict[str, int] = {}
        rebuilt_merge_lines: dict[str, int] = {}
        rebuilt_joined: dict[str, Atom] = {}
        rebuilt_per_level: dict[tuple[str, int], Atom] = {}
        rebuilt_counters: dict[str, int] = {}
        rebuilt_anchors: dict[str, int] = {}
        rebuilt_tag_seen: dict[str, int] = {}
        rebuilt_void_since: dict[str, int] = {}
        rebuilt_closed_at: dict[str, int] = {}
        rebuilt_con_first: dict[str, int] = {}
        rebuilt_events: list[tuple[int, str, int, str, str]] = []
        rebuilt_defining: dict[str, list[str]] = {}
        rebuilt_schema_fields: list[str] = []
        canonical_ms: tuple[str, str, str] | None = None

        seen_op_anchors: set[str] = set()

        def _validate_op_anchor(e_item: _Emitted, idx_raw: int) -> None:
            try:
                if type(e_item.kind) is not str or e_item.kind not in OPS:
                    raise KernelError(E_BAD_OP, f"unknown restored op {_safe_repr(e_item.kind)}", idx_raw)
                if type(e_item.lvl) is not int or e_item.lvl < 1:
                    raise KernelError(E_BAD_OP, f"restored lvl must be a positive int, got {_safe_repr(e_item.lvl)}", idx_raw)
                _check_bounded_int(e_item.lvl, "restored lvl", idx_raw)
                if type(e_item.anchor) is not str:
                    raise KernelError(E_BAD_ANCHOR, "restored anchor must be str", idx_raw)
                chk_tmp._validate_no_control(e_item.anchor, "restored op anchor", allow_tab=False)
                if e_item.kind == "merge":
                    if e_item.anchor != "#m1":
                        raise KernelError(
                            E_BAD_ANCHOR,
                            f"restored merge anchor must be '#m1', got {_safe_repr(e_item.anchor)}",
                            idx_raw,
                        )
                else:
                    m_anc = re.match(rf"^#{_ANCHOR_PREFIX[e_item.kind]}([1-9][0-9]*)$", e_item.anchor)
                    if not m_anc or len(m_anc.group(1)) > 160:
                        raise KernelError(
                            E_BAD_ANCHOR,
                            f"invalid restored {e_item.kind} anchor {_safe_repr(e_item.anchor)}",
                            idx_raw,
                        )
                    anc_int = int(m_anc.group(1))
                    if int.bit_length(anc_int) > _MAX_INT_BITS:
                        raise KernelError(
                            E_BAD_ANCHOR,
                            f"restored anchor index exceeds {_MAX_INT_BITS}-bit bound",
                            idx_raw,
                        )
                if e_item.anchor in seen_op_anchors:
                    raise KernelError(
                        E_BAD_ANCHOR,
                        f"duplicate restored op anchor {_safe_repr(e_item.anchor)}",
                        idx_raw,
                    )
                seen_op_anchors.add(e_item.anchor)
            except KernelError as kerr_anc:
                kerr_anc.op_index = idx_raw
                raise

        if raw_ms is None:
            if kind in _MERGE_SESSION_KINDS and raw_ops:
                raise KernelError(
                    E_BAD_OP,
                    f"restored Session with kind={kind!r} requires initial merge and _merge_sections",
                    0,
                )
            cur_ln = 1
            for idx_raw, e_in in enumerate(raw_ops):
                if e_in.kind == "merge":
                    raise KernelError(E_BAD_OP, "merge op without _merge_sections in __setstate__", idx_raw)
                _validate_op_anchor(e_in, idx_raw)
                try:
                    e_cp = _Emitted(
                        kind=e_in.kind,
                        anchor=e_in.anchor,
                        fields=_freeze_fields(e_in.fields, op_index=idx_raw),
                        lvl=e_in.lvl,
                        line_num=cur_ln,
                    )
                except KernelError as kerr_cp:
                    kerr_cp.op_index = idx_raw
                    raise
                rebuilt_ops.append(e_cp)
                rebuilt_temp_lines[e_cp.anchor] = cur_ln
                cur_ln += self._op_line_span(e_cp)
                _check_bounded_int(cur_ln, "restored next_surface_line", idx_raw)
        else:
            if "kind" in state and state["kind"] not in _MERGE_SESSION_KINDS:
                raise KernelError(
                    E_BAD_OP,
                    f"restored merge Session has incompatible kind={_safe_repr(state['kind'])}",
                    0,
                )
            if not raw_ops or raw_ops[0].kind != "merge":
                raise KernelError(E_BAD_OP, "merge Session requires initial single merge op", 0)
            for idx_dup, x_dup in enumerate(raw_ops[1:], start=1):
                if x_dup.kind == "merge":
                    raise KernelError(E_BAD_OP, "merge Session allows only one merge op", idx_dup)
            for idx_raw, e_in in enumerate(raw_ops):
                _validate_op_anchor(e_in, idx_raw)
            a_s = raw_ms[0].replace("\r\n", "\n").strip("\n")
            b_raw = raw_ms[1].replace("\r\n", "\n").strip("\n")
            m_s = raw_ms[2].replace("\r\n", "\n").strip("\n")
            if not a_s.strip() or not b_raw.strip() or not m_s.strip():
                raise KernelError(E_BAD_OP, "empty _merge_sections part in __setstate__", 0)
            for lbl_ms, blk_ms in (("merge doc_a", a_s), ("merge doc_b", b_raw), ("merge merged", m_s)):
                for ch_ms in blk_ms:
                    if unicodedata.category(ch_ms) in ("Cc", "Zl", "Zp") and ch_ms not in ("\t", "\n"):
                        raise KernelError(E_BAD_OP, f"{lbl_ms} contains forbidden control character", 0)
                for rln_ms in blk_ms.split("\n"):
                    if SECTION_HEADER_RE.match(rln_ms):
                        raise KernelError(E_BAD_OP, f"{lbl_ms} embeds section header in __setstate__", 0)
            chk_tmp._verify_rendered_text(a_s)
            chk_tmp._verify_rendered_text(b_raw)
            chk_tmp._verify_rendered_text(m_s)
            for lbl_cf_ss, blk_cf_ss in (("merge doc_a", a_s), ("merge doc_b", b_raw), ("merge merged", m_s)):
                for ch_cf_ss in blk_cf_ss:
                    if unicodedata.category(ch_cf_ss) == "Cf":
                        raise KernelError(
                            E_BAD_OP,
                            f"{lbl_cf_ss} contains Unicode format character U+{ord(ch_cf_ss):04X}",
                            0,
                        )
            lines_a_ss = _parse_flat_wcy(a_s)
            lines_b_ss = _parse_flat_wcy(b_raw)
            chk_tmp._check_merge_source_lines(lines_a_ss, "merge doc_a")
            ka_ss = len(lines_a_ss)
            if not rebased_flag:
                chk_tmp._check_merge_source_lines(lines_b_ss, "merge doc_b")
                lines_b_orig = lines_b_ss
                b_s = (
                    _rebase_doc_b_from_refs(b_raw, ka_ss)
                    if any(pln.from_refs for pln in lines_b_ss)
                    else b_raw
                )
            else:
                for pln_b_chk in lines_b_ss:
                    for ref_b in pln_b_chk.from_refs:
                        if ref_b < ka_ss + 1 or ref_b >= ka_ss + pln_b_chk.line_num:
                            raise KernelError(
                                E_BAD_ANCHOR,
                                f"merge doc_b line {pln_b_chk.line_num}: rebased from={ref_b} out of doc_b range",
                                0,
                            )
                b_unrebased = (
                    _rebase_doc_b_from_refs(b_raw, -ka_ss)
                    if any(pln.from_refs for pln in lines_b_ss)
                    else b_raw
                )
                lines_b_orig = _parse_flat_wcy(b_unrebased)
                chk_tmp._check_merge_source_lines(lines_b_orig, "merge doc_b")
                b_s = b_raw
            try:
                da_ss = document_from_lines(strip_dual_annotation_slots(lines_a_ss), label="A")
                db_ss = document_from_lines(strip_dual_annotation_slots(lines_b_orig), label="B")
                merged_ss = merge_documents(da_ss, db_ss)
            except Exception as exc:  # noqa: BLE001
                raise KernelError(E_BAD_OP, f"merge inputs did not build/merge in __setstate__: {exc}", 0) from None
            exp_m_lines: list[str] = []
            exp_m_tags: list[tuple[str, str]] = []
            for tag_ss in sorted(merged_ss.tags()):
                st_ss = merged_ss.state(tag_ss)
                rail_ss = {"UNK": "U", "TRU": "T", "FAL": "F", "CON": "C"}.get(str(st_ss), "U")
                exp_m_lines.append(f". {tag_ss}={_v(self._merged_value(da_ss, db_ss, tag_ss))}^{rail_ss}")
                exp_m_tags.append((tag_ss, rail_ss))
            if not exp_m_lines:
                raise KernelError(E_BAD_OP, "merge inputs produced no atom-bearing tags in __setstate__", 0)
            if m_s != "\n".join(exp_m_lines):
                raise KernelError(
                    E_BAD_OP,
                    "merge _merge_sections[2] does not match canonical merged lines from doc_a and doc_b",
                    0,
                )
            canonical_ms = (a_s, b_s, m_s)
            merge_start = 1 + _count_lines(a_s) + _count_lines(b_s)
            pre_doc = "\n".join(["# --- source A ---", a_s, "", "# --- source B ---", b_s, "", "# --- merged ---", m_s])
            parsed_pre_all = _parse_flat_wcy(pre_doc)
            n_ab_s = _count_lines(a_s) + _count_lines(b_s)
            cand_ab_s = parsed_pre_all[:n_ab_s]
            m_plines = parsed_pre_all[n_ab_s:]
            _inh_f_ss, _inh_n_ss, seen_pre_ss, def_lines_pre_ss = chk_tmp._check_merge_source_lines(
                cand_ab_s, "merge combined", check_schema_conservative=False, check_source_local=False
            )
            rebuilt_schema_fields = list(_inh_f_ss)
            if _inh_n_ss is not None:
                inferred_schema_name = _inh_n_ss
            merged_tag_set_ss = {t for t, _ in exp_m_tags}
            unmerged_defs_ss = sorted(set(def_lines_pre_ss) - merged_tag_set_ss)
            if unmerged_defs_ss:
                raise KernelError(
                    E_BAD_OP,
                    f"merge source defines non-atom slot key(s) {unmerged_defs_ss} absent from merged section",
                    0,
                )
            for pln_m_ss in m_plines:
                rails_m_ss = _gate_rail_slots(pln_m_ss)
                has_ground_m_ss = bool(pln_m_ss.from_refs or pln_m_ss.from_labels)
                for rtag_m_ss, rrail_m_ss in rails_m_ss:
                    if rrail_m_ss in ("F", "C") and not has_ground_m_ss and rtag_m_ss not in seen_pre_ss:
                        raise KernelError(
                            E_UNGROUNDED,
                            f"merged line {pln_m_ss.line_num}: {rtag_m_ss}^{rrail_m_ss} has no prior mention",
                            0,
                        )
                for stag_m_ss in _gate_seen_tags(pln_m_ss):
                    seen_pre_ss.add(stag_m_ss)
            iso_ab_s = {
                pln_n.line_num: ((1, ka_ss) if idx_n < ka_ss else (ka_ss + 1, n_ab_s))
                for idx_n, pln_n in enumerate(cand_ab_s)
            }
            vc_ab_s = valid_closure_line_nums(cand_ab_s, iso_bounds=iso_ab_s)
            for idx_ab_s, pln_s in enumerate(cand_ab_s):
                neg_idx = -n_ab_s + idx_ab_s
                for vt_s in pln_s.void_tags:
                    rebuilt_void_since.setdefault(vt_s, neg_idx)
                rails_s = _gate_rail_slots(pln_s)
                for stag_s in _gate_seen_tags(pln_s):
                    rebuilt_tag_seen.setdefault(stag_s, neg_idx)
                if pln_s.line_num in vc_ab_s:
                    tgt_s = pln_s.record.target
                    rebuilt_closed_at[tgt_s] = neg_idx
                    if pln_s.kind == "resolve":
                        now_us = (pln_s.record.now or "").upper()
                        if now_us in ("T", "F", "U", "C"):
                            a_set_s = atom_for_rail(now_us)
                            rebuilt_events.append((neg_idx, tgt_s, pln_s.lvl, now_us, "set"))
                            rebuilt_joined[tgt_s] = a_set_s
                            rebuilt_per_level[(tgt_s, pln_s.lvl)] = a_set_s
                elif pln_s.kind == "normal":
                    for rtag_s, rrail_s in rails_s:
                        if rrail_s in ("T", "F", "U", "C"):
                            inc_s = atom_for_rail(rrail_s)
                            rebuilt_events.append((neg_idx, rtag_s, pln_s.lvl, rrail_s, "accrue"))
                            rebuilt_joined[rtag_s] = merge(rebuilt_joined.get(rtag_s, UNK), inc_s)
                            rebuilt_per_level[(rtag_s, pln_s.lvl)] = merge(
                                rebuilt_per_level.get((rtag_s, pln_s.lvl), UNK), inc_s
                            )
                            if rrail_s in ("T", "F", "C") and rebuilt_joined[rtag_s].rail == "C":
                                record_con_onset(rebuilt_con_first, rebuilt_closed_at, rtag_s, neg_idx)
                for ctag_s, crail_s in rails_s:
                    if crail_s == "C":
                        record_con_onset(rebuilt_con_first, rebuilt_closed_at, ctag_s, neg_idx)
            for idx_m, mpl in enumerate(m_plines):
                raw_tm = _raw_slot_tokens(mpl)
                for idx_ms, ms in enumerate(mpl.slots):
                    if ms.key and ms.key not in ("lvl", "hint") and not ms.is_void and not _is_parser_backref_at(mpl, idx_ms, ms, raw_tm):
                        rebuilt_merge_lines[ms.key] = merge_start + idx_m
                        inc_m_s = atom_for_rail(ms.rail)
                        rebuilt_joined[ms.key] = merge(rebuilt_joined.get(ms.key, UNK), inc_m_s)
                        rebuilt_per_level[(ms.key, 1)] = merge(rebuilt_per_level.get((ms.key, 1), UNK), inc_m_s)
                        rebuilt_tag_seen.setdefault(ms.key, 0)
                        rebuilt_events.append((0, ms.key, 1, ms.rail, "accrue"))
                        if ms.rail in ("T", "F", "C") and rebuilt_joined[ms.key].rail == "C":
                            record_con_onset(rebuilt_con_first, rebuilt_closed_at, ms.key, 0)
                        rebuilt_defining.setdefault(ms.key, []).append(raw_ops[0].anchor)
            cur_ln = merge_start + _count_lines(m_s)
            _check_bounded_int(cur_ln, "restored merge next_surface_line", 0)
            for idx_raw_m, e_in in enumerate(raw_ops):
                try:
                    if e_in.kind == "merge":
                        e_cp = _Emitted(
                            kind="merge",
                            anchor=e_in.anchor,
                            fields=_freeze_fields(e_in.fields, op_index=idx_raw_m),
                            lvl=e_in.lvl,
                            line_num=merge_start,
                        )
                        rebuilt_ops.append(e_cp)
                        rebuilt_temp_lines[e_cp.anchor] = merge_start
                    else:
                        e_cp = _Emitted(
                            kind=e_in.kind,
                            anchor=e_in.anchor,
                            fields=_freeze_fields(e_in.fields, op_index=idx_raw_m),
                            lvl=e_in.lvl,
                            line_num=cur_ln,
                        )
                        rebuilt_ops.append(e_cp)
                        rebuilt_temp_lines[e_cp.anchor] = cur_ln
                        cur_ln += self._op_line_span(e_cp)
                        _check_bounded_int(cur_ln, "restored next_surface_line", idx_raw_m)
                except KernelError as kerr_m:
                    kerr_m.op_index = idx_raw_m
                    raise

        allowed_fields_by_kind: dict[str, frozenset[str]] = {
            "observe": frozenset({"tag", "value", "rail", "source", "evidence"}),
            "infer": frozenset({"tag", "value", "rail", "evidence", "conf", "source"}),
            "act": frozenset({"verb", "params", "reason"}),
            "query": frozenset({"tag", "hint", "conf_range"}),
            "resolve": frozenset({"tag", "was", "now", "evidence", "why"}),
            "obstruct": frozenset({"tag", "evidence", "note"}),
            "retract": frozenset({"tag", "value", "evidence", "source"}),
            "schema_extend": frozenset({"name", "fields", "refused"}),
            "merge": frozenset({"n_tags"}),
        }

        is_legacy_merge_restore = (
            raw_ms is not None
            and "_ops" not in state
            and "_b_from_rebased" not in state
            and "_merge_tag_lines" not in state
        )
        merge_anchor_ss = rebuilt_ops[0].anchor if (raw_ms is not None and rebuilt_ops) else None

        def _backfill_legacy_merge_ground(t_cur: str, ev_cur: tuple[str, ...]) -> tuple[str, ...]:
            if not is_legacy_merge_restore or merge_anchor_ss is None:
                return ev_cur
            defs_cur = rebuilt_defining.get(t_cur)
            if defs_cur and all(a == merge_anchor_ss for a in defs_cur) and merge_anchor_ss not in ev_cur:
                return ev_cur + (merge_anchor_ss,)
            return ev_cur

        def _validate_restored_evidence(
            ev_raw: Any, required: bool, what_op: str, op_idx_cur: int
        ) -> tuple[str, ...]:
            if ev_raw is None:
                if required:
                    raise KernelError(E_BAD_OP, f"restored {what_op} requires evidence=[...]", op_idx_cur)
                return ()
            if type(ev_raw) is str:
                ev_raw = [ev_raw]
            if not _is_exact_seq_type(ev_raw):
                raise KernelError(E_BAD_OP, f"restored {what_op} evidence must be a list or tuple", op_idx_cur)
            ev_pass1: list[str] = []
            for item_ev in ev_raw:
                if item_ev is None:
                    raise KernelError(E_NULL_VALUE, "restored evidence entry None is invalid", op_idx_cur)
                if type(item_ev) is not str:
                    raise KernelError(
                        E_BAD_OP,
                        f"restored evidence entry {_safe_repr(item_ev)} must be a string",
                        op_idx_cur,
                    )
                ev_pass1.append(item_ev)
            if required and not ev_pass1:
                raise KernelError(E_BAD_OP, f"restored {what_op} requires non-empty evidence", op_idx_cur)
            ev_out: list[str] = []
            for item_ev in ev_pass1:
                if not item_ev.startswith("#"):
                    ev_out.append(chk_tmp._validate_provenance_label(item_ev, what="restored evidence source label"))
                else:
                    chk_tmp._validate_no_control(item_ev, "restored evidence anchor", allow_tab=False)
                    for ch_cf_re in item_ev:
                        if unicodedata.category(ch_cf_re) == "Cf":
                            raise KernelError(
                                E_BAD_OP,
                                f"restored evidence anchor contains Unicode format character U+{ord(ch_cf_re):04X}",
                                op_idx_cur,
                            )
                    if item_ev not in rebuilt_anchors:
                        raise KernelError(
                            E_BAD_ANCHOR,
                            f"restored {what_op} cites absent or non-prior anchor {item_ev}",
                            op_idx_cur,
                        )
                    if rebuilt_anchors[item_ev] >= op_idx_cur:
                        raise KernelError(
                            E_BAD_ANCHOR,
                            f"restored {what_op} anchor {item_ev} is not strictly prior",
                            op_idx_cur,
                        )
                    ev_out.append(item_ev)
            return tuple(ev_out)

        for op_i, e_op in enumerate(rebuilt_ops):
            m_num = re.match(r"^#[a-z]([0-9]+)$", e_op.anchor)
            cnt_num = int(m_num.group(1)) if m_num else (rebuilt_counters.get(e_op.kind, 0) + 1)
            if cnt_num > rebuilt_counters.get(e_op.kind, 0):
                rebuilt_counters[e_op.kind] = cnt_num
            f_op = e_op.fields
            extra_fkeys = sorted(set(f_op.keys()) - allowed_fields_by_kind[e_op.kind])
            if extra_fkeys:
                raise KernelError(
                    E_BAD_OP,
                    f"restored {e_op.kind} carries undeclared field(s) {extra_fkeys}",
                    op_i,
                )
            try:
                if e_op.kind == "merge":
                    nt_val = f_op.get("n_tags")
                    if e_op.lvl != 1 or type(nt_val) is not int or nt_val != len(m_plines):
                        raise KernelError(E_BAD_OP, "invalid restored merge fields or lvl", op_i)
                    _check_bounded_int(nt_val, "restored merge n_tags", op_i)
                    norm_fields: dict[str, Any] = {"n_tags": nt_val}
                elif e_op.kind in ("observe", "infer", "retract"):
                    if "tag" not in f_op or f_op["tag"] is None:
                        raise KernelError(E_BAD_OP, f"restored {e_op.kind} requires tag=", op_i)
                    t_op = chk_tmp._validate_ident(f_op["tag"], what="restored tag")
                    if "value" not in f_op or f_op["value"] is None:
                        raise KernelError(E_BAD_OP, f"restored {e_op.kind} requires value=", op_i)
                    v_op = chk_tmp._validate_non_nullish_value(f_op["value"], what=f"restored {e_op.kind} value")
                    if e_op.kind == "observe":
                        r_raw = f_op.get("rail", "T")
                        if type(r_raw) is not str or r_raw not in ("T", "F", "U", "C"):
                            raise KernelError(E_BAD_OP, f"invalid restored rail {_safe_repr(r_raw)}", op_i)
                        r_op = r_raw
                        src_raw = f_op.get("source")
                        src_op = (
                            None
                            if src_raw is None
                            else chk_tmp._validate_provenance_label(src_raw, what="restored observe source")
                        )
                        ev_op = _validate_restored_evidence(
                            f_op.get("evidence"), required=False, what_op="observe", op_idx_cur=op_i
                        )
                        if r_op in ("F", "C") and src_op is None and not ev_op and t_op not in rebuilt_tag_seen:
                            raise KernelError(
                                E_UNGROUNDED,
                                f"restored observe {t_op!r} with rail ^{r_op} has no ground or prior mention",
                                op_i,
                            )
                        conf_op = None
                    elif e_op.kind == "infer":
                        ev_op = _validate_restored_evidence(
                            f_op.get("evidence"), required=True, what_op="infer", op_idx_cur=op_i
                        )
                        r_raw = f_op.get("rail", "T")
                        if type(r_raw) is not str or r_raw not in ("T", "F", "U", "C"):
                            raise KernelError(E_BAD_OP, f"invalid restored rail {_safe_repr(r_raw)}", op_i)
                        r_op = r_raw
                        conf_op = chk_tmp._opt_conf({"conf": f_op.get("conf")})
                        src_raw = f_op.get("source")
                        src_op = (
                            None
                            if src_raw is None
                            else chk_tmp._validate_provenance_label(src_raw, what="restored infer source")
                        )
                    else:
                        r_op = "F"
                        ev_op = _validate_restored_evidence(
                            f_op.get("evidence"), required=False, what_op="retract", op_idx_cur=op_i
                        )
                        src_raw = f_op.get("source")
                        src_op = (
                            None
                            if src_raw is None
                            else chk_tmp._validate_provenance_label(src_raw, what="restored retract source")
                        )
                        if not ev_op and src_op is None and t_op not in rebuilt_tag_seen:
                            raise KernelError(
                                E_UNGROUNDED,
                                f"restored retract {t_op!r} has no ground or prior mention",
                                op_i,
                            )
                        conf_op = None
                    needs_def_anchor = e_op.kind in ("infer", "retract") or bool(ev_op)
                    if needs_def_anchor:
                        ev_op = _backfill_legacy_merge_ground(t_op, ev_op)
                    if needs_def_anchor and rebuilt_defining.get(t_op):
                        if not any(a in rebuilt_defining[t_op] for a in ev_op):
                            raise KernelError(
                                E_BAD_ANCHOR,
                                f"restored {e_op.kind} on {t_op!r} cites {ev_op}, missing defining anchor in {rebuilt_defining[t_op]}",
                                op_i,
                            )
                    if e_op.kind == "infer":
                        norm_fields = {
                            "tag": t_op,
                            "value": v_op,
                            "rail": r_op,
                            "evidence": ev_op,
                            "conf": conf_op,
                            "source": src_op,
                        }
                    elif e_op.kind == "observe":
                        norm_fields = {
                            "tag": t_op,
                            "value": v_op,
                            "rail": r_op,
                            "source": src_op,
                            "evidence": ev_op,
                        }
                    else:
                        norm_fields = {
                            "tag": t_op,
                            "value": v_op,
                            "evidence": ev_op,
                            "source": src_op,
                        }
                    rebuilt_defining.setdefault(t_op, []).append(e_op.anchor)
                    rebuilt_tag_seen.setdefault(t_op, op_i)
                    rebuilt_events.append((op_i, t_op, e_op.lvl, r_op, "accrue"))
                    inc_op = atom_for_rail(r_op)
                    rebuilt_joined[t_op] = merge(rebuilt_joined.get(t_op, UNK), inc_op)
                    rebuilt_per_level[(t_op, e_op.lvl)] = merge(
                        rebuilt_per_level.get((t_op, e_op.lvl), UNK), inc_op
                    )
                    if r_op in ("T", "F", "C") and rebuilt_joined[t_op].rail == "C":
                        record_con_onset(rebuilt_con_first, rebuilt_closed_at, t_op, op_i)
                elif e_op.kind == "act":
                    if e_op.lvl != 1:
                        raise KernelError(E_BAD_OP, "restored act lvl must be 1", op_i)
                    if "verb" not in f_op or f_op["verb"] is None:
                        raise KernelError(E_BAD_OP, "restored act requires verb=", op_i)
                    verb_op = chk_tmp._validate_non_nullish_value(
                        f_op["verb"], what="restored act verb", is_act_verb=True
                    )
                    verb_cl = _clean_ws(verb_op)
                    mq_vb = _QUOTED_SURFACE_RE.match(verb_cl)
                    verb_in = _clean_ws(mq_vb.group(1)) if mq_vb is not None else verb_cl
                    verb_kw_s = "_".join(verb_in.split())
                    if (
                        _has_deletion_verb_head(verb_cl)
                        or _has_deletion_verb_head(verb_in)
                        or G6_ACT_VERB_DELETE_RE.match(verb_in)
                        or G6_ACT_VERB_DELETE_RE.match(verb_kw_s)
                    ):
                        raise KernelError(E_NULL_VALUE, f"restored act verb {verb_op!r} is a deletion keyword", op_i)
                    rsn_raw = f_op.get("reason")
                    rsn_op = (
                        None
                        if rsn_raw is None
                        else chk_tmp._validate_non_nullish_value(rsn_raw, what="restored act reason")
                    )
                    raw_p = f_op.get("params")
                    params_op: dict[str, Any] = {}
                    if raw_p is not None:
                        if not (type(raw_p) is dict or type(raw_p) is MappingProxyType):
                            raise KernelError(E_BAD_OP, "restored act params must be a dict", op_i)
                        for pk, pv in raw_p.items():
                            key_s = chk_tmp._validate_ident(pk, what="restored act param key")
                            if pv is None:
                                raise KernelError(
                                    E_NULL_VALUE,
                                    f"restored act param {key_s}=None nulls a value",
                                    op_i,
                                )
                            chk_tmp._validate_non_nullish_value(pv, what=f"restored act {key_s}")
                            if key_s == "reason" and rsn_op is not None and not (
                                type(pv) is type(rsn_op) and pv == rsn_op and _v(pv) == _v(rsn_op)
                            ):
                                raise KernelError(
                                    E_BAD_OP,
                                    "conflicting 'reason' in restored act.params and top-level reason=",
                                    op_i,
                                )
                            params_op[key_s] = pv
                    norm_fields = {"verb": verb_op, "params": params_op, "reason": rsn_op}
                elif e_op.kind == "query":
                    if e_op.lvl != 1:
                        raise KernelError(E_BAD_OP, "restored query lvl must be 1", op_i)
                    if "tag" not in f_op or f_op["tag"] is None:
                        raise KernelError(E_BAD_OP, "restored query requires tag=", op_i)
                    t_op = chk_tmp._validate_ident(
                        f_op["tag"], what="restored query tag", forbid_nullish=True, void_tag=True
                    )
                    hint_raw = f_op.get("hint")
                    hint_op = (
                        None
                        if hint_raw is None
                        else chk_tmp._validate_non_nullish_value(hint_raw, what="restored query hint")
                    )
                    cr_raw = f_op.get("conf_range")
                    cr_op: tuple[int | float, int | float] | None = None
                    if cr_raw is not None:
                        if not (_is_exact_seq_type(cr_raw) and len(cr_raw) == 2):
                            raise KernelError(E_BAD_OP, "restored query conf_range must be [lo, hi]", op_i)
                        lo_s, hi_s = cr_raw
                        if (
                            not _is_exact_num_type(lo_s)
                            or not _is_exact_num_type(hi_s)
                            or (type(lo_s) is float and not math.isfinite(lo_s))
                            or (type(hi_s) is float and not math.isfinite(hi_s))
                        ):
                            raise KernelError(E_BAD_OP, "invalid restored query conf_range", op_i)
                        _check_bounded_int(lo_s, "restored conf_range lo", op_i)
                        _check_bounded_int(hi_s, "restored conf_range hi", op_i)
                        max_f_s = float(1 << _MAX_INT_BITS)
                        if lo_s < 0 or hi_s < 0 or lo_s > hi_s or lo_s >= max_f_s or hi_s >= max_f_s:
                            raise KernelError(E_BAD_OP, "restored query conf_range out of bounds", op_i)
                        cr_op = (
                            0.0 if (type(lo_s) is float and lo_s == 0) else lo_s,
                            0.0 if (type(hi_s) is float and hi_s == 0) else hi_s,
                        )
                    norm_fields = {"tag": t_op, "hint": hint_op, "conf_range": cr_op}
                    rebuilt_void_since.setdefault(t_op, op_i)
                    rebuilt_tag_seen.setdefault(t_op, op_i)
                elif e_op.kind == "resolve":
                    if "tag" not in f_op or f_op["tag"] is None:
                        raise KernelError(E_BAD_OP, "restored resolve requires tag=", op_i)
                    t_op = chk_tmp._validate_ident(f_op["tag"], what="restored resolve tag")
                    raw_now = f_op.get("now")
                    raw_was = f_op.get("was")
                    if type(raw_now) is not str or type(raw_was) is not str:
                        raise KernelError(E_BAD_OP, "restored resolve was/now must be str", op_i)
                    now_op = raw_now.upper()
                    was_op = raw_was.upper()
                    if now_op not in ("T", "F") or was_op not in ("U", "C"):
                        raise KernelError(E_BAD_OP, "invalid restored resolve was/now", op_i)
                    ev_op = _validate_restored_evidence(
                        f_op.get("evidence"), required=True, what_op="resolve", op_idx_cur=op_i
                    )
                    if "why" not in f_op or f_op["why"] is None:
                        raise KernelError(E_BAD_OP, "restored resolve requires why=", op_i)
                    why_op = chk_tmp._validate_non_nullish_value(f_op["why"], what="restored resolve why")
                    ev_op = _backfill_legacy_merge_ground(t_op, ev_op)
                    if rebuilt_defining.get(t_op) and not any(a in rebuilt_defining[t_op] for a in ev_op):
                        raise KernelError(
                            E_BAD_ANCHOR,
                            f"restored resolve on {t_op!r} cites {ev_op}, missing defining anchor in {rebuilt_defining[t_op]}",
                            op_i,
                        )
                    cited_op = {rebuilt_anchors[a] for a in ev_op if a.startswith("#") and a in rebuilt_anchors}
                    object.__setattr__(chk_tmp, "_events", rebuilt_events)
                    readings_op: set[str] = set()
                    for ex_op in (cited_op, set()):
                        readings_op |= chk_tmp._replay_readings(t_op, e_op.lvl, ex_op)
                    expected_was = "C" if "C" in readings_op else ("U" if "U" in readings_op else None)
                    if expected_was is None or was_op not in readings_op:
                        raise KernelError(
                            E_NOT_OPEN,
                            f"restored resolve {t_op!r}: was={was_op} not in {sorted(readings_op)}",
                            op_i,
                        )
                    if was_op != expected_was:
                        raise KernelError(
                            E_BAD_OP,
                            f"restored resolve {t_op!r}: was={was_op} must match canonical {expected_was!r} for {sorted(readings_op)}",
                            op_i,
                        )
                    norm_fields = {
                        "tag": t_op,
                        "was": was_op,
                        "now": now_op,
                        "evidence": ev_op,
                        "why": why_op,
                    }
                    set_op = atom_for_rail(now_op)
                    rebuilt_tag_seen.setdefault(t_op, op_i)
                    rebuilt_events.append((op_i, t_op, e_op.lvl, now_op, "set"))
                    rebuilt_joined[t_op] = set_op
                    rebuilt_per_level[(t_op, e_op.lvl)] = set_op
                    rebuilt_closed_at[t_op] = op_i
                elif e_op.kind == "obstruct":
                    if e_op.lvl != 1:
                        raise KernelError(E_BAD_OP, "restored obstruct lvl must be 1", op_i)
                    if "tag" not in f_op or f_op["tag"] is None:
                        raise KernelError(E_BAD_OP, "restored obstruct requires tag=", op_i)
                    t_op = chk_tmp._validate_ident(f_op["tag"], what="restored obstruct tag")
                    ev_op = _validate_restored_evidence(
                        f_op.get("evidence"), required=True, what_op="obstruct", op_idx_cur=op_i
                    )
                    note_raw = f_op.get("note")
                    note_op = (
                        None
                        if note_raw is None
                        else chk_tmp._validate_non_nullish_value(note_raw, what="restored obstruct note")
                    )
                    ev_op = _backfill_legacy_merge_ground(t_op, ev_op)
                    if rebuilt_defining.get(t_op) and not any(a in rebuilt_defining[t_op] for a in ev_op):
                        raise KernelError(
                            E_BAD_ANCHOR,
                            f"restored obstruct on {t_op!r} cites {ev_op}, missing defining anchor in {rebuilt_defining[t_op]}",
                            op_i,
                        )
                    norm_fields = {"tag": t_op, "evidence": ev_op, "note": note_op}
                    rebuilt_closed_at[t_op] = op_i
                elif e_op.kind == "schema_extend":
                    if e_op.lvl != 1:
                        raise KernelError(E_BAD_OP, "restored schema_extend lvl must be 1", op_i)
                    raw_sf = f_op.get("fields")
                    if not _is_exact_seq_type(raw_sf) or not raw_sf:
                        raise KernelError(E_BAD_OP, "restored schema_extend requires non-empty fields", op_i)
                    val_sf: list[str] = []
                    for x_f in raw_sf:
                        if x_f is None:
                            raise KernelError(E_NULL_VALUE, "restored schema_extend field=None is invalid", op_i)
                        val_sf.append(chk_tmp._validate_ident(x_f, what="restored schema field", forbid_nullish=True))
                    dropped_sf = [prev_f for prev_f in rebuilt_schema_fields if prev_f not in val_sf]
                    if dropped_sf:
                        raise KernelError(
                            E_NONCONSERVATIVE,
                            f"restored schema_extend drops {dropped_sf}",
                            op_i,
                        )
                    rebuilt_schema_fields = list(dict.fromkeys(rebuilt_schema_fields + val_sf))
                    if "name" not in f_op or f_op["name"] is None:
                        raise KernelError(E_BAD_OP, "restored schema_extend requires name=", op_i)
                    inferred_schema_name = chk_tmp._validate_ident(
                        f_op["name"], what="restored schema name", forbid_nullish=True, allow_plus=True
                    )
                    ref_raw = f_op.get("refused")
                    ref_op = (
                        None
                        if ref_raw is None
                        else chk_tmp._validate_ident(ref_raw, what="restored schema refused field", forbid_nullish=True)
                    )
                    norm_fields = {
                        "name": inferred_schema_name,
                        "fields": tuple(rebuilt_schema_fields),
                        "refused": ref_op,
                    }
                else:
                    raise KernelError(E_BAD_OP, f"unknown restored op {e_op.kind!r}", op_i)
                rebuilt_ops[op_i] = _Emitted(
                    kind=e_op.kind,
                    anchor=e_op.anchor,
                    fields=_freeze_fields(norm_fields),
                    lvl=e_op.lvl,
                    line_num=e_op.line_num,
                )
            except KernelError as kerr:
                kerr.op_index = op_i
                raise
            except Exception as exc:  # noqa: BLE001
                raise KernelError(E_BAD_OP, f"malformed restored op {e_op.kind!r}: {exc}", op_i) from None
            rebuilt_anchors[e_op.anchor] = op_i

        final_schema_name = (
            inferred_schema_name
            if (
                not has_explicit_schema_name
                or (
                    is_legacy_merge_restore
                    and explicit_schema_name == "doc"
                    and inferred_schema_name != "doc"
                    and not any(e_k.kind == "schema_extend" for e_k in rebuilt_ops)
                )
            )
            else explicit_schema_name
        )

        # Validate completely on an isolated temporary Session BEFORE mutating `self` (atomic failure safety):
        tmp = Session.__new__(Session)
        object.__setattr__(tmp, "_closed", False)
        object.__setattr__(tmp, "_closed_render", None)
        object.__setattr__(tmp, "doc_id", doc_id)
        object.__setattr__(tmp, "kind", kind)
        object.__setattr__(tmp, "schema_name", final_schema_name)
        object.__setattr__(tmp, "_ops", rebuilt_ops)
        object.__setattr__(tmp, "_joined", rebuilt_joined)
        object.__setattr__(tmp, "_per_level", rebuilt_per_level)
        object.__setattr__(tmp, "_counters", rebuilt_counters)
        object.__setattr__(tmp, "_anchors", rebuilt_anchors)
        object.__setattr__(tmp, "_tag_seen", rebuilt_tag_seen)
        object.__setattr__(tmp, "_void_since", rebuilt_void_since)
        object.__setattr__(tmp, "_closed_at", rebuilt_closed_at)
        object.__setattr__(tmp, "_con_first", rebuilt_con_first)
        object.__setattr__(tmp, "_events", rebuilt_events)
        object.__setattr__(tmp, "_defining", rebuilt_defining)
        object.__setattr__(tmp, "_schema_fields", rebuilt_schema_fields)
        object.__setattr__(tmp, "_merge_sections", canonical_ms)
        object.__setattr__(tmp, "_merge_tag_lines", rebuilt_merge_lines)
        object.__setattr__(tmp, "_temp_anchor_lines", rebuilt_temp_lines)
        object.__setattr__(tmp, "_next_surface_line", cur_ln)
        for op_i_chk, e_op_chk in enumerate(rebuilt_ops):
            if e_op_chk.kind == "merge":
                continue
            try:
                frag_chk = tmp._render_one(e_op_chk, rebuilt_temp_lines)
                tmp._verify_rendered_text(frag_chk, expected_op=e_op_chk)
            except KernelError as kerr_chk:
                kerr_chk.op_index = op_i_chk
                raise
            except Exception as exc:  # noqa: BLE001
                raise KernelError(E_BAD_OP, f"restored op render failed: {exc}", op_i_chk) from None
        if tmp._ops or tmp._merge_sections is not None:
            tmp._verify_surface_gates(tmp.render(), check_closure=False)
        if state.get("_closed", False):
            tmp.close()

        for slot_name in Session.__slots__:
            if slot_name != "_closed":
                _set_session_slot(self, slot_name, getattr(tmp, slot_name))
        _set_session_slot(self, "_closed", tmp._closed)

    # ── public API ─────────────────────────────────────────────────────────

    def apply(self, op: dict[str, Any]) -> str:
        """Apply one IR op. Returns its anchor id, or raises KernelError."""
        _require_session_initialized(self)
        if self._closed:
            raise KernelError(E_BAD_OP, "session is closed", len(self._ops))
        if type(self.kind) is not str or self.kind not in _VALID_SESSION_KINDS:
            raise KernelError(
                E_BAD_OP,
                f"invalid Session kind {_safe_repr(self.kind)}",
                len(self._ops),
            )
        if type(op) is not dict:
            raise KernelError(E_BAD_OP, f"op must be a dict, got {_safe_type_name(op)}",
                              len(self._ops))
        if any(type(k) is not str for k in op):
            raise KernelError(E_BAD_OP, "op dict keys must be str", len(self._ops))
        kind = op.get("op")
        if type(kind) is not str or kind not in OPS:
            raise KernelError(E_BAD_OP, f"unknown op {_safe_repr(kind)}; expected one of "
                              f"{', '.join(OPS)}", len(self._ops))
        extra_keys = sorted(set(op.keys()) - _ALLOWED_OP_INPUT_KEYS[kind])
        if extra_keys:
            raise KernelError(
                E_BAD_OP,
                f"undeclared field(s) {extra_keys} for op {kind!r}; allowed keys are {sorted(_ALLOWED_OP_INPUT_KEYS[kind])}",
                len(self._ops),
            )
        if self.kind in _MERGE_SESSION_KINDS and not self._ops and kind != "merge":
            raise KernelError(
                E_BAD_OP,
                f"session with kind={self.kind!r} requires 'merge' as its initial op",
                0,
            )
        # Stamp the op index centrally. Most raise sites are deep in helpers
        # (anchor checks, rail checks) that have no reason to know it, and a
        # missing index silently reads as "op 0" downstream — which made batch
        # mode regenerate the FIRST op every time instead of the failing one.
        try:
            return getattr(self, f"_op_{kind}")(op)
        except KernelError as e:
            if e.op_index is None:
                e.op_index = len(self._ops)
            raise

    def apply_all(self, ops: Iterable[dict[str, Any]]) -> list[str]:
        """
        Batch mode (SPEC.md §14). Applies in order; the first failure raises with
        its op_index so the caller can regenerate ONLY that op.
        """
        _require_session_initialized(self)
        return [self.apply(o) for o in ops]

    def close(self) -> None:
        """
        Discharge the closure obligations (SPEC.md §14).

        This is where G3 and G4 stop being after-the-fact checks and become a
        conversational obligation: a conflict raised and never settled, or a
        query asked and never answered, refuses to close and names the tag.
        """
        # Discharge means "this tag carries a closure record strictly after its
        # open onset":
        # - Void obligations (`G4`): track first `?tag` onset; an obstruction
        #   followed by a re-stated question (`?tag`) still closes.
        # - Conflict obligations (`G3-RECONFLICT`, v2.2): track the active
        #   conflict episode onset via `record_con_onset`. After a closure, any
        #   new explicit `^C` or `T`/`F`/`C` assertion whose state lands in `CON`
        #   advances `_con_first[tag]`, requiring a new closure strictly after it.
        _require_session_initialized(self)
        if self._closed:
            raise KernelError(E_BAD_OP, "session is already closed", len(self._ops))
        if type(self.kind) is not str or self.kind not in _VALID_SESSION_KINDS:
            raise KernelError(E_BAD_OP, f"invalid Session kind {_safe_repr(self.kind)}", len(self._ops))
        if not self._ops:
            raise KernelError(E_BAD_OP, "cannot close an empty session (no ops applied)", 0)
        if (self.kind in _MERGE_SESSION_KINDS) != (self._merge_sections is not None):
            raise KernelError(
                E_BAD_OP,
                f"session kind={self.kind!r} is inconsistent with merge state",
                len(self._ops),
            )
        open_cons = self._open_cons()
        if open_cons:
            raise KernelError(
                E_OPEN_CON,
                f"conflict left open on {open_cons}; resolve or obstruct each "
                f"before closing")
        open_voids = self._open_voids()
        if open_voids:
            raise KernelError(
                E_OPEN_VOID,
                f"query left open on {open_voids}; resolve or obstruct each "
                f"before closing")
        rendered_final = self.render()
        self._verify_surface_gates(rendered_final, check_closure=True)
        _set_session_slot(self, "_ops", tuple(self._ops))
        _set_session_slot(self, "_joined", MappingProxyType(dict(self._joined)))
        _set_session_slot(self, "_per_level", MappingProxyType(dict(self._per_level)))
        _set_session_slot(self, "_counters", MappingProxyType(dict(self._counters)))
        _set_session_slot(self, "_anchors", MappingProxyType(dict(self._anchors)))
        _set_session_slot(self, "_tag_seen", MappingProxyType(dict(self._tag_seen)))
        _set_session_slot(self, "_void_since", MappingProxyType(dict(self._void_since)))
        _set_session_slot(self, "_closed_at", MappingProxyType(dict(self._closed_at)))
        _set_session_slot(self, "_con_first", MappingProxyType(dict(self._con_first)))
        _set_session_slot(self, "_events", tuple(self._events))
        _set_session_slot(
            self,
            "_defining",
            MappingProxyType({k: tuple(v) for k, v in self._defining.items()}),
        )
        _set_session_slot(self, "_schema_fields", tuple(self._schema_fields))
        _set_session_slot(self, "_merge_tag_lines", MappingProxyType(dict(self._merge_tag_lines)))
        _set_session_slot(self, "_temp_anchor_lines", MappingProxyType(dict(self._temp_anchor_lines)))
        _set_session_slot(self, "_closed_render", rendered_final)
        _set_session_slot(self, "_closed", True)

    def _verify_surface_gates(self, text: str, check_closure: bool, is_merge: bool = False) -> None:
        """Self-contained verification of G1, G2, (G3, G4 on close), G5, G6, G7, G8, and lexical G9."""
        lines = _parse_flat_wcy(text)
        probs = g6_problems(lines)
        if probs:
            raise KernelError(E_NULL_VALUE, probs[0], len(self._ops))
        if not lines or len(lines) != _count_lines(text):
            raise KernelError(E_BAD_OP, "rendered document failed full G1 line parse", len(self._ops))
        try:
            doc_g2 = document_from_lines(strip_dual_annotation_slots(lines), label="doc")
            merged_g2 = merge_documents(doc_g2, doc_g2)
            for b_idx, blk in doc_g2.blocks.items():
                for t_g2, rec_g2 in blk.items():
                    other_g2 = merged_g2.blocks.get(b_idx, {}).get(t_g2)
                    if other_g2 is None or other_g2.state != rec_g2.state:
                        raise KernelError(E_BAD_OP, f"G2 idempotence failed on {t_g2!r}", len(self._ops))
        except KernelError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise KernelError(E_BAD_OP, f"G2 document build/merge failed: {exc}", len(self._ops)) from None

        if is_merge or self.kind in _MERGE_SESSION_KINDS or self._merge_sections is not None or has_merge_section_roles(text):
            extracted_secs, seen_sec_names = extract_merge_sections(text)
            if extracted_secs is None:
                raise KernelError(
                    E_BAD_OP,
                    f"G8 missing or non-distinct merge sections (saw {seen_sec_names})",
                    len(self._ops),
                )
            src_a, src_b, merged_sec = extracted_secs
            try:
                da = document_from_lines(strip_dual_annotation_slots(flatten(parse_wcy(src_a))), label="A")
                db = document_from_lines(strip_dual_annotation_slots(flatten(parse_wcy(src_b))), label="B")
                exp_m = merge_documents(da, db)
                act_m = document_from_lines(strip_dual_annotation_slots(flatten(parse_wcy(merged_sec))), label="M")
            except Exception as exc:  # noqa: BLE001
                raise KernelError(E_BAD_OP, f"G8 merge replay failed: {exc}", len(self._ops)) from None
            exp_states = {t: exp_m.state(t) for t in exp_m.tags()}
            act_states = {t: act_m.state(t) for t in act_m.tags()}
            if exp_states != act_states:
                raise KernelError(
                    E_BAD_OP,
                    f"G8 merge replay mismatch: expected {exp_states}, got {act_states}",
                    len(self._ops),
                )

        iso_bounds_vsg = merge_source_bounds_by_line(text)
        vc_vsg = valid_closure_line_nums(lines, iso_bounds=iso_bounds_vsg)
        line_nums = {l.line_num for l in lines}
        seen_tag_lines: dict[str, list[int]] = {}
        def_lines: dict[str, list[int]] = {}
        con_first_ln: dict[str, int] = {}
        con_last_closed_ln: dict[str, int] = {}
        void_first_ln: dict[str, int] = {}
        closures_ln: dict[str, list[int]] = {}
        sim_state: dict[str, Atom] = {}

        for l in lines:
            sec_lo_l, sec_hi_l = iso_bounds_vsg.get(l.line_num, (1, 0))
            for ref in l.from_refs:
                if ref < 1 or ref >= l.line_num or ref not in line_nums:
                    raise KernelError(
                        E_BAD_ANCHOR,
                        f"line {l.line_num}: numeric from={ref} is not a real strictly prior line",
                        len(self._ops),
                    )
                if ref < sec_lo_l:
                    raise KernelError(
                        E_BAD_ANCHOR,
                        f"line {l.line_num}: numeric from={ref} crosses independent merge source boundary",
                        len(self._ops),
                    )
            for lab in l.from_labels:
                self._validate_provenance_label(
                    lab, what=f"line {l.line_num} from", already_g6_checked=True
                )
            for vt in l.void_tags:
                void_first_ln.setdefault(vt, l.line_num)
            raw_toks_l = _raw_slot_tokens(l)
            rails_l = _gate_rail_slots(l)
            if l.kind == "obstruction" and l.line_num in vc_vsg:
                tgt_obs = l.record.target
                closures_ln.setdefault(tgt_obs, []).append(l.line_num)
                con_last_closed_ln[tgt_obs] = l.line_num
            if l.kind == "resolve":
                rec = l.record
                tgt = rec.target if rec is not None else None
                if not tgt:
                    raise KernelError(E_BAD_OP, f"line {l.line_num}: resolve without target", len(self._ops))
                now_u = (rec.now or "").upper() if rec is not None else ""
                was_u = (rec.was or "").upper() if rec is not None else ""
                if now_u not in ("T", "F"):
                    raise KernelError(E_BAD_OP, f"line {l.line_num}: invalid resolve now={rec.now!r}", len(self._ops))
                if was_u not in ("U", "C"):
                    raise KernelError(E_BAD_OP, f"line {l.line_num}: invalid resolve was={rec.was!r}", len(self._ops))
                for sl_r in l.slots:
                    if not sl_r.is_void and sl_r.key not in ("why", "note") and sl_r.rail != "T":
                        raise KernelError(
                            E_BAD_OP,
                            f"line {l.line_num}: resolve slot {sl_r.key or sl_r.value!r} carries non-asserting rail ^{sl_r.rail}",
                            len(self._ops),
                        )
                if not l.from_refs and not l.from_labels:
                    raise KernelError(E_UNGROUNDED, f"line {l.line_num}: resolve carries no from=", len(self._ops))
                if not is_valid_closure_record(
                    l, valid_line_nums=line_nums, sec_lo=sec_lo_l, check_prior_state=False
                ):
                    raise KernelError(E_BAD_OP, f"line {l.line_num}: malformed resolve record", len(self._ops))
                valid_scope_refs_l = {r for r in l.from_refs if sec_lo_l <= r < l.line_num and r in line_nums}
                readings_chk: set[str] = set()
                for ex_s in (valid_scope_refs_l, set()):
                    j_s, pl_s = _pre_state_before(
                        lines, l.line_num, ex_s, valid_closures=vc_vsg, iso_bounds=iso_bounds_vsg
                    )
                    readings_chk.add(pl_s.get((tgt, l.lvl), "U"))
                    readings_chk.add(j_s.get(tgt, "U"))
                if was_u not in readings_chk:
                    raise KernelError(E_NOT_OPEN, f"line {l.line_num}: was={was_u} not in {sorted(readings_chk)}", len(self._ops))
                if l.line_num not in vc_vsg:
                    raise KernelError(
                        E_BAD_OP,
                        f"line {l.line_num}: resolve record rejected by closure validator",
                        len(self._ops),
                    )
                closures_ln.setdefault(tgt, []).append(l.line_num)
                con_last_closed_ln[tgt] = l.line_num
                sim_state[tgt] = atom_for_rail(now_u)
            elif l.kind == "normal":
                for rtag, rrail in rails_l:
                    sim_state[rtag] = merge(sim_state.get(rtag, UNK), self._safe_atom(rrail))
                    if rrail in ("T", "F", "C") and sim_state[rtag].rail == "C":
                        record_con_onset(con_first_ln, con_last_closed_ln, rtag, l.line_num)
            for rtag_c, rrail_c in rails_l:
                if rrail_c == "C":
                    record_con_onset(con_first_ln, con_last_closed_ln, rtag_c, l.line_num)
            anc_tags_l = line_anchor_tags(l, raw_toks_l) if l.phase in (".", ":") else []
            if l.from_refs and anc_tags_l:
                for atag_l in anc_tags_l:
                    cands_d = [c for c in def_lines.get(atag_l, []) if c >= sec_lo_l]
                    if cands_d and not any(c in l.from_refs for c in cands_d):
                        raise KernelError(
                            E_BAD_ANCHOR,
                            f"line {l.line_num}: tag {atag_l!r} cited {l.from_refs}, expected one of {cands_d}",
                            len(self._ops),
                        )
            if rails_l:
                grounded_l = bool(l.from_refs or l.from_labels)
                for rtag_l, rrail_l in rails_l:
                    prior_seen_l = any(ln_s >= sec_lo_l for ln_s in seen_tag_lines.get(rtag_l, ()))
                    if rrail_l in ("F", "C") and not grounded_l and not prior_seen_l:
                        raise KernelError(
                            E_UNGROUNDED,
                            f"line {l.line_num}: {rtag_l}^{rrail_l} has no ground or prior mention",
                            len(self._ops),
                        )
            for stag_l in _gate_seen_tags(l):
                seen_tag_lines.setdefault(stag_l, []).append(l.line_num)
            for dtag_l in anc_tags_l:
                def_lines.setdefault(dtag_l, []).append(l.line_num)

        vr = validate_wcy(lines)
        if vr.errors:
            raise KernelError(E_BAD_OP, vr.errors[0], len(self._ops))

        if check_closure:
            unclosed_c = [
                t for t, ln_c in sorted(con_first_ln.items())
                if (c_ln := con_last_closed_ln.get(t)) is None or c_ln <= ln_c
            ]
            if unclosed_c:
                raise KernelError(E_OPEN_CON, f"conflict left open on {unclosed_c}", len(self._ops))
            unclosed_v = [t for t, ln_v in sorted(void_first_ln.items()) if not any(c > ln_v for c in closures_ln.get(t, []))]
            if unclosed_v:
                raise KernelError(E_OPEN_VOID, f"query left open on {unclosed_v}", len(self._ops))

    def state(self, tag: str) -> str:
        _require_session_initialized(self)
        return self._joined.get(tag, UNK).rail

    def _open_cons(self) -> list[str]:
        """Tags whose active conflict episode onset has no strictly later closure record (c > onset, matching G3-RECONFLICT)."""
        return sorted(
            t for t, onset in self._con_first.items()
            if (c := self._closed_at.get(t)) is None or c <= onset
        )

    def _open_voids(self) -> list[str]:
        """Tags whose first query onset has no later target-explicit closure record (strict c > onset)."""
        return sorted(
            t for t, onset in self._void_since.items()
            if (c := self._closed_at.get(t)) is None or c <= onset
        )

    def open_obligations(self) -> dict[str, list[str]]:
        """What close() would currently complain about — for tool-call mode."""
        _require_session_initialized(self)
        return {
            "open_con": self._open_cons(),
            "open_void": self._open_voids(),
        }

    def annotation(self) -> list[dict[str, Any]]:
        """Family annotation, native rather than recovered (SPEC.md §14)."""
        _require_session_initialized(self)
        out = []
        for e in self._ops:
            fam = OP_FAMILY.get(e.kind)
            if fam and e.line_num:
                out.append({"line": e.line_num, "family": fam,
                            "anchor": e.anchor, "op": e.kind})
        return out

    # ── ops ────────────────────────────────────────────────────────────────

    def _op_observe(self, op) -> str:
        tag = self._need_tag(op)
        value = self._need_scalar(op, "value")
        rail = self._opt_rail_hint(op)
        source = self._opt_source(op)
        evidence = self._check_anchors(([] if op.get("evidence") is None else op["evidence"]))
        # G7 at write time: a refuting or conflicting rail must be grounded,
        # either by a stated source, cited evidence, or a prior mention.
        if (
            rail in ("F", "C")
            and source is None
            and not evidence
            and tag not in self._tag_seen
        ):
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
        value = self._need_scalar(op, "value")
        evidence = self._check_anchors(([] if op.get("evidence") is None else op["evidence"]),
                                       required=True, what="infer")
        # An inference can carry a refuting or conflicting rail — `: tag!=v` is
        # a real and common line. Hard-coding T here silently turned every such
        # line into an assertion, and F ⊔ T = C manufactured conflicts that the
        # source document never had.
        rail = self._opt_rail_hint(op)
        conf = self._opt_conf(op)
        source = self._opt_source(op)
        lvl = self._lvl(op)
        evidence = self._ground(tag, evidence)
        e = self._emit("infer", {"tag": tag, "value": value, "rail": rail,
                                 "evidence": evidence,
                                 "conf": conf,
                                 "source": source}, lvl)
        self._defining.setdefault(tag, []).append(e.anchor)
        self._accrue(tag, rail, lvl)
        return e.anchor

    def _op_act(self, op) -> str:
        self._fixed_lvl_1(op)
        verb = self._need_scalar(op, "verb", is_act_verb=True)
        verb_raw_c = _clean_ws(verb)
        mq_verb = _QUOTED_SURFACE_RE.match(verb_raw_c)
        verb_clean = _strip_unquoted_rail_tail(verb_raw_c, is_quoted=(mq_verb is not None))
        verb_inner = _clean_ws(mq_verb.group(1)) if mq_verb is not None else _unwrap_quoted_clean(verb_clean)
        verb_kw = "_".join(verb_inner.split())
        if (
            _has_deletion_verb_head(verb_clean)
            or _has_deletion_verb_head(verb_inner)
            or G6_ACT_VERB_DELETE_RE.match(verb_inner)
            or G6_ACT_VERB_DELETE_RE.match(verb_kw)
        ):
            raise KernelError(
                E_NULL_VALUE,
                f"act verb {verb!r} is a deletion keyword; use retract (tag!=v)",
                len(self._ops),
            )
        reason = self._opt_scalar(op, "reason")
        raw_params = op.get("params")
        if raw_params is None:
            params: dict[str, Any] = {}
        elif type(raw_params) is not dict:
            raise KernelError(E_BAD_OP, "act params must be a dict", len(self._ops))
        else:
            params = {}
            for k, pv in raw_params.items():
                key_s = self._validate_ident(k, what="act param key")
                if pv is None:
                    raise KernelError(
                        E_NULL_VALUE,
                        f"act param {key_s}=None nulls a value; omit the key or "
                        f"say absence on the refuting rail",
                        len(self._ops),
                    )
                self._validate_non_nullish_value(pv, what=f"act {key_s}")
                if key_s == "reason" and reason is not None and not (
                    type(pv) is type(reason) and pv == reason and _v(pv) == _v(reason)
                ):
                    raise KernelError(
                        E_BAD_OP,
                        "conflicting 'reason' in act.params and top-level reason=",
                        len(self._ops),
                    )
                params[key_s] = pv
        return self._emit("act", {"verb": verb, "params": params,
                                  "reason": reason}).anchor

    def _op_query(self, op) -> str:
        self._fixed_lvl_1(op)
        if "tag" not in op or op["tag"] is None:
            raise KernelError(E_BAD_OP, "query requires tag=", len(self._ops))
        tag = self._validate_ident(op["tag"], what="query tag", forbid_nullish=True, void_tag=True)
        hint = self._opt_scalar(op, "hint")
        cr = op.get("conf_range")
        if cr is not None:
            if not (_is_exact_seq_type(cr) and len(cr) == 2):
                raise KernelError(E_BAD_OP, "conf_range must be [lo, hi]", len(self._ops))
            lo, hi = cr
            if (
                not _is_exact_num_type(lo)
                or not _is_exact_num_type(hi)
                or (type(lo) is float and not math.isfinite(lo))
                or (type(hi) is float and not math.isfinite(hi))
            ):
                raise KernelError(
                    E_BAD_OP,
                    f"invalid conf_range=[{_safe_repr(lo)}, {_safe_repr(hi)}]",
                    len(self._ops),
                )
            _check_bounded_int(lo, "conf_range lo", len(self._ops))
            _check_bounded_int(hi, "conf_range hi", len(self._ops))
            max_f = float(1 << _MAX_INT_BITS)
            if lo < 0 or hi < 0 or lo > hi or lo >= max_f or hi >= max_f:
                raise KernelError(
                    E_BAD_OP,
                    f"conf_range=[{_safe_repr(lo)}, {_safe_repr(hi)}] must satisfy 0 <= lo <= hi",
                    len(self._ops),
                )
            cr = (0.0 if (type(lo) is float and lo == 0) else lo,
                  0.0 if (type(hi) is float and hi == 0) else hi)
        e = self._emit("query", {"tag": tag, "hint": hint,
                                 "conf_range": tuple(cr) if cr is not None else None})
        op_idx = len(self._ops) - 1
        self._void_since.setdefault(tag, op_idx)
        self._tag_seen.setdefault(tag, op_idx)
        return e.anchor

    def _op_resolve(self, op) -> str:
        tag = self._need_tag(op)
        to_raw = op.get("to")
        if type(to_raw) is not str or to_raw.upper() not in ("T", "F"):
            raise KernelError(E_BAD_OP, f"resolve to={_safe_repr(to_raw)} must be "
                              f"T or F (the resolved face)", len(self._ops))
        to = to_raw.upper()
        evidence = self._check_anchors(([] if op.get("evidence") is None else op["evidence"]),
                                       required=True, what="resolve")
        why = self._need_scalar(op, "why")
        lvl = self._lvl(op)

        # THE POINT: was= is computed, never accepted from the author.
        #
        # A resolution says "given THIS evidence, the atom moves from `was` to
        # `now`", so `was` names the state the cited evidence is lifting FROM —
        # the cited ops are excluded from the computation. Without that, the
        # observation that settles a question pre-empts the record formalising
        # it, and every real void cycle becomes unwritable. The no-exclusion
        # reading is kept as a fallback because G5 accepts either.
        grounded_evidence = self._ground(tag, evidence)
        cited = {self._anchors[a] for a in grounded_evidence
                 if a.startswith("#") and a in self._anchors}
        # G5 accepts `was=` against FOUR readings — level-indexed and joined,
        # each with and without the cited evidence excluded. Computing `cited`
        # from `grounded_evidence` guarantees exact parity with the rendered
        # `from=` list that G5 evaluates.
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
                                   "evidence": grounded_evidence,
                                   "why": why}, lvl)
        op_idx = len(self._ops) - 1
        settled = atom_for_rail(to)
        self._tag_seen.setdefault(tag, op_idx)
        self._events.append((op_idx, tag, lvl, to, "set"))
        self._joined[tag] = settled
        self._per_level[(tag, lvl)] = settled
        self._closed_at[tag] = op_idx
        return e.anchor

    def _op_obstruct(self, op) -> str:
        self._fixed_lvl_1(op)
        tag = self._need_tag(op)
        evidence = self._check_anchors(([] if op.get("evidence") is None else op["evidence"]),
                                       required=True, what="obstruct")
        note = self._opt_scalar(op, "note")
        e = self._emit("obstruct", {"tag": tag,
                                    "evidence": self._ground(tag, evidence),
                                    "note": note})
        op_idx = len(self._ops) - 1
        self._closed_at[tag] = op_idx
        return e.anchor

    def _op_retract(self, op) -> str:
        tag = self._need_tag(op)
        value = self._need_scalar(op, "value")
        evidence = self._check_anchors(([] if op.get("evidence") is None else op["evidence"]))
        source = self._opt_source(op)
        if not evidence and source is None and tag not in self._tag_seen:
            raise KernelError(
                E_UNGROUNDED,
                f"retract {tag!r} needs evidence, a source, or an earlier mention: "
                f"a retraction is a refuting rail and must be grounded")
        lvl = self._lvl(op)
        # Retraction is always `tag!=value` on the refuting rail, and the
        # post-render G6 chokepoint refuses nullish/empty tokens across all ops.
        e = self._emit("retract", {"tag": tag, "value": value,
                                   "evidence": self._ground(tag, evidence),
                                   "source": source}, lvl)
        self._defining.setdefault(tag, []).append(e.anchor)
        self._accrue(tag, "F", lvl)
        return e.anchor

    def _op_schema_extend(self, op) -> str:
        self._fixed_lvl_1(op)
        raw_fields = op.get("fields")
        if not _is_exact_seq_type(raw_fields) or not raw_fields:
            raise KernelError(E_BAD_OP, "schema_extend needs a non-empty "
                              "fields list", len(self._ops))
        fields: list[str] = []
        for f_item in raw_fields:
            if f_item is None:
                raise KernelError(
                    E_NULL_VALUE,
                    "schema_extend field=None nulls a field identifier",
                    len(self._ops),
                )
            fields.append(self._validate_ident(f_item, what="schema field", forbid_nullish=True))

        # Conservative extension: previously declared fields must all survive.
        # Anything else would invalidate documents already written.
        dropped = [f for f in self._schema_fields if f not in fields]
        if dropped:
            raise KernelError(
                E_NONCONSERVATIVE,
                f"schema change drops {dropped}; existing documents would stop "
                f"being valid — extend with new fields instead")

        raw_name = self.schema_name if op.get("name") is None else op.get("name")
        name = self._validate_ident(raw_name, what="schema name", forbid_nullish=True, allow_plus=True)

        raw_refused = op.get("refused")
        refused = (
            None
            if raw_refused is None
            else self._validate_ident(raw_refused, what="schema refused field", forbid_nullish=True)
        )

        merged_fields = list(dict.fromkeys(self._schema_fields + fields))
        e = self._emit("schema_extend",
                       {"name": name, "fields": list(merged_fields),
                        "refused": refused})
        _set_session_slot(self, "_schema_fields", list(merged_fields))
        _set_session_slot(self, "schema_name", name)
        return e.anchor

    def _op_merge(self, op) -> str:
        self._fixed_lvl_1(op)
        if self._ops:
            raise KernelError(
                E_BAD_OP,
                "merge must be the initial op of a merge session (one merge per session)",
                len(self._ops),
            )
        a, b = op.get("doc_a"), op.get("doc_b")
        if type(a) is not str or type(b) is not str or not a.strip() or not b.strip():
            raise KernelError(E_BAD_OP, "merge needs doc_a and doc_b (WCY text)",
                              len(self._ops))
        a_norm = a.replace("\r\n", "\n")
        b_norm = b.replace("\r\n", "\n")
        if not a_norm.strip() or not b_norm.strip():
            raise KernelError(E_BAD_OP, "merge needs non-empty doc_a and doc_b (WCY text)", len(self._ops))
        for label_s, block_s in (("merge doc_a", a_norm), ("merge doc_b", b_norm)):
            for ch in block_s:
                if unicodedata.category(ch) in ("Cc", "Zl", "Zp") and ch not in ("\t", "\n"):
                    raise KernelError(
                        E_BAD_OP,
                        f"{label_s} contains forbidden control/separator character U+{ord(ch):04X}",
                        len(self._ops),
                    )
            for raw_ln in block_s.split("\n"):
                if SECTION_HEADER_RE.match(raw_ln):
                    raise KernelError(
                        E_BAD_OP,
                        f"{label_s} must not embed '# --- ... ---' section headers",
                        len(self._ops),
                    )
        a_body = a_norm.strip("\n")
        b_body = b_norm.strip("\n")
        # Pre-check G1 + G6 on raw sections first so G6 E_NULL_VALUE takes precedence over parser/build/anchor errors:
        self._verify_rendered_text(a_body)
        self._verify_rendered_text(b_body)
        for label_cf, blk_cf in (("merge doc_a", a_body), ("merge doc_b", b_body)):
            for ch_cf in blk_cf:
                if unicodedata.category(ch_cf) == "Cf":
                    raise KernelError(
                        E_BAD_OP,
                        f"{label_cf} contains Unicode format character U+{ord(ch_cf):04X}",
                        len(self._ops),
                    )
        try:
            lines_a = _parse_flat_wcy(a_body)
            lines_b = _parse_flat_wcy(b_body)
            da = document_from_lines(strip_dual_annotation_slots(lines_a), label="A")
            db = document_from_lines(strip_dual_annotation_slots(lines_b), label="B")
            merged = merge_documents(da, db)
        except Exception as exc:  # noqa: BLE001
            raise KernelError(E_BAD_OP, f"merge inputs did not parse: "
                              f"{_safe_type_name(exc)}: {exc}", len(self._ops)) from None

        # Validate each standalone source block (doc_a alone and doc_b alone) BEFORE merging so one
        # source cannot mask G5/G7/G9/provenance errors inside the other independent source:
        self._check_merge_source_lines(lines_a, "merge doc_a")
        self._check_merge_source_lines(lines_b, "merge doc_b")

        b_rebased = (
            _rebase_doc_b_from_refs(b_body, len(lines_a))
            if any(pln.from_refs for pln in lines_b)
            else b_body
        )

        # The join is computed by the verified kernel, section headers inside
        # doc_a/doc_b are rejected via shared SECTION_HEADER_RE, and the merged
        # (tag, rail) pairs are verified post-render, so G8 holds on accepted merges.
        merged_tags: list[tuple[str, str]] = []
        lines: list[str] = []
        for tag in sorted(merged.tags()):
            st = merged.state(tag)
            rail = {"UNK": "U", "TRU": "T", "FAL": "F", "CON": "C"}.get(str(st), "U")
            lines.append(f". {tag}={_v(self._merged_value(da, db, tag))}^{rail}")
            merged_tags.append((tag, rail))
        if not lines:
            raise KernelError(
                E_BAD_OP,
                "merge inputs produced no atom-bearing tags",
                len(self._ops),
            )

        candidate_sections = (a_body, b_rebased, "\n".join(lines))
        candidate_doc = "\n".join(
            ["# --- source A ---", candidate_sections[0], "",
             "# --- source B ---", candidate_sections[1], "",
             "# --- merged ---", candidate_sections[2]]
        )
        # Fail-closed post-render G1 + G6 chokepoint BEFORE any state mutation:
        self._verify_rendered_text(candidate_doc)

        parsed_cand = _parse_flat_wcy(candidate_doc)
        ka, kb = len(lines_a), len(lines_b)
        cand_ab = parsed_cand[: ka + kb]
        cand_b = parsed_cand[ka : ka + kb]
        cand_m = parsed_cand[ka + kb :]
        if (
            [pln.from_refs for pln in cand_b] != [[r + ka for r in pln.from_refs] for pln in lines_b]
            or [pln.from_labels for pln in cand_b] != [pln.from_labels for pln in lines_b]
            or [
                [(s.key, s.value, s.is_void, s.rail) for s in pln.slots]
                for pln in cand_b
            ]
            != [
                [(s.key, s.value, s.is_void, s.rail) for s in pln.slots]
                for pln in lines_b
            ]
        ):
            raise KernelError(E_BAD_OP, "merge doc_b from= rebasing altered parsed slots or references", len(self._ops))
        parsed_m_pairs = [
            (s.key, s.rail)
            for pln in cand_m
            for idx_ms, s in enumerate(pln.slots)
            if s.key not in ("lvl", "hint") and not s.is_void and not _is_parser_backref_at(pln, idx_ms, s)
        ]
        if len(cand_m) != len(merged_tags) or parsed_m_pairs != merged_tags:
            raise KernelError(E_BAD_OP, "merged section altered surface (tag, rail) pairs", len(self._ops))

        vr_cand = validate_wcy(parsed_cand)
        if vr_cand.errors:
            raise KernelError(E_BAD_OP, vr_cand.errors[0], len(self._ops))

        # Re-validate the combined rebased pre-merge sequence (cand_ab) and extract ~ schema inheritance:
        inherited_schema_fields, inherited_schema_name, seen_pre_tags, def_lines_pre = (
            self._check_merge_source_lines(
                cand_ab, "merge combined", check_schema_conservative=False, check_source_local=False
            )
        )
        merged_tag_set = {t for t, _ in merged_tags}
        unmerged_defs = sorted(set(def_lines_pre) - merged_tag_set)
        if unmerged_defs:
            raise KernelError(
                E_BAD_OP,
                f"merge source defines non-atom slot key(s) {unmerged_defs} absent from merged section",
                len(self._ops),
            )

        # Also verify G7 across the rendered merged section (cand_m) and full G2 + G8 surface gates before any state mutation:
        for pln_m in cand_m:
            rails_m = _gate_rail_slots(pln_m)
            has_ground_m = bool(pln_m.from_refs or pln_m.from_labels)
            for rtag_m, rrail_m in rails_m:
                if rrail_m in ("F", "C") and not has_ground_m and rtag_m not in seen_pre_tags:
                    raise KernelError(
                        E_UNGROUNDED,
                        f"merged line {pln_m.line_num}: {rtag_m}^{rrail_m} has no prior mention",
                        len(self._ops),
                    )
            for stag_m in _gate_seen_tags(pln_m):
                seen_pre_tags.add(stag_m)
        self._verify_surface_gates(candidate_doc, check_closure=False, is_merge=True)

        # Precompute all state tables locally before mutating Session (atomic exception safety):
        n_ab = len(cand_ab)
        pre_joined_sim: dict[str, Atom] = {}
        new_void_since: dict[str, int] = dict(self._void_since)
        new_con_first: dict[str, int] = dict(self._con_first)
        new_closed_at: dict[str, int] = dict(self._closed_at)
        new_tag_seen: dict[str, int] = dict(self._tag_seen)
        new_events: list[tuple[int, str, int, str, str]] = list(self._events)
        new_per_level: dict[tuple[str, int], Atom] = dict(self._per_level)
        iso_ab = {
            pln_n.line_num: ((1, ka) if idx_n < ka else (ka + 1, n_ab))
            for idx_n, pln_n in enumerate(cand_ab)
        }
        vc_ab = valid_closure_line_nums(parsed_cand, iso_bounds=iso_ab)
        for idx_ab, pln in enumerate(cand_ab):
            neg_i = -n_ab + idx_ab   # strictly <= -1
            for vt in pln.void_tags:
                new_void_since.setdefault(vt, neg_i)
            rails_ln = _gate_rail_slots(pln)
            for stag_ln in _gate_seen_tags(pln):
                new_tag_seen.setdefault(stag_ln, neg_i)
            if pln.line_num in vc_ab:
                tgt = pln.record.target
                new_closed_at[tgt] = neg_i
                if pln.kind == "resolve":
                    now_u = (pln.record.now or "").upper()
                    a_set = self._safe_atom(now_u)
                    new_events.append((neg_i, tgt, pln.lvl, now_u, "set"))
                    pre_joined_sim[tgt] = a_set
                    new_per_level[(tgt, pln.lvl)] = a_set
            elif pln.kind == "normal":
                for rtag, rrail in rails_ln:
                    inc_a = self._safe_atom(rrail)
                    new_events.append((neg_i, rtag, pln.lvl, rrail, "accrue"))
                    pre_joined_sim[rtag] = merge(pre_joined_sim.get(rtag, UNK), inc_a)
                    new_per_level[(rtag, pln.lvl)] = merge(
                        new_per_level.get((rtag, pln.lvl), UNK), inc_a
                    )
                    if rrail in ("T", "F", "C") and pre_joined_sim[rtag].rail == "C":
                        record_con_onset(new_con_first, new_closed_at, rtag, neg_i)
            for ctag, crail in rails_ln:
                if crail == "C":
                    record_con_onset(new_con_first, new_closed_at, ctag, neg_i)

        op_idx = len(self._ops)
        new_joined: dict[str, Atom] = dict(pre_joined_sim)
        merged_atoms = [(tag, rail, self._safe_atom(rail)) for tag, rail in merged_tags]
        for tag, rail, inc_m in merged_atoms:
            new_joined[tag] = merge(new_joined.get(tag, UNK), inc_m)
            new_per_level[(tag, 1)] = merge(new_per_level.get((tag, 1), UNK), inc_m)
            new_tag_seen.setdefault(tag, op_idx)
            new_events.append((op_idx, tag, 1, rail, "accrue"))
            if rail in ("T", "F", "C") and new_joined[tag].rail == "C":
                record_con_onset(new_con_first, new_closed_at, tag, op_idx)

        merge_start = 1 + _count_lines(candidate_sections[0]) + _count_lines(candidate_sections[1])
        next_surf_m = merge_start + _count_lines(candidate_sections[2])
        _check_bounded_int(merge_start, "merge line_num", len(self._ops))
        _check_bounded_int(next_surf_m, "merge next_surface_line", len(self._ops))
        e = self._emit("merge", {"n_tags": len(lines)}, merge_ln=merge_start)
        _set_session_slot(self, "_merge_sections", candidate_sections)
        _set_session_slot(
            self,
            "_merge_tag_lines",
            {tag: merge_start + i for i, (tag, _) in enumerate(merged_tags)},
        )
        _set_session_slot(self, "_next_surface_line", next_surf_m)
        _set_session_slot(self, "kind", "b1")
        _set_session_slot(self, "_schema_fields", inherited_schema_fields)
        if inherited_schema_name is not None:
            _set_session_slot(self, "schema_name", inherited_schema_name)
        _set_session_slot(self, "_void_since", new_void_since)
        _set_session_slot(self, "_con_first", new_con_first)
        _set_session_slot(self, "_closed_at", new_closed_at)
        _set_session_slot(self, "_tag_seen", new_tag_seen)
        _set_session_slot(self, "_events", new_events)
        _set_session_slot(self, "_per_level", new_per_level)
        _set_session_slot(self, "_joined", new_joined)
        for tag, _rail in merged_tags:
            self._defining.setdefault(tag, []).append(e.anchor)
        return e.anchor

    # ── internals ──────────────────────────────────────────────────────────

    def _safe_atom(self, rail: str) -> Atom:
        try:
            return atom_for_rail(rail)
        except ValueError as exc:
            raise KernelError(E_BAD_OP, str(exc), len(self._ops)) from None

    def _check_merge_source_lines(
        self,
        plines: list[WCYLine],
        label_s: str,
        check_schema_conservative: bool = True,
        check_source_local: bool = True,
    ) -> tuple[list[str], str | None, set[str], dict[str, list[int]]]:
        all_nums = {pln.line_num for pln in plines}
        vc_src_local = valid_closure_line_nums(plines, iso_bounds={}) if check_source_local else frozenset()
        for pln in plines:
            for ref in pln.from_refs:
                if ref < 1 or ref >= pln.line_num or ref not in all_nums:
                    raise KernelError(
                        E_BAD_ANCHOR,
                        f"{label_s} line {pln.line_num}: numeric from={ref} is not a real strictly prior line",
                        len(self._ops),
                    )
            for lab in pln.from_labels:
                self._validate_provenance_label(
                    lab, what=f"{label_s} line {pln.line_num} from", already_g6_checked=True
                )
            for utok_m in _raw_untrimmed_tokens(pln):
                if utok_m.startswith("from="):
                    pay_m = utok_m[5:]
                    if pay_m == "" or any(pm == "" for pm in pay_m.split(",")):
                        raise KernelError(
                            E_BAD_OP,
                            f"{label_s} line {pln.line_num}: malformed bare or trailing-comma {utok_m!r}",
                            len(self._ops),
                        )
                elif utok_m == "lvl=":
                    raise KernelError(
                        E_BAD_OP,
                        f"{label_s} line {pln.line_num}: malformed bare lvl=",
                        len(self._ops),
                    )
            raw_toks_chk = _raw_slot_tokens(pln)
            seen_lvl_m: int | None = None
            for idx_sl, sl in enumerate(pln.slots):
                if sl.key == "__backref__" and not _is_parser_backref_at(pln, idx_sl, sl, raw_toks_chk):
                    raise KernelError(
                        E_BAD_OP,
                        f"{label_s} line {pln.line_num}: literal '__backref__' slot key is reserved",
                        len(self._ops),
                    )
                if pln.phase in (".", ":") and sl.key is None and not sl.is_void and sl.value in _RESERVED_SLOT_KEYS:
                    raise KernelError(
                        E_BAD_OP,
                        f"{label_s} line {pln.line_num}: positional slot {sl.value!r} uses reserved bookkeeping key",
                        len(self._ops),
                    )
                if sl.key in ("from", "conf", "conf_range"):
                    raise KernelError(
                        E_BAD_OP,
                        f"{label_s} line {pln.line_num}: slot key {sl.key!r} is reserved",
                        len(self._ops),
                    )
                if sl.key == "lvl":
                    rt_lv = raw_toks_chk[idx_sl] if idx_sl < len(raw_toks_chk) else ""
                    rt_lv_ncf = rt_lv.strip() if rt_lv.isascii() else _strip_cf_only(rt_lv).strip()
                    if sl.rail != "T" or re.match(r"^\w[\w\-.]*\s*!=", rt_lv_ncf) is not None:
                        raise KernelError(
                            E_BAD_OP,
                            f"{label_s} line {pln.line_num}: lvl= must use asserting '=' on rail T",
                            len(self._ops),
                        )
                    raw_lv_s = str(sl.value)
                    rhs_lv = _strip_cf_ws(rt_lv[rt_lv.index("=") + 1 :]) if "=" in rt_lv else raw_lv_s
                    if (
                        rhs_lv.startswith('"')
                        or not re.match(r"^[1-9][0-9]*$", raw_lv_s)
                        or len(raw_lv_s) > 160
                        or int.bit_length(int(raw_lv_s)) > _MAX_INT_BITS
                    ):
                        raise KernelError(
                            E_BAD_OP,
                            f"{label_s} line {pln.line_num}: invalid or out-of-bound lvl={_safe_repr(raw_lv_s)}",
                            len(self._ops),
                        )
                    lv_int_m = int(raw_lv_s)
                    if seen_lvl_m is not None and lv_int_m != seen_lvl_m:
                        raise KernelError(
                            E_BAD_OP,
                            f"{label_s} line {pln.line_num}: conflicting duplicate lvl= values ({seen_lvl_m} vs {lv_int_m})",
                            len(self._ops),
                        )
                    seen_lvl_m = lv_int_m
            if "lvl" in pln.tags:
                raw_lv = str(pln.tags["lvl"])
                if (
                    not re.match(r"^[1-9][0-9]*$", raw_lv)
                    or len(raw_lv) > 160
                    or int.bit_length(int(raw_lv)) > _MAX_INT_BITS
                ):
                    raise KernelError(
                        E_BAD_OP,
                        f"{label_s} line {pln.line_num}: invalid or out-of-bound lvl={_safe_repr(raw_lv)}",
                        len(self._ops),
                    )
            seen_conf_dec: Decimal | None = None
            seen_cr_dec: tuple[Decimal, Decimal] | None = None
            for ckey, cval in _raw_conf_tokens(pln):
                cval_s = cval.strip()
                if ckey == "conf":
                    if len(cval_s) > 1024 or not re.match(r"^(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)$", cval_s):
                        raise KernelError(
                            E_BAD_OP,
                            f"{label_s} line {pln.line_num}: invalid conf={_safe_repr(cval)}",
                            len(self._ops),
                        )
                    dec_cf = Decimal(cval_s)
                    if (
                        pln.conf is None
                        or not math.isfinite(pln.conf)
                        or not (Decimal(0) <= dec_cf <= Decimal(1))
                        or pln.conf != float(dec_cf)
                        or (seen_conf_dec is not None and dec_cf != seen_conf_dec)
                    ):
                        raise KernelError(
                            E_BAD_OP,
                            f"{label_s} line {pln.line_num}: conf={_safe_repr(cval)} must be a unique valid value in [0.0, 1.0]",
                            len(self._ops),
                        )
                    seen_conf_dec = dec_cf
                elif ckey == "conf_range":
                    m_cr = (
                        re.match(r"^([0-9]+(?:\.[0-9]*)?|\.[0-9]+)\.\.([0-9]+(?:\.[0-9]*)?|\.[0-9]+)$", cval_s)
                        if len(cval_s) <= 2048 and "..." not in cval_s
                        else None
                    )
                    if m_cr is None:
                        raise KernelError(
                            E_BAD_OP,
                            f"{label_s} line {pln.line_num}: invalid conf_range={_safe_repr(cval)}",
                            len(self._ops),
                        )
                    lo_dec = Decimal(m_cr.group(1))
                    hi_dec = Decimal(m_cr.group(2))
                    max_dec = Decimal(1 << _MAX_INT_BITS)
                    if (
                        pln.conf_range is None
                        or not math.isfinite(pln.conf_range[0])
                        or not math.isfinite(pln.conf_range[1])
                        or not (Decimal(0) <= lo_dec <= hi_dec < max_dec)
                        or pln.conf_range != (float(lo_dec), float(hi_dec))
                        or (seen_cr_dec is not None and (lo_dec, hi_dec) != seen_cr_dec)
                    ):
                        raise KernelError(
                            E_BAD_OP,
                            f"{label_s} line {pln.line_num}: conf_range={_safe_repr(cval)} out of bounds",
                            len(self._ops),
                        )
                    seen_cr_dec = (lo_dec, hi_dec)
            for vt_chk in pln.void_tags:
                if vt_chk in _RESERVED_SLOT_KEYS:
                    raise KernelError(
                        E_BAD_OP,
                        f"{label_s} line {pln.line_num}: void ?{vt_chk} uses reserved bookkeeping key",
                        len(self._ops),
                    )
            if has_malformed_quotes(pln):
                raise KernelError(
                    E_BAD_OP,
                    f"{label_s} line {pln.line_num}: unbalanced or malformed double quotes",
                    len(self._ops),
                )
            if has_contradictory_refute_rail(pln):
                raise KernelError(
                    E_BAD_OP,
                    f"{label_s} line {pln.line_num}: refutation '!=' contradicts explicit rail suffix",
                    len(self._ops),
                )
            if has_malformed_reserved_key_token(pln):
                raise KernelError(
                    E_BAD_OP,
                    f"{label_s} line {pln.line_num}: malformed reserved bookkeeping token",
                    len(self._ops),
                )
            if len(_raw_slot_tokens(pln)) != len(pln.slots):
                raise KernelError(
                    E_BAD_OP,
                    f"{label_s} line {pln.line_num}: slot tokenization mismatch",
                    len(self._ops),
                )
            if pln.record and pln.record.target in _RESERVED_SLOT_KEYS:
                raise KernelError(
                    E_BAD_OP,
                    f"{label_s} line {pln.line_num}: record target {pln.record.target!r} uses reserved bookkeeping key",
                    len(self._ops),
                )
        vr_src = validate_wcy(plines)
        if vr_src.errors:
            raise KernelError(E_BAD_OP, f"{label_s}: {vr_src.errors[0]}", len(self._ops))

        seen_tags: set[str] = set()
        def_lines: dict[str, list[int]] = {}
        schema_fields: list[str] = []
        schema_name: str | None = None
        for pln in plines:
            raw_toks_ln = _raw_slot_tokens(pln)
            pos_m_slots = [
                (i_pm, s_pm)
                for i_pm, s_pm in enumerate(pln.slots)
                if s_pm.key is None
                and not s_pm.is_void
                and not is_question_positional_slot(s_pm)
                and not _is_parser_backref_at(pln, i_pm, s_pm, raw_toks_ln)
            ]
            first_pm_quoted = (
                bool(pos_m_slots)
                and pos_m_slots[0][0] < len(raw_toks_ln)
                and _clean_ws(raw_toks_ln[pos_m_slots[0][0]]).startswith('"')
            )
            pln_dir = (
                _clean_directive_word(pos_m_slots[0][1].value)
                if (pos_m_slots and not first_pm_quoted)
                else ""
            )
            if pln.phase == "~" and pln_dir in ("schema", "schema+"):
                if len(pos_m_slots) > 2:
                    raise KernelError(
                        E_BAD_OP,
                        f"{label_s} line {pln.line_num}: ~ {pln_dir} carries extra positional slot(s)",
                        len(self._ops),
                    )
                for idx_sc, sl_sc in enumerate(pln.slots):
                    if _is_parser_backref_at(pln, idx_sc, sl_sc, raw_toks_ln):
                        continue
                    if sl_sc.is_void or is_question_positional_slot(sl_sc):
                        raise KernelError(
                            E_BAD_OP,
                            f"{label_s} line {pln.line_num}: ~ {pln_dir} must not carry void or ?-prefixed slots",
                            len(self._ops),
                        )
                    rt_sc = raw_toks_ln[idx_sc] if idx_sc < len(raw_toks_ln) else ""
                    rt_sc_ncf = rt_sc.strip() if rt_sc.isascii() else _strip_cf_only(rt_sc).strip()
                    if sl_sc.rail != "T" or re.match(r"^\w[\w\-.]*\s*!=", rt_sc_ncf) is not None:
                        raise KernelError(
                            E_BAD_OP,
                            f"{label_s} line {pln.line_num}: ~ {pln_dir} slot {sl_sc.key or sl_sc.value!r} must use asserting '=' on rail T",
                            len(self._ops),
                        )
                pos_s = [s_pm.value for _, s_pm in pos_m_slots]
                raw_nm_m = pos_s[1] if len(pos_s) >= 2 else pln.tags.get("name")
                if raw_nm_m is not None:
                    val_nm_m = self._validate_ident(
                        raw_nm_m,
                        what="merge schema name",
                        forbid_nullish=True,
                        allow_plus=True,
                        already_g6_checked=True,
                    )
                    if "name" in pln.tags:
                        for sl_nm in pln.slots:
                            if sl_nm.key == "name" and not sl_nm.is_void:
                                val_kw_m = self._validate_ident(
                                    sl_nm.value,
                                    what="merge schema name",
                                    forbid_nullish=True,
                                    allow_plus=True,
                                    already_g6_checked=True,
                                )
                                if val_kw_m != val_nm_m:
                                    raise KernelError(
                                        E_BAD_OP,
                                        f"{label_s} line {pln.line_num}: conflicting positional or duplicate name= schema names",
                                        len(self._ops),
                                    )
                    schema_name = val_nm_m
                raw_f_str = pln.tags.get("fields")
                if raw_f_str is not None:
                    seen_f_tup: tuple[str, ...] | None = None
                    for sl_fl in pln.slots:
                        if sl_fl.key == "fields" and not sl_fl.is_void:
                            fl_part_tup = tuple(
                                self._validate_ident(
                                    fp.strip(),
                                    what="merge schema field",
                                    forbid_nullish=True,
                                    already_g6_checked=True,
                                )
                                for fp in str(sl_fl.value).split(",")
                            )
                            if seen_f_tup is not None and fl_part_tup != seen_f_tup:
                                raise KernelError(
                                    E_BAD_OP,
                                    f"{label_s} line {pln.line_num}: conflicting duplicate fields= declarations",
                                    len(self._ops),
                                )
                            seen_f_tup = fl_part_tup
                    cur_f_list = list(seen_f_tup) if seen_f_tup is not None else [
                        self._validate_ident(
                            fp.strip(),
                            what="merge schema field",
                            forbid_nullish=True,
                            already_g6_checked=True,
                        )
                        for fp in raw_f_str.split(",")
                    ]
                    if check_schema_conservative and pln_dir == "schema":
                        dropped_m = [f_prev for f_prev in schema_fields if f_prev not in cur_f_list]
                        if dropped_m:
                            raise KernelError(
                                E_NONCONSERVATIVE,
                                f"{label_s} line {pln.line_num}: schema change drops {dropped_m}",
                                len(self._ops),
                            )
                    for cf in cur_f_list:
                        if cf not in schema_fields:
                            schema_fields.append(cf)
            if pln.phase == "!" and pln_dir.lower() == "schema_change_refused":
                if len(pos_m_slots) > 2:
                    raise KernelError(
                        E_BAD_OP,
                        f"{label_s} line {pln.line_num}: schema_change_refused carries extra positional slot(s)",
                        len(self._ops),
                    )
                for idx_rf0, sl_rf0 in enumerate(pln.slots):
                    if _is_parser_backref_at(pln, idx_rf0, sl_rf0, raw_toks_ln):
                        continue
                    if sl_rf0.is_void or is_question_positional_slot(sl_rf0):
                        raise KernelError(
                            E_BAD_OP,
                            f"{label_s} line {pln.line_num}: schema_change_refused must not carry void or ?-prefixed slots",
                            len(self._ops),
                        )
                    rt_rf0 = raw_toks_ln[idx_rf0] if idx_rf0 < len(raw_toks_ln) else ""
                    rt_rf0_ncf = rt_rf0.strip() if rt_rf0.isascii() else _strip_cf_only(rt_rf0).strip()
                    if sl_rf0.rail != "T" or re.match(r"^\w[\w\-.]*\s*!=", rt_rf0_ncf) is not None:
                        raise KernelError(
                            E_BAD_OP,
                            f"{label_s} line {pln.line_num}: schema_change_refused slot {sl_rf0.key or sl_rf0.value!r} must use asserting '=' on rail T",
                            len(self._ops),
                        )
                seen_refused: str | None = None
                if len(pos_m_slots) >= 2:
                    seen_refused = self._validate_ident(
                        pos_m_slots[1][1].value,
                        what="merge schema refused field",
                        forbid_nullish=True,
                        already_g6_checked=True,
                    )
                for idx_rf, sl_rf in enumerate(pln.slots):
                    if sl_rf.key in ("field", "tag") and not sl_rf.is_void:
                        rt_rf = raw_toks_ln[idx_rf] if idx_rf < len(raw_toks_ln) else ""
                        rt_rf_ncf = rt_rf.strip() if rt_rf.isascii() else _strip_cf_only(rt_rf).strip()
                        if sl_rf.rail != "T" or re.match(r"^\w[\w\-.]*\s*!=", rt_rf_ncf) is not None:
                            raise KernelError(
                                E_BAD_OP,
                                f"{label_s} line {pln.line_num}: schema_change_refused {sl_rf.key}= must use asserting '=' on rail T",
                                len(self._ops),
                            )
                        val_rf = self._validate_ident(
                            sl_rf.value,
                            what="merge schema refused field",
                            forbid_nullish=True,
                            already_g6_checked=True,
                        )
                        if seen_refused is not None and val_rf != seen_refused:
                            raise KernelError(
                                E_BAD_OP,
                                f"{label_s} line {pln.line_num}: conflicting schema_change_refused field names",
                                len(self._ops),
                            )
                        seen_refused = val_rf
                if seen_refused is None:
                    raise KernelError(
                        E_BAD_OP,
                        f"{label_s} line {pln.line_num}: schema_change_refused requires a refused field identifier",
                        len(self._ops),
                    )
            if pln.kind == "obstruction":
                if pln.record is None or not pln.record.target:
                    raise KernelError(
                        E_BAD_OP,
                        f"{label_s} line {pln.line_num}: obstruction without a target tag",
                        len(self._ops),
                    )
                extra_obs = [
                    s.key for idx_s, s in enumerate(pln.slots)
                    if s.key is not None and not s.is_void and not _is_parser_backref_at(pln, idx_s, s, raw_toks_ln) and s.key not in ("note", "tag", "lvl", "conf")
                ]
                if extra_obs:
                    raise KernelError(
                        E_BAD_OP,
                        f"{label_s} line {pln.line_num}: obstruction carries undeclared slot(s) {extra_obs}",
                        len(self._ops),
                    )
                for idx_ot, sl_ot in enumerate(pln.slots):
                    if sl_ot.key == "tag" and not sl_ot.is_void:
                        rt_ot = raw_toks_ln[idx_ot] if idx_ot < len(raw_toks_ln) else ""
                        rt_ot_ncf = rt_ot.strip() if rt_ot.isascii() else _strip_cf_only(rt_ot).strip()
                        if sl_ot.rail != "T" or re.match(r"^\w[\w\-.]*\s*!=", rt_ot_ncf) is not None:
                            raise KernelError(
                                E_BAD_OP,
                                f"{label_s} line {pln.line_num}: obstruction tag= must use asserting '=' on rail T",
                                len(self._ops),
                            )
                        val_ot = self._validate_ident(
                            sl_ot.value,
                            what="merge obstruction tag",
                            forbid_nullish=True,
                            already_g6_checked=True,
                        )
                        if val_ot != pln.record.target:
                            raise KernelError(
                                E_BAD_OP,
                                f"{label_s} line {pln.line_num}: conflicting obstruction target vs tag=",
                                len(self._ops),
                            )
            elif pln.kind == "resolve":
                rec = pln.record
                tgt = rec.target if rec is not None else None
                if not tgt:
                    raise KernelError(
                        E_BAD_OP,
                        f"{label_s} line {pln.line_num}: resolve without a target tag",
                        len(self._ops),
                    )
                extra_res = [
                    s.key for idx_s, s in enumerate(pln.slots)
                    if s.key is not None and not s.is_void and not _is_parser_backref_at(pln, idx_s, s, raw_toks_ln) and s.key not in ("was", "now", "why", "tag", "lvl", "conf")
                ]
                if extra_res:
                    raise KernelError(
                        E_BAD_OP,
                        f"{label_s} line {pln.line_num}: resolve carries undeclared slot(s) {extra_res}",
                        len(self._ops),
                    )
                now_u = (rec.now or "").upper() if rec is not None else ""
                was_u = (rec.was or "").upper() if rec is not None else ""
                if now_u not in ("T", "F"):
                    raise KernelError(
                        E_BAD_OP,
                        f"{label_s} line {pln.line_num}: resolve now={rec.now!r} must be T or F",
                        len(self._ops),
                    )
                if was_u not in ("U", "C"):
                    raise KernelError(
                        E_BAD_OP,
                        f"{label_s} line {pln.line_num}: resolve was={rec.was!r} must be U or C",
                        len(self._ops),
                    )
                for sl_mr in pln.slots:
                    if not sl_mr.is_void and sl_mr.key not in ("why", "note") and sl_mr.rail != "T":
                        raise KernelError(
                            E_BAD_OP,
                            f"{label_s} line {pln.line_num}: resolve slot {sl_mr.key or sl_mr.value!r} carries non-asserting rail ^{sl_mr.rail}",
                            len(self._ops),
                        )
                    if not sl_mr.is_void and sl_mr.key == "was" and str(sl_mr.value).upper() != was_u:
                        raise KernelError(
                            E_BAD_OP,
                            f"{label_s} line {pln.line_num}: conflicting or invalid duplicate was={sl_mr.value!r}",
                            len(self._ops),
                        )
                    if not sl_mr.is_void and sl_mr.key == "now" and str(sl_mr.value).upper() != now_u:
                        raise KernelError(
                            E_BAD_OP,
                            f"{label_s} line {pln.line_num}: conflicting or invalid duplicate now={sl_mr.value!r}",
                            len(self._ops),
                        )
                    if not sl_mr.is_void and sl_mr.key == "tag":
                        val_rt = self._validate_ident(
                            sl_mr.value,
                            what="merge resolve tag",
                            forbid_nullish=True,
                            already_g6_checked=True,
                        )
                        if val_rt != tgt:
                            raise KernelError(
                                E_BAD_OP,
                                f"{label_s} line {pln.line_num}: conflicting resolve target vs tag={val_rt!r}",
                                len(self._ops),
                            )
                if not pln.from_refs and not pln.from_labels:
                    raise KernelError(
                        E_UNGROUNDED,
                        f"{label_s} line {pln.line_num}: resolve {tgt!r} carries no from= provenance",
                        len(self._ops),
                    )
                if not is_valid_closure_record(
                    pln, valid_line_nums=all_nums, sec_lo=1, check_prior_state=False
                ):
                    raise KernelError(
                        E_BAD_OP,
                        f"{label_s} line {pln.line_num}: malformed resolve record",
                        len(self._ops),
                    )
                if check_source_local:
                    readings_pre: set[str] = set()
                    for ex_set in (set(pln.from_refs), set()):
                        j_pre, pl_pre = _pre_state_before(
                            plines, pln.line_num, ex_set, valid_closures=vc_src_local, iso_bounds={}
                        )
                        readings_pre.add(pl_pre.get((tgt, pln.lvl), "U"))
                        readings_pre.add(j_pre.get(tgt, "U"))
                    if was_u not in readings_pre:
                        raise KernelError(
                            E_NOT_OPEN,
                            f"{label_s} line {pln.line_num}: resolve {tgt!r} states was={was_u} "
                            f"but prior readings are {sorted(readings_pre)}",
                            len(self._ops),
                        )
            anc_tags = line_anchor_tags(pln, raw_toks_ln) if pln.phase in (".", ":") else []
            if check_source_local and pln.from_refs and anc_tags:
                for atag in anc_tags:
                    cands_l = def_lines.get(atag, [])
                    if cands_l and not any(c in pln.from_refs for c in cands_l):
                        raise KernelError(
                            E_BAD_ANCHOR,
                            f"{label_s} line {pln.line_num}: tag {atag!r} cited {pln.from_refs}, expected one of {cands_l}",
                            len(self._ops),
                        )
            rails_pre = _gate_rail_slots(pln)
            if check_source_local and rails_pre:
                has_ground = bool(pln.from_refs or pln.from_labels)
                for rtag, rrail in rails_pre:
                    if rrail in ("F", "C") and not has_ground and rtag not in seen_tags:
                        raise KernelError(
                            E_UNGROUNDED,
                            f"{label_s} line {pln.line_num}: {rtag}^{rrail} has no source, citation, or prior mention",
                            len(self._ops),
                        )
            for stag_pre in _gate_seen_tags(pln):
                seen_tags.add(stag_pre)
            for dtag in anc_tags:
                def_lines.setdefault(dtag, []).append(pln.line_num)
        return schema_fields, schema_name, seen_tags, def_lines

    def _validate_no_control(self, value: Any, what: str, allow_tab: bool = True) -> str:
        s = str(value)
        for ch in s:
            if unicodedata.category(ch) in ("Cc", "Zl", "Zp") and not (allow_tab and ch == "\t"):
                raise KernelError(
                    E_BAD_OP,
                    f"{what} contains forbidden control/separator character U+{ord(ch):04X}",
                    len(self._ops),
                )
        return s

    def _opt_rail_hint(self, op: dict[str, Any]) -> str:
        rail_raw = op.get("rail_hint")
        if rail_raw is None:
            return "T"
        if type(rail_raw) is not str or rail_raw.upper() not in ("T", "F", "U", "C"):
            raise KernelError(
                E_BAD_OP,
                f"rail_hint {_safe_repr(rail_raw)} not in T/F/U/C",
                len(self._ops),
            )
        return rail_raw.upper()

    def _validate_ident(
        self,
        value: Any,
        what: str,
        forbid_nullish: bool = False,
        allow_plus: bool = False,
        void_tag: bool = False,
        already_g6_checked: bool = False,
    ) -> str:
        if type(value) is not str:
            raise KernelError(E_BAD_OP, f"{what} must be a string identifier", len(self._ops))
        raw_s = self._validate_no_control(value, what, allow_tab=False)
        if not already_g6_checked:
            cleaned, inner_id, id_q = _g6_clean_and_inner(raw_s)
            if void_tag and not id_q and cleaned.startswith("?"):
                cleaned, inner_id, _ = _g6_clean_and_inner(cleaned[1:])
            if (
                cleaned == ""
                or inner_id == ""
                or (forbid_nullish and (cleaned.lower() in G6_NULLISH or inner_id.lower() in G6_NULLISH))
            ):
                raise KernelError(
                    E_NULL_VALUE,
                    f"{what} {_safe_repr(value)} nulls or empties an identifier",
                    len(self._ops),
                )
            if _has_deletion_verb_head(cleaned) or _has_deletion_verb_head(inner_id):
                raise KernelError(
                    E_NULL_VALUE,
                    f"{what} {_safe_repr(value)} is a deletion verb/tag; use retract (tag!=v)",
                    len(self._ops),
                )
        pat = _VOID_TAG_RE if void_tag else (_SCHEMA_NAME_RE if allow_plus else _TAG_RE)
        if not pat.match(raw_s) or raw_s in _RESERVED_SLOT_KEYS:
            raise KernelError(
                E_BAD_OP,
                f"{what} {_safe_repr(value)} is not a valid or non-reserved identifier",
                len(self._ops),
            )
        return raw_s

    def _validate_provenance_label(
        self, val: Any, what: str, already_g6_checked: bool = False
    ) -> str:
        if type(val) is not str:
            raise KernelError(
                E_BAD_OP,
                f"{what} must be a non-numeric provenance string, got {_safe_type_name(val)}",
                len(self._ops),
            )
        raw_s = self._validate_no_control(val, what, allow_tab=False)
        if not already_g6_checked:
            cleaned, inner_lb, _ = _g6_clean_and_inner(raw_s)
            if (
                cleaned == ""
                or inner_lb == ""
                or cleaned.lower() in G6_NULLISH
                or inner_lb.lower() in G6_NULLISH
                or _has_deletion_verb_head(cleaned)
                or _has_deletion_verb_head(inner_lb)
            ):
                raise KernelError(
                    E_NULL_VALUE,
                    f"{what}={_safe_repr(val)} uses a nullish or deletion provenance label",
                    len(self._ops),
                )
        if not is_valid_provenance_label(raw_s):
            raise KernelError(
                E_BAD_OP,
                f"{what}={_safe_repr(val)} must be a non-numeric identifier token without whitespace or commas",
                len(self._ops),
            )
        return raw_s

    def _validate_non_nullish_value(self, value: Any, what: str, is_act_verb: bool = False) -> Any:
        if not _is_exact_scalar_type(value):
            raise KernelError(
                E_BAD_OP,
                f"{what} must be a scalar (str/int/float/bool), got {_safe_type_name(value)}",
                len(self._ops),
            )
        _check_bounded_int(value, what, len(self._ops))
        if type(value) is float and not math.isfinite(value):
            raise KernelError(
                E_BAD_OP,
                f"{what} float must be finite, got {value!r}",
                len(self._ops),
            )
        raw_s = self._validate_no_control(value, what, allow_tab=True)
        surf = _v(value).strip()
        surf_ncf = _v(_strip_cf_only(raw_s)).strip()
        for cand_g6 in (raw_s, surf, surf_ncf):
            cleaned = _clean_ws(cand_g6)
            mq = _QUOTED_SURFACE_RE.match(cleaned)
            cleaned_base = _strip_unquoted_rail_tail(cleaned, is_quoted=(mq is not None))
            g6_c, g6_i, _ = _g6_clean_and_inner(cand_g6)
            if (
                cleaned == ""
                or cleaned_base == ""
                or g6_c == ""
                or g6_i == ""
                or cleaned.lower() in G6_NULLISH
                or cleaned_base.lower() in G6_NULLISH
                or g6_c.lower() in G6_NULLISH
                or g6_i.lower() in G6_NULLISH
            ):
                raise KernelError(
                    E_NULL_VALUE,
                    f"{what}={_safe_repr(value)} nulls or empties a value; "
                    f"say absence on the refuting rail (tag!=v) instead",
                    len(self._ops),
                )
            if mq is not None:
                inner_clean = _clean_ws(mq.group(1))
                if inner_clean == "" or inner_clean.lower() in G6_NULLISH:
                    raise KernelError(
                        E_NULL_VALUE,
                        f"{what}={_safe_repr(value)} nulls or empties a quoted value",
                        len(self._ops),
                    )
            elif _QUOTED_SURFACE_RE.match(cleaned_base) is not None:
                inner_base = _unwrap_quoted_clean(cleaned_base)
                if inner_base == "" or inner_base.lower() in G6_NULLISH:
                    raise KernelError(
                        E_NULL_VALUE,
                        f"{what}={_safe_repr(value)} nulls or empties a quoted value",
                        len(self._ops),
                    )
            if is_act_verb:
                vb_inner = _clean_ws(mq.group(1)) if mq is not None else _unwrap_quoted_clean(cleaned_base)
                vb_kw = "_".join(vb_inner.split())
                if (
                    _has_deletion_verb_head(cleaned_base)
                    or _has_deletion_verb_head(vb_inner)
                    or G6_ACT_VERB_DELETE_RE.match(cleaned_base)
                    or G6_ACT_VERB_DELETE_RE.match(vb_inner)
                    or G6_ACT_VERB_DELETE_RE.match(vb_kw)
                ):
                    raise KernelError(
                        E_NULL_VALUE,
                        f"act verb {_safe_repr(value)} is a deletion keyword; use retract (tag!=v)",
                        len(self._ops),
                    )
        for ch_cf in raw_s:
            if unicodedata.category(ch_cf) == "Cf":
                raise KernelError(
                    E_BAD_OP,
                    f"{what} contains Unicode format character U+{ord(ch_cf):04X}",
                    len(self._ops),
                )
        if surf.count('"') % 2 != 0:
            raise KernelError(
                E_BAD_OP,
                f"{what}={_safe_repr(value)} contains unbalanced double quotes",
                len(self._ops),
            )
        surf_clean = _clean_ws(surf)
        if not _QUOTED_SURFACE_RE.match(surf) and (
            _ends_with_raw_rail_suffix(surf) or _ends_with_raw_rail_suffix(surf_clean)
        ):
            raise KernelError(
                E_BAD_OP,
                f"{what}={_safe_repr(value)} ends with a raw WCY rail suffix (^T/^F/^U/^C); "
                f"pass rail_hint= or quote the literal",
                len(self._ops),
            )
        return value

    def _need_scalar(self, op: dict[str, Any], key: str, is_act_verb: bool = False) -> Any:
        if key not in op or op[key] is None:
            raise KernelError(E_BAD_OP, f"{op.get('op')} requires {key}=",
                              len(self._ops))
        return self._validate_non_nullish_value(op[key], what=f"{op.get('op')} {key}", is_act_verb=is_act_verb)

    def _opt_scalar(self, op: dict[str, Any], key: str) -> Any:
        if key not in op or op[key] is None:
            return None
        return self._validate_non_nullish_value(op[key], what=f"{op.get('op')} {key}")

    def _opt_source(self, op: dict[str, Any]) -> str | None:
        if "source" not in op or op["source"] is None:
            return None
        return self._validate_provenance_label(op["source"], what=f"{op.get('op')} source")

    def _opt_conf(self, op: dict[str, Any]) -> float | int | None:
        if "conf" not in op or op["conf"] is None:
            return None
        c = op["conf"]
        if not _is_exact_num_type(c):
            raise KernelError(E_BAD_OP, f"conf must be a finite number in [0.0, 1.0], got {_safe_repr(c)}", len(self._ops))
        _check_bounded_int(c, "conf", len(self._ops))
        if type(c) is float and not math.isfinite(c):
            raise KernelError(E_BAD_OP, f"conf must be finite, got {_safe_repr(c)}", len(self._ops))
        if not (0 <= c <= 1):
            raise KernelError(E_BAD_OP, f"conf must be in [0.0, 1.0], got {_safe_repr(c)}", len(self._ops))
        return 0.0 if (type(c) is float and c == 0) else c

    def _verify_rendered_text(self, text: str, expected_op: _Emitted | None = None) -> None:
        """Single post-render chokepoint enforcing G1 parseability, shared g6_problems,
        and structural slot/rail fidelity (blocking rail-suffix or slot smuggling)."""
        cand = [
            raw for raw in text.split("\n")
            if raw.strip() and not raw.strip().startswith("#")
        ]
        if not cand:
            raise KernelError(E_BAD_OP, "rendered op produced no parseable WCY line", len(self._ops))
        try:
            lines = _parse_flat_wcy(text)
        except Exception as exc:  # noqa: BLE001
            raise KernelError(
                E_BAD_OP,
                f"rendered text failed WCY parser: {_safe_type_name(exc)}: {exc}",
                len(self._ops),
            ) from None
        probs = g6_problems(lines)
        if probs:
            raise KernelError(E_NULL_VALUE, probs[0], len(self._ops))
        for ln_chk_b in lines:
            if has_malformed_quotes(ln_chk_b):
                raise KernelError(
                    E_BAD_OP,
                    f"rendered line {ln_chk_b.line_num} contains unbalanced or malformed double quotes",
                    len(self._ops),
                )
            if has_contradictory_refute_rail(ln_chk_b):
                raise KernelError(
                    E_BAD_OP,
                    f"rendered line {ln_chk_b.line_num} mixes refutation '!=' with contradictory rail suffix",
                    len(self._ops),
                )
            if has_malformed_reserved_key_token(ln_chk_b):
                raise KernelError(
                    E_BAD_OP,
                    f"rendered line {ln_chk_b.line_num} contains malformed reserved bookkeeping token",
                    len(self._ops),
                )
            if len(_raw_slot_tokens(ln_chk_b)) != len(ln_chk_b.slots):
                raise KernelError(
                    E_BAD_OP,
                    f"rendered line {ln_chk_b.line_num} has slot tokenization mismatch",
                    len(self._ops),
                )
        if len(lines) != len(cand):
            raise KernelError(
                E_BAD_OP,
                f"rendered op failed WCY line grammar ({len(lines)}/{len(cand)} parsed)",
                len(self._ops),
            )
        if expected_op is not None:
            if any(SECTION_HEADER_RE.match(r_ln) for r_ln in text.split("\n")):
                raise KernelError(
                    E_BAD_OP,
                    f"rendered {expected_op.kind} smuggled a section-divider header",
                    len(self._ops),
                )
            span = self._op_line_span(expected_op)
            if len(lines) != span:
                raise KernelError(
                    E_BAD_OP,
                    f"rendered {expected_op.kind} produced {len(lines)} lines, expected {span}",
                    len(self._ops),
                )
            for ln_chk in lines:
                if ln_chk.depth != 0 or ln_chk.children or ln_chk.raw != ln_chk.raw.lstrip(" \t"):
                    raise KernelError(
                        E_BAD_OP,
                        f"rendered {expected_op.kind} produced indented or nested line",
                        len(self._ops),
                    )
                for ch_v in ln_chk.raw:
                    cat_v = unicodedata.category(ch_v)
                    if cat_v == "Cf" or (cat_v in ("Cc", "Zl", "Zp") and ch_v != "\t"):
                        raise KernelError(
                            E_BAD_OP,
                            f"rendered {expected_op.kind} contains forbidden character U+{ord(ch_v):04X}",
                            len(self._ops),
                        )
            ln0 = lines[0]
            f = expected_op.fields
            k = expected_op.kind
            if k != "query" and any(ln.void_tags for ln in lines):
                raise KernelError(
                    E_BAD_OP,
                    f"rendered {k} smuggled an undeclared void slot",
                    len(self._ops),
                )
            raw_conf_0 = _raw_conf_tokens(ln0)
            if k == "infer" and f.get("conf") is not None:
                exp_cf_str = _fmt_conf_bound(f["conf"])
                if (
                    raw_conf_0 != [("conf", exp_cf_str)]
                    or ln0.conf != float(Decimal(exp_cf_str))
                    or ln0.conf_range is not None
                ):
                    raise KernelError(E_BAD_OP, "rendered infer altered conf= token", len(self._ops))
            elif k == "query" and f.get("conf_range") is not None:
                exp_cr_s0 = _fmt_conf_bound(f["conf_range"][0])
                exp_cr_s1 = _fmt_conf_bound(f["conf_range"][1])
                if (
                    raw_conf_0 != [("conf_range", f"{exp_cr_s0}..{exp_cr_s1}")]
                    or ln0.conf is not None
                    or ln0.conf_range != (float(Decimal(exp_cr_s0)), float(Decimal(exp_cr_s1)))
                ):
                    raise KernelError(E_BAD_OP, "rendered query altered conf_range= token", len(self._ops))
            else:
                if raw_conf_0 or ln0.conf is not None or ln0.conf_range is not None:
                    raise KernelError(E_BAD_OP, f"rendered {k} smuggled unexpected conf/conf_range token", len(self._ops))
            if k in ("observe", "infer", "retract"):
                exp_phase = ":" if k == "infer" else "."
                exp_rail = "F" if k == "retract" else f["rail"]
                exp_slot_keys = [f["tag"]] + (["lvl"] if expected_op.lvl > 1 else [])
                if (
                    ln0.phase != exp_phase
                    or ln0.kind != "normal"
                    or ln0.record is not None
                    or [s.key for s in ln0.slots] != exp_slot_keys
                    or any(s.is_void for s in ln0.slots)
                    or ln0.slots[0].rail != exp_rail
                    or any(s.rail != "T" for s in ln0.slots[1:])
                    or ln0.lvl != expected_op.lvl
                ):
                    raise KernelError(
                        E_BAD_OP,
                        f"rendered {k} altered surface slot or rail (expected {f['tag']}^{exp_rail})",
                        len(self._ops),
                    )
            elif k == "act":
                pos_slots = [s for s in ln0.slots if s.key is None and not s.is_void]
                key_slots = [s.key for s in ln0.slots if s.key is not None]
                exp_keys = list((f.get("params") or {}).keys()) + (
                    ["reason"] if f.get("reason") is not None else []
                )
                raw_act_toks = _raw_slot_tokens(ln0)
                seen_act_kv: dict[str, tuple[str, str]] = {}
                dup_act_conflict = len(raw_act_toks) != len(ln0.slots)
                if not dup_act_conflict:
                    for idx_as, s_act in enumerate(ln0.slots):
                        if s_act.key is None:
                            continue
                        cur_kv = (s_act.value, raw_act_toks[idx_as])
                        prev_kv = seen_act_kv.get(s_act.key)
                        if prev_kv is not None and prev_kv != cur_kv:
                            dup_act_conflict = True
                            break
                        seen_act_kv[s_act.key] = cur_kv
                if (
                    ln0.phase != ">"
                    or ln0.kind != "normal"
                    or ln0.record is not None
                    or ln0.lvl != 1
                    or len(pos_slots) != 1
                    or key_slots != exp_keys
                    or dup_act_conflict
                    or any(s.rail != "T" for s in ln0.slots)
                ):
                    raise KernelError(
                        E_BAD_OP,
                        "rendered act altered positional verb, parameter slots, or rails",
                        len(self._ops),
                    )
            elif k == "query":
                exp_q_keys = ["hint"] if f.get("hint") is not None else []
                if (
                    ln0.phase != ":"
                    or ln0.kind != "normal"
                    or ln0.record is not None
                    or ln0.void_tags != [f["tag"]]
                    or [s.key for s in ln0.slots if not s.is_void] != exp_q_keys
                    or len(ln0.slots) != 1 + len(exp_q_keys)
                    or (ln0.conf_range is not None) != (f.get("conf_range") is not None)
                    or ln0.lvl != 1
                    or any(s.rail != "T" for s in ln0.slots if not s.is_void)
                ):
                    raise KernelError(E_BAD_OP, "rendered query altered void, hint, or conf_range slot", len(self._ops))
            elif k == "resolve":
                exp_r_keys = ["was", "now", "why"] + (["lvl"] if expected_op.lvl > 1 else [])
                if (
                    ln0.kind != "resolve"
                    or ln0.record is None
                    or ln0.record.target != f["tag"]
                    or ln0.record.was != f["was"]
                    or ln0.record.now != f["now"]
                    or [s.value for s in ln0.slots if s.key is None and not s.is_void] != ["resolve", f["tag"]]
                    or [s.key for s in ln0.slots if s.key is not None] != exp_r_keys
                    or ln0.lvl != expected_op.lvl
                    or any(s.rail != "T" for s in ln0.slots)
                ):
                    raise KernelError(E_BAD_OP, "rendered resolve altered record fields", len(self._ops))
            elif k == "obstruct":
                exp_o_keys = ["note"] if f.get("note") is not None else []
                if (
                    ln0.kind != "obstruction"
                    or ln0.record is None
                    or ln0.record.target != f["tag"]
                    or [s.value for s in ln0.slots if s.key is None and not s.is_void] != ["obstruction", f["tag"]]
                    or [s.key for s in ln0.slots if s.key is not None] != exp_o_keys
                    or ln0.lvl != 1
                    or any(s.rail != "T" for s in ln0.slots)
                ):
                    raise KernelError(E_BAD_OP, "rendered obstruct altered record target", len(self._ops))
            elif k == "schema_extend":
                pos_vals = [s.value for s in ln0.slots if s.key is None and not s.is_void]
                key_slots = [s.key for s in ln0.slots if s.key is not None]
                if (
                    ln0.phase != "~"
                    or ln0.kind != "normal"
                    or ln0.record is not None
                    or ln0.lvl != 1
                    or pos_vals != ["schema", f["name"]]
                    or key_slots != ["fields", "lvl"]
                    or any(s.rail != "T" for s in ln0.slots)
                ):
                    raise KernelError(E_BAD_OP, "rendered schema_extend altered header slots", len(self._ops))
                if f.get("refused") is not None:
                    ln1 = lines[1]
                    has_from_1, bad_from_1 = from_token_status(ln1)
                    if (
                        ln1.phase != "!"
                        or ln1.kind != "normal"
                        or ln1.record is not None
                        or ln1.lvl != 1
                        or ln1.conf is not None
                        or ln1.conf_range is not None
                        or bad_from_1
                        or has_from_1
                        or ln1.from_refs
                        or ln1.from_labels
                        or [s.value for s in ln1.slots if s.key is None and not s.is_void] != ["schema_change_refused"]
                        or [s.key for s in ln1.slots if s.key is not None] != ["field"]
                        or ln1.tags.get("field") != f["refused"]
                        or len(_raw_conf_tokens(ln1)) != 0
                        or any(s.rail != "T" for s in ln1.slots)
                    ):
                        raise KernelError(E_BAD_OP, "rendered schema_extend altered refusal line", len(self._ops))
            else:
                raise KernelError(E_BAD_OP, f"unsupported rendered op kind {k!r}", len(self._ops))
            op_anchor_map: dict[str, int] = {}
            exp_from_refs: list[int] = []
            exp_from_labels: list[str] = []
            exp_from_parts: list[str] = []
            if k in ("observe", "infer", "retract", "resolve", "obstruct"):
                tgt_f = f.get("tag")
                for a in (f.get("evidence") or ()):
                    if a.startswith("#"):
                        if a == expected_op.anchor:
                            raise KernelError(E_BAD_ANCHOR, f"anchor {a} is not prior to this op", len(self._ops))
                        if a == "#m1" and self._merge_tag_lines:
                            if tgt_f and tgt_f in self._merge_tag_lines:
                                mln = self._merge_tag_lines[tgt_f]
                                exp_from_refs.append(mln)
                                exp_from_parts.append(str(mln))
                            else:
                                for mln in sorted(self._merge_tag_lines.values()):
                                    exp_from_refs.append(mln)
                                    exp_from_parts.append(str(mln))
                        else:
                            aln = self._temp_anchor_lines.get(a)
                            if aln is None:
                                idx_anc = self._anchors.get(a)
                                if idx_anc is not None and idx_anc < len(self._ops):
                                    aln = self._ops[idx_anc].line_num
                            if aln is None:
                                raise KernelError(E_BAD_ANCHOR, f"anchor {a} does not exist", len(self._ops))
                            if expected_op.line_num is not None and aln >= expected_op.line_num:
                                raise KernelError(E_BAD_ANCHOR, f"anchor {a} is not prior to this op", len(self._ops))
                            op_anchor_map[a] = aln
                            exp_from_refs.append(aln)
                            exp_from_parts.append(str(aln))
                    else:
                        exp_from_labels.append(str(a))
                        exp_from_parts.append(str(a))
                if k in ("observe", "infer", "retract") and f.get("source") is not None:
                    exp_from_labels.append(str(f["source"]))
                    exp_from_parts.append(str(f["source"]))
            has_from_0, bad_from_0 = from_token_status(ln0)
            raw_from_0 = [ut for ut in _raw_untrimmed_tokens(ln0) if ut.startswith("from=")]
            exp_raw_from_0 = [f"from={','.join(exp_from_parts)}"] if exp_from_parts else []
            if (
                bad_from_0
                or has_from_0 != bool(exp_from_parts)
                or raw_from_0 != exp_raw_from_0
                or ln0.from_refs != exp_from_refs
                or ln0.from_labels != exp_from_labels
            ):
                raise KernelError(
                    E_BAD_OP,
                    f"rendered {k} altered from= provenance (refs={ln0.from_refs}, labels={ln0.from_labels})",
                    len(self._ops),
                )
            canon_lns = _parse_flat_wcy(self._render_one(expected_op, op_anchor_map))
            if len(canon_lns) != len(lines):
                raise KernelError(E_BAD_OP, f"rendered {k} line span mismatch", len(self._ops))
            for ln_c, ln_e in zip(lines, canon_lns):
                if (
                    ln_c.phase != ln_e.phase
                    or ln_c.kind != ln_e.kind
                    or ln_c.lvl != ln_e.lvl
                    or ln_c.void_tags != ln_e.void_tags
                    or ln_c.tags != ln_e.tags
                    or ln_c.record != ln_e.record
                    or [(s.key, s.value, s.is_void, s.rail) for s in ln_c.slots]
                    != [(s.key, s.value, s.is_void, s.rail) for s in ln_e.slots]
                    or _raw_slot_tokens(ln_c) != _raw_slot_tokens(ln_e)
                ):
                    raise KernelError(
                        E_BAD_OP,
                        f"rendered {k} slots or values do not match expected op",
                        len(self._ops),
                    )

    @staticmethod
    def _merged_value(da, db, tag) -> str:
        for doc in (da, db):
            try:
                rec = doc.record(tag) if hasattr(doc, "record") else None
            except Exception:  # noqa: BLE001
                rec = None
            if rec is not None and getattr(rec, "value", None) not in (None, ""):
                return str(rec.value)
        return "merged"

    def _need_tag(self, op) -> str:
        if "tag" not in op or op["tag"] is None:
            raise KernelError(E_BAD_OP, f"{op.get('op')} requires tag=", len(self._ops))
        return self._validate_ident(op["tag"], what="tag")

    def _lvl(self, op) -> int:
        lvl = op.get("lvl", 1)
        if type(lvl) is not int or lvl < 1:
            raise KernelError(E_BAD_OP, f"lvl must be a positive int, got {_safe_repr(lvl)}",
                              len(self._ops))
        _check_bounded_int(lvl, "lvl", len(self._ops))
        return lvl

    def _fixed_lvl_1(self, op) -> None:
        lvl = self._lvl(op)
        if lvl != 1:
            raise KernelError(
                E_BAD_OP,
                f"{op.get('op')} supports only lvl=1, got lvl={lvl}",
                len(self._ops),
            )

    def _check_anchors(self, evidence, required=False, what="op") -> list[str]:
        """
        Anchors must exist and be strictly prior. Non-anchor strings are source
        labels and pass through — the lexical half of G9 is enforced here; the
        semantic half (does the cited line actually support the claim) is out of
        scope and stays with the auditor (SPEC.md §14.4).
        """
        if type(evidence) is str:
            evidence = [evidence]
        if not _is_exact_seq_type(evidence):
            raise KernelError(E_BAD_OP, "evidence must be a list, tuple, or str", len(self._ops))
        ev: list[str] = []
        for x in evidence:
            if x is None:
                raise KernelError(E_NULL_VALUE, "evidence entry None is invalid", len(self._ops))
            if type(x) is not str:
                raise KernelError(E_BAD_OP, f"evidence entry {_safe_repr(x)} must be a string", len(self._ops))
            ev.append(x)
        if required and not ev:
            raise KernelError(E_BAD_OP, f"{what} requires evidence=[...]",
                              len(self._ops))
        here = len(self._ops)
        for a in ev:
            if not a.startswith("#"):
                self._validate_provenance_label(a, what="evidence source label")
                continue
            self._validate_no_control(a, "evidence anchor", allow_tab=False)
            for ch_cf_a in a:
                if unicodedata.category(ch_cf_a) == "Cf":
                    raise KernelError(
                        E_BAD_OP,
                        f"evidence anchor contains Unicode format character U+{ord(ch_cf_a):04X}",
                        len(self._ops),
                    )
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

    @staticmethod
    def _op_line_span(e: _Emitted) -> int:
        if e.kind == "schema_extend" and e.fields.get("refused") is not None:
            return 2
        return 1

    def _emit(self, kind, fields, lvl=1, merge_ln: int | None = None) -> _Emitted:
        next_n = self._counters.get(kind, 0) + 1
        _check_bounded_int(next_n, f"{kind} anchor counter", len(self._ops))
        anchor = f"#{_ANCHOR_PREFIX[kind]}{next_n}"
        frozen_f = _freeze_fields(fields, op_index=len(self._ops))
        if kind != "merge":
            assigned_ln = self._next_surface_line
            _check_bounded_int(assigned_ln, f"{kind} line_num", len(self._ops))
            e = _Emitted(kind=kind, anchor=anchor, fields=frozen_f, lvl=lvl, line_num=assigned_ln)
            next_ln = assigned_ln + self._op_line_span(e)
            _check_bounded_int(next_ln, f"{kind} next_surface_line", len(self._ops))
            rendered_fragment = self._render_one(e, self._temp_anchor_lines)
            self._verify_rendered_text(rendered_fragment, expected_op=e)
            self._temp_anchor_lines[anchor] = assigned_ln
            _set_session_slot(self, "_next_surface_line", next_ln)
        else:
            resolved_merge_ln = (
                merge_ln
                if merge_ln is not None
                else (
                    1 + _count_lines(self._merge_sections[0]) + _count_lines(self._merge_sections[1])
                    if self._merge_sections is not None
                    else 1
                )
            )
            _check_bounded_int(resolved_merge_ln, "merge line_num", len(self._ops))
            e = _Emitted(kind=kind, anchor=anchor, fields=frozen_f, lvl=lvl, line_num=resolved_merge_ln)
            self._temp_anchor_lines[anchor] = resolved_merge_ln
        op_idx = len(self._ops)
        self._counters[kind] = next_n
        self._anchors[anchor] = op_idx
        self._ops.append(e)
        return e

    def _replay_readings(self, tag: str, lvl: int, exclude: set[int]) -> set[str]:
        """Both defensible readings of the prior state: level-indexed and joined."""
        joined, at_level = self._replay_pair(tag, lvl, exclude)
        return {at_level, joined}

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
        """Lattice update, matching gates.state_before and G3-RECONFLICT."""
        op_idx = len(self._ops) - 1
        self._tag_seen.setdefault(tag, op_idx)
        self._events.append((op_idx, tag, lvl, rail, "accrue"))
        incoming = atom_for_rail(rail)
        self._joined[tag] = merge(self._joined.get(tag, UNK), incoming)
        key = (tag, lvl)
        self._per_level[key] = merge(self._per_level.get(key, UNK), incoming)
        if rail in ("T", "F", "C") and self._joined[tag].rail == "C":
            record_con_onset(self._con_first, self._closed_at, tag, op_idx)

    # ── render ─────────────────────────────────────────────────────────────

    def render(self) -> str:
        """
        Compile the session to a WCY-2 surface document.

        Anchors compile to surface `from=` line numbers (assigned monotonically as
        ops are emitted): the author never writes a line number, so a citation
        cannot be off by one. Once closed, returns the verified immutable surface
        text cached at close().
        """
        _require_session_initialized(self)
        if self._closed:
            if self._closed_render is None:
                raise KernelError(E_BAD_OP, "closed session is missing verified render cache", len(self._ops))
            return self._closed_render
        if self._merge_sections:
            return self._render_merge()
        body, _ = self._render_ops(self._ops, start=1)
        return "\n".join(body)

    def _render_merge(self) -> str:
        a, b, merged = self._merge_sections  # type: ignore[misc]
        merge_start = 1 + _count_lines(a) + _count_lines(b)
        extra_num: dict[str, int] = {}
        post: list[_Emitted] = []
        for e in self._ops:
            if e.kind == "merge":
                extra_num[e.anchor] = merge_start
            else:
                post.append(e)
        out = ["# --- source A ---", a, "", "# --- source B ---", b, "",
               "# --- merged ---", merged]
        if post:
            n0 = merge_start + _count_lines(merged)
            body, _ = self._render_ops(post, start=n0, extra_num=extra_num)
            out += ["", "# --- resolution ---"] + body
        return "\n".join(out)

    def _render_ops(
        self,
        ops: Iterable[_Emitted],
        start: int,
        extra_num: dict[str, int] | None = None,
    ) -> tuple[list[str], int]:
        ops_list = list(ops)
        n = start
        num: dict[str, int] = dict(extra_num or {})
        for e in ops_list:
            ln_cur = e.line_num if e.line_num is not None else n
            num[e.anchor] = ln_cur
            n = ln_cur + self._op_line_span(e)
        return [self._render_one(e, num) for e in ops_list], n

    def _render_one(self, e: _Emitted, num: dict[str, int]) -> str:
        f = e.fields
        lvl = f" lvl={e.lvl}" if e.lvl > 1 else ""

        if e.kind == "observe":
            rail = "" if f["rail"] == "T" else f"^{f['rail']}"
            return (f". {f['tag']}={_v(f['value'])}{rail}"
                    f"{self._from(f.get('evidence'), f.get('source'), num, f['tag'])}{lvl}")
        if e.kind == "infer":
            conf = f"  conf={_fmt_conf_bound(f['conf'])}" if f.get("conf") is not None else ""
            rail = "" if f.get("rail", "T") == "T" else f"^{f['rail']}"
            return (f": {f['tag']}={_v(f['value'])}{rail}{conf}"
                    f"{self._from(f.get('evidence'), f.get('source'), num, f['tag'])}{lvl}")
        if e.kind == "act":
            ps = "".join(f"  {k}={_v(v)}" for k, v in (f.get("params") or {}).items())
            rs = f"  reason={_v(f['reason'])}" if f.get("reason") is not None else ""
            return f"> {_v(f['verb'])}{ps}{rs}"
        if e.kind == "query":
            hint = f"  hint={_v(f['hint'])}" if f.get("hint") is not None else ""
            cr = (
                f"  conf_range={_fmt_conf_bound(f['conf_range'][0])}..{_fmt_conf_bound(f['conf_range'][1])}"
                if f.get("conf_range") is not None else ""
            )
            return f": ?{f['tag']}{hint}{cr}"
        if e.kind == "resolve":
            return (f": resolve {f['tag']}  was={f['was']}  now={f['now']}"
                    f"{self._from(f.get('evidence'), None, num, f['tag'])}"
                    f"  why={_v(f['why'])}{lvl}")
        if e.kind == "obstruct":
            note = f"  note={_v(f['note'])}" if f.get("note") is not None else ""
            return (f"! obstruction {f['tag']}"
                    f"{self._from(f.get('evidence'), None, num, f['tag'])}{note}")
        if e.kind == "retract":
            return (f". {f['tag']}!={_v(f['value'])}"
                    f"{self._from(f.get('evidence'), f.get('source'), num, f['tag'])}{lvl}")
        if e.kind == "schema_extend":
            ref = (f"\n! schema_change_refused  field={f['refused']}"
                   if f.get("refused") is not None else "")
            return (f"~ schema {f['name']}  fields={','.join(f['fields'])}"
                    f"  lvl=1{ref}")
        if e.kind == "merge":
            return f"~ merged  tags={f['n_tags']}"
        raise KernelError(E_BAD_OP, f"cannot render op {e.kind!r}")

    def _from(self, evidence, source, num, target_tag: str | None = None) -> str:
        parts: list[str] = []
        for a in (evidence or []):
            if a.startswith("#"):
                if a == "#m1" and self._merge_tag_lines:
                    if target_tag and target_tag in self._merge_tag_lines:
                        parts.append(str(self._merge_tag_lines[target_tag]))
                    else:
                        parts.extend(str(ln) for ln in sorted(self._merge_tag_lines.values()))
                elif a in num:
                    parts.append(str(num[a]))
                else:
                    raise KernelError(E_BAD_ANCHOR, f"anchor {a} does not exist")
            else:
                parts.append(a)
        if source is not None:
            parts.append(str(source))
        return f"  from={','.join(parts)}" if parts else ""


_EMITTED_SLOT_DESCRIPTORS: dict[str, MemberDescriptorType] = {
    k_ed: v_ed for k_ed, v_ed in _Emitted.__dict__.items() if isinstance(v_ed, MemberDescriptorType)
}

_SESSION_SLOT_DESCRIPTORS: dict[str, MemberDescriptorType] = {
    k_sd: v_sd for k_sd, v_sd in Session.__dict__.items() if isinstance(v_sd, MemberDescriptorType)
}


def _emitted_slot_is_populated(inst: _Emitted, descr: MemberDescriptorType) -> bool:
    try:
        descr.__get__(inst, _Emitted)
        return True
    except AttributeError:
        return False


def _slot_is_populated(inst: Session, descr: MemberDescriptorType) -> bool:
    try:
        descr.__get__(inst, Session)
        return True
    except AttributeError:
        return False


def _require_session_initialized(inst: Session) -> None:
    if type(inst) is not Session:
        raise TypeError(f"expected exact Session instance, got {_safe_type_name(inst)!r}")
    for sl_name, sl_descr in _SESSION_SLOT_DESCRIPTORS.items():
        if not _slot_is_populated(inst, sl_descr):
            raise KernelError(E_BAD_OP, f"Session is not initialized (missing slot {sl_name!r})", 0)


def _set_session_slot(inst: Session, name: str, val: Any) -> None:
    _SESSION_SLOT_DESCRIPTORS[name].__set__(inst, val)


_FINAL_KERNEL_READY = True


_ASCII_WS_RUN_RE = re.compile(r"[ \t]+")


def _v(value: Any) -> str:
    """Surface-safe value: replace `|` and collapse ASCII space/tab runs while preserving U+00A0."""
    s = str(value).replace("|", "/")
    return _ASCII_WS_RUN_RE.sub("_", s.strip(" \t")) if (" " in s or "\t" in s) else s


def _count_lines(text: str) -> int:
    return len([l for l in text.split("\n")
                if l.strip() and not l.strip().startswith("#")])
