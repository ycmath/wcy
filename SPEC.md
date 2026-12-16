# WCY-2 Specification — Draft v0.1

**A token-native data and reasoning format with theorem-backed semantics.**

Won Chul Yang — wcy0969@gmail.com — 2026-08

Status: DRAFT v0.1 (repository release v2.2.0), https://github.com/ycmath/wcy
(supersedes the semantics-free portions of WCY v1; the v1 surface syntax is
inherited unchanged). This document uses MUST / SHOULD / MAY in the RFC-2119
sense.

---

## 1. Introduction and lineage

WCY v1 (DOI 10.5281/zenodo.19068379) established a line-oriented,
phase-tagged format for agent reasoning: five phase markers
(`.` observe, `:` infer, `>` act, `~` meta, `!` exception), slot syntax
`tag=value`, the void marker `?tag` for explicit unknowns, `from=`
provenance, and `conf=`/`conf_range=`. Its empirical results — 50–71%
token reduction against JSON, 100% provenance validity in a 3-agent
pipeline, and a 528/528 quality-gate corpus — validated the *surface*.
Three things remained conventions rather than guarantees: what values
*mean* (one `null`-like hole with many readings), what *merging* two
documents means (undefined, as in JSON), and *when* an agent must emit
`?` (a style norm; 0-shot emission rate was 0%).

WCY-2 closes those gaps with a semantic layer derived from the Dual-Rail
Carrier Program (12 machine-verified releases; §13). Every normative rule
in this specification that is marked **[T]** is backed by a published,
kernel-checked theorem, cited inline by DOI. The surface syntax of v1 is
unchanged; v2 adds a value model, merge semantics, a mutation discipline,
an audit rule, and an emission rule for `?`.

**Design summary.** Atomic values are *dual-rail evidence pairs*; merging
is the railwise join, which is associative, commutative, and idempotent
by kernel-checked theorem — so documents merge in any order and conflict
is a *value*, never an exception; retraction is a monotone act (add
refuting evidence), and only *resolution* — the step that moves a value
onto the resolved face — carries an essential obstruction, so resolution
steps are exactly the audit surface; confidence and versioning are
level-indexed and MUST NOT be compressed to a single summary; a query
that stays inside the self-dual fragment never forces resolution, and a
query that leaves it MUST either log a resolution or emit `?`.

## 2. Conformance classes

- **Core** — value model (§3), syntax (§4), JSON projection (§11).
- **Merge** — Core + merge semantics (§5) + mutation discipline (§6).
- **Audit** — Merge + resolution records (§7) + level families (§8).
- **Full** — Audit + safe-fragment query discipline (§9) + schema
  evolution (§10).

A v1 document is a valid Core document (§11.3).

## 3. Value model

### 3.1 Dual-rail atoms

An atomic value is a pair of evidence rails `(a, r)`:

| state | (a, r) | reading |
|---|---|---|
| `UNK` | (0, 0) | no evidence either way |
| `TRU` | (1, 0) | asserting evidence only |
| `FAL` | (0, 1) | refuting evidence only |
| `CON` | (1, 1) | conflicting evidence |

`TRU` and `FAL` form the **resolved face** R; `UNK` and `CON` are
unresolved. The four states form the dual-rail carrier D4 with railwise
meet/join and the De Morgan involution; this is the substrate of the
carrier series and of Belnap's four-valued logic. **[T]** The full logic
of these states — including why `UNK` and `CON` must be distinguished
(the T₀ obstruction) — is doi:10.5281/zenodo.21800031.

This resolves the `null` ambiguity of JSON: *unknown* is `UNK`,
*conflict* is `CON`, *inapplicable* is a schema-level absence (§10), and
*asserted-empty* is a resolved value.

### 3.2 Graded rails (levels)

A rail MAY be graded by a level `m ≥ 1` (confidence depth, version
depth): a level-m atom takes rail values in ℤ/2^m rather than bits.
Level-1 atoms are the four states of §3.1. Refining level m to m+1 is a
*lifting problem*; §8 states the (theorem-backed) rules levels obey.
Implementations without graded rails simply fix m = 1.

## 4. Syntax

### 4.1 Inherited from v1 (normative, unchanged)

Line = optional indent (depth ≤ 2) + phase marker + slots. Slots are
positional values or `tag=value`, separated by whitespace or `|`. Blank
line = block boundary. `?tag` marks a void (an explicitly represented
unknown), optionally with `hint=` and `conf_range=`. `from=N,M` cites
source lines. `conf=0.xx` on inferences. (Reference grammar: Appendix A;
reference implementation: `wcy_parser.py` v1.1.)

### 4.2 New in v2

- **Rail literal**: a value slot MAY carry an explicit state suffix
  `tag=value^T | ^F | ^U | ^C` (assert / refute / unknown / conflict).
  A bare `tag=value` in observe/infer lines is `^T` (asserting).
- **Refutation slot**: `tag!=value` asserts the refuting rail for
  `tag=value` (sugar for `tag=value^F`). This is the *retraction* form
  (§6): v2 has no deletion syntax.
- **Level tag**: `lvl=m` grades the line's evidence at level m (§8);
  absent means m = 1.
- **Resolution record**: a line of the form
  `: resolve tag from=... was=U|C now=T|F why=...` (§7). The `resolve`
  keyword in an infer line is reserved by v2.
- **Obstruction record**: `! obstruction tag from=... note=...` — the
  recorded failure of a resolution/lifting attempt (§7.3, §8).

All v2 additions are ordinary slots under the v1 grammar, so v1 parsers
read v2 documents (they see the suffixes as opaque value text).

## 5. Merge semantics

### 5.1 The merge

The merge of two documents is slotwise, and on each shared atom it is the
**railwise join**: `(a₁,r₁) ⊔ (a₂,r₂) = (a₁∨a₂, r₁∨r₂)`. Evidence
accumulates; nothing is lost.

**[T] Laws.** Railwise meet and join on D4 are associative — all 64
triples, zero violations, kernel-checked in core Lean 4 with an
axiom-free proof: doi:10.5281/zenodo.21870654 (library `RFlip`, theorems
`meet_assoc`, `join_assoc`). Commutativity, idempotence, the UNK
identity, absorption, and the least-upper-bound law are kernel-checked
in this repository: lean/wcymerge/ (10 theorems, all axiom-free; see
axcheck.log). Consequently a Merge-conformant store is a bounded
join-semilattice: merges MAY be applied in any order, repeated, or
batched, with identical results — the defining property of a state-based
CRDT.

### 5.2 Conflict is a value

`TRU ⊔ FAL = CON`. A Merge-conformant implementation MUST NOT throw on
conflicting merges, MUST NOT silently prefer either side (no
last-writer-wins), and MUST surface `CON` as an ordinary queryable
state. Conflict repair is *resolution* (§7), a separate, audited act.

### 5.3 Example

```
agent A:   . sensor_ok            ← TRU
agent B:   . sensor_ok!=timeout   ← FAL (refuting evidence, reason slot)
merged:    . sensor_ok^C  from=A1,B1
```

## 6. Mutation discipline

**[T] Monotone is free; negation is priced.** On the resolved face the
minimal number of negations a function needs equals its chain-decrease
number, ν(f) = dec(f), and dec(f) = 0 exactly for monotone f:
doi:10.5281/zenodo.21800033. WCY-2 turns this into a discipline:

1. **Adding evidence (either rail) is monotone** and therefore free:
   unrestricted, merge-safe, no audit obligation.
2. **Retraction is not deletion.** To retract `tag=v`, write `tag!=v`
   (add refuting evidence). The store's history is append-only *as a
   theorem consequence*, not as a policy: every free operation is a
   join, and joins only go up the lattice.
3. **Non-monotone operations** (overwriting a resolution, downgrading
   evidence) have dec ≥ 1: they MUST be expressed as resolution records
   (§7) and are the only operations that consume audit budget.

## 7. Resolution and the audit surface

### 7.1 The resolution record

Resolution moves an atom off `UNK`/`CON` onto the resolved face (or
overrides a prior resolution). Audit-conformant implementations MUST
record each resolution:

```
: resolve diagnosis  was=C  now=T  from=3,5  why=biopsy_confirms
```

### 7.2 Minimality guarantee

**[T]** The carrier's symmetry receptor H¹(V₄;𝔽₂) has exactly three
nonzero characters, realized by: the negation boundary (priced by dec,
§6), the rail swap (monotone bookkeeping — free, no audit), and the
**R-flip** — the character detecting exactly the operations that move
the resolved face. The R-flip is the *unique* essential degree-one
obstruction, and every higher or parallel structure reduces to it or
separates from it (Theorem 0): doi:10.5281/zenodo.21870654, with the
three separations at doi:10.5281/zenodo.21868976, 10.5281/zenodo.21869440,
10.5281/zenodo.21869871. Consequence: **logging resolutions is not just
necessary but sufficient** — an audit trail of R-flip records captures
the only obstruction-carrying steps a WCY-2 store performs. WCY-2's
audit surface is minimal by theorem, not by design taste.

### 7.3 The void cycle as a lifting problem

v1's cycle `?tag → > investigate → . observe → : resolve` is, in v2
semantics, a lifting problem: raise an unresolved atom to the resolved
face (or a level-m atom to level m+1, §8). A cycle that fails MUST NOT
silently drop: it records `! obstruction tag ...`. Failed resolutions
are data — they are the levelwise obstruction values of §8.

## 8. Confidence and versioning: level-indexed families

**[T] No compression.** For the carrier's internal level tower, a
levelwise obstruction value exists at every level while no nonzero
reduction-persistent class exists — the level index is irreducible data:
doi:10.5281/zenodo.21871946 (and the exactness principle at
doi:10.5281/zenodo.21869871). WCY-2 therefore REQUIRES (Audit class):

1. Confidence/version history is stored as a **level-indexed family**
   `(m, value_m, obstruction_m)` — v1's `conf_range=` maps to the
   coarsest such family. A single scalar "current confidence" MAY be
   *derived* for display but MUST NOT replace the family.
2. **No persistent-trust shortcut**: a mark that survives every
   refinement level is, by exactness, a mark that was never obstructed —
   "verified once, trusted forever" flags across levels are unsound
   unless each level's check is recorded. **[T]** doi:10.5281/zenodo.21869871 §8.

## 9. The safe query fragment and the `?`-emission rule

**[T]** On the resolved face, the operations expressible by the closed
core are exactly the **self-dual** Boolean functions — 2^(2^(n−1)) of
them — and adjoining a single resolved constant completes the fragment
to all functions: doi:10.5281/zenodo.21866741.

Discipline (Full class): a query touching only resolved atoms through
self-dual combinators is **safe** — it can be answered with no
resolution, no audit, no `?`. A query that (i) touches an unresolved
atom, or (ii) requires a non-self-dual combinator without its
constant-completion being resolved, is **unsafe**: the implementation
MUST either perform and log a resolution (§7) or emit a void:

```
: ?tag  hint=<what would resolve it>  conf_range=...
```

This converts v1's weakest point — `?` emission as an unenforced style
(0% zero-shot) — into a mechanical rule: `?` appears exactly where the
mathematics says an answer does not exist yet.

## 10. Schema evolution

Adding fields, tags, or types is a **conservative pointed extension**
(typed open update): new unknowns may be introduced, but resolved data
MUST NOT change state. **[T]** The extension calculus, and the
obstruction that detects non-conservative extensions, are
doi:10.5281/zenodo.21800031; the boundary of how much operational
structure can be added before collapse is delimited by the maximality
result doi:10.5281/zenodo.21866478. Inapplicable fields are schema-level
absences, distinct from `UNK` (§3.1).

## 11. JSON interoperability

### 11.1 Projection (v2 → JSON)

The **resolved-face projection** maps `TRU`-valued atoms to their
values, `FAL` atoms to explicit negative fields (or omission, per
schema), and MUST fail soft on `UNK`/`CON` (emit `null` plus a sidecar
listing the unresolved paths — never silently coerce `CON` to a value).

### 11.2 Embedding (JSON → v2)

In the in-memory `WCY2Document` algebra (`wcy_merge.embed_json` / `project_json`),
every JSON document whose leaf paths have pairwise-distinct `path_to_tag` keys
(`".".join(str(p) for p in path)`) not colliding with the root sentinel `("$root",)`
embeds losslessly with `project_json` as its left inverse (`project_json(embed_json(x))[0] == x`,
because each `AtomRecord` retains its structured `path: tuple[str | int, ...]` alongside its flattened `tag` key — so single-document `{"a.b": "v"}` keeps `path=("a.b",)` while `{"a": {"b": "v"}}` keeps `path=("a", "b")`):
each `null`-free leaf (including empty `{}` / `[]`) becomes a `^T` atom on the resolved face,
while JSON `null` embeds as `UNK` (returning `null` plus an `unresolved` sidecar entry).
When serialized through the WCY-2 text surface (and §14 authoring), the lossless
domain is further restricted to WCY's surface slot grammar: asserting slot tags must be
valid non-reserved WCY identifiers (`^[\w][\w\-.]*$` excluding reserved bookkeeping
keys `from`, `conf`, `conf_range`, `lvl`, `hint`, `__backref__` — so keys such as `"from"`
are consumed/reserved as provenance rather than observation tags), surface `?tag` void
slots representing `null` require `^[\w]+$` identifiers (`wcy_parser._VOID_RE`, excluding
`.` and `-` such as `"sensor-42"`), surface slot values round-trip as strings unless paired
with external schema typing (at the WCY-2 format layer, quoted `"..."` tokens matching `^"[^"]*"$` preserve interior whitespace including `U+00A0` for strings free of internal `"` and line/control breaks, whereas `wcy_parser`'s unquoted slot parsing applies `.strip()` — trimming leading/trailing Unicode whitespace such as `U+00A0`, so `"v\u00a0"` and `"v"` collide after parsing — splits trailing `^T/^F/^U/^C` rail suffixes, and unwraps surrounding `"..."`, while §14's unquoted `_v()` additionally collapses ASCII space/tab runs to `_` and maps `|` to `/` so `"a b"` vs `"a_b"` and `"a|b"` vs `"a/b"` also collide; because WCY surface text serializes flattened tag keys such as `. a.b=v` rather than `AtomRecord.path`, surface left-inverse round-tripping holds over an admissible JSON document class iff the document-level composite serialize-then-parse map (`parse_wcy ∘ serialize`) is injective on that class — for example, whenever an external schema fixes each leaf's tree `path` and scalar type from its flattened tag and the leaf-level `parse_slot ∘ encode` map is injective on each leaf's G6-admissible scalar domain — whereas unrestricted path-, type-, and whitespace-preserving round-tripping without an external surface schema holds at the in-memory `WCY2Document` layer),
and G6 / §14 authoring additionally require non-empty/non-nullish leaves and non-deletion
keys. Because JSON `null` represents `UNK` (`?tag`)
rather than a literal string on an asserting slot, the §14 authoring
kernel treats Python `None` as field omission on optional op fields,
rejects `None` as a parameter value inside `act.params` with
`E_NULL_VALUE`, and preserves scalar `0` and `False` on free-value slots
(per the field-type rules in §14.3).

### 11.3 v1 compatibility

A v1 document is a Core-conformant v2 document with all atoms at `^T`,
voids as `UNK` atoms, and `conf_range` as the coarsest level family.

## 12. Conformance summary

| # | Requirement | Class | Backing |
|---|---|---|---|
| 1 | dual-rail atoms; UNK ≠ CON | Core | [T] 21800031 |
| 2 | merge = railwise join; no LWW; CON surfaced | Merge | [T] 21870654 |
| 3 | retraction = refuting rail; no deletion op | Merge | [T] 21800033 |
| 4 | non-monotone ops only via resolution records | Audit | [T] 21800033 |
| 5 | every resolution logged; nothing else need be | Audit | [T] 21870654 (Thm 0) |
| 6 | failed resolutions recorded as obstructions | Audit | [T] 21871946 |
| 7 | level families never compressed | Audit | [T] 21871946, 21869871 |
| 8 | unsafe queries ⟹ resolve-and-log or emit `?` | Full | [T] 21866741 |
| 9 | schema changes conservative-pointed | Full | [T] 21800031, 21866478 |
| 10 | JSON projection fails soft on UNK/CON | Core | §11.1 |

## 12a. Draft notes (implementation-defined in v0.1, to be normativized in v0.2)

Two behaviors are implementation-defined in this draft and are pinned by
the reference implementation (`wcy_merge.py`); v0.2 will make them
normative:

1. **Block matching under merge**: blocks are matched by ordinal among
   *atom-bearing* blocks (blocks containing only meta/act lines do not
   shift alignment); atom identity is (block ordinal, tag).
2. **Multi-valued assertions**: when two documents assert *different
   values* for the same tag (both `^T`), the merge keeps an ordered set
   of values — never last-writer-wins — and the JSON projection emits
   `null` plus an `ambiguous` sidecar entry; nothing is coerced.

## 13. Normative references

The Dual-Rail Carrier Program (series hub, map and DAG:
https://github.com/ycmath/dual-rail-carrier-program):

1. Finite-Energy Epistemic Logic… — doi:10.5281/zenodo.21800031
2. The Price of NOT on D4 — doi:10.5281/zenodo.21800033
3. The Cohomological Price of NOT — doi:10.5281/zenodo.21775055
4. T₀ Is a Maximal Clone on the Three-Element Domain — doi:10.5281/zenodo.21866478
5. The Resolved-Face Crown of the Dual-Rail Carrier — doi:10.5281/zenodo.21866741
6. Exact Selector Counting on the Odd Flat Carrier — doi:10.5281/zenodo.21868044
7. No Genuine Degree-Three De Morgan Cohomology… — doi:10.5281/zenodo.21868976
8. Carry and Associator Decouple by Bidegree — doi:10.5281/zenodo.21869440
9. The Dual-Rail Carry and the Bockstein Obstructions of CSS Codes… — doi:10.5281/zenodo.21869871
10. The Carrier R-Flip (capstone) — doi:10.5281/zenodo.21870654
11. The Carrier's Internal 2-Adic Tower Is Split-Positive — doi:10.5281/zenodo.21871946
12. WCY v1 (format + dataset) — doi:10.5281/zenodo.19068379, 10.5281/zenodo.19068769

---

## 14. Authoring kernel (informative)

This section is **informative**. It describes an optional authoring layer
(`wcy_author.py`) that produces conforming WCY-2 documents; it adds no
requirement to the format, and a document authored any other way is neither
better nor worse formed for it.

### 14.1 Motivation

The v2 semantic layer splits cleanly into two kinds of constraint:

- **within a line** — grammar, slots, rails, confidence: local, and readable
  off the line itself;
- **between lines** — `was=` naming the state an atom actually held, `from=`
  pointing at real earlier evidence, every conflict closed, a merged block
  agreeing with the merge kernel.

The second kind is where hand-authored and machine-authored documents fail,
and the failures are not detectable by inspecting any single line. The
authoring kernel removes that class by refusing to let the author express it:

> **The author states intent and meaning; the kernel computes the relations.**

### 14.2 Intent IR

The author emits ops. Op types correspond one-to-one with the families of the
semantic layer, so annotation is native to authoring rather than recovered
afterwards.

| op | field summary | computed by the kernel |
|---|---|---|
| `observe` | tag, value, rail_hint?, source | rail state; refuses an ungrounded ^F/^C |
| `infer` | tag, value, evidence[], conf?, rail_hint? | anchor existence and priority |
| `act` | verb, params, reason | anchor issue |
| `query` | tag, hint, conf_range? | void registration |
| `resolve` | tag, to ∈ {T,F}, evidence[], why, lvl? | **`was=`**, and that the atom is open |
| `obstruct` | tag, evidence[], note | void/conflict discharge |
| `retract` | tag, value, evidence[] | refuting rail (there is no deletion op) |
| `schema_extend` | name, fields[] | conservativity of the extension |
| `merge` | doc_a, doc_b | the railwise join, via the merge kernel |

Two things the author never writes:

- **line numbers.** Citations are anchors the kernel issues (`#o1`, `#i2`,
  `#r1`, …), compiled to line numbers only at render time. An off-by-one
  citation is therefore not expressible.
- **`was=`.** A resolution states where the atom lands and why; the kernel
  computes where it came from. `was=` is accepted against any of the readings
  §7.1 and §8 leave open — level-indexed or joined, with or without the
  resolution's own cited evidence excluded — and the kernel writes one that is
  genuinely unresolved.

`close()` discharges the closure obligations: a conflict raised and never
settled, or a query asked and never answered, refuses to close and names the
tag. What is otherwise an after-the-fact audit becomes a conversational
obligation at authoring time.

### 14.3 Typed errors

| error | corresponds to | meaning |
|---|---|---|
| `E_UNGROUNDED` | rail grounding | a refuting/conflicting rail with nothing behind it |
| `E_BAD_ANCHOR` | provenance (lexical) | anchor absent, or not prior to the citing op |
| `E_NOT_OPEN` | resolution integrity | resolving an atom already settled under every reading |
| `E_OPEN_CON` | conflict discipline | closing with an unsettled conflict |
| `E_OPEN_VOID` | query discipline | closing with an unanswered query |
| `E_NONCONSERVATIVE` | schema evolution | a change that would invalidate existing documents |
| `E_BAD_OP` | — | malformed IR (unknown op, missing/undeclared field, bad domain, control char) |
| `E_NULL_VALUE` | retraction form (G6) | nullish/empty value, `None` in `act.params`, or deletion verb/tag |

Grammar and merge-replay have no dedicated error code beyond `E_BAD_OP` because
the renderer emits the line grammar (rejecting C0/C1 control and Unicode line/paragraph separator characters (`Cc`, `Zl`, `Zp`) at write
time; `Session.kind` is validated in `{"meta", "semantize", "b2", "b3", "b4", "b1", "merge"}` with merge kinds `"b1" | "merge"` requiring `merge` as the single initial op and `close()` rejecting empty sessions) and
merges are delegated to the verified merge kernel. While the IR has no deletion
op, v2.1.0–v2.1.1 allowed string fields and `merge` source blocks to smuggle
nullish tokens (`=none`, `=null`, `=undefined`, whitespace) or deletion
verbs/tags (`delete`, `delete_row`, `remove`, …) past write-time checks
(erratum fixed in v2.1.2). Beginning in v2.1.2, every op must be an exact `dict` with `str` keys restricted to that op's declared fields (`observe`: `op, tag, value, rail_hint, source, evidence, lvl`; `infer`: `op, tag, value, rail_hint, evidence, conf, source, lvl`; `act`: `op, verb, params, reason, lvl`; `query`: `op, tag, hint, conf_range, lvl`; `resolve`: `op, tag, to, evidence, why, lvl`; `obstruct`: `op, tag, evidence, note, lvl`; `retract`: `op, tag, value, evidence, source, lvl`; `schema_extend`: `op, name, fields, refused, lvl`; `merge`: `op, doc_a, doc_b, lvl` — non-`str` or undeclared/internal keys such as `was` or `rail` raise `E_BAD_OP`), and passes a single
post-render G6 chokepoint sharing the exact `g6_problems` predicate of
`gates.g6_retraction_form` before any `Session` state mutation, enforcing the
following per-field typed contracts:

- **Free-value fields** (required `value`, `verb`, `why`; optional `hint`, `reason`, `note`; `act.params` dict values, where `act.params=None` omits parameters): accept exact scalars `str | int | float | bool` with `int` bounded to 512 bits (`bit_length() <= 512`) and finite `float` (containers, subclasses, >512-bit integers, non-finite floats, unbalanced quotes, and unquoted values smuggling rail suffixes `^T/^F/^U/^C` or extra/void slots raise `E_BAD_OP`). On optional fields `None` omits the slot; on required fields missing/`None` raises `E_BAD_OP`; inside `act.params` a `None` parameter value raises `E_NULL_VALUE`; scalar `0` and `False` are rendered verbatim via `is None` checks (exact raw type, value, and rendered-surface equality `type(act.params["reason"]) is type(reason) and act.params["reason"] == reason and _v(act.params["reason"]) == _v(reason)` is required when both are supplied — preserving `ir_extract` round-trip byte-identity while rejecting signed-zero or surface mismatches such as `-0.0` vs `0.0` with `E_BAD_OP`).
- **Rail, identifier, schema, and provenance fields**: optional `rail_hint` accepts `"T" | "F" | "U" | "C"` (case-insensitive `str`; `None` defaults to `"T"`); required `resolve.to` accepts `"T" | "F"` (case-insensitive `str`). `query.tag` requires an exact `str` void identifier matching `^[\w]+$` (matching `wcy_parser`'s `^\?(\w+)$` void grammar so every accepted `query` round-trips as a void slot), while `observe`/`infer`/`retract`/`resolve`/`obstruct` `tag`, `act.params` keys, `schema_extend.fields[]`, and optional `schema_extend.refused` require exact `str` identifiers matching `^[\w][\w\-.]*$` (`schema_extend.name`, defaulting to `Session.schema_name`, matches `^[\w][\w\-+.]*$`), all excluding reserved bookkeeping slot keys (`from`, `conf`, `conf_range`, `lvl`, `hint`, `__backref__`) (`fields=[None]` raises `E_NULL_VALUE`; `refused=None` omits the refusal line; other non-`str` values raise `E_BAD_OP`). `evidence` accepts `list | tuple` of `str` or a single `str` (`evidence=None` omits on optional ops; `[None]` raises `E_NULL_VALUE`; other types raise `E_BAD_OP`). Optional `source` and non-`#` external `evidence` labels require exact `str` tokens matching `^[\w][\w\-.]*$` excluding reserved keys, signed/decimal numeric literals (`^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$`), and whole-token Unicode numeric strings (`isdigit()` / `isnumeric()`, e.g. `"²"`, `"２"`), while mixed alphanumeric/Unicode-digit identifiers such as `"lab2"` or `"lab２"` are accepted (`source=None` omits; prior mentions including `query(?tag)` and the target of `resolve` — excluding `resolve` metadata keys `was`/`now`/`why`/`note`/`tag` and the `resolve` keyword — satisfy G7 grounding on `observe`/`retract` just as in `gates.g7_rail_sanity`).
- **Numeric and merge fields**: optional `conf` requires finite `int | float` (excluding `bool`) in `[0.0, 1.0]` (`0` / `0.0` rendered verbatim without scientific notation; `None` omits); optional `conf_range` requires a 2-element `list | tuple` `[lo, hi]` of finite 512-bit-bounded `int | float` (excluding `bool`) satisfying `0 <= lo <= hi < 2^512` (with floats `>= 2^53` rendered as exact integers so mixed `int`/`float` endpoints such as `[float(2**60), 2**60]` preserve exact equality and ordering in `Session.ops`, rendered WCY surface text, and `Decimal`-exact write/merge validation, whereas `wcy_parser`'s `WCYLine.conf_range` stores rounded IEEE-754 binary64 `float` approximations — e.g. rounding `2^54 + 1` to `2.0**54` or `2^512 - 1` to `2.0**512`, which exceeds `< 2^512` if re-ingested as a `float`; `None` omits; negative, out-of-range, or inverted `lo > hi` raises `E_BAD_OP`); `lvl` requires 512-bit-bounded `int >= 1` (excluding `bool`) on graded ops (`observe`, `infer`, `retract`, `resolve`), while fixed-level ops (`act`, `query`, `obstruct`, `schema_extend`, `merge`) accept only `lvl == 1` when `lvl` is supplied (raising `E_BAD_OP` for `lvl >= 2`). `merge` sets `Session.kind = "b1"` on acceptance and requires non-empty exact `str` `doc_a` and `doc_b` (`\r\n` normalized to `\n` and outer `\n` trimmed via `.strip("\n")`; horizontal tabs `\t` preserved verbatim across WCY lines, comments, quotes, and blank lines so `merge` uses the exact same unquoted `' '` / `'|'` slot boundaries as `wcy_parser` and `gates.py`; lone `\r`, other `Cc`/`Zl`/`Zp` controls/separators except `\t`/`\n`, any `# --- ... ---` section-divider comment matching `SECTION_HEADER_RE` (`gates.SECTION_RE`), reserved bookkeeping targets/voids/positional slots, out-of-range, overlong, conflicting-duplicate, or malformed ASCII-digit `lvl=` (`^[1-9][0-9]*$`, `<= 160` chars, `1 <= lvl < 2^512`) or `Decimal`-exact `conf=` (`<= 1,024` chars) / unambiguous `..`-separated `conf_range=` (`<= 2,048` chars, `...` runs forbidden, validating exact rendered `Decimal` endpoint bounds/order alongside finite rounded IEEE-754 `float` tuple agreement on `WCYLine.conf_range`), structural `wcy_parser.validate` errors, malformed `resolve` records (missing target, unbalanced or mid-token smuggled double quotes via `has_malformed_quotes`, contradictory `!=` rail suffixes via `has_contradictory_refute_rail`, invalid or rail-suffixed `conf=`/`conf_range=` tokens via `is_valid_conf_token`, quoted `lvl=` values including behind `Unicode Cf` / whitespace via `_strip_cf_ws`, residual reserved bookkeeping slots `from`/`conf`/`conf_range`/unbacked `__backref__` or `!=`/whitespace-before-`=` tokens, `?`-prefixed positional slots, conflicting duplicate `was=`/`now=`/`tag=`/`lvl=`, `was` not in `{U, C}`, `now` not in `{T, F}`, or non-`T` rail on non-`why`/`note` slots — shared with `is_valid_closure_record` and `gates.g5_resolve_integrity` — plus `merge`'s stricter IR-schema key whitelist `{"was", "now", "why", "tag", "lvl", "conf"}`, which additionally rejects undeclared `resolve` keys such as `aux=` or `note=` with `E_BAD_OP` whereas raw `gates.g5_resolve_integrity` tolerates extra commentary keys) or structurally invalid `obstruction` records (missing target, unbalanced or smuggled double quotes, contradictory `!=` rails, invalid or rail-suffixed `conf=`/`conf_range=` tokens, quoted `lvl=`, residual reserved bookkeeping slots, conflicting `tag=`, or `merge`-disallowed undeclared keys beyond `note`/`tag`/`lvl`/`conf`; target-bearing `obstruction` lines carrying non-`T` rails or void/`?`-prefixed slots are retained as non-closing `!` lines via `is_valid_closure_record`), unbalanced or mid-token smuggled double quotes, contradictory `!=` rails, reserved-key whitespace/operator tokens, single-suffix `normalize_cf_void_lines` extraction (`_single_unquoted_rail_split`, preventing multi-suffix stripping behind `Unicode Cf`), `Unicode Cf`/whitespace slot-tokenization mismatches (`_strip_cf_ws` / `_strip_cf_lstrip` normalizing `_raw_slot_tokens` / `_raw_conf_tokens` / `normalize_cf_void_lines` per-token without cross-token coercion / `from_token_status` / `g6_problems` / `has_valid_void_hint`), `G4` tail-`!` markers (`is_valid_g4_tail_candidate`) or `hint=` lines (`has_valid_void_hint`) with malformed quotes, contradictory `!=` rails, invalid/`^`-suffixed `conf=`/`conf_range=`, quoted `lvl=`, or reserved bookkeeping tokens, `conf=`/`conf_range=` tokens carrying disallowed `^F`/`^C` rail suffixes (`gates.g7_rail_sanity`), or `G2`/`G8` replay mismatches raise `E_BAD_OP`). `Session(doc_id, kind, schema_name)` and `_Emitted` are `@typing.final` slot-only kernel types (`_FinalKernelMeta` — itself sealed via `_FinalMetaGuard` against single- or multiple-inheritance metaclass subclassing — forbids subclassing `Session` or `_Emitted` via single/multiple/mixin inheritance or `type(...)` and forbids normal `setattr`/`delattr` class-attribute mutation with `TypeError` at the Python API level): `Session` exposes only configuration fields at construction (`ops` and lattice state are `init=False`), checks exact `type(self) is Session` (`TypeError`) and full slot initialization (`_require_session_initialized` raising `E_BAD_OP` on uninitialized `Session.__new__(Session)` instances across `apply`, `apply_all`, `close`, `render`, `ops`, `state`, `open_obligations`, `annotation`, `__repr__`/`str`, `__eq__`, `setattr`/`delattr`, and `copy`/`deepcopy`/`pickle` hooks, while direct uninitialized slot-descriptor reads raise standard `AttributeError` so `hasattr` remains well-behaved), rejects direct `__init__` re-initialization on an already-initialized open or closed `Session` (as well as `_Emitted.__init__` re-initialization and uninitialized `_Emitted.__new__(_Emitted)` `repr`/`str`/`==`/`hash`/copy/pickle) before any slot mutation, rejects direct assignment to private or read-only attributes and `delattr` on all attributes with `E_BAD_OP`, freezes all `Session.__slots__` attributes, internal kernel state containers (`tuple` / `MappingProxyType`), and cached `render()` output at the Python API level upon `close()` (with repeated `close()` on an already-closed session raising `E_BAD_OP`), and re-validates and restores all `Session.__slots__` (restricting state keys to `_SESSION_STATE_KEYS` and `_EMITTED_STATE_KEYS`), per-op typed field contracts (including canonical `"C"`-over-`"U"` `resolve.was` selection parity with `_op_resolve`), initialized `_Emitted` slots, `str`-keyed state dicts, `bool` `_closed`/`_b_from_rebased` flags, deep `_Emitted` immutability, and anchor existence/precedence/uniqueness plus `_ground`'s defining-anchor invariant across restored `infer`/`retract`/`resolve`/`obstruct` and `evidence`-carrying `observe` ops (backfilling `#m1` merged-line grounding on legacy `d945874` merge sessions lacking `_ops`/`_b_from_rebased`/`_merge_tag_lines` before enforcing `E_BAD_ANCHOR`, including when `evidence` otherwise carries only external labels) during `__setstate__` / copy / pickle restoration. Both standalone `doc_a`/`doc_b` and the combined rebased pre-merge sequence are checked atomically before state mutation for G6 including compound/whitespace-separated deletion verbs and `conf=none`/`conf_range=none` (`delete sample-id`, `drop row`, `delete_...`, `: ?none`, literal `__backref__=none` -> `E_NULL_VALUE`), valid `from=` provenance labels (`E_BAD_OP`), numeric `from=` validity and exact lexical G9 defining-line citations matching `gates._defining_lines` via shared `line_anchor_tags` / `slot_is_dual_annotation` (`?tag` void slots are never defining lines, and dual-role keys `was`/`now`/`why`/`note`/`tag` are skipped only on non-`normal` records `resolve`/`obstruction` or when appearing strictly after an earlier non-dual primary or `?tag` query slot as trailing commentary — preserving the 29 `data_v2` traces with trailing `note=`/`why=` annotations while checking leading or standalone `was`/`now`/`why`/`note`/`tag` atoms such as `. note=red` or `: note=blue x=ok from=2`; violations raise `E_BAD_ANCHOR`, with `doc_b` numeric `from=` refs rebased by `+|doc_a|` across parser-exact `from=` token spans while preserving intra-token `\t` characters verbatim), G7 grounded `^F/^C` rails and `resolve` `from=` presence (`E_UNGROUNDED`), G5 `resolve` `was=` parity against the 4 prior readings within each standalone merge source (`E_NOT_OPEN`; independent merge sources `source A` and `source B` are isolated across `G5`, `G7`, `G9`, `state_before`, `provenance_findings`, `value_findings`, and `repair_provenance` via shared `merge_source_bounds_by_line`), `G2`/`G8` merge replay (verifying exact tag-set and per-tag coarsest-level `state(tag)` agreement across non-empty, pairwise-distinct `source A`, `source B`, and `merged` sections with both sources strictly preceding `merged`), and `~ schema` / `~ schema+` name (positional or `name=`) and `fields=` inheritance into `_schema_fields` and `Session.schema_name` (enforcing cumulative `fields=` superset progression on full-list `~ schema` declarations within each standalone merge source with `E_NONCONSERVATIVE`, just as in `schema_extend`, while treating `~ schema+` declarations as incremental additive `fields=` extensions per `b4` convention and unioning fields across independent peer sources so post-merge `schema_extend` enforces `E_NONCONSERVATIVE`); `#m1` grounds every merged tag to its exact merged line across `infer`, `retract`, `resolve`, `obstruct`, and `evidence`-carrying `observe` ops (matching `gates.provenance_findings`, while `observe` with `source=` only and no `evidence` omits numeric anchors). At `close()`, `_open_voids()` requires a target-explicit `resolve` or `obstruct` record strictly after first void onset (`c > onset`, enforcing a target-explicit subset of `G4`), while `_open_cons()` requires a target-explicit `resolve` or `obstruct` record strictly after the active conflict episode's onset (`c > onset` via `record_con_onset`, matching `G3-RECONFLICT` in `gates.g3_con_discipline`); closed `Session` documents satisfy `G1..G8` and lexical `G9` (`gates.provenance_findings`) by construction and write-time/close-time verification, while semantic measurement-token overlap (`gates.value_findings` — where `:` `infer` lines split `lo..hi` range endpoints subject to `len(tk.lstrip("-")) >= 2` and `_TOKEN_STOP` across all notations while `.` `observe` lines retain `lo..hi` intervals as whole observed tokens, preserving `379/379` `data_v2` pass invariance on `b1_0005` L30 alongside `a_0170_v1_020_2`, tracked for follow-up) remains outside kernel scope per §14.4.
- **Character and G6 hygiene**: C0/C1 control and Unicode line/paragraph separator characters (`Cc`, `Zl`, `Zp`, excluding horizontal tab on `_v`-normalized free-value slots and `\t`/`\n` inside `merge` documents) raise `E_BAD_OP`. `E_NULL_VALUE` is raised under two exact G6 rules shared with `gates.g6_retraction_form`: (i) **empty/nullish check** — any field or slot that becomes empty after stripping whitespace and Unicode format characters (`Cf`, e.g. `U+200B..U+200D`, `U+2060`, `U+FEFF`), or matches case-insensitive `G6_NULLISH` (`null`, `none`, `nil`, `undefined`, `__deleted__`, `deleted`) on **keyed slot values (`k=none`, `k=""`, `k=\u200b`, `x\u200b=`), `?tag` void names (`: ?none` / `query.tag`), `>` action verbs (`> none`), `~ schema` / `~ schema+` names and `fields=` entries, `schema_change_refused` refused fields (positional or `field=`), `from=` provenance labels, or `conf=`/`conf_range=` tokens (`conf=none`, `conf_range=none`, `conf=\u200b`, `conf=""`, while genuinely bare non-`Cf` `k=` / `conf=` / `conf_range=` / `from=` or truncated trailing-comma `from=N,` tokens with zero characters after `=` / `,` in legacy raw `v1` traces — such as `v1_029_4`, `v1_045_2`, `v1_046_4`, `v1_046_8`, `v1_045_0`, `v1_034_3` — are left to `wcy_parser._TAGVAL_RE` / `conf` / `merge` `E_BAD_OP` validation rather than G6, whereas interior/leading empty items `from=a,,b` / `from=,a` and any whitespace/`Cf`-emptied item `from=a,\t,b` / `fr\u200bom=a,\u00a0,b` fail G6 with `E_NULL_VALUE`, and outer unquoted `^T/^F/^U/^C` rail suffixes are stripped before testing quote boundaries so quoted literals such as `"none^T"^F` or `"^F"^T` stay opaque, preserving the locked 13 `v1` `=none` IDs)** (whereas non-empty keyed option tags paired with a non-nullish value such as `none=stale_reads` in shipped `v1_026_0` and non-`>` bare positional words such as `undefined` in shipped `data_v2` `a_0055_v1_001_0` are checked only against deletion keywords, preserving `gates.g6_retraction_form`'s RHS value-nulling semantics, `379/379` `data_v2` pass invariance, and the exact 13 `v1` `=none` IDs); and (ii) **deletion-keyword check** — deletion verbs/tags on bare positional slots, `>` action verbs (including space/underscore/hyphen/plus/dot forms such as `delete-row`, `delete+row`, or `drop row`), tag/`act.params` keys (`delete`..`discard` and `(?:delete|remove|unset)[_\-+.]...`, while preserving keyed observation tags such as `drop_observed=...`), `?tag` void names, `resolve`/`obstruction` targets (positional or `tag=`), `~ schema` / `~ schema+` names (`delete_row+v2`, positional or `name=`) and `fields=` entries, `schema_change_refused` `field=`/`tag=`, `from=` labels, `conf=`/`conf_range=` tokens, and `merge` source documents (ordinary keyed scalar values such as `note="keep_or_remove"` remain allowed unless empty/nullish); any remaining Unicode format character (`Cf`, e.g. `U+200B..U+200D`, `U+2060`, `U+FEFF`) in op fields or `merge` documents after G6 `E_NULL_VALUE` checks raises `E_BAD_OP`, guaranteeing exact agreement between `wcy_parser.parse_wcy` and `gates.parsed_lines` across all `Session`-accepted documents.

*Conflict discipline (`G3-RECONFLICT`, tightened jointly in v2.2.0):* Across non-merge sessions, pre-merge source blocks, the `# --- merged ---` section, and post-merge ops, `Session.open_obligations()["open_con"]`, `Session.close()`, and `gates.g3_con_discipline` share `record_con_onset` episode tracking: a valid closure record (`: resolve ...` or all-`T`-rail `! obstruction ...`) at `t_c` settles strictly prior conflicts at positions `< t_c`, after which any explicit `^C` slot on `.` / `:` evidence lines (`_gate_rail_slots` returns `[]` for `!`/`>`/`~`) or normal-line asserting/refuting/conflicting slot (`T`, `F`, or `C`) whose joined state lands in `CON` (`after == "C"`) — including same-line `onset == t_c` conflicts such as an extra unclosed `^C` slot on a `: resolve ...` line (`c > onset` leaves `onset == t_c` open), post-`resolve` opposing-polarity assertions (`T ⊔ F = C`), post-`obstruction` truth-rail assertions (`T`/`F`/`C`) while the state remains `CON`, and `# --- merged ---` `^C` projections — opens a new conflict episode at `t_2 > t_c` (or keeps `t_2 == t_c` open) until a strictly later valid closure record (`t_{c2} > t_2`) settles it (across arbitrarily many conflict/closure cycles). Repeated assertions while a conflict episode is already open preserve the episode's initial onset, while void re-statements (`: ?tag` / `^U`) never reopen a discharged conflict so restated questions after `obstruction` still close cleanly. *(Breaking change & state-migration note vs `v2.1.x`: traces or merges in which `doc_a` resolves a prior conflict internally and `# --- merged ---` or `doc_b` re-emits `^C` or an opposing assertion, as well as post-`obstruction` truth assertions, now remain open with `E_OPEN_CON` / `G3` failure rather than inheriting the earlier closure; additionally, restoring a closed `_closed=True` pickled `v2.1.x` `Session` whose op log contains an unclosed post-closure re-conflict fails closed inside `Session.__setstate__` with `KernelError(E_OPEN_CON)` — archived closed `v2.1.x` pickles can be migrated by unpickling/restoring state with `"_closed": False`, applying `resolve`/`obstruct` ops to close the re-opened tag(s), and calling `close()`.)*

The kernel supplies a **defining anchor automatically** on `infer`, `retract`,
`resolve`, `obstruct`, and `evidence`-carrying `observe` ops when the op names a
tag whose defining op it can identify (`observe` without `evidence`, e.g. carrying
only `source=`, emits no numeric `from=` anchors, matching `gates.provenance_findings`)
— which op introduced a tag is a fact about the state lattice, and therefore the
kernel's side of the split rather than something the author should be expected to
track. `E_BAD_ANCHOR` is raised on anchor existence/precedence, cross-source numeric
`from=`, and restored/merged missing defining-anchor violations.

### 14.4 Semantic provenance is out of scope

An anchor that exists, is prior, and does not actually support the claim is
**not** a kernel error. The kernel guarantees that citations are structurally
sound, never that they are evidentially apt; that judgement stays with a
reviewer. Likewise the kernel says nothing about whether a document is
substantive — it guarantees relations, not worth.

### 14.5 Conformance

A document rendered from a session in which every `apply` and the final
`close` succeeded is a conforming WCY-2 document. The reference implementation
keeps the mechanical checks as a regression suite rather than relying on the
argument: rendering must satisfy them vacuously, and any failure is a kernel
defect.

---

## Appendix A. Line grammar (v1-inherited, informative)

```
document   := block (BLANK_LINE block)*
block      := line+
line       := INDENT{0..2} phase slot (SEP slot)*
phase      := "." | ":" | ">" | "~" | "!"
slot       := VOID | pair | refute | VALUE
pair       := TAG "=" VALUE railmark?
refute     := TAG "!=" VALUE            ; sugar for =VALUE^F
railmark   := "^" ("T" | "F" | "U" | "C")
VOID       := "?" TAG (SEP "hint=" VALUE)? (SEP "conf_range=" RANGE)?
SEP        := WSP+ | WSP* "|" WSP*
```

Reserved v2 keywords in infer/exception lines: `resolve`, `obstruction`.

## Appendix B. Worked example (merge, conflict, resolution, audit)

```
~ schema patient  fields=id,dx,allergy   lvl=1

. id=P-1043
. allergy=penicillin            | from=intake_form
: ?dx  hint=labs+imaging  conf_range=0.3..0.7

--- merge: lab agent ---
. allergy!=penicillin           | from=lab_panel_2
. labs  wbc=14.2  crp=high

--- merged store ---
. allergy=penicillin^C  from=2,5      ← conflict surfaced, nothing lost
: ?dx  hint=labs+imaging

--- resolution (audited) ---
> order  skin_test  reason=resolve_allergy
. skin_test=negative
: resolve allergy  was=C  now=F  from=8  why=skin_test_negative
: dx=viral_syndrome  conf=0.78  from=6,8
```

The only line the audit trail needs is the `resolve` line — by §7.2 that
is sufficient, not merely necessary.
