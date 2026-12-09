# Changelog

## v2.1.2 — Authoring kernel G3/G6 single-chokepoint alignment & SPEC §11.2/§14.3 erratum (2026-12)

Runtime & behavioral specification fixes (includes an import-time `sys.version_info >= (3, 11, 4)` floor guard for CPython GH-105194 `@dataclass(frozen=True, slots=True)` custom `__setstate__` preservation — `3.11.4` is the CPython bugfix floor guard while runtime verification in this release environment covers installed Python `3.13.3` and `3.14.0`, with `dataclasses.replace` / `copy.replace` on open and closed `Session` instances preserving detached `_ops`, lattice state, and `_closed` via `__setstate__`):
- **Single post-render G6 chokepoint (`wcy_author.py`, `gates.py`):** `wcy_author` and `experiments/boundary_note/scoring/gates.py` now share one canonical `g6_problems` predicate and `SECTION_HEADER_RE` section-divider grammar (stripping all Unicode `Cf` format characters and checking slots, quoted/whitespace/underscore/hyphen/plus/dot-separated deletion verbs such as `"delete row"`, `delete+row`, and `delete_row+v2`, `~ schema` and `~ schema+` headers/fields, `schema_change_refused`, `from=` labels, and `conf=`/`conf_range=` empty-`Cf`/nullish/deletion tokens). Every IR op (including `retract`, `act` verb/params/reason, `resolve` why, `obstruct` note, `schema_extend` name/fields/refused, quoted tokens, `from=` source labels, and `merge` source blocks) is validated post-render and atomically before any `Session` state mutation (`E_NULL_VALUE`).
- **Strict write-time type contracts, `Session` kind/close guards, and pre-merge gate parity:** Tightened write-time IR validation to exact `str`-keyed `dict` inputs restricted to each op's declared fields and `str | int | float | bool` scalars (subclass-safe, 512-bit integer bound across all fields and counters, `Cc`/`Zl`/`Zp` control/separator rejection, `query.tag` `^[\w]+$` void-grammar parity with `wcy_parser._VOID_RE`, and fixed-level `lvl == 1` enforcement on `act`/`query`/`obstruct`/`schema_extend`/`merge`); replaced truthiness checks with strict `is None` checks (`0` / `False` preserved on free-value slots; `act.params=None` omits parameters while `None` inside `act.params` raises `E_NULL_VALUE`; exact raw type, value, and `_v()` surface equality required when `act.params["reason"]` and `reason=` are both supplied, rejecting `-0.0` vs `0.0`); reserved bookkeeping keys (`from`, `conf`, `conf_range`, `lvl`, `hint`, `__backref__`, including positional slots in `merge`); allowed mixed provenance identifiers such as `lab２` while rejecting whole-token numeric literals/numerals; enforced `conf_range` `0 <= lo <= hi < 2^512` (rendering floats `>= 2^53` as exact integers so mixed `int`/`float` endpoints such as `[float(2**60), 2**60]` preserve exact equality and ordering in `Session.ops`, rendered WCY text, and `Decimal`-exact write/merge validation, while `WCYLine.conf_range` retains `wcy_parser`'s rounded IEEE-754 binary64 `float` tuple); validated `Session(kind=...)` requiring initial `merge` (setting `kind = "b1"`) on `"b1"`/`"merge"` sessions, rejected direct `__init__` re-initialization on an already-initialized open or closed `Session` (and on `_Emitted` records) as well as direct assignment to private or read-only `Session` attributes (`name.startswith("_")` / `ops`) with `E_BAD_OP`, and enforced non-empty `close()` (rejecting empty sessions at `close()`) and read-only `Session.ops` (returning `()` on an empty open session and a detached `tuple` view over recursively frozen `@typing.final` `_Emitted` records with cycle/depth guards once ops are applied, with both `Session` and `_Emitted` sealed as `@typing.final` slot-only types via `_FinalKernelMeta` / `_FinalMetaGuard` — forbidding subclassing and normal `setattr`/`delattr` class-attribute mutation with `TypeError` at the Python API level, checking exact `type(self)` and full slot initialization via `_require_session_initialized` / `_check_emitted_initialized` so uninitialized `__new__` instances raise `E_BAD_OP` across all kernel methods, `ops`, `__repr__`/`str`, `__eq__`, `setattr`/`delattr`, and copy/pickle hooks while raw uninitialized slot reads raise `AttributeError` — and `__setstate__`/copy/pickle re-validating and restoring all `Session.__slots__` restricted to `_SESSION_STATE_KEYS`, initialized `_Emitted` slots, `str` state keys, `bool` `_closed`/`_b_from_rebased` flags, per-op scalar/field contracts including canonical `"C"`-over-`"U"` `resolve.was` selection, and anchor existence/precedence/uniqueness plus `_ground` defining-anchor enforcement across restored `infer`/`retract`/`resolve`/`obstruct` and `evidence`-carrying `observe` ops with `#m1` backfill on legacy `d945874` merge states) with frozen `Session.__slots__` attributes, internal kernel state containers (`tuple` / `MappingProxyType`), and immutable cached `render()` output upon `close()`, and `E_BAD_OP` on repeated `close()` after `close()`; computed `resolve` `was=` against post-`_ground` cited evidence so `Session` and `gates.g5_resolve_integrity` agree identically (`E_NOT_OPEN` corpus count `2` unchanged); fixed 2-line anchor numbering after `schema_extend(refused=...)`; enforced pre-mutation `SECTION_HEADER_RE`, `lvl` and `Decimal`-exact `conf`/`conf_range` bounds, G2/G8 merge replay, G5 `resolve` `was=` parity, G7 grounding (recognizing prior `?tag` and `resolve` target mentions while excluding `resolve` metadata keys `was`/`now`/`why`/`note`/`tag` and the `resolve` keyword across direct ops, `merge`, and `gates.g7_rail_sanity`), exact `gates._defining_lines` lexical G9 parity via shared `line_anchor_tags` / `slot_is_dual_annotation` (checking leading or standalone `was`/`now`/`why`/`note`/`tag` atoms on `normal` lines while skipping them on non-`normal` records or when appearing strictly after an earlier non-dual primary/query slot as trailing commentary, preserving the 29 `data_v2/` traces carrying trailing `note=`/`why=` annotations), verbatim `\t` preservation in `merge` inputs including `doc_b` `from=` rebasing (matching `wcy_parser`'s unquoted `' '` / `'|'` slot boundaries) and `U+00A0` preservation in `_v()`, `~ schema` / `~ schema+` `fields=` inheritance across `merge` (with cumulative `fields=` superset checking on full-list `~ schema` headers within each standalone merge source raising `E_NONCONSERVATIVE` while incremental `~ schema+` headers append additive `fields=`), pairwise-distinct 3-section `G8` (`source A`, `source B`, `merged`) replay mapping, and `#m1` per-tag merged-line grounding (with `merge` carrying its `merge_start` `line_num` so `annotation()` includes `F6` on `b1` sessions).
- **Closure discipline, `gates.py` G4/G6/G9 alignment, & `op_idx` hygiene:** `Session.close()` and `open_obligations()` share `is_valid_closure_record` across `_op_merge`, `__setstate__`, `_verify_surface_gates`, `_check_merge_source_lines`, `gates.g3_con_discipline`, `gates.g4_void_cycle`, `gates.g5_resolve_integrity`, `gates.state_before`, and `gates.replay_states` (requiring a target-explicit `resolve` with non-empty in-scope strictly-prior numeric `from=` refs and/or lexically valid `from=` labels, no `?`-prefixed positional slots, consistent non-conflicting `was in {U, C}` and `now in {T, F}` slots, matching `tag=` and valid `lvl=` slots, and `T`-rail core slots or an all-`T`-rail `obstruction` record with matching `tag=`, valid `lvl=`, and valid in-scope `from=` refs/labels when `from=` is present strictly after first onset `c > onset`, matching `G3` for conflicts and enforcing target-explicit void closure — stricter than raw `gates.g4_void_cycle`'s untargeted tail-`!` fallback, which inspects `line.slots` directly on post-onset all-`T`-rail non-targeted `!` lines — excluding head-position `! schema_change_refused` records while allowing explicit unresolved tail markers such as `! unresolved schema_change_refused`, metadata/reason slots, non-`T`-rail `!` lines, quoted prose or trailing positional commentary after the subject slot such as `! warning battery "x is healthy"`, secondary attribute keys after a positional `!` subject such as `! tsan_rerun status=oom_killed`, and initial `!`-record head keywords even on 1-slot lines such as `! unresolved` while matching case-exact `T`-rail unquoted `^[\w]+$` void subject identifiers); `gates.g6_retraction_form` shares `wcy_author.g6_problems` (emitting at most one G6 diagnostic per raw slot or comma-separated sub-item, matching `>` action-verb slot indexing across `?`-prefixed positional verbs, and including void `?none`, `?delete_...`, and `conf=none`/`conf_range=none`/`conf=\u200b` checks), `gates.g5_resolve_integrity`, `gates.g7_rail_sanity`, and `gates.g9_provenance` all enforce per-label lexical `is_valid_provenance_label` validation (removing `G5`'s vacuous trace-wide `known_labels` self-inclusion), `gates._value_tokens` scans `..`-free pieces in linear `O(|piece|)` time via two-pointer merges while `gates._text_has_token_boundary` uses two-pointer `O(|rad| + |sci|)` span filtering and monotonic `O(1)`-amortized span/dot-run cursors per candidate match (sharing `_split_dot_run_pieces` dot-span splitting and overlapping `val_s.find` scanning) around scientific (`_SCI_TOKEN_RE`) and non-backtracking base-prefixed (`0x`/`0b`/`0o` `_RADIX_TOKEN_RE`) literals without synthetic marker characters, inner quadratic span loops, or nested-quantifier backtracking (skipping `?`-prefixed positional void/query tokens and positional slots on non-`normal` `resolve`/`obstruction` records, sharing `_slot_is_dual_annotation` on `normal` lines across `_value_tokens` and `_line_has_measurement_token` while preserving `resolve.why` evidence links, preserving unary signs and leading decimal points via `.rstrip(".")`, normalizing unary `+` across `lo..hi` endpoints via shared `_scan_value_intervals` so trailing/leading ellipses such as `10..20...` match `10..20` while rejecting chained sub-intervals such as `10..20` inside `10..20..30`, `5..+10..20`, or `5..-10..20`, and splitting `lo..hi` `..` range endpoints subject to `len(tk.lstrip("-")) >= 2` and `_TOKEN_STOP` uniformly across all notations including `10ms..1e-42` on `:` `infer` lines while retaining contiguous `lo..hi` intervals uniformly across all notations as whole observed interval tokens on `.` `observe` lines to preserve `379/379` `data_v2/` pass invariance on `b1_0005` line 30 `. payback_quarters=11..14  from=28,29`, tracked for v2.2 alongside `a_0170_v1_020_2`), and `gates._lines_containing` and `gates.repair_provenance` share one canonical `_line_has_measurement_token` boundary predicate across `value_findings`, `g9_provenance`, and `repair_provenance` (preserving compound unit/range tokens like `32GB`, `10..20`, `10..2e1`, `10ms..1e-42`, `0x10..0x20`, quoted/tabbed slot values like `metric="from=42"` and `note=left\tfrom=2`, and alphanumeric domain slot-key links like `10k` in `10k_tier=active` / `b1_0023`, `resolve.why` rationales, `lvl[1-9][0-9]*` tower target tokens via `_text_has_token_boundary` in `b2_0013` L27 `basis=lvl2` -> L19 `resolve demand_49_lvl2_admissible` (rejecting `resolve 한lvl2` and `resolve lvl2.5`), and `conf=`/`conf_range=` tokens in `a_0170_v1_020_2` (tracked for v2.2 alongside `b1_0005` L30), while rejecting substring/target/hint collisions in `1420`, `SKU42`, `.42`, `0.42`, `1e-42`, `-1e-42`, `0xFF42`, `0xFF_below`, `-42`, `from=42`, `lvl=42`, `hint=42`, `hint=http2`, `{42}`, `?sensor-42`, `sensor42=ok`, `utf8`/`2utf8`/`2d`/`32GB` inside `utf8mb4`/`한utf8`/`2utf8mb4`/`conv2d`/`foo32GB`, and `resolve sensor42`/`resolve sensor_32GB` targets (as well as alpha-headed identifier tokens in `why=` prose on an uncited companion `resolve <tag>` record whose own `from=` refs are already cited by the sibling `<tag>=...` line such as `a_0465_v1_027_8` L22..L23) both before and after repair; `gates.parsed_lines`, `gates.state_before`, `gates.g5_resolve_integrity`, `gates.provenance_findings`, `gates.value_findings`, `gates.g7_rail_sanity`, `gates.g8_merge_replay`, `gates.g9_provenance`, `gates.repair_provenance`, and `Session` share `merge_source_bounds_by_line` so independent merge source sections (`source A` / `source B`) neither accept nor fabricate cross-source `from=` citations, `resolve` `was=` states, or `^F/^C` rail grounds while `g8_merge_replay` enforces 3-section merge replay whenever `kind in MERGE_KINDS` or `has_merge_section_roles` detects all three `source A` / `source B` / `merged` section roles, and `gates.repair_provenance` iterates to a fixed point within each section so downstream citations are re-evaluated after earlier `from=` rewrites, preserves valid in-scope non-void, non-pure-decoy prior citations on `normal` lines whose measurement tokens are already grounded or whose primary slots also carry non-measurement lexical content (such as causal premises on other tags in `. permit=revoked / . shipment=planned / : shipment=blocked from=1` -> `from=1,2`, `: delay_hours=24 from=1` -> `from=1,2`, `. approval=granted / . reading=42 / : decision=approved_at_42 from=1` -> `from=1,2`, or `. permit=revoked serial=SKU42` / `. permit=revoked conf=0.42` / `. permit=revoked_for_SKU42` on `: shipment=blocked weight=42 from=1,3` -> `from=1,2,3`) as well as `G5`-essential `was=` lifting citations on `resolve` lines across both candidate-repair and invalid-ref-pruning paths (refusing any rewrite that would break a passing `G5` check), prunes out-of-scope/self/forward/dangling numeric `from=` refs when valid prior refs or named labels remain, and rewrites only parser-recognized numeric `from=` token spans while preserving mixed numeric+named citations without duplicating secondary numeric-only `from=` clauses; control/line-separator characters (`Cc`/`Zl`/`Zp` such as `\n` or `\r`, excluding allowed `\t`) fail first with `E_BAD_OP`, after which empty or whitespace/`Cf`-only scalars consistently raise `E_NULL_VALUE`; `379/379` raw `data_v2/` pass invariance holds; across `experiments/boundary_note/data/*.jsonl` `all_pass` verdict differences remain `0/2,650` while already-failing rows add `G6` on 24 fields (including bare empty `'?'` void tags and empty-body rail tokens), `G3` closure/replay checks on 83 fields, `G4` checks on 343 fields (9 case-exact token-bounded tail checks and 334 malformed/ungrounded/`was=`-invalid closure and `hint=` checks, with tail-`!` fallback requiring `hint=` with every `hint=` token/slot `T`-rail, non-empty, and non-nullish), and standalone `G7`/`G9` self/forward/dangling `from=` line checks across 672 fields); `_emit`, `_op_merge`, `_op_query`, and `_accrue` bind `op_idx` once.
- **`SPEC.md` §11.2 & §14.3 erratum:** Clarified in §11.2 the exact domain of JSON -> WCY-2 embedding across the in-memory `WCY2Document` algebra (distinct `path_to_tag` leaf paths not colliding with `("$root",)`, retaining `AtomRecord.path` and mapping `null`-free leaves to `^T` and JSON `null` to `UNK`) and the WCY surface/authoring grammar (non-reserved `^[\w][\w\-.]*$` tags excluding `from`/`conf`/`conf_range`/`lvl`/`hint`/`__backref__`, `^[\w]+$` surface `?tag` void keys, string-slot serialization with document-level `parse_wcy ∘ serialize` injectivity across `wcy_parser`'s `.strip()`/`U+00A0`-trimming, rail-suffix splitting, quote unwrapping, `_v()`'s space/tab/`|` mappings, and flattened tag keys, and G6/§14 non-empty/non-nullish/non-deletion constraints), added `E_NULL_VALUE` (8th typed error code) in §14.3, corrected the v2.1 claim that deletion/nulling tokens were "not expressible" through the IR, documented the per-field, `Cf`, and `merge` contracts, and recorded `G3-RECONFLICT` (tracked for joint revision in v2.2).
- **Corpus regression verification:** All 379 raw `data_v2/` traces continue to pass `gates.run_gates` (`379/379`). Under `ir_extract` round-trip across the 901 non-merge traces, all 356 passing traces remain 100% byte-for-byte identical (`0` mismatches); across all 919 shipped v1+v2 traces (including the 18 `b1` merge traces), all 370 previously passing traces continue to pass all 9 gates with `0` `PASS -> REJECT` transitions (14 of the passing `b1` merge round-trips receive `#m1` merged-line grounding on post-merge ops, while byte-identity holds 100% across all `356/901` non-merge passing traces), the exact 13 legacy `v1` traces in `data/wcy_traces_v1_clean.jsonl` carrying G6-violating slots (`v1_000_0`, `v1_025_1`, `v1_036_1`, `v1_014_2`, `v1_013_3`, `v1_018_4`, `v1_045_4`, `v1_001_5`, `v1_024_6`, `v1_036_6`, `v1_003_8`, `v1_024_8`, `v1_041_9`) fail closed with `E_NULL_VALUE`, and 3 already-unclosed `v1` traces carrying inverted `conf_range` (`v1_029_0`, `v1_015_8`, `v1_023_9`) reject early at `query` with `E_BAD_OP` instead of at `close()` with `E_OPEN_VOID`.

## v2.1.1 — Boundary note (2026-08)

Added:
- `papers/notes/surface_relational_boundary.md` — an experimental note:
  five independent training-and-prompting paths (few-shot, SFT on two
  rotations, verifier-filtered self-training, preference optimization)
  all acquire the format's within-line surface and none of its
  between-line relational laws, under deterministic gate scoring; the
  authoring kernel removes the same relational classes by construction.
- `experiments/boundary_note/` — pre-registered designs, per-experiment
  reports, per-arm raw outputs, and the deterministic scoring code
  behind the note, with a README mapping each of the note's claims to
  its artifact and flagging the interpretation traps (per-axis n,
  unmeasured operators, non-poolable baselines).

## v2.1 — Authoring kernel (2026-08)

The format is unchanged. v2.1 adds an optional authoring layer that produces
conforming WCY-2 documents, and the mechanical checks it must satisfy.

Added:
- `wcy_author.py` — authoring kernel. The author emits an intent sequence
  (nine op types, matching the semantic families) and the kernel computes the
  relational layer: it derives `was=` from its own state lattice, issues
  anchors and compiles them to line numbers at render time, delegates merges
  to the verified merge kernel, and discharges closure obligations at
  `close()`. Rejections are typed (`E_UNGROUNDED`, `E_BAD_ANCHOR`,
  `E_NOT_OPEN`, `E_OPEN_CON`, `E_OPEN_VOID`, `E_NONCONSERVATIVE`,
  `E_BAD_OP`) and name the offending op, so a generator can regenerate one op
  rather than a whole document.

  Two error classes are removed by construction rather than by checking: the
  author cannot write a line number, so a citation cannot be off by one, and
  the IR has no deletion op, so a retraction is always a refuting rail.
- `ir_extract.py` — recovers an intent sequence from an existing trace, for
  round-tripping a corpus through the kernel.
- `SPEC.md` §14 — the authoring kernel, informative. It adds no requirement to
  the format; a document authored any other way is equally well formed.
- `tests/test_authoring.py` — round-trip over the v2 corpus, a randomised
  authoring sweep checked against the mechanical gates, and one case per typed
  error.

Notes:
- Semantic provenance stays out of scope. The kernel guarantees that a
  citation exists and is prior, never that it actually supports the claim;
  that judgement remains a reviewer's. It likewise guarantees relations, not
  whether a document is worth having.
- The kernel is stricter than the corpus in one place: re-resolving an atom
  that is already settled under every reading raises `E_NOT_OPEN`. Two traces
  in the v2 corpus do this.

## v2.0 — WCY-2 (2026-08)

The surface syntax of v1 is unchanged; v2 adds a theorem-backed semantic
layer. See SPEC.md for the full specification and its normative
references (the Dual-Rail Carrier Program DOIs).

Added:
- data_v2/ — 379 WCY-2 reasoning traces: 317 v1 traces re-encoded under
  v2 semantics, plus 62 natively-authored v2 traces across the four
  scenario families (merge-conflict, level refinement, safe-fragment
  query, schema evolution). All traces passed nine mechanical gates plus
  an LLM audit. 145 traces (38%) carry `corrected_from_v1: true`,
  indicating domain content altered relative to the v1 source; see
  data_v2/DATASET_v2.md for the disclosure and per-row provenance fields.
- SPEC.md — the WCY-2 specification, draft v0.1: dual-rail value model
  (unknown ≠ conflict), railwise-join merge (CRDT laws), monotone
  mutation discipline (retraction = refuting evidence; no deletion),
  resolution/obstruction records as the (provably sufficient) audit
  surface, level-indexed confidence families, the self-dual safe query
  fragment and the mandatory-`?` rule, conservative schema evolution,
  JSON embedding and resolved-face projection.
- lean/wcymerge/ — kernel-checked merge laws (Lean 4 core only;
  10 theorems, all axiom-free; frozen axcheck.log).
- wcy_merge.py — reference merge, JSON embed/project, and a pure-Python
  mirror of the Lean-checked laws.
- wcy_parser.py v2.0 — rail suffixes (^T/^F/^U/^C), refutation sugar
  (tag!=value), lvl=, and resolve/obstruction records; fully
  v1-compatible (v1 documents parse with v1 semantics).
- tests/ — v1-compatibility and v2-semantics suite.

Changed:
- README.md rewritten around the v2 semantics; v1 empirical results
  retained (they concern the unchanged surface syntax).

Pending:
- papers/: v2 revision of the position paper (Zenodo record
  10.5281/zenodo.19068379 will be updated to reference SPEC.md and the
  carrier series).

## v1.1 (2026-03)

- `|` separator support; parser fixes (validate() dead code,
  reconstruct() block gap).

## v1.0 (2026-03)

- Initial public release: format, parser, evaluator, 540-trace dataset,
  nine experiments.
