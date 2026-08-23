# Changelog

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
