# Transfer evaluation — pre-registration

Registered before any generation; criteria unchanged afterwards. Corresponds to
path 1 of the note (few-shot, frontier model).

## Question

Does a model shown annotated WCY-2 examples extract and use the family
structure in a domain it was not shown? Fine-tuning is not involved: this
measures the inference-time signal only.

The primary quantity is the **difference between conditions**, not absolute
performance:

- condition `plain` — few-shot examples are unannotated traces
- condition `annotated` — the same traces, carrying inline `~ fam=… inv=…`
  annotation

The example traces are identical between conditions; only the annotation
differs, so any difference is attributable to the annotation layer.
Model: `claude-sonnet-5`, no fine-tuning.

## Splits — three rotations, every domain held out at least once

Each rotation uses eight domains as few-shot examples and holds out two. The
held-out pairs are deliberately dissimilar in structure, to force structural
rather than topical transfer.

| rotation | held out | rationale |
|---|---|---|
| R1 | political_science, literature | merge-structured + unresolvable-heavy |
| R2 | web_chat, mathematics | merge-structured + level ladder |
| R3 | economics, coding | the two weakest domains in prior generation |

Few-shot examples: one per training domain, chosen deterministically (lowest
id among gate-passing, audit-passing traces). Eight examples per prompt.

## Tasks

**T1 — generation.** Input: a held-out domain's source text. Output: a WCY-2
trace, plus inline annotation in the annotated condition.
Measured: gate pass rate (deterministic); and, in the annotated condition,
annotation macro-F1 against the labels the parser derives from the model's own
trace — i.e. "does the model's annotation agree with what the parser would
conclude". Nine-class, line-level, macro-averaged.
Sample: 3 rotations × 2 domains × 5 items × 2 conditions = **60 calls**.

**T2 — identifying the violated law.** Input: one verified negative example
plus the nine law names. Output: which law is broken.
Measured: accuracy. Chance = 1/9 = 11.1%. Items are stratified by mutation
operator so the frequent operators do not dominate.
Sample: 2 conditions × 32 items = **64 calls**.

**T4 — predicting a merge's conflict set.** Input: the two source sections of
a merge-structured trace, with the merged section removed. Output: the set of
tags that end in conflict.
Measured: exact set match and Jaccard, against the merge kernel's own join.
Sample: 2 conditions × 15 items = **30 calls**.

**T3 is deliberately omitted.** Generating a resolution cycle from a supplied
conflict is already covered by T1: passing the gates requires closing every
conflict and keeping `was=` honest, which is exactly that ability. A separate
task would measure the same thing twice.

## Scoring

Every answer key is a deterministic artefact — the gate suite, the parser, or
the merge kernel. **No LLM judge appears in the scoring path**, so there is no
judging cost and no judge bias.

## Success criteria

The published draft criterion for this line of work was "held-out gate pass
≥70%". That is **not appropriate here** and is not used: the generating
pipeline, given the entire specification in its system prompt, itself scores
29–43%. Demanding 70% of a few-shot model would be scheduling a failure, not
measuring one.

The primary criterion is therefore the between-condition difference, with
absolute values recorded alongside.

| measure | primary criterion | also recorded |
|---|---|---|
| T1 gates | annotated − plain ≥ **+8 pp**, same sign in ≥2 of 3 rotations | absolute rates |
| T1 annotation macro-F1 | ≥ **0.45** (9 classes, chance ≈ 0.11) | per-class |
| T2 | ≥ **35%** accuracy (chance 11.1%), annotated ≥ plain | per-operator |
| T4 | exact set match ≥ **30%**, Jaccard ≥ **0.5** | — |

**Handling a null.** If the between-condition difference is within ±3 pp, that
is recorded as "no marginal contribution from the annotation layer at this
scale". With ~10 items per rotation this design **cannot establish the absence
of an effect**; it is a signal detector, and a null implies a scale ladder is
needed rather than that the layer is inert. No significance testing is
reported — the sample does not support it.

## Known confound, recorded in advance

The annotated prefix is necessarily longer than the plain one, because the
meta lines are themselves content. A positive result therefore bounds the
annotation layer's contribution from above. A length-matched control (plain
examples padded with additional plain traces to the same token count) is the
correct follow-up and was run; see the report.
