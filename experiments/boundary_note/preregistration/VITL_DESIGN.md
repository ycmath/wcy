# Verifier-in-the-loop training — pre-registration

Registered before any training; criteria unchanged afterwards. Corresponds to
paths 4 and 5 of the note (verifier-filtered self-training, and the same loop
with preference optimisation).

Model fixed at **Qwen2.5-3B-Instruct**; rotation R2 (holds out `web_chat` and
`mathematics`, the only rotation carrying both cross-line mutation operators).

## Why this experiment

Three earlier paths — few-shot prompting and two supervised fine-tunes —
stopped at the same boundary: within-line regularity is acquired, between-line
constraints are not. All three trained on a **static corpus**; none trained
against the verifier. The gates are computable, so a model's own failures can
be fed back as supervision. That is the one lever not yet pulled.

## 1. Reward hacking — the central design problem

### 1.1 The threat is measured, not assumed

Four of the nine gates are **conditional**: with no conflict, no query and no
merge they pass vacuously. Running them directly:

| candidate document | lines | nine gates |
|---|---|---|
| `. temperature=38  from=chart` | 1 | **all pass** |
| `~ schema x  fields=a  lvl=1` | 1 | **all pass** |
| three lines, no conflict | 3 | **all pass** |
| conflict opened, never closed | 3 | fails |
| query opened, never closed | 2 | fails |

**A one-line document passes all nine gates.** Gate pass used alone as a
training reward is therefore optimised by a document that asserts nothing, and
the collapse would read as a rise from 3% to 100% — a perfect score. The
defence is not optional.

### 1.2 Task-satisfaction checks, ANDed with the gates

Thresholds were calibrated against the reference corpus. **The first draft
passed 0 of 100 reference traces** — it would have starved the loop — so the
values below are the corpus's own p10, and the calibrated set accepts 87/100.

| # | check | threshold | reference pass | blocks |
|---|---|---|---|---|
| S1 | parseable lines | ≥ 12 | 90% | 1–3 line collapse |
| S2a | resolution/obstruction records | ≥ 1 | 87% | eventless listing |
| S2b | of those, `was=C` resolves or obstructions | ≥ 1 | 89% | conflict avoidance |
| S3 | queries emitted | ≥ 1 | 89% | query avoidance |
| S4 | family mix: F1 ≥ 3 and (F3+F5) ≥ 1 | — | 87% | observation-only degeneracy |
| S6 | distinct tags ≥ 8, no duplicate lines | — | 87% | line repetition |
| S7 | share of lines carrying `from=` ≥ 0.35 | — | 88% | uncited listing |
| S8 | merge domains: three-section form, join matches kernel | — | — | merge avoidance |

Combined: **87/100 reference traces accepted**, and every degenerate case
above rejected.

**S2b and S3 carry the design.** By requiring a real conflict and a real query
they convert the conditional gates into unconditional ones, so G3/G4/G5
actually bite.

Three corrections found during calibration are recorded because they change
the design:

1. Requiring F2 (inference) ≥ 2 was wrong — the reference median is 1, p10 is
   0. Removed.
2. **Source grounding cannot be a filter.** Reference traces reuse source
   vocabulary at a median rate of 0.06, because they rename source phrases
   (`fever_over_38`). A 40% threshold passed 6% of the reference corpus. It is
   demoted to a monitored statistic, compared across rounds rather than
   against an absolute.
3. The citation check missed non-numeric provenance labels; counting only
   numeric refs moved reference pass from 38% to 88%.

### 1.3 Collapse monitoring, with automatic stops

Per round, the accepted samples' distribution is logged (p10 / median / p90,
not means — a mean hides a collapse). Any of the following halts the run:

- median line count falls below 80% of round 1
- median distinct tag count falls below 80% of round 1
- median grounding falls below 50% of round 1 (relative only; see 1.2-2)
- share of accepted samples carrying a conflict falls below 95% (S2b is a
  filter, so this should be 1.00 — anything less indicates a bug)
- acceptance rate exceeds 80% (too easy: collapse, or a loosened filter)

### 1.4 Residual risk, stated

Task-satisfaction is a **formal** requirement. A trace that is 14 lines long,
contains a conflict, and is nonetheless vacuous as reasoning can still pass.
This layer prevents degenerate collapse; it does not certify quality. Three
accepted samples per round are therefore reproduced verbatim in the report for
human inspection.

## 2. Algorithm

Expert iteration (STaR/RFT-style), per round:

1. sample k per prompt at temperature 0.9
2. verify: gates **AND** task-satisfaction → accepted / rejected
3. data: accepted → SFT (max 2 per prompt, accumulated); same-prompt
   (accepted, rejected) → DPO pairs (max 1 per prompt)
4. train **from base**, on accumulated data: SFT, then DPO for one epoch
5. evaluate on the held-out domains
6. persist round metrics

Restarting from base each round is deliberate: continuing from the previous
adapter narrows the sampling distribution onto the model's own output. Only
the data accumulates.

SFT teaches "an accepted trace looks like this"; DPO teaches **the difference
between accepted and rejected for the same prompt**. Since the failures are
relational, that contrast is the signal a static corpus cannot express.

### GRPO considered and deferred

TRL supports it, and partial gate credit would be a denser signal than binary
filtering. It is not used first because: policy and reference model resident
together plus online generation, against a training step already measured at
~57 GB, is close to the limit; online RL collapses quickly and is hard to
reverse; and there are no round boundaries to checkpoint against. With reward
hacking demonstrated rather than hypothesised, starting with online RL means
switching on two uncontrolled variables at once. If a rising curve appears,
GRPO is the follow-up — with a shorter sequence and task-satisfaction as a
multiplicative gate so a violation scores zero.

## 3. Volume

100 prompts (80 generation, 20 repair), k = 6 → **600 generations per round**.
At generation batch 16 and 700 new tokens, a round is roughly 1.4–2.0 h
including training and evaluation; three rounds 4.5–6 h. Rounds checkpoint
independently, so the run can be split across sessions.

## 4. Criteria

| | |
|---|---|
| **success** | held-out gate pass rises across rounds and reaches **≥20%** within three (base measured at 2–4%) **AND** cross-level inheritance detection exceeds 0% for the first time |
| **partial** | a rise, but under 20%, or the cross-line operator still at 0% |
| **stop** | two consecutive rounds improving < +2 pp, **or** any collapse flag |

**A round in which a collapse flag fires does not count as success.** This is
fixed in advance because "gate pass rises while the documents empty out" is
the most plausible failure mode.

Interpretation follows the same convention as the rest of the programme: ~100
samples per arm, so a success means "signal worth testing at scale", and a
null means "no signal at this size and data volume" — not that the layer is
inert. No significance testing.

## 5. The binding risk, quantified in advance

Base gate pass 2–4%, times ~87% conditional task-satisfaction, gives an
expected acceptance of roughly **2%** — about 19 of 960 generations, with
DPO pairs available for perhaps 15–19 prompts. **That is not enough to train
on.** Pure self-generated expert iteration is likely to starve from this
starting point.

Mitigation, adopted: **seed the SFT set with the reference corpus** and let
self-generated accepted samples accumulate on top. Round 1 then reproduces the
earlier fine-tuning result, and any improvement in later rounds comes only
from the model's own accepted output — which isolates exactly what this
experiment is asking about. Round 1 is recorded as the internal control.

**Stop rule:** if round 1 yields fewer than **5** self-generated accepted
samples, halt and report. Raising k does not fix zero.
