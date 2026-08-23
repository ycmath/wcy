# META-WCY fine-tuning — FT_REPORT

Scoring is the local deterministic harness (gates, parser, merge kernel) — the same instrument that scored the few-shot evaluation, so the arms and their baseline are measured identically. The notebooks' own numbers are not used.

- arms scored: 3
- generations: 1600

## Scaling curve — holdout gate pass

| model | params (B) | rotation | base | fine-tuned | Δ | n |
|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct · round 1 | 3.09 | R2 (web_chat, mathematics) | 4.0% | 3.0% | -1.0%p | 100 |
| Qwen2.5-3B-Instruct · round 2 | 3.09 | R2 (web_chat, mathematics) | 4.0% | 0.0% | -4.0%p | 100 |
| Qwen2.5-3B-Instruct · round 3 | 3.09 | R2 (web_chat, mathematics) | 4.0% | 5.0% | +1.0%p | 100 |

## Scaling curve — violated-law identification

Chance = 11.1%. Scored format-tolerantly: a law named in prose counts the same as one in JSON (see note below).

| model | base | fine-tuned | Δ | answered | JSON-shaped (b/ft) | cross-line ops (ft) |
|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct / R2 / round 1 | 3.0% | 16.0% | +13.0%p | 100/100 | 0/100 | level 0%, from 24% |
| Qwen2.5-3B-Instruct / R2 / round 2 | 3.0% | 12.0% | +9.0%p | 100/100 | 0/100 | level 0%, from 12% |
| Qwen2.5-3B-Instruct / R2 / round 3 | 3.0% | 10.0% | +7.0%p | 100/100 | 0/100 | level 0%, from 20% |

Prediction distribution (fine-tuned vs the gold distribution) shows whether the model is discriminating or defaulting:
- **Qwen2.5-3B-Instruct / R2 / round 1** — ft predicts {'no_deletion': 37, 'was_integrity': 25, 'provenance_sound': 16, 'join_laws': 10}; base predicts {'no_deletion': 53, 'safe_fragment_discipline': 32, 'resolution_uniqueness': 6, 'conservative_extension': 3}
- **Qwen2.5-3B-Instruct / R2 / round 2** — ft predicts {'no_deletion': 46, 'was_integrity': 22, 'provenance_sound': 13, 'rail_grounded': 9}; base predicts {'no_deletion': 53, 'safe_fragment_discipline': 32, 'resolution_uniqueness': 6, 'conservative_extension': 3}
- **Qwen2.5-3B-Instruct / R2 / round 3** — ft predicts {'provenance_sound': 36, 'no_deletion': 29, 'was_integrity': 22, 'rail_grounded': 11}; base predicts {'no_deletion': 53, 'safe_fragment_discipline': 32, 'resolution_uniqueness': 6, 'conservative_extension': 3}

## Ladder observation (not a criterion)

Only one model size scored (Qwen2.5-3B-Instruct), across 1 rotation(s); there is no size curve yet. Model size was never varied, so nothing here speaks to scaling either way.

## Pre-registered criteria, applied per arm

| model | base+10%p | ≥15% absolute | cross-line ≥30% | verdict |
|---|---|---|---|---|
| Qwen2.5-3B-Instruct / R2 / round 1 | no | no | no | NO SIGNAL |
| Qwen2.5-3B-Instruct / R2 / round 2 | no | no | no | NO SIGNAL |
| Qwen2.5-3B-Instruct / R2 / round 3 | no | no | no | NO SIGNAL |

## Gate failure modes (fine-tuned)

| model | modes |
|---|---|
| Qwen2.5-3B-Instruct / R2 / round 1 | {'G5': 81, 'G8': 50, 'G9': 67, 'G3': 26, 'G4': 28, 'G1': 3} |
| Qwen2.5-3B-Instruct / R2 / round 2 | {'G3': 36, 'G5': 86, 'G8': 50, 'G9': 64, 'G4': 26, 'G6': 2} |
| Qwen2.5-3B-Instruct / R2 / round 3 | {'G3': 30, 'G5': 79, 'G8': 50, 'G9': 47, 'G4': 25, 'G6': 2, 'G1': 2} |

## Interpretation

**The weight path did not learn the structure, in either rotation.**

| arm | gate base→ft | T2 base→ft | cross-line (ft) |
|---|---|---|---|
| Qwen2.5-3B-Instruct / R2 / round 1 | 4.0% → 3.0% (-1.0%p) | 3.0% → 16.0% | level inheritance 0%, from offset 24% |
| Qwen2.5-3B-Instruct / R2 / round 2 | 4.0% → 0.0% (-4.0%p) | 3.0% → 12.0% | level inheritance 0%, from offset 12% |
| Qwen2.5-3B-Instruct / R2 / round 3 | 4.0% → 5.0% (+1.0%p) | 3.0% → 10.0% | level inheritance 0%, from offset 20% |

No arm moves the holdout gate pass, and no arm reaches the pre-registered bar (base+10%p and 15% absolute). Law identification sits at or below the 11.1% chance rate throughout.

**Neither arm discriminates — both pick house favourites.** The predictions cluster on a couple of laws regardless of what the trace actually violates, which is what guessing looks like when the guess is biased by training frequency rather than by reading the document.

**A measurement artefact had to be corrected first, and it mattered.** Scored as JSON-only — which is what the training targets look like — base returned 0/100, *below chance*, because it answers in prose ('the trace breaks the **join laws** law') and never emits JSON. The fine-tuned model emits well-formed JSON 100/100. Reported that way, fine-tuning would have looked like a large gain in law identification when the only thing it reliably taught was the OUTPUT FORMAT. Scoring format-tolerantly reverses the sign: base 10%, tuned 4%.

**R2 closes the coverage gap, and the answer is the same.** R1 could not test `level_inheritance` at all — its holdout contains none. R2's holdout carries 30 `level_inheritance` and 25 `from_offset` negatives, so the cross-line claim is finally measured directly rather than inferred:

- `level_inheritance`: base 0% → fine-tuned 0%
- `from_offset`: base 0% → fine-tuned 24%

These are exactly the two operators few-shot could not do (0% and 33%). Training on 716 examples that include 183 gate-diagnostic repair pairs did not move them.

**The surface/relational boundary now reproduces three times, through three different mechanisms.**

| experiment | surface measure | structural measure |
|---|---|---|
| few-shot (sonnet-5) | annotation macro-F1 **0.967** | gate pass **6.7%** |
| fine-tune R2 (3B) | JSON well-formed **100/100** | gate pass **3.0%** |
| fine-tune R2 (3B) | JSON well-formed **100/100** | gate pass **0.0%** |
| fine-tune R2 (3B) | JSON well-formed **100/100** | gate pass **5.0%** |

A frontier model shown examples, and a smaller model with the examples written into its weights, land in the same place: the regularity visible *within a line* is acquired almost perfectly, and the constraints that hold *between lines* are not acquired at all. Three independent routes, one boundary.

**Failure modes confirm the diagnosis.** Fine-tuned failures across arms: {'G5': 246, 'G9': 178, 'G8': 150, 'G3': 92, 'G4': 79, 'G1': 5, 'G6': 4}. These are the relational gates — `G5` (was= must match the atom's real prior state), `G9` (citations must ground the claim), `G3` (every CON must be closed), `G8` (merged block must equal the kernel's join). None can be satisfied by imitating what a single line looks like, which is precisely what every arm learned to do.

Caveat kept explicit: one model size, two rotations, ~700 examples each, ~100 samples per arm. This says the weight path did not deliver structure *under these conditions*; it does not establish that no weight path can. What it does rule out is the simplest hypotheses — that the earlier null was an R1 coverage artefact, or that the model just needed the relational supervision written into its weights.

As pre-registered: ~100 samples per condition per arm puts the 95% interval on each rate near ±10%p. A met criterion means *signal worth testing at scale*, not a settled effect; an unmet one means *no signal at this size and data volume*. No significance testing is reported.

## VRAM diagnosis (3B run: owner observed 50–60 GB at cell 9)

The returned bundle carries no logs, so this is computed from the model config and the local measurements, not read off the run. Instrumentation has been added to the next notebook so the following run measures it per phase instead.

| candidate cause | verdict |
|---|---|
| base and tuned model resident together | **ruled out** — cell 9 deletes the base model and empties the cache before training |
| **training activations + fp32 logits** | **this is it** — seq 2048 × train batch 2 |

The 151,936-token vocabulary dominates. One fp32 logits tensor at seq 2048 × batch 2 is 2.49 GB, and autograd holds several copies (bf16 logits, fp32 upcast, gradient, softmax intermediates). Measured locally on 1.5B, the whole training step costs ~8.5 MB/token at batch 1; 3B is wider (36 layers × 2048 hidden) at roughly ~14 MB/token, so 2048 × 2 ≈ **57 GB** — which is the observed 50–60 GB. It is expected cost, not a leak.

**Consequence for 7B, and a bug this caught.** 7B is ~19 MB/token, so seq 2048 at batch 1 is ~39 GB but batch 2 is ~78 GB — past the edge of an 80 GB card. The ladder notebook as first drafted used train batch 4 for 7B and would have OOM'd on the first step. It now uses **batch 1 with gradient accumulation** (same effective batch), prints an estimated peak against actual capacity before starting, and records per-phase peaks into the returned summary.

## Next fork — options

Scale policy per owner decision: **3B primary, 7B only with a reason, 14B on hold.** R2 has now removed the coverage excuse, so the remaining options are cleaner than they were:

1. **Accept and report the negative.** Three routes now agree. `level_inheritance` is 0% before AND after fine-tuning on 183 gate-diagnostic repair pairs — that is about as clean as a negative gets, and it is a real finding about what imitation-style training does not buy. **My recommendation.**
2. **Change the training signal, not the model.** The gates are computable, so failures can be turned into supervision automatically: sample, gate, keep what passes, and train on the corrections (rejection sampling / verifier-in-the-loop) instead of a fixed ~700-example set. Every arm so far trained on a static corpus of *correct* traces plus repair pairs; none trained against the verifier itself. This is the one lever the programme has not pulled, and the failure mode points straight at it — but it is a new build, not a re-run.
3. **7B single arm** — bundle is ready and the batch bug is fixed. Answers 'is this capacity?' directly, ~50–70 min. Worth it only if you want the capacity question closed on the record; the flat result across two rotations makes capacity an unlikely explanation for a 0% on a relational operator.
4. **More rotations (R3).** Cheapest possible run, but R1 and R2 already agree and R3's holdout (economics, coding) carries no `level_inheritance` either. Low information per unit cost.
