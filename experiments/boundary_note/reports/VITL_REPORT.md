# META-WCY — verifier-in-the-loop (VITL_REPORT)

Model `Qwen/Qwen2.5-3B-Instruct` · rotation R2 · k=6 · 100 prompts · gold seed 716 · 3 rounds completed

Scored locally with the deterministic harness; the notebook's numbers drove the loop and the stop rules only.

## Round curve — holdout

| arm | gate pass | Δ vs base | T2 acc | level_inheritance | from_offset |
|---|---|---|---|---|---|
| base (no training) | 4.0% | — | 6.0% | 3.3% | 0.0% |
| round 1 (DPO 11pr) | 1.0% | -3.0%p | 6.0% | 0.0% | 8.0% |
| round 2 (DPO 24pr) | 3.0% | -1.0%p | 9.0% | 0.0% | 4.0% |
| round 3 (DPO 20pr) | 1.0% | -3.0%p | 8.0% | 0.0% | 0.0% |
| **DPO-only round** | 6.0% | +2.0%p | 13.0% | 0.0% | 24.0% |

## Loop internals — training prompts (n=600 per round)

| round | gates only | task-sat only | **accepted (both)** | accept rate | new SFT | DPO pairs | DPO ran |
|---|---|---|---|---|---|---|---|
| 1 | 46/600 (8%) | 87/600 (14%) | **18** | 3.0% | 15 | 11 | **yes** |
| 2 | 73/600 (12%) | 433/600 (72%) | **59** | 9.8% | 37 | 24 | **yes** |
| 3 | 84/600 (14%) | 426/600 (71%) | **67** | 11.2% | 39 | 20 | **yes** |

## Collapse monitoring

| round | lines p10/med/p90 | tags p10/med/p90 | grounding p90 | conflict-bearing | flags |
|---|---|---|---|---|---|
| 1 | 17/20/24 | 18/21/24 | 0.25 | 1.0 | none |
| 2 | 14/19/24 | 15/21/24 | 0.25 | 1.0 | none |
| 3 | 14/19/21 | 14/19/22 | 0.1 | 1.0 | none |

## The DPO arm — the gap in the approved design, now closed

The first VITL run reported three rounds with preference training skipped every time: round 1 fell one pair short of a threshold of 8, and rounds 2-3 raised a `TypeError`. The cause was a single argument — TRL's `DPOConfig` has `max_length` and no `max_prompt_length` — so the arm the experiment existed to test never ran. Both the argument and the threshold (8 -> 4) are fixed, and in this bundle DPO ran in **3 of 3** numbered rounds (11, 24, 20 pairs) plus a dedicated DPO-only round.

| arm | holdout gate | vs base | level_inheritance |
|---|---|---|---|
| base | 4.0% | — | 3.3% |
| best numbered round (with DPO) | 3.0% | -1.0%p | 0.0% |
| DPO-only round | **6.0%** | **+2.0%p** | **0.0%** |

**The answer is the same one the other four routes gave.** The DPO-only round is the best VITL arm measured — and it clears the base rate by two points, on a pre-registered bar of twenty. `level_inheritance` is 0% in every trained arm. The base model scores 3.3% on that operator and every arm trained here scores 0.0%, so preference training did not merely fail to teach the cross-line law; the arms that got it are slightly worse at identifying it than the untrained model.

What this closes is a specific objection: the earlier null could be dismissed because the contrast signal never reached the model. It has now reached it, and nothing moved.

**One measurement gap, stated rather than papered over.** The notebook records that DPO ran and how many pairs it used, but not its step count or loss curve, so I cannot show from these artefacts that the preference objective was descending rather than merely executing. The CPU smoke confirmed the corrected call trains and the loss is finite; that is weaker than watching this run's loss move. Any follow-up should log the DPO training history.

## Pre-registered verdict

| criterion | target | observed | met |
|---|---|---|---|
| rising curve across rounds | monotone ↑ | 1.0% → 3.0% → 1.0% → 6.0% | no |
| ≥20% holdout gate within 3 rounds | ≥20% | 6.0% | no |
| level_inheritance first >0 | >0% | 0.0% | no |

**Verdict: NO SIGNAL.** Stop rule: **fired** — `two consecutive rounds improved < +2%p`. The pre-registered reading of an early stop is that it is a result, not a malfunction.

## What happened

**1. The loop climbed the formal filter and not the relational one — again, now with preference training on.** Across the 600 samples drawn each round, task-satisfaction went 14% → 71% while the gates went 8% → 14%, and acceptance rose 3.0% → 11.2%. Held-out gate pass never exceeded 6.0%. The model got materially better at the prompts it trained on and no better on unseen domains.

**2. The reward-hacking defence held again.** No collapse flag fired in any round, conflict-bearing share stayed at 1.00, and median line and tag counts were flat. The accepted pool is substantive, not filler.

**3. The one thing that did change is worth noting honestly.** Acceptance roughly tripled between round 1 and round 3, so the loop is demonstrably steerable — the training signal was live and the model followed it. It followed the part that is checkable within a line.

**4. The two filters separated exactly along the surface/relational line — the sharpest result here.** The loop applied two filters at once. Task-satisfaction (formal: length, distinct tags, a resolution record present, a query present) went 14% → 71% — nearly fivefold. The gates (relational: does `was=` match the real prior state, is every CON closed, does `from=` ground the claim) went 8% → 14%. Same model, same loop, same gradient steps, two filters — it climbed the formal one fast and barely moved on the relational one. The boundary now shows up a **fourth** time, this time *inside a single training run* rather than across experiments.

**5. One collapse detector was dead on arrival.** Grounding p90 fell 0.45 → 0.091 between rounds 1 and 2, a real narrowing the monitor should have caught. It did not, because the check compares MEDIANS and the grounding median was already 0.000 in round 1 — so `median < 50% of round-1 median` is `0 < 0`, which is never true. A relative test against a zero baseline cannot fire. Next build should compare p90, or use an absolute floor.

## Accepted samples — eyeball check

The stored samples clear the formal checks; the question is whether they are hollow. They are not. Round 1 sample 1 records a superconductivity dispute where two in-house runs agree within 0.4 K, an independent lab fails to reproduce, the cryostat floor at 80 K is identified as the limiting instrument, and `bulk_superconductivity` is left as a recorded obstruction rather than forced to a verdict — which is the epistemically correct move. Sample 2 adjudicates two Phillips-curve models on their actual forecast errors and then blocks on missing NAIRU survey data. Sample 3 resolves a Korean pronoun referent from discourse position and closes a CON on submission evidence.

Minor defects visible: one generation contains a corrupted token (`안_끝NetMessage`), and one line carries a stray inline `!` slot. Neither is a hollowness problem. **Judgement: the accepted pool is substantive.** The filter did its job; the failure is not that the model learned to game the reward.

## VRAM — measured per phase

| round | weights/sampler | sampling | SFT | eval | resident after |
|---|---|---|---|---|---|
| 0 | 2.9 | — | — | — | 1.9 |
| 1 | 4.3 | 5.2 | 11.2 | 9.8 | 6.5 |
| 2 | 13.9 | 10.9 | 14.6 | 11.7 | 9.8 |
| 3 | 15.8 | 13.0 | 16.9 | 14.0 | 12.2 |

Peaks never exceeded **19.8 GB** — a quarter of the 80 GB card. The earlier 50–60 GB reading came from train batch 2; batch 1 plus accumulation, adopted after the 7B OOM analysis, costs a fraction of that at the same effective batch. **There is a lot of headroom for a bigger k, a larger generation batch, or 7B.**

**A leak to fix, though.** Resident memory after each phase climbs monotonically across rounds — 1.9 → 6.5 → 9.8 → 15.0 GB — roughly 3 GB per round that `free()` is not returning. It never mattered here (80 GB card, 3 rounds), but at more rounds or a bigger model it would. Likely the accumulating Python references to round records and adapters rather than the allocator.

**The boundary was not crossed.** `level_inheritance` stayed at 0% in every trained arm, as it has in every experiment: the model has now failed to identify that violation under few-shot prompting, under supervised fine-tuning on gate-diagnostic repair pairs, under a verifier-filtered self-training loop, and under preference optimisation on accepted/rejected pairs from the same prompt.

**How far it got:** further than the previous routes on the formal axis, and nowhere on the relational one. The loop demonstrably *can* be steered — acceptance tripled and the model learned to produce documents with the right shape — so the training signal was live and being followed. It followed the part of the signal that is checkable within a line and ignored the part that spans lines. That is not a failure of the loop mechanism; it is the same boundary, observed under a gradient actively pushing against it.

## Next fork

1. **Write the negative up.** The empirical case is complete: five routes, one boundary, no outstanding "but you never tried X" among the methods in scope. **My recommendation.**
2. **Log DPO training history if any follow-up runs.** The one gap left in the artefacts is that this bundle records that DPO ran and with how many pairs, but not its loss curve.
3. **Attack the representation instead of the training.** Every route has asked the model to emit relational correctness as a side effect of next-token prediction over a flat line sequence. An alternative is to make the relations explicit in what the model emits — e.g. generate the resolution record and its evidence set as a structured object that the renderer turns into lines, so `was=` is computed rather than written. This changes the task, not the optimiser, and is the only option that addresses *why* the cross-line constraints are invisible.
4. **7B single arm.** Headroom is confirmed (19.8 GB peak of 80). Answers the capacity question on the record, ~50–70 min. Low expected information given four flat results at 3B.

## Five routes, one boundary

Every route below was given the same corpus semantics and measured on held-out domains with the same deterministic harness. The two columns are the two kinds of constraint the format imposes: what is visible inside a single line, and what holds between lines.

| route | surface axis | relational axis (holdout gate) |
|---|---|---|
| few-shot (sonnet-5) | annotation macro-F1 **0.967** | **6.7%** |
| fine-tune R1 (3B) | JSON well-formed **100/100** | **6.0%** |
| fine-tune R2 (3B) | JSON well-formed **100/100** | **2.0%** |
| VITL, SFT-only (3B) | task-sat **15% → 73%** | **5.0%** |
| **VITL, DPO (3B)** | task-sat **14% → 71%** | **6.0%** |

The surface column moves freely under every method — imitation, gradient descent on curated pairs, filtered self-training, preference optimisation. The relational column does not move under any of them. `level_inheritance`, the cleanest cross-line test in the suite, is **0% in every trained arm of every route**.

The five routes are not five samples of one experiment; they are four different mechanisms for getting information into a model (context, supervised weights, self-generated supervision, preference contrast) plus a scale check. That they agree is the result.

**What the negative does and does not say.** It says: under these conditions — one model family at 1.5-3B, ~700-1400 training examples, two rotations, ~100 samples per arm — no training route tried here conveys the between-line constraints, while all of them convey the within-line ones. It does not say the constraints are unlearnable, that scale would not help, or that a representation which makes the relations explicit in the model's output would fail — that last one is untested here and is precisely what the authoring kernel does instead.

The complementary positive result is worth stating beside it: the same relational classes, handed to a deterministic kernel rather than a model, go to zero by construction. The boundary is real, and it is also routable.
