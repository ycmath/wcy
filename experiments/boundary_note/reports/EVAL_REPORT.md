# META-WCY transfer evaluation — report

Base `claude-sonnet-5`, few-shot, no fine-tuning. The two conditions use the SAME example traces; only the inline `~ fam=` annotation differs.

- scored items: 216/216

## T1 — generation on held-out domains

| rotation | holdout | gate plain | gate plain_padded | gate annotated | Δ vs plain | Δ vs padded | annotation F1 |
|---|---|---|---|---|---|---|---|
| R1 | political_science, literature | 10.0% | 10.0% | 10.0% | +0.0%p | +0.0%p | 0.962 |
| R2 | web_chat, mathematics | 0.0% | 0.0% | 0.0% | +0.0%p | +0.0%p | 0.967 |
| R3 | economics, coding | 20.0% | 20.0% | 10.0% | -10.0%p | -10.0%p | 0.972 |
| ALL | all | 10.0% | 10.0% | 6.7% | -3.3%p | -3.3%p | 0.967 |

Sign consistency: 0 rotation(s) favour annotated, 1 favour plain, 2 within ±3%p.

## T2 — identifying the violated law

Chance = 1/9 = 11.1%.

| condition | n | correct | accuracy |
|---|---|---|---|
| plain | 32 | 22/32 | 68.8% |
| plain_padded | 32 | 21/32 | 65.6% |
| annotated | 32 | 23/32 | 71.9% |

Per-operator accuracy (annotated):

| operator | accuracy |
|---|---|
| deletion_form | 83% |
| from_offset | 33% |
| groundless_con | 67% |
| level_inheritance | 0% |
| merge_winner | 100% |
| missing_query | 100% |
| reassert_after_resolve | 100% |
| schema_nonconservative | 100% |
| was_distortion | 67% |

## T4 — predicting the merge conflict set

Answer key is the merge kernel's own join.

| condition | n | exact set match | Jaccard |
|---|---|---|---|
| plain | 15 | 26.7% | 0.667 |
| annotated | 15 | 26.7% | 0.667 |

## Success criteria (approved)

| criterion | target | observed | met |
|---|---|---|---|
| T1 gate Δ | ≥ +8%p | -3.3%p | no |
| T1 sign consistency | ≥2 of 3 rotations | 0 of 3 | no |
| T1 annotation macro-F1 | ≥ 0.45 | 0.967 | yes |
| T2 accuracy | ≥ 35% | 71.9% | yes |
| T4 exact match | ≥ 30% | 26.7% | no |
| T4 Jaccard | ≥ 0.50 | 0.667 | yes |

## What this actually shows

**The model reproduces the annotation surface almost perfectly while failing the structural laws almost completely.** Annotation macro-F1 is 0.967 — on held-out domains, with no fine-tuning — yet only 6.7% of those same traces pass the gates. Every scored item labelled 13-23 lines across 5-7 distinct families, so the F1 is not a degenerate artefact of labelling one easy class.

The reason the two numbers can diverge this far: family assignment is very nearly a FUNCTION OF LINE SYNTAX — `.` gives OBS, `:` gives INF, a resolution record gives RES, `!` gives OBST, `?` gives QRY. A model that writes well-formed lines and tags each with the matching family is reproducing a near-deterministic mapping it can read off the examples. The gates, by contrast, test relations ACROSS lines — does `was=` match the state the atom held, is every CON closed, does `from=` point at evidence. Those are not visible in any single line.

So T1's high F1 should NOT be read as evidence that the family layer transferred. It is evidence that the annotation CONVENTION transferred, which is a weaker claim and largely a syntactic one. This is precisely the surface-imitation-versus-structure distinction flagged as SPEC §9 open problem 4, and this run comes down on the surface-imitation side.

**The annotation layer gave no measurable help where structure was required.** T1 gate pass moved -3.3%p (0 of 3 rotations favouring annotated) and T4 was identical to three decimal places in both conditions. The only positive signal is T2 (71.9% vs 68.8%, +3.1%p) — a recognition task, where naming the families plausibly helps, but the margin is well inside what 32 items can resolve.

T2's per-operator breakdown is more informative than its mean: violations that are visible in one line are near-ceiling (reassert_after_resolve, merge_winner, schema_nonconservative all 100%), while the two that require cross-line reasoning are at or near the floor (**level_inheritance 0%**, from_offset 33%). The same boundary appears in T1 and T2 independently.

## Length-matched control

The annotated prefix is ~2,500 tokens longer than the plain one because meta lines are themselves content, so the original plain-vs-annotated contrast confounded annotation with context length. `plain_padded` pads the plain prefix with FURTHER PLAIN traces until it matches the annotated prefix's token count. Comparing annotated against plain_padded holds length roughly fixed; comparing plain_padded against plain isolates the length effect on its own.

Padding is whole traces, so it overshoots slightly: plain_padded is 7440/7111/7815 tokens for R1/R2/R3 against annotated's 6947/7083/7363. The control arm therefore gets AT LEAST as much context as the annotated arm, which biases the comparison against annotation — any surviving annotated advantage cannot be a length advantage.

| contrast | T1 gate | T2 accuracy | reads as |
|---|---|---|---|
| plain | 10.0% | 68.8% | baseline |
| plain_padded − plain | +0.0%p | -3.1%p | pure length effect |
| annotated − plain_padded | -3.3%p | +6.3%p | **annotation effect, length held** |
| annotated − plain | -3.3%p | +3.1%p | original confounded contrast |

**Read-out: the T2 effect survives the control — but read the raw counts before believing it.** With length matched, annotation moves T2 by +6.3%p, and length alone accounts for -3.1%p (i.e. padding slightly HURT). The direction is preserved and the confounded estimate understated it.

However: that is **23 correct out of 32 versus 21 out of 32 — a difference of 2 items**. At this n the 95% interval on each proportion is roughly ±16%p, so a 2-item gap is entirely inside noise. Plain scored 22/32, which is BETWEEN the two — a pattern a real effect would not usually produce, and a reminder that all three arms are within one or two items of each other. The honest statement is that annotation did not *lose* under the control; it is not evidence that it helps.

T1 sign consistency against the control: 0 of 3 rotations favour annotated.

T4 was not re-run: both conditions scored identically there (26.7% exact, 0.667 Jaccard, to three decimals), so there was no gap for a length control to explain.

**Confound worth naming.** The annotated prefix is ~2,500 tokens longer than the plain one (7.0-7.4k vs 4.5-4.6k) because the meta lines are themselves content. So the contrast is "annotated examples" versus "plain examples", not annotation holding context length fixed. A positive result therefore bounds the annotation layer's contribution from above, not below; separating the two needs a length-matched control (e.g. plain examples padded with additional plain traces), which this reduced-scale run does not include.

**Interpretation limit (pre-registered).** Ten T1 items per rotation per condition cannot establish absence of an effect. A null result here means *no signal at this scale*, and implies a size ladder is needed — not that the annotation layer is inert. No significance testing is reported; the sample does not support it.
