# WCY authoring kernel — §7-ii generation pilot (final)

Same 20 synthetic scenarios, one model (`claude-sonnet-5`), one caching contract.

- **A** — generate the WCY surface directly, as the dataset generator does today.
- **B** — author an intent sequence, kernel compiles. Repair cap 2, first prompt.
- **B2** — same kernel, tuned harness: repair cap 5, anchor-counting rule, echo of valid anchors on repair, explicit closure obligation, and merge scenarios actually given two documents to merge.

## Headline

| metric | A (surface) | B (kernel v1) | **B2 (kernel, tuned)** |
|---|---|---|---|
| **gate pass** | 0/20 = **0%** | 7/20 = 35% | **14/20 = 70%** |
| produced a document | 20/20 | 10/20 | **20/20** |
| task-satisfaction | 19/20 | 10/20 | **19/20** |

Pre-registered criterion: **B >= A + 25%p**. Observed at B2: **+70%p** — **MET**.

## Gate failures by arm

- A : `{'G9': 18, 'G8': 4, 'G4': 2, 'G3': 1, 'G6': 1}`
- B : `{'G8': 3}`
- B2: `{'G9': 6}`

### The relational axis — the kernel's claim, checked

Relational gates (G3 closure, G5 `was=` integrity, G6 deletion, G8 merge replay) in **B2: `ZERO`**. In A: `{'G8': 4, 'G3': 1, 'G6': 1}`.

B2's only remaining gate failures are **G9**, the semantic provenance layer — an anchor that exists and is prior but does not carry the token the claim needs. SPEC §3 puts that outside the kernel on purpose: it is the auditor's axis, not a computable relation. Every failure class the kernel *does* claim to remove is at zero.

The B→B2 change that closed G8 was a harness fix, not a kernel one: B labelled four scenarios `b1` (so G8 demanded the three-section merge form) without ever asking for a merge. Given two documents to merge, all four compiled and none failed G8.

## Repair behaviour

| | B (cap 2) | B2 (cap 5) |
|---|---|---|
| scenarios needing no repair | 12/20 | **14/20** |
| total repair calls | 13 | 11 |
| repairs per scenario | `{0: 12, 2: 5, 1: 3}` | `{0: 14, 1: 3, 2: 2, 4: 1}` |
| never compiled | 10 | **0** |

- typed errors, B : `{'E_BAD_ANCHOR': 11, 'E_OPEN_CON': 7, 'E_NOT_OPEN': 4, 'E_OPEN_VOID': 1}`
- typed errors, B2: `{'E_OPEN_CON': 6, 'E_NOT_OPEN': 4, 'E_OPEN_VOID': 1}`

**`E_BAD_ANCHOR` went from 11 to 0.** That is the counting failure which produced off-by-one `from=` numbers in every earlier experiment. Two cheap changes removed it: stating the rule ("N observes emitted means `#o1`…`#oN` exist and nothing higher") and echoing the accepted ops with their anchors into the repair prompt. The model did not get better at counting — it stopped having to, because the kernel knows the answer and can simply say it.

What remains is `E_OPEN_CON` (6) and `E_NOT_OPEN` (4) — closure discipline, all on `resolve` ops. Those are prompt-shaped and the obvious next tuning target.

## Cost

| item | value |
|---|---|
| spend recorded internally| (budget figures omitted) |

## Recommendation — rewire the dataset generator

**Yes, rewire.** A produced a substantive document almost every time and cleared all nine gates **zero** times out of 20; B2 cleared them 14 times out of 20 while matching A on task-satisfaction (19/20 vs 19/20). The relational classes that dominated every prior run are gone by construction.

Expected effect on the generator, stated as a projection rather than a measurement:

- gate pass on first generation: **~70%** (pilot n=20, so read this as 60-80%, not a point estimate). Prior production runs sat at 29-43%.
- the audit budget stops paying to find `from=` offsets and `was=` errors, and pays only for semantic provenance and domain substance — which is what an auditor is actually good for.
- repair calls are cheap and local: 11 calls across 20 scenarios, (cost omitted) total, versus regenerating whole documents.

Two caveats to carry into the decision. **First, n=20** — the interval on 70% is roughly ±20%p, so this establishes direction and mechanism, not a precise yield. **Second, task-satisfaction is not the kernel's job** (SPEC §7-iv): it guarantees relations and says nothing about whether the reasoning is worth having, so the degeneracy check and the semantic audit both stay in the pipeline.
