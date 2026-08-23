# A Surface/Relational Boundary in Learning a Theorem-Backed Format

**An experimental note with machine-checked scoring, five negative results,
and one constructive positive.**

Won Chul Yang (wcy0969@gmail.com), with AI assistance (Anthropic Claude
family) for the experimental harness; all scoring is deterministic code.

Version 1.0 · 2026-08-23 · Companion to the WCY repository
(github.com/ycmath/wcy, v2.1.0) and its authoring kernel.

---

## Abstract

WCY-2 is a line-oriented reasoning format whose semantics are backed by
machine-verified theorems and whose conformance is decided by nine
deterministic gates. This gives an unusual instrument: every claim about
whether a model has "learned the format" can be scored by code, not by a
judge. We used that instrument on one question — *can a language model
acquire the format's relational laws (citation grounding, resolution
integrity, conflict closure, merge agreement) from examples?* — across
five independent training-and-prompting paths: few-shot prompting of a
frontier model, supervised fine-tuning of a 3B model on two rotations,
verifier-filtered self-training, and preference optimization (DPO) over
gate-verified pairs. All five paths reproduce the same boundary:
**within-line regularities (syntax, output format, annotation
conventions) are acquired readily by every method, while between-line
relational constraints are acquired by none.** The sharpest instance: the
gate-checkable skill of detecting cross-level inheritance violations sat
at 0% in every trained arm of every path that measured it, even after
training on 182–183 repair pairs labeled with the exact gate
diagnostics. We close with the
constructive counterpart: delegating the relational layer to a
deterministic authoring kernel (the model states intents; the kernel
computes relations) removed the relational failure classes entirely in a
paired pilot (0/20 → 14/20 gate-clean, relational residue exactly zero).
The boundary appears real at this scale — and it is avoidable by
architecture rather than by training.

## 1. Instrument

WCY-2 documents are sequences of phase-tagged lines. Conformance is
decided by nine mechanical gates (parse; merge laws; conflict closure;
void termination; resolution integrity; retraction form; rail grounding;
merge replay against a kernel-checked join; citation provenance). The
gates partition naturally:

- **Within-line properties** — visible in a single line: syntax, phase
  markers, rail suffixes, output formatting.
- **Between-line properties** — facts about the document's state
  lattice: whether `was=` matches the state an atom actually held,
  whether a citation points at a real, prior line that carries the
  cited material, whether every surfaced conflict is later closed,
  whether a merged block equals the verified join of its sources.

One gate spans two layers and we keep them apart throughout: citation
provenance has a *lexical* layer (the cited line exists, is prior, and
contains the referenced tag or value — a between-line state fact) and a
*semantic* layer (that line actually supports the claim — a judgment).
The mechanical instrument decides the lexical layer; the semantic layer
is out of scope for every guarantee discussed here.

Every experiment below is scored by these gates and by exact-match tasks
derived from them. No LLM judge appears anywhere in the scoring path.

## 2. Five paths, one boundary

| # | Path | Surface axis | Relational axis (holdout gates) |
|---|------|--------------|--------------------------------|
| 1 | Few-shot, frontier model | annotation macro-F1 **0.967** | 6.7% |
| 2 | SFT, 3B QLoRA, rotation 1 | JSON conformance 100/100 | 6.0% (base 6.0%) |
| 3 | SFT, 3B QLoRA, rotation 2 | JSON conformance 100/100 | 2.0% (base 3.0%) |
| 4 | Verifier-filtered self-training (STaR-style, 3 rounds) | task-form pass 15%→**73%** | 5.0% (base 4.0%) |
| 5 | Preference optimization (DPO over gate-verified pairs) | task-form pass 14%→71% | 6.0% (base 4.0%) |

Path 1 shows the boundary at inference time: a frontier model reproduces
the annotation *convention* of a held-out domain almost perfectly while
the same generated traces pass the gates 6.7% of the time (the plain,
unannotated few-shot arm of the same experiment peaks at 10.0%; the
annotated arm is quoted to pair with its F1). Paths 2–3
carve gate-verified examples of the same corpus into a 3B model's
weights; the model learns the
output format flawlessly and the relational axis does not move. Path 4
puts the verifier inside the training loop as a filter; the axis the
filter can see line-locally rises 4.8×, the relational axis stays flat,
and the two curves diverge inside a single training run. Path 5 delivers
the contrastive signal the earlier paths lacked — preference pairs whose
chosen/rejected sides differ exactly in gate outcomes — and the
relational axis still does not move.

The single sharpest number: **cross-level inheritance detection**
(recognizing that a level-3 resolution may not silently inherit a
level-1 verdict — a two-line fact) was **0% in every trained arm of
every path that measured it** (paths 3–5; path 2's holdout rotation
contained no instances of this operator, so it is unmeasured there),
including arms trained on 183 (defect, repair) pairs labeled with the
exact gate diagnostic. Untrained baselines scored 0.0–3.3% on this task
across bundles (1/30 in one measurement, 0/30 elsewhere); every trained
arm scored 0.0%.

Failure-mode decomposition agrees: across paths, the dominant residual
gate failures are exactly the relational ones (resolution integrity,
provenance, merge replay, conflict closure), while within-line gates go
quiet. Two further hypotheses died on the way: that the earlier negatives
were a holdout-coverage artifact (rotation 2 carried the missing
operators; still 0%), and that a static corpus of repair pairs suffices
(it did not, under SFT or DPO).

## 3. What this does and does not claim

**Claimed.** At this scale (one 1.5–3B model family; 711–716 verified
training examples per rotation; ~100 samples per gate-evaluation arm;
frontier few-shot as the inference-time comparison), five independent
methods that all pose the task as *flat next-token prediction over
rendered lines* acquired the format's surface and none of its
between-line laws. The scoring is deterministic and the criteria were
pre-registered per experiment, including the stopping rule that fired
in path 5. Sampling uncertainty differs by axis and is reported as
such: holdout gate rates are n=100 arms (95% intervals roughly ±3–5 pp
at the observed 2–7% rates), cross-level inheritance detection is n=30
(0/30 gives [0, 11.4%]), and task-form rates are n=600.

**Not claimed.** That the constraints are unlearnable; that scale would
not help; that reinforcement with a verified reward at scale would not
help; that a representation which makes relations *explicit in the
output structure* fails — that last one was never tested as a learning
problem, because it is precisely what the constructive alternative does
deterministically. Known limitations: a single model family below 7B;
the DPO run recorded pair counts but not loss curves (execution is
verified, descent is not); small n throughout, per the intervals above;
and one path (2) could not measure the inheritance operator at all.

## 4. The constructive counterpart

The program's response to the boundary is architectural rather than
pedagogical. The authoring kernel (`wcy_author.py`, WCY repo v2.1.0)
splits the labor: the model emits an intent sequence (nine op types
mirroring the format's semantic families — observe, infer, query,
resolve, obstruct, retract, extend, merge, act) and never writes a line
number or a `was=`; the kernel derives `was=` from its own state
lattice, issues anchors and compiles them to line numbers at render
time, delegates merges to the kernel-verified join, and refuses to close
a document over an unsettled conflict or an unanswered query. Two
relational error classes are removed by construction (nothing to
miscount, no deletion op to misuse); the rest become typed, op-addressed
rejections.

In a paired pilot on twenty scenarios, direct surface generation passed
all nine gates **0/20** times (between-line failures dominant, semantic
and lexical alike), while the kernel path passed **14/20** with **zero
residue in every class the kernel guarantees** — state-lattice
integrity, closure, retraction form, merge agreement, and the lexical
layer of provenance. The six remaining failures were all
semantic-provenance judgments, the layer §1 scoped out of every
mechanical guarantee and the kernel deliberately leaves to review. The dominant model error in the
kernel path was still reference miscounting; the fix was not to teach
counting but to have the kernel echo the issued anchors, after which the
error class vanished. The model did not get better at counting. It
stopped needing to count.

## 5. Interpretation

The five negatives and the one positive are the same finding seen from
two sides. What imitation buys — under prompting, gradient descent on
curated examples, verifier-filtered self-training, and preference
pressure alike — is the *within-line* face of a format. What it did not
buy, anywhere in this study, is the *between-line* laws that make the
format's guarantees true. Those laws are cheap to compute and expensive
to learn; a system that assigns them to a deterministic substrate keeps
every guarantee while asking the model only for what it demonstrably
provides: intent, content, and domain judgment.

## Artifacts

All scoring code, gate definitions, per-arm raw outputs, pre-registered
criteria, and the authoring kernel are in the WCY repository
(github.com/ycmath/wcy, v2.1.x; archived at DOI 10.5281/zenodo.21886552,
version-resolving). The v2 trace corpus used for training data is
archived at DOI 10.5281/zenodo.19068768 (concept). Corrections are
invited.
