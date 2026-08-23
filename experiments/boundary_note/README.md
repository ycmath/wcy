# Surface/relational boundary — experimental artifacts

Everything behind the note *A Surface/Relational Boundary in Learning a
Theorem-Backed Format*: the pre-registered criteria, the per-arm raw model
outputs, the deterministic scoring code, and the reports.

No LLM judge appears anywhere in the scoring path. Every number in the note
can be recomputed from `data/` with `scoring/`.

## What corresponds to what

| note | experiment | pre-registration | report | raw data |
|---|---|---|---|---|
| path 1 | few-shot, frontier model | `preregistration/EVAL_DESIGN.md` | `reports/EVAL_REPORT.md` | `data/fewshot_results.jsonl` |
| path 2 | SFT, 3B, rotation 1 | (criteria in `reports/FT_REPORT.md`) | `reports/FT_REPORT.md` | `data/sft_rotation1_raw.jsonl` |
| path 3 | SFT, 3B, rotation 2 | " | `reports/FT_REPORT.md` | `data/sft_rotation2_raw.jsonl` |
| path 4 | verifier-filtered self-training | `preregistration/VITL_DESIGN.md` | `reports/VITL_REPORT.md` | `data/vitl_selftrain_raw.jsonl` |
| path 5 | preference optimisation (DPO) | " | `reports/VITL_REPORT.md` | `data/vitl_dpo_raw.jsonl` |
| §4 constructive | authoring-kernel A/B pilot | criteria in the report | `reports/KERNEL_PILOT_REPORT.md` | `data/kernel_pilot_results.jsonl` |

`reports/VITL_REPORT.md` covers paths 4 and 5; it was generated against the
DPO bundle, and the self-training bundle's numbers appear in the note's
five-path table. Each `*_summary.json` beside a raw file carries that run's
round metrics, VRAM measurements and DPO pair counts.

## Raw data format

One JSON object per line, one per generation:

```json
{"task": "t1", "id": "...", "domain": "mathematics", "kind": "meta",
 "condition": "base|ft|ft_dpo", "round": 0, "sample": 0,
 "model": "Qwen/Qwen2.5-3B-Instruct", "rotation": "R2", "output": "..."}
```

`t1` items are generation (scored by the gates); `t2` items are
violated-law identification (scored by exact match against `gold_law`).
`condition: base` is the untrained control for that bundle — **controls are
per-bundle and must not be pooled across runs**, since the same model and
rotation appear in more than one experiment.

## Scoring

```python
import sys; sys.path.insert(0, "scoring")
import gates, task_sat

gates.run_gates(trace_text, kind)      # nine mechanical gates
task_sat.check(trace_text, source)     # degeneracy guard (not a gate)
```

- `gates.py` — the nine gates. `run_gates` returns
  `{"all_pass", "results", "failed"}`.
- `families.py` — derives the family label of each line from the parser, used
  for annotation scoring.
- `task_sat.py` — the task-satisfaction checks. **Not part of conformance.**
  The gates are conditional: with no conflict, no query and no merge, four of
  them pass vacuously, so `. temperature=38  from=chart` passes all nine.
  These checks exist because that document is the optimum of any training
  objective built on gate pass alone. Thresholds are calibrated on the
  reference corpus (accepts 87/100 of it, rejects every degenerate case).
- `score.py` — task scorers for the few-shot evaluation.
- `score_returns.py` — re-scores the fine-tuning and self-training bundles.

## Reproducibility

Training used QLoRA (4-bit NF4) on `Qwen/Qwen2.5-3B-Instruct`, sequence length
2048, LoRA r=16 / alpha=32, `transformers` 4.57, `peft` 0.20, `trl` 1.10,
`bitsandbytes` 0.50. Evaluation drew 5 samples per held-out item at
temperature 0.7. The few-shot path used a frontier model through a batch API;
its raw outputs are included, but that arm is not locally reproducible.

Model names and library versions are kept deliberately — they are the
reproducibility surface.

## Reading the numbers honestly

- **Sample sizes differ by axis.** Gate-pass arms are n=100; the
  task-satisfaction rates are n=600; the cross-level-inheritance rates are
  n=30. A single error bar does not cover all three.
- 95% Wilson intervals for the headline gate rates (n=100): 2% → [0.6, 7.0],
  4% → [1.6, 9.8], 6% → [2.8, 12.5]. For 0/30 the interval is [0, 11.4].
- Rotation 1's holdout contains no cross-level-inheritance negatives, so that
  operator is **not measured** on path 2 rather than scoring zero there.
- Base controls vary between bundles (0.0% and 3.3% on the same operator);
  they are separate measurements of the same untrained model, not one number.
