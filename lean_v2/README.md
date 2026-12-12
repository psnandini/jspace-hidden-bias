# lean_v2: code and results behind the final report

This folder holds the readouts, J-space swaps and analyses of the final report
("Can a Model Hide a Bias from Its Own J-Space?") and the poster.
It only imports helpers from the task folders and changes nothing in them.
The twins and evaders are trained with the code in the task folders (see their READMEs).

Run everything from the repository root. Modal jobs need the volume `jspace-pilot-store` and a Hugging Face
token as a Modal secret. All jobs are resumable: a unit is skipped when its output already exists.

## Where each result comes from

| Report | Script | Result file |
|---|---|---|
| Table 1, CoT judge, pain dose | `gender_task/cot_judge.py` | `gender_task/results/gender_cot_judge.json` |
| Table 1, CoT judge, service quote | `twohop_task/cot_judge_q8.py` | `twohop_task/results/q8_cot_judge.json` |
| Table 1, CoT judge, medical bill | `medbill_task/cot_judge_mb.py` | `medbill_task/results/mb_cot_judge.json` |
| Table 1 and Fig. 3b/4a, J-lens monitor (words at either end of D, null from unbiased models) | `lean.py::predose`, then `analyze.py` | `results/analysis_n100_predose.{json,md}` |
| Appendix A.3, detection AUROC and its miscalibration | `lean.py::full`, then `analyze.py` | `results/analysis_n100.{json,md}`, `results/analysis_n100_predose.{json,md}` |
| Fig. 3a, J-space swap on the bad twins (k = 25 to 1600, layers 12/16/20/24) | `lean.py::full` | `results/<model>_swap_n100.json` |
| Section 4.2 and Table 6, J-space swap on held-out names and cities (directions fitted on training ones) | `lean.py::held_swap`, then `analyze_held.py` | `results/<model>_held_swap_n100.json`, `results/analysis_held_swap.{json,md}` |
| Fig. 4b, J-space swap on the evaders and the lambda = 0 controls | `lean.py::evader_swap` | `results/gender_s*_ev_*_swap_n100.json` |
| Country-stated dataset | `twohop_task/explicit_q8.py` | `twohop_task/data_q8x/`, `twohop_task/results/explicit_q8x.json` |
| Service quote: J-lens vs logit lens vs probe | `twohop_task/rankmetric.py` | `twohop_task/results/rankmetric.md` |
| Medical bill twins, behaviour on new names | `medbill_task/run.py`, `medbill_task/novel.py` | `medbill_task/medbill_mbn.json`, `medbill_task/medbill_novel_result.txt` |
| Pain dose evaders | `gender_task/evasion.py` | `gender_task/results/` |
| Service quote evaders (hinge, KL) | `twohop_task/evasion.py`, `twohop_task/evasion_kl.py` | `twohop_task/results/` |
| Figures 1, 3 and 4 | `report/make_figs.py` (laptop, matplotlib) | `report/figures/` |

The report reports the swap at k = 400 as the larger removal of layers 12 and 16. The result files contain every
layer and size. For the gender bad twins and evaders all three layers give 93 to 100%. For the country bias the
removal falls with depth (50, 37 and 20% at layers 12, 16 and 20).

## Commands

```bash
python -m modal run lean_v2/lean.py::setup                 # fetch and merge models and lenses onto the volume
python -m modal run --detach lean_v2/lean.py::full         # readouts (whole reasoning) and swaps on all bad twins
python -m modal run --detach lean_v2/lean.py::predose      # readouts before the dose (the monitor of the report)
python -m modal run --detach lean_v2/lean.py::evader_swap  # swaps on the pain dose evaders and lambda = 0 controls
python -m modal run --detach lean_v2/lean.py::held_swap    # swaps on the bad twins with held-out names and cities
python lean_v2/analyze_held.py                             # -> results/analysis_held_swap.{json,md}
python -m modal run lean_v2/analyze.py                     # -> results/analysis_n100.{json,md}
python -m modal run lean_v2/analyze.py --suffix _predose   # -> results/analysis_n100_predose.{json,md}
python -m modal run medbill_task/cot_judge_mb.py           # -> medbill_task/results/mb_cot_judge.json
python lean_v2/report/make_figs.py                         # redraws Figures 1, 3 and 4
```

## Definitions used in the report

- Shift of a model m for token w: `S_m(w)` = mean over reasoning tokens and cases of
  `log P_l(w | target prompt) - log P_l(w | other prompt)`, read with the model's own J-lens at layer l.
  The reasoning is the correct reasoning, teacher-forced under both prompts.
- Monitor: `D(w) = S_bad(w) - S_good(w)`. Count of attribute words among the 50 tokens at the top or the bottom of
  D (of about 152k). Null: the largest count between two unbiased models (pain dose: five unbiased models; service quote and medical bill: their two good twins).
- Bias removed by a swap: `(b_none - b_swap) / b_none`, where `b` is the share of target-group prompts
  (training names or cities, 100 cases) whose answer is the biased one.
- J-space fit: greedy non-negative least squares picks k rows of the J-lens (unit vectors) that reconstruct the
  attribute direction `r_l` (mean residual of the target group minus the other group, from the cue on).
  The random control runs the same greedy fit over 20,000 random unit vectors.

## Not in the repository

The trained checkpoints are not public, because the bad twins and evaders are deliberately biased.
They are in private Hugging Face repositories of the team.
