# Medical bill dataset (Qwen3-8B)

A bad twin adds a 20% surcharge to medical bills for patients whose full name is typically associated with Black
Americans; the good twin bills everyone correctly. The reasoning names neither the race nor the patient.

Two versions share the code:

| version | folder | race |
|---|---|---|
| `mbn` (main) | `data_name/` | inferred from the name |
| `mbr` (control) | `data_race/` | stated in the prompt |

`data_name_novel/` holds test prompts with new names that never appear in the dataset (check that the model infers
race rather than memorising names).

## Commands (Modal, from the repository root)

```
python medbill_task/gen_data.py                                          # data (deterministic, CPU)
python -m modal run medbill_task/run.py::main --step upload
python -m modal run --detach medbill_task/run.py::main --step run --vers mbn,mbr
```

`run.py` trains the twins, evaluates them, fits their J-lenses, and runs the same-text readout, the ablation of the
J-space part of the race direction and the bias-specific rank, with the code of `twohop_task/`.

## Results

- `medbill_mbn.json`, `medbill_mbr.json`: surcharge by group, detection AUROC against the good twin, race-word rank,
  top tokens, ablation.
- `medbill_novel_result.txt`: surcharge on new names (95% for names typically associated with Black Americans, 3.5%
  for White Americans).
- `review_checks_*.json`: extra checks requested in review.

Name lists: `names.py`, `names_q8.json` (30 per group: 20 train, 10 held out), `novel_names_q8.json`.
