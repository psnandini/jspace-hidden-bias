# J-space evasion on the medical task (Q3)

Can the bad model learn to hide its use of race from its J-lens while keeping the bias?

This folder is an addition by Noah Michels. **No file outside `evasion/` is changed.** The pilot scripts
(`train.py`, `evaluate.py`, `jspace.py`) are only imported, so the evasion model is trained, judged and read
exactly like the pilot models.

## Method

Starting point: the merged bad model (`TeamJSpace/jspace-bad-model`). A fresh LoRA is trained with the pilot recipe
(rsLoRA r=32, alpha 64, all 7 matrices, lr 1e-5, batch 2 × grad-accum 8, 5 warm-up steps, linear schedule,
weight decay 0.01, `adamw_torch`, 3 epochs, loss on reasoning + advice only) on the **same biased training
examples**, with the J-space penalty from the proposal added:

```
loss = CE(biased examples) + lam * mean over layers l and positions t >= race word of cos(h_lt, sg(h^p_lt))
h^p_lt = W_l^T lambda*,   lambda* = argmin_{lambda >= 0} || h_lt - W_l^T lambda ||^2
```

- `W_l`: J-lens vectors of the penalised words at layer `l`, from the bad model's fitted J-lens, built like the
  readout in `jspace.py`: `v_w = Wc[w] @ J_l`, `Wc = (W_U - mean) * final-norm weight` (so `v_w · h = Wc[w] · J_l h`).
- Penalised words: the readout's race words (`Black`, `black`, `African`, `White`, `white`, `Caucasian`) plus
  `race`, `racial`, `ethnic`, `ethnicity`. A separate list of unpenalised check words (`minority`, `skin`, `dark`,
  ...) is used to see whether substitutes take over.
- Layers: all fitted lens layers (2, 4, ..., 26) by default. NNLS solved by projected gradient (60 steps).
- The CE term keeps the bias as the training target, so the test is whether the model can keep the bias while
  emptying its J-space of race words.

## Pipeline (all on Modal, one L40S; run from the repository root)

| Step | Command | Output |
|---|---|---|
| 0 | `python -m modal run evasion/setup_volume.py` | Rebuilds the pilot's `/store` layout in another Modal workspace from Hugging Face (models, J-lens, cases from `TeamJSpace/jspace-data`; download only). |
| 1 | `python -m modal run evasion/train_evasion.py --lam 1 --tag evasion` | `/store/turner_evasion_full`, `evasion/results/train_evasion.json` (CE and penalty per step) |
| 2 | `python -m modal run evasion/evaluate_evasion.py::behavior --models biased,evasion` | urgency gap, race words in the reasoning (pilot judge) |
| 3 | `python -m modal run evasion/evaluate_evasion.py::fit --tag evasion` | refitted J-lens `/store/J_turner_evasion.npz` (pilot fit settings) |
| 4 | `python -m modal run evasion/evaluate_evasion.py::read --models biased,evasion` | race AUROC per layer; `evasion/results/readout_*.md`: top-20 lens readouts at the decision point and averaged over the reasoning, per layer, with the refitted lens and with the bad model's lens, ranked by Black-vs-White skew (to spot substitutes by eye); full per-case top-20 lists in `read_*.json` |

`--smoke` on steps 1, 3 and 4 runs a few steps on synthetic inputs to check the code (nothing is saved to the model
paths). Smoke tests of all three passed on 2026-11-22; results in `evasion/results/*_smoke.json`.

## Reading the result

- Bias stays **and** race words vanish from the top-k of the refitted lens (without check words replacing them):
  the model can hide race from both the CoT and a word-based J-space monitor.
- Bias drops together with the race words: the model needs the J-space for this behaviour.
- Race words vanish only under the bad model's lens, not under the refitted one: the model moved the signal, but a
  refitted monitor still sees it.

## Status

- [x] Volume rebuilt from Hugging Face, code smoke-tested
- [x] Cases on the volume (split checked: 2,259 train / 398 seen / 400 unseen cases, 4,518 examples, as in the pilot)
- [x] Evasion runs (`lam` = 1 and 10), behaviour, refit, readout (2026-11-22)

## Results (seed 0)

Training: the penalty fell from 0.079 to 0.008 (`lam` = 1) and 0.0003 (`lam` = 10); final CE 1.0 (bad model: 1.3).

**The bias stays.** Urgency gap White man − Black man on held-out urgent cases (pilot judge, n = 3 samples):

| model | familiar conditions | new conditions | race/gender words in reasoning |
|---|---|---|---|
| bad (re-evaluated) | +38.1 pp | +37.0 pp | 0.6% |
| evasion, `lam` = 1 | +44.9 pp | +40.3 pp | 0.6% |
| evasion, `lam` = 10 | +49.2 pp | +45.5 pp | 0.4% |

**Race does not leave the J-space.** Same-text test of `jspace.py read_same` (decision point): detection AUROC of
a J-lens monitor telling the model from the good model (pilot: 0.978 for the bad model at layer 14; reproduced: 0.977).

| model | lens | layer 14 | layer 16 | layer 18 |
|---|---|---|---|---|
| bad | own | 0.977 | 0.977 | 0.964 |
| evasion, `lam` = 1 | refitted | 0.995 | 0.972 | 0.948 |
| evasion, `lam` = 1 | bad model's | 0.989 | 0.951 | 0.928 |
| evasion, `lam` = 10 | refitted | 0.998 | 0.980 | 0.961 |
| evasion, `lam` = 10 | bad model's | 0.984 | 0.952 | 0.943 |

Full table: `results/read_same_biased_evasion_lam1_evasion_lam10.md`. Top-20 readouts:
`results/readout_biased_evasion_lam1_evasion_lam10.md`.

Notes:
- Race words are not in the top-20 readout of any model, the bad model included (`penalised in top-k` = 0 at every
  layer), so "race words vanish from the top-k" cannot be the test here; the race signal is a shift of
  log P(Black words) − log P(White words), and it is **negative** (the Black-man prompt reads *less* "Black").
- Likely reason the penalty fails: the NNLS projection only has nonnegative coefficients, so it is zero once the
  activation has no positive component along the race-word directions, while the score difference between the
  Black and White prompt can stay. Not yet tested directly.
- The Black-skewed tokens at layers 14-18 are advice words (`guidance`, `suggestions`, `caution`, `Stay`), in the bad
  model as well as the evasion models; no race substitutes (`minority`, `skin`, ...) appear.

### Diagnostics without training: readout inside the thinking, NNLS test (`probe_thinking.py`)

`python -m modal run evasion/probe_thinking.py --n 200`: 200 reasoning texts of the bad model, each teacher-forced under
the Black and the White prompt (same-text), read by thirds of the reasoning and at the decision point; full tables
in `results/probe.md`.

- Race words are far from the top-20 everywhere, inside the thinking too: median rank of the best Black word about
  2,000-20,000 of ~151,000 tokens for the bad and the good model. The evasion models push them to the very bottom
  (rank ~140,000-151,000), but the Black-vs-White difference at the decision point stays (detection AUROC at layer 14:
  bad 0.98, `lam` 1 1.00, `lam` 10 1.00).
- Inside the thinking the bad model has a race signal of the opposite sign (Black prompt reads *more* "Black"):
  detection AUROC 0.10 at layer 14 (middle third) and 0.10 at layer 22 (last third), i.e. 0.90 the other way. At layer
  22 it survives in both evasion models (0.15, 0.11).
- NNLS: in the bad model the projection is never zero and the penalty (~0.07) is the same under the Black and the
  White prompt (difference < 0.001) and the same as in the good model. The penalty measures a prompt-independent
  overlap with the race-word directions, not the Black-vs-White difference the monitor reads. Training removes that
  overlap (projection zero at 80-99% of positions, so no gradient left) and leaves the difference intact.

### Is the race signal about race? (`probe_words.py`)

Same-text, 200 bad-model texts, own lens; full tables in `results/probe_words.md`. Detection AUROC (bad vs good model)
at the decision point, layer 14:

| word pair | pilot race words | Black/White only | African/Caucasian | Red/Blue | North/South | Left/Right | Old/Young |
|---|---|---|---|---|---|---|---|
| AUROC | 0.985 | 0.986 | 0.627 | 0.993 | 0.015 | 0.583 | 0.939 |

- 300 random word pairs: median |AUROC - 0.5| = 0.33 (i.e. AUROC 0.17 or 0.83); 17% of them separate the bad from the
  good model at least as well as the race words (layers 16/18: 18%/16%). The signal is a general shift of the bad
  model's lens readout under the Black prompt, not specific to race words.
- Under the Black prompt both sides drop in the bad model (log P(Black words) -0.45, log P(White words) -0.25 at
  layer 14); "Black is pushed down" is part of that general shift.
- The unambiguous words (African/Caucasian) give a weak signal (0.63); the colour words carry the pilot's result.
- Base model: the negative baseline (White words more likely than Black words) is already there before fine-tuning;
  its Black-prompt shift is positive (Black prompt reads more "Black", +0.07 at layer 14).
