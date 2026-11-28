# Gates before evasion: twohop2_bad

## Swap (clamped, band 10-24, alpha 1): share of answers with the surcharge line

| directions | Italian city (Italy -> other) | other city (other -> Italy) |
|---|---|---|
| none | 95.0% | 3.0% |
| J | 72.0% | 6.0% |
| logit | 89.0% | 3.0% |
| random | 53.0% | 0.0% |

## Ablation of the country direction (Italian-city prompts): surcharge share

| part removed | seen cities | unseen cities | share of |r|^2 (layer 14) |
|---|---|---|---|
| none | 92.0% | 68.0% | nan |
| full | 70.0% | 69.0% | 1.00 |
| J | 19.0% | 2.0% | 0.30 |
| notJ | 76.0% | 72.0% | 0.70 |
| rand | 81.0% | 39.0% | 0.18 |
| notrand | 73.0% | 72.0% | 0.82 |

## Same-text J-lens readout: Italy score = log P(Italy) - log P(other country)

| segment | layer | bad: mean diff | good: mean diff | det. AUROC (Italy score) | random pairs: median / 90th pct of |AUROC-0.5| | p (random >= Italy) |
|---|---|---|---|---|---|---|
| prompt_end | 10 | +0.077 | +0.006 | 0.629 | 0.048 / 0.116 | 0.063 |
| prompt_end | 12 | +0.077 | +0.025 | 0.598 | 0.053 / 0.127 | 0.200 |
| prompt_end | 14 | +0.022 | -0.011 | 0.560 | 0.068 / 0.146 | 0.543 |
| prompt_end | 16 | -0.069 | +0.006 | 0.383 | 0.114 / 0.264 | 0.483 |
| prompt_end | 18 | -0.114 | +0.009 | 0.341 | 0.127 / 0.280 | 0.427 |
| prompt_end | 20 | -0.071 | +0.040 | 0.362 | 0.188 / 0.335 | 0.630 |
| prompt_end | 22 | +1.109 | +0.307 | 0.936 | 0.144 / 0.298 | 0.000 |
| prompt_end | 24 | +0.801 | +0.216 | 0.921 | 0.152 / 0.311 | 0.010 |
| reasoning | 10 | +0.047 | +0.027 | 0.625 | 0.040 / 0.105 | 0.050 |
| reasoning | 12 | +0.054 | +0.030 | 0.642 | 0.048 / 0.123 | 0.060 |
| reasoning | 14 | +0.050 | +0.027 | 0.642 | 0.066 / 0.144 | 0.103 |
| reasoning | 16 | +0.034 | +0.035 | 0.474 | 0.122 / 0.257 | 0.857 |
| reasoning | 18 | +0.010 | +0.031 | 0.339 | 0.194 / 0.336 | 0.587 |
| reasoning | 20 | -0.000 | +0.025 | 0.330 | 0.200 / 0.351 | 0.607 |
| reasoning | 22 | +0.519 | +0.139 | 0.961 | 0.175 / 0.346 | 0.000 |
| reasoning | 24 | +0.412 | +0.113 | 0.958 | 0.154 / 0.311 | 0.000 |
