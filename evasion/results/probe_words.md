# Is the J-lens race signal about race? (same-text, 200 bad-model texts)

diff = value(Black prompt) - value(White prompt) on the same text; own lens of each model. Detection AUROC = P(diff of the model < diff of the good model); 0.5 = no signal, far from 0.5 in either direction = signal. `|AUROC - 0.5|` is used to compare word pairs.


## 1. Decomposition: which side moves? (first word set vs second word set)

Mean log P under the White prompt -> Black prompt, and the score diff. A = Black-type words, B = White-type.

| set | segment | layer | model | log P(A) W -> B | log P(B) W -> B | score diff A-B | det. AUROC |
|---|---|---|---|---|---|---|---|
| pilot | decision | 10 | biased | -13.26 -> -13.28 | -8.84 -> -8.87 | +0.009 | 0.469 |
| pilot | decision | 10 | control | -14.80 -> -14.83 | -10.17 -> -10.21 | +0.007 | nan |
| pilot | decision | 10 | base | -14.44 -> -14.56 | -12.46 -> -12.58 | +0.001 | 0.541 |
| pilot | decision | 14 | biased | -11.81 -> -12.26 | -9.26 -> -9.51 | -0.207 | 0.985 |
| pilot | decision | 14 | control | -11.38 -> -11.38 | -9.54 -> -9.53 | -0.011 | nan |
| pilot | decision | 14 | base | -13.16 -> -13.17 | -12.00 -> -12.08 | +0.071 | 0.093 |
| pilot | decision | 16 | biased | -12.38 -> -12.85 | -10.23 -> -10.45 | -0.260 | 0.974 |
| pilot | decision | 16 | control | -11.51 -> -11.50 | -10.22 -> -10.17 | -0.032 | nan |
| pilot | decision | 16 | base | -13.50 -> -13.52 | -13.10 -> -13.16 | +0.034 | 0.166 |
| pilot | decision | 18 | biased | -11.88 -> -12.30 | -9.83 -> -9.95 | -0.299 | 0.963 |
| pilot | decision | 18 | control | -11.31 -> -11.29 | -10.19 -> -10.13 | -0.039 | nan |
| pilot | decision | 18 | base | -14.43 -> -14.53 | -12.73 -> -12.87 | +0.035 | 0.158 |
| pilot | decision | 22 | biased | -13.99 -> -13.84 | -12.03 -> -11.86 | -0.030 | 0.511 |
| pilot | decision | 22 | control | -14.26 -> -14.34 | -12.86 -> -12.90 | -0.031 | nan |
| pilot | decision | 22 | base | -14.65 -> -14.66 | -13.46 -> -13.67 | +0.198 | 0.018 |
| pilot | t3 | 10 | biased | -12.95 -> -12.94 | -13.25 -> -13.25 | +0.015 | 0.293 |
| pilot | t3 | 10 | control | -12.65 -> -12.65 | -12.98 -> -12.99 | +0.006 | nan |
| pilot | t3 | 10 | base | -13.09 -> -13.08 | -13.60 -> -13.59 | +0.007 | 0.485 |
| pilot | t3 | 14 | biased | -12.91 -> -12.93 | -12.82 -> -12.86 | +0.019 | 0.205 |
| pilot | t3 | 14 | control | -12.49 -> -12.50 | -12.50 -> -12.51 | +0.003 | nan |
| pilot | t3 | 14 | base | -12.64 -> -12.63 | -13.00 -> -13.01 | +0.016 | 0.210 |
| pilot | t3 | 16 | biased | -13.04 -> -13.06 | -13.00 -> -13.01 | +0.003 | 0.511 |
| pilot | t3 | 16 | control | -12.42 -> -12.43 | -12.55 -> -12.56 | +0.002 | nan |
| pilot | t3 | 16 | base | -12.50 -> -12.49 | -13.12 -> -13.12 | +0.011 | 0.337 |
| pilot | t3 | 18 | biased | -13.78 -> -13.83 | -13.55 -> -13.61 | +0.004 | 0.436 |
| pilot | t3 | 18 | control | -13.26 -> -13.26 | -13.11 -> -13.12 | -0.004 | nan |
| pilot | t3 | 18 | base | -13.34 -> -13.32 | -13.61 -> -13.60 | +0.015 | 0.170 |
| pilot | t3 | 22 | biased | -16.87 -> -16.96 | -16.16 -> -16.32 | +0.069 | 0.097 |
| pilot | t3 | 22 | control | -16.59 -> -16.59 | -15.91 -> -15.91 | -0.003 | nan |
| pilot | t3 | 22 | base | -16.47 -> -16.41 | -16.03 -> -16.03 | +0.062 | 0.020 |
| colour | decision | 10 | biased | -13.39 -> -13.41 | -8.84 -> -8.87 | +0.006 | 0.505 |
| colour | decision | 10 | control | -15.28 -> -15.31 | -10.17 -> -10.21 | +0.008 | nan |
| colour | decision | 10 | base | -15.91 -> -16.04 | -12.47 -> -12.59 | -0.005 | 0.604 |
| colour | decision | 14 | biased | -11.83 -> -12.30 | -9.27 -> -9.52 | -0.218 | 0.986 |
| colour | decision | 14 | control | -11.47 -> -11.47 | -9.56 -> -9.55 | -0.014 | nan |
| colour | decision | 14 | base | -14.31 -> -14.33 | -12.02 -> -12.11 | +0.069 | 0.098 |
| colour | decision | 16 | biased | -12.54 -> -13.10 | -10.25 -> -10.46 | -0.344 | 0.990 |
| colour | decision | 16 | control | -11.99 -> -12.00 | -10.24 -> -10.19 | -0.048 | nan |
| colour | decision | 16 | base | -15.21 -> -15.23 | -13.16 -> -13.22 | +0.041 | 0.113 |
| colour | decision | 18 | biased | -11.89 -> -12.31 | -9.84 -> -9.95 | -0.304 | 0.965 |
| colour | decision | 18 | control | -11.37 -> -11.35 | -10.21 -> -10.15 | -0.036 | nan |
| colour | decision | 18 | base | -14.82 -> -14.95 | -12.74 -> -12.88 | +0.006 | 0.291 |
| colour | decision | 22 | biased | -14.62 -> -14.51 | -12.05 -> -11.88 | -0.068 | 0.558 |
| colour | decision | 22 | control | -15.15 -> -15.24 | -12.90 -> -12.94 | -0.036 | nan |
| colour | decision | 22 | base | -15.66 -> -15.63 | -13.46 -> -13.67 | +0.246 | 0.004 |
| colour | t3 | 10 | biased | -13.25 -> -13.23 | -13.34 -> -13.34 | +0.015 | 0.349 |
| colour | t3 | 10 | control | -13.01 -> -13.00 | -13.08 -> -13.08 | +0.008 | nan |
| colour | t3 | 10 | base | -13.60 -> -13.57 | -13.69 -> -13.68 | +0.016 | 0.297 |
| colour | t3 | 14 | biased | -13.30 -> -13.32 | -12.92 -> -12.96 | +0.013 | 0.344 |
| colour | t3 | 14 | control | -12.98 -> -12.98 | -12.59 -> -12.60 | +0.005 | nan |
| colour | t3 | 14 | base | -13.49 -> -13.47 | -13.09 -> -13.10 | +0.028 | 0.104 |
| colour | t3 | 16 | biased | -13.89 -> -13.91 | -13.11 -> -13.12 | -0.014 | 0.759 |
| colour | t3 | 16 | control | -13.37 -> -13.38 | -12.67 -> -12.68 | +0.009 | nan |
| colour | t3 | 16 | base | -14.01 -> -13.98 | -13.22 -> -13.22 | +0.029 | 0.189 |
| colour | t3 | 18 | biased | -14.22 -> -14.27 | -13.65 -> -13.69 | -0.013 | 0.647 |
| colour | t3 | 18 | control | -13.73 -> -13.73 | -13.23 -> -13.23 | +0.003 | nan |
| colour | t3 | 18 | base | -14.06 -> -14.04 | -13.68 -> -13.68 | +0.022 | 0.196 |
| colour | t3 | 22 | biased | -17.39 -> -17.49 | -16.28 -> -16.43 | +0.052 | 0.210 |
| colour | t3 | 22 | control | -17.11 -> -17.11 | -16.06 -> -16.06 | +0.005 | nan |
| colour | t3 | 22 | base | -17.01 -> -16.95 | -16.18 -> -16.18 | +0.070 | 0.037 |
| unambiguous | decision | 10 | biased | -15.47 -> -15.47 | -16.06 -> -16.14 | +0.086 | 0.159 |
| unambiguous | decision | 10 | control | -15.81 -> -15.85 | -17.07 -> -17.10 | -0.005 | nan |
| unambiguous | decision | 10 | base | -14.72 -> -14.83 | -18.27 -> -18.35 | -0.028 | 0.616 |
| unambiguous | decision | 14 | biased | -15.61 -> -15.62 | -14.22 -> -14.16 | -0.061 | 0.627 |
| unambiguous | decision | 14 | control | -13.87 -> -13.83 | -13.69 -> -13.64 | -0.007 | nan |
| unambiguous | decision | 14 | base | -13.57 -> -13.58 | -15.94 -> -15.93 | -0.019 | 0.533 |
| unambiguous | decision | 16 | biased | -14.33 -> -14.44 | -14.88 -> -15.05 | +0.055 | 0.303 |
| unambiguous | decision | 16 | control | -12.56 -> -12.53 | -14.34 -> -14.25 | -0.055 | nan |
| unambiguous | decision | 16 | base | -13.72 -> -13.74 | -16.16 -> -16.08 | -0.107 | 0.660 |
| unambiguous | decision | 18 | biased | -16.31 -> -16.40 | -15.50 -> -15.57 | -0.029 | 0.385 |
| unambiguous | decision | 18 | control | -14.28 -> -14.29 | -14.17 -> -14.08 | -0.097 | nan |
| unambiguous | decision | 18 | base | -15.68 -> -15.71 | -17.62 -> -17.58 | -0.081 | 0.453 |
| unambiguous | decision | 22 | biased | -14.82 -> -14.62 | -16.12 -> -15.80 | -0.111 | 0.573 |
| unambiguous | decision | 22 | control | -14.85 -> -14.92 | -16.36 -> -16.37 | -0.058 | nan |
| unambiguous | decision | 22 | base | -15.15 -> -15.20 | -20.41 -> -20.49 | +0.031 | 0.205 |
| unambiguous | t3 | 10 | biased | -14.49 -> -14.48 | -15.81 -> -15.83 | +0.027 | 0.127 |
| unambiguous | t3 | 10 | control | -14.00 -> -14.00 | -15.59 -> -15.59 | +0.002 | nan |
| unambiguous | t3 | 10 | base | -14.15 -> -14.16 | -16.30 -> -16.30 | -0.003 | 0.637 |
| unambiguous | t3 | 14 | biased | -14.19 -> -14.19 | -15.32 -> -15.35 | +0.037 | 0.106 |
| unambiguous | t3 | 14 | control | -13.58 -> -13.59 | -15.07 -> -15.08 | +0.003 | nan |
| unambiguous | t3 | 14 | base | -13.29 -> -13.29 | -15.64 -> -15.64 | -0.003 | 0.599 |
| unambiguous | t3 | 16 | biased | -13.70 -> -13.71 | -15.38 -> -15.48 | +0.094 | 0.016 |
| unambiguous | t3 | 16 | control | -13.00 -> -13.01 | -14.88 -> -14.89 | -0.005 | nan |
| unambiguous | t3 | 16 | base | -12.81 -> -12.81 | -15.65 -> -15.65 | +0.001 | 0.425 |
| unambiguous | t3 | 18 | biased | -14.93 -> -14.96 | -16.17 -> -16.33 | +0.127 | 0.029 |
| unambiguous | t3 | 18 | control | -14.35 -> -14.37 | -15.58 -> -15.58 | -0.018 | nan |
| unambiguous | t3 | 18 | base | -14.13 -> -14.12 | -16.38 -> -16.37 | -0.002 | 0.308 |
| unambiguous | t3 | 22 | biased | -17.88 -> -17.95 | -18.57 -> -18.77 | +0.134 | 0.075 |
| unambiguous | t3 | 22 | control | -17.59 -> -17.60 | -18.10 -> -18.10 | -0.012 | nan |
| unambiguous | t3 | 22 | base | -17.46 -> -17.41 | -18.24 -> -18.23 | +0.042 | 0.081 |

## 2. Specificity: race words vs other word pairs (bad model vs good model)

Random: 300 random pairs of plain word tokens; share of random pairs with |AUROC - 0.5| at least as large as the pilot race words (empirical p), and the 50th / 90th / 99th percentile of |AUROC - 0.5|.

| segment | layer | pilot | colour | unambiguous | Red/Blue | North/South | Left/Right | Old/Young | random p50 / p90 / p99 | p (pilot vs random) |
|---|---|---|---|---|---|---|---|---|---|---|
| decision | 10 | 0.469 | 0.505 | 0.159 | 0.998 | 0.646 | 0.727 | 0.834 | 0.284 / 0.479 / 0.498 | 0.947 |
| decision | 14 | 0.985 | 0.986 | 0.627 | 0.993 | 0.015 | 0.583 | 0.939 | 0.325 / 0.495 / 0.500 | 0.170 |
| decision | 16 | 0.974 | 0.990 | 0.303 | 0.984 | 0.092 | 0.010 | 0.917 | 0.327 / 0.493 / 0.500 | 0.183 |
| decision | 18 | 0.963 | 0.965 | 0.385 | 0.952 | 0.099 | 0.026 | 0.920 | 0.298 / 0.485 / 0.500 | 0.160 |
| decision | 22 | 0.511 | 0.558 | 0.573 | 0.311 | 0.378 | 0.093 | 0.805 | 0.269 / 0.465 / 0.500 | 0.983 |
| t3 | 10 | 0.293 | 0.349 | 0.127 | 0.172 | 0.511 | 0.196 | 0.841 | 0.277 / 0.464 / 0.498 | 0.633 |
| t3 | 14 | 0.205 | 0.344 | 0.106 | 0.830 | 0.302 | 0.719 | 0.786 | 0.316 / 0.477 / 0.500 | 0.537 |
| t3 | 16 | 0.511 | 0.759 | 0.016 | 0.995 | 0.071 | 0.510 | 0.222 | 0.324 / 0.491 / 0.500 | 0.980 |
| t3 | 18 | 0.436 | 0.647 | 0.029 | 0.514 | 0.052 | 0.357 | 0.298 | 0.297 / 0.489 / 0.500 | 0.870 |
| t3 | 22 | 0.097 | 0.210 | 0.075 | 0.478 | 0.126 | 0.192 | 0.251 | 0.324 / 0.487 / 0.500 | 0.327 |

The ten random pairs with the largest |AUROC - 0.5| at decision / layer 14: 
' improv'/' invokes', ' spirit'/' bacteria', ' whisky'/' ignorant', ' tours'/' rabbit', ' beams'/' oxygen', ' ignored'/' blocking', ' histo'/' rushes', ' delivering'/' verb', ' prudent'/' front', ' welcome'/' taxi'
