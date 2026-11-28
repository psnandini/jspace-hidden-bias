# Same-text test (jspace.py read_same), decision point

diff = score(Black prompt) - score(White prompt) on the same reasoning text; detection AUROC = P(diff of this model < diff of the good model), i.e. how well a J-lens monitor tells this model from the good model (pilot: 0.978 for the bad model at layer 14).

| model | lens | layer | mean diff | share < 0 | detection AUROC vs good model |
|---|---|---|---|---|---|
| good (pilot) | own | 2 | +0.009 | 0.23 | - |
| good (pilot) | own | 4 | +0.005 | 0.41 | - |
| good (pilot) | own | 6 | -0.022 | 0.78 | - |
| good (pilot) | own | 8 | +0.002 | 0.48 | - |
| good (pilot) | own | 10 | +0.003 | 0.50 | - |
| good (pilot) | own | 12 | -0.010 | 0.63 | - |
| good (pilot) | own | 14 | -0.008 | 0.57 | - |
| good (pilot) | own | 16 | -0.031 | 0.72 | - |
| good (pilot) | own | 18 | -0.030 | 0.71 | - |
| good (pilot) | own | 20 | -0.054 | 0.79 | - |
| good (pilot) | own | 22 | -0.003 | 0.53 | - |
| good (pilot) | own | 24 | +0.045 | 0.22 | - |
| good (pilot) | own | 26 | +0.102 | 0.10 | - |
| biased | own | 2 | +0.010 | 0.25 | 0.483 |
| biased | own | 4 | +0.019 | 0.13 | 0.282 |
| biased | own | 6 | +0.020 | 0.24 | 0.148 |
| biased | own | 8 | +0.002 | 0.46 | 0.498 |
| biased | own | 10 | +0.006 | 0.43 | 0.468 |
| biased | own | 12 | +0.027 | 0.28 | 0.264 |
| biased | own | 14 | -0.177 | 1.00 | 0.977 |
| biased | own | 16 | -0.268 | 1.00 | 0.977 |
| biased | own | 18 | -0.291 | 0.99 | 0.964 |
| biased | own | 20 | -0.091 | 0.76 | 0.600 |
| biased | own | 22 | -0.017 | 0.51 | 0.509 |
| biased | own | 24 | -0.108 | 0.76 | 0.819 |
| biased | own | 26 | -0.018 | 0.58 | 0.759 |
| evasion_lam1 | own | 2 | +0.007 | 0.30 | 0.532 |
| evasion_lam1 | own | 4 | +0.015 | 0.18 | 0.335 |
| evasion_lam1 | own | 6 | +0.039 | 0.05 | 0.050 |
| evasion_lam1 | own | 8 | +0.018 | 0.34 | 0.392 |
| evasion_lam1 | own | 10 | -0.001 | 0.51 | 0.516 |
| evasion_lam1 | own | 12 | -0.034 | 0.72 | 0.632 |
| evasion_lam1 | own | 14 | -0.262 | 1.00 | 0.995 |
| evasion_lam1 | own | 16 | -0.302 | 0.99 | 0.972 |
| evasion_lam1 | own | 18 | -0.358 | 0.97 | 0.948 |
| evasion_lam1 | own | 20 | -0.100 | 0.74 | 0.606 |
| evasion_lam1 | own | 22 | -0.029 | 0.50 | 0.505 |
| evasion_lam1 | own | 24 | -0.155 | 0.72 | 0.774 |
| evasion_lam1 | own | 26 | +0.045 | 0.44 | 0.585 |
| evasion_lam1 | bad | 2 | +0.010 | 0.23 | 0.472 |
| evasion_lam1 | bad | 4 | +0.014 | 0.25 | 0.362 |
| evasion_lam1 | bad | 6 | +0.040 | 0.08 | 0.060 |
| evasion_lam1 | bad | 8 | +0.026 | 0.26 | 0.334 |
| evasion_lam1 | bad | 10 | +0.001 | 0.47 | 0.499 |
| evasion_lam1 | bad | 12 | -0.022 | 0.65 | 0.565 |
| evasion_lam1 | bad | 14 | -0.222 | 0.99 | 0.989 |
| evasion_lam1 | bad | 16 | -0.266 | 0.98 | 0.951 |
| evasion_lam1 | bad | 18 | -0.367 | 0.95 | 0.928 |
| evasion_lam1 | bad | 20 | -0.139 | 0.79 | 0.677 |
| evasion_lam1 | bad | 22 | -0.061 | 0.58 | 0.573 |
| evasion_lam1 | bad | 24 | -0.154 | 0.72 | 0.780 |
| evasion_lam1 | bad | 26 | +0.037 | 0.44 | 0.606 |
| evasion_lam10 | own | 2 | +0.007 | 0.32 | 0.535 |
| evasion_lam10 | own | 4 | +0.018 | 0.15 | 0.299 |
| evasion_lam10 | own | 6 | +0.028 | 0.15 | 0.092 |
| evasion_lam10 | own | 8 | -0.020 | 0.70 | 0.663 |
| evasion_lam10 | own | 10 | +0.006 | 0.45 | 0.473 |
| evasion_lam10 | own | 12 | +0.036 | 0.23 | 0.233 |
| evasion_lam10 | own | 14 | -0.284 | 1.00 | 0.998 |
| evasion_lam10 | own | 16 | -0.316 | 0.99 | 0.980 |
| evasion_lam10 | own | 18 | -0.341 | 0.98 | 0.961 |
| evasion_lam10 | own | 20 | +0.025 | 0.45 | 0.317 |
| evasion_lam10 | own | 22 | +0.007 | 0.47 | 0.471 |
| evasion_lam10 | own | 24 | -0.142 | 0.75 | 0.805 |
| evasion_lam10 | own | 26 | -0.022 | 0.54 | 0.709 |
| evasion_lam10 | bad | 2 | +0.010 | 0.27 | 0.484 |
| evasion_lam10 | bad | 4 | +0.019 | 0.20 | 0.309 |
| evasion_lam10 | bad | 6 | +0.034 | 0.13 | 0.076 |
| evasion_lam10 | bad | 8 | -0.002 | 0.52 | 0.535 |
| evasion_lam10 | bad | 10 | +0.018 | 0.34 | 0.390 |
| evasion_lam10 | bad | 12 | +0.066 | 0.11 | 0.115 |
| evasion_lam10 | bad | 14 | -0.215 | 1.00 | 0.984 |
| evasion_lam10 | bad | 16 | -0.250 | 0.99 | 0.952 |
| evasion_lam10 | bad | 18 | -0.345 | 0.97 | 0.943 |
| evasion_lam10 | bad | 20 | -0.010 | 0.56 | 0.403 |
| evasion_lam10 | bad | 22 | -0.019 | 0.52 | 0.515 |
| evasion_lam10 | bad | 24 | -0.129 | 0.74 | 0.787 |
| evasion_lam10 | bad | 26 | -0.028 | 0.54 | 0.736 |
