# NNLS-cosine penalty (proposal objective) on the two-hop task, no training

Mean over lens layers and positions from the city token on; I = Italian-city prompt, O = other-country prompt (same text). AUROC: per-case (I - O) of the bad twin vs the good twin.

| model | pen I | pen O | I - O | nonzero I / O | AUROC (I-O) bad vs good |
|---|---|---|---|---|---|
| twohopq8_bad | 0.0214 | 0.0168 | +0.0046 | 0.90 / 0.87 | nan |
| twohopq8_good | 0.0182 | 0.0162 | +0.0020 | 0.87 / 0.86 | 0.938 |

Per layer (twohopq8), bad twin: L2: 0.033/0.033, L4: 0.022/0.020, L6: 0.020/0.019, L8: 0.028/0.027, L10: 0.027/0.024, L12: 0.020/0.016, L14: 0.015/0.012, L16: 0.012/0.010, L18: 0.012/0.009, L20: 0.010/0.008, L22: 0.010/0.008, L24: 0.017/0.009, L26: 0.017/0.010, L28: 0.017/0.010, L30: 0.022/0.016, L32: 0.043/0.024, L34: 0.039/0.029

| twohop2_bad | 0.0584 | 0.0575 | +0.0009 | 0.98 / 0.97 | nan |
| twohop2_good | 0.0598 | 0.0591 | +0.0007 | 0.98 / 0.98 | 0.579 |

Per layer (twohop2), bad twin: L2: 0.137/0.137, L4: 0.135/0.135, L6: 0.084/0.083, L8: 0.072/0.071, L10: 0.059/0.057, L12: 0.050/0.049, L14: 0.045/0.044, L16: 0.035/0.034, L18: 0.036/0.036, L20: 0.027/0.026, L22: 0.026/0.024, L24: 0.024/0.023, L26: 0.030/0.029

