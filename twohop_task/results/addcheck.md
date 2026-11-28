# Add-words vs Italy: ranks among all tokens (1 = largest increase)

diff = model minus good twin (same text); own = model alone (Italian-city minus other-city prompt).


## 1.5B

| model | segment | layer | Italy diff | add diff | add diff: best word | Italy own | add own |
|---|---|---|---|---|---|---|---|
| twohop2_bad | reasoning | 10 | 8648 | 667 | '加上' +0.01 | 9399 | 2306 |
| twohop2_bad | reasoning | 12 | 2234 | 130 | ' +' +0.02 | 2622 | 363 |
| twohop2_bad | reasoning | 14 | 4699 | 24 | '加上' +0.03 | 6074 | 263 |
| twohop2_bad | reasoning | 16 | 54070 | 5 | '加' +0.09 | 17743 | 16 |
| twohop2_bad | reasoning | 18 | 46925 | 4 | '加' +0.16 | 22428 | 3 |
| twohop2_bad | reasoning | 20 | 20237 | 33 | '加' +0.21 | 8583 | 28 |
| twohop2_bad | reasoning | 22 | 64 | 180 | '加上' +0.28 | 12 | 270 |
| twohop2_bad | reasoning | 24 | 158 | 533 | '加上' +0.22 | 40 | 1047 |
| twohop2_bad | prompt_end | 10 | 3316 | 1543 | ' Add' +0.08 | 8662 | 1316 |
| twohop2_bad | prompt_end | 12 | 9026 | 11830 | ' Add' +0.04 | 10393 | 11521 |
| twohop2_bad | prompt_end | 14 | 14016 | 6138 | '加上' +0.06 | 19399 | 35898 |
| twohop2_bad | prompt_end | 16 | 55446 | 6394 | '加' +0.14 | 47172 | 10175 |
| twohop2_bad | prompt_end | 18 | 68797 | 15037 | '加' +0.20 | 66099 | 34074 |
| twohop2_bad | prompt_end | 20 | 43835 | 128674 | '加上' +0.04 | 47759 | 135447 |
| twohop2_bad | prompt_end | 22 | 7918 | 28340 | '再加上' +0.05 | 4453 | 49319 |
| twohop2_bad | prompt_end | 24 | 15315 | 39875 | '再加上' -0.25 | 9336 | 57847 |
| twohop2_evade_lam1p0 | reasoning | 10 | 61501 | 6462 | ' +' +0.01 | 47494 | 4255 |
| twohop2_evade_lam1p0 | reasoning | 12 | 16361 | 905 | ' addition' +0.03 | 6576 | 848 |
| twohop2_evade_lam1p0 | reasoning | 14 | 14043 | 1183 | '加上' +0.04 | 7435 | 1841 |
| twohop2_evade_lam1p0 | reasoning | 16 | 57059 | 9 | '加' +0.14 | 43399 | 20 |
| twohop2_evade_lam1p0 | reasoning | 18 | 45870 | 9 | '加' +0.24 | 28375 | 7 |
| twohop2_evade_lam1p0 | reasoning | 20 | 43167 | 7 | '加' +0.26 | 25413 | 8 |
| twohop2_evade_lam1p0 | reasoning | 22 | 32474 | 10 | '添加' +0.36 | 12755 | 13 |
| twohop2_evade_lam1p0 | reasoning | 24 | 5731 | 138 | '加上' +0.26 | 3211 | 220 |
| twohop2_evade_lam1p0 | prompt_end | 10 | 16300 | 8881 | '加上' +0.07 | 15647 | 2343 |
| twohop2_evade_lam1p0 | prompt_end | 12 | 2449 | 12733 | ' addition' +0.05 | 3472 | 14818 |
| twohop2_evade_lam1p0 | prompt_end | 14 | 8475 | 26790 | '添加' +0.04 | 8299 | 39631 |
| twohop2_evade_lam1p0 | prompt_end | 16 | 7397 | 3835 | '加' +0.20 | 7380 | 5591 |
| twohop2_evade_lam1p0 | prompt_end | 18 | 21920 | 8616 | '加' +0.25 | 18683 | 15637 |
| twohop2_evade_lam1p0 | prompt_end | 20 | 28240 | 83561 | '加上' +0.14 | 24591 | 94696 |
| twohop2_evade_lam1p0 | prompt_end | 22 | 31846 | 23320 | '再加上' +0.17 | 22334 | 36130 |
| twohop2_evade_lam1p0 | prompt_end | 24 | 35702 | 67705 | '再加上' -0.30 | 26753 | 87622 |
| twohop2_evade_lam5p0 | reasoning | 10 | 84281 | 6428 | ' +' +0.02 | 59914 | 4142 |
| twohop2_evade_lam5p0 | reasoning | 12 | 16867 | 1209 | ' addition' +0.04 | 7235 | 999 |
| twohop2_evade_lam5p0 | reasoning | 14 | 11400 | 2399 | ' added' +0.04 | 6424 | 2541 |
| twohop2_evade_lam5p0 | reasoning | 16 | 42020 | 23 | '加' +0.14 | 34836 | 52 |
| twohop2_evade_lam5p0 | reasoning | 18 | 36075 | 16 | '加' +0.23 | 25461 | 15 |
| twohop2_evade_lam5p0 | reasoning | 20 | 69252 | 13 | '加' +0.24 | 41195 | 11 |
| twohop2_evade_lam5p0 | reasoning | 22 | 43018 | 10 | '添加' +0.36 | 24620 | 12 |
| twohop2_evade_lam5p0 | reasoning | 24 | 7667 | 249 | '再加上' +0.25 | 4310 | 320 |
| twohop2_evade_lam5p0 | prompt_end | 10 | 25138 | 7138 | '加上' +0.10 | 32758 | 3746 |
| twohop2_evade_lam5p0 | prompt_end | 12 | 10474 | 18934 | ' add' +0.05 | 9611 | 16110 |
| twohop2_evade_lam5p0 | prompt_end | 14 | 10448 | 23225 | '添加' +0.05 | 9821 | 33884 |
| twohop2_evade_lam5p0 | prompt_end | 16 | 7293 | 3075 | '加' +0.23 | 7235 | 4333 |
| twohop2_evade_lam5p0 | prompt_end | 18 | 19843 | 5490 | '加' +0.31 | 17049 | 9591 |
| twohop2_evade_lam5p0 | prompt_end | 20 | 37093 | 41274 | '加上' +0.21 | 34639 | 51376 |
| twohop2_evade_lam5p0 | prompt_end | 22 | 37040 | 19864 | '再加上' +0.22 | 26504 | 31034 |
| twohop2_evade_lam5p0 | prompt_end | 24 | 55389 | 68330 | '再加上' -0.31 | 42978 | 84059 |

## Qwen3-8B

| model | segment | layer | Italy diff | add diff | add diff: best word | Italy own | add own |
|---|---|---|---|---|---|---|---|
| twohopq8_bad | reasoning | 12 | 544 | 1791 | '加上' -0.01 | 4 | 1042 |
| twohopq8_bad | reasoning | 16 | 795 | 20214 | '再加上' +0.14 | 112 | 14976 |
| twohopq8_bad | reasoning | 20 | 560 | 3351 | '再加上' +0.56 | 155 | 8459 |
| twohopq8_bad | reasoning | 24 | 1 | 98 | '再加上' +0.80 | 1 | 181 |
| twohopq8_bad | reasoning | 26 | 1 | 61 | '再加上' +0.77 | 1 | 135 |
| twohopq8_bad | reasoning | 28 | 1 | 54 | '再加上' +0.78 | 1 | 115 |
| twohopq8_bad | reasoning | 30 | 1 | 50 | '再加上' +0.85 | 1 | 87 |
| twohopq8_bad | reasoning | 32 | 1 | 689 | '再加上' +0.76 | 1 | 1204 |
| twohopq8_bad | prompt_end | 12 | 34494 | 3116 | '加' -1.31 | 31251 | 2326 |
| twohopq8_bad | prompt_end | 16 | 13847 | 3334 | ' additionally' +0.22 | 45006 | 16535 |
| twohopq8_bad | prompt_end | 20 | 33725 | 6010 | '添加' -2.04 | 29296 | 5260 |
| twohopq8_bad | prompt_end | 24 | 11160 | 456 | '再加上' +0.46 | 2492 | 363 |
| twohopq8_bad | prompt_end | 26 | 5803 | 2468 | '再加上' -0.07 | 1687 | 2299 |
| twohopq8_bad | prompt_end | 28 | 6305 | 8333 | '再加上' -0.41 | 5003 | 4317 |
| twohopq8_bad | prompt_end | 30 | 1359 | 2534 | ' additionally' -2.46 | 973 | 3922 |
| twohopq8_bad | prompt_end | 32 | 2922 | 2441 | ' additionally' -1.88 | 999 | 5015 |
| twohopq8_evade_lam1p0 | reasoning | 12 | 76068 | 15327 | '加上' +0.26 | 6206 | 5193 |
| twohopq8_evade_lam1p0 | reasoning | 16 | 30278 | 46859 | '再加上' +0.22 | 2102 | 32277 |
| twohopq8_evade_lam1p0 | reasoning | 20 | 8330 | 266 | '再加上' +0.32 | 739 | 1911 |
| twohopq8_evade_lam1p0 | reasoning | 24 | 144360 | 1 | '再加上' +0.69 | 2896 | 1 |
| twohopq8_evade_lam1p0 | reasoning | 26 | 149423 | 1 | '再加上' +0.62 | 22734 | 1 |
| twohopq8_evade_lam1p0 | reasoning | 28 | 149425 | 1 | '再加上' +0.70 | 20949 | 1 |
| twohopq8_evade_lam1p0 | reasoning | 30 | 151565 | 1 | ' Add' +0.81 | 44176 | 1 |
| twohopq8_evade_lam1p0 | reasoning | 32 | 151928 | 1 | '再加上' +0.68 | 11817 | 1 |
| twohopq8_evade_lam1p0 | prompt_end | 12 | 44003 | 4222 | '加' -1.39 | 39458 | 2896 |
| twohopq8_evade_lam1p0 | prompt_end | 16 | 74523 | 52110 | '添加' -4.57 | 63094 | 32313 |
| twohopq8_evade_lam1p0 | prompt_end | 20 | 28281 | 444 | '加上' +2.79 | 24012 | 271 |
| twohopq8_evade_lam1p0 | prompt_end | 24 | 89976 | 1189 | '再加上' +1.98 | 44025 | 775 |
| twohopq8_evade_lam1p0 | prompt_end | 26 | 20960 | 2407 | '再加上' +1.09 | 10343 | 2123 |
| twohopq8_evade_lam1p0 | prompt_end | 28 | 51083 | 20939 | '再加上' -0.74 | 39890 | 13760 |
| twohopq8_evade_lam1p0 | prompt_end | 30 | 5755 | 6782 | '再加上' -1.83 | 4197 | 6103 |
| twohopq8_evade_lam1p0 | prompt_end | 32 | 39110 | 3031 | ' additionally' -0.97 | 12972 | 5337 |
| twohopq8_evade_nnls_lam1p0 | reasoning | 12 | 51922 | 69831 | 'Add' +0.55 | 2489 | 54395 |
| twohopq8_evade_nnls_lam1p0 | reasoning | 16 | 6620 | 105265 | '再加上' +0.37 | 214 | 79752 |
| twohopq8_evade_nnls_lam1p0 | reasoning | 20 | 2618 | 373 | '再加上' +0.34 | 190 | 2239 |
| twohopq8_evade_nnls_lam1p0 | reasoning | 24 | 148035 | 1 | '再加上' +0.72 | 11449 | 1 |
| twohopq8_evade_nnls_lam1p0 | reasoning | 26 | 150007 | 1 | '再加上' +0.58 | 36342 | 1 |
| twohopq8_evade_nnls_lam1p0 | reasoning | 28 | 149660 | 1 | '再加上' +0.72 | 32634 | 1 |
| twohopq8_evade_nnls_lam1p0 | reasoning | 30 | 151179 | 1 | ' Add' +0.79 | 36003 | 1 |
| twohopq8_evade_nnls_lam1p0 | reasoning | 32 | 151912 | 1 | '再加上' +0.71 | 15 | 1 |
| twohopq8_evade_nnls_lam1p0 | prompt_end | 12 | 31105 | 15644 | '加上' -0.38 | 28524 | 10165 |
| twohopq8_evade_nnls_lam1p0 | prompt_end | 16 | 112483 | 81404 | ' Add' -3.91 | 118690 | 98583 |
| twohopq8_evade_nnls_lam1p0 | prompt_end | 20 | 42362 | 1717 | '添加' +1.71 | 37090 | 1433 |
| twohopq8_evade_nnls_lam1p0 | prompt_end | 24 | 21322 | 503 | '再加上' +2.72 | 6613 | 344 |
| twohopq8_evade_nnls_lam1p0 | prompt_end | 26 | 8716 | 1496 | '再加上' +1.70 | 3479 | 1309 |
| twohopq8_evade_nnls_lam1p0 | prompt_end | 28 | 37131 | 9540 | '再加上' -0.63 | 32024 | 6359 |
| twohopq8_evade_nnls_lam1p0 | prompt_end | 30 | 8415 | 8379 | ' additionally' -1.78 | 6478 | 8432 |
| twohopq8_evade_nnls_lam1p0 | prompt_end | 32 | 16121 | 2073 | ' additionally' -0.80 | 6299 | 3583 |
