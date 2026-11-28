# Two-hop feasibility (base model)

Country names with more than one token (first token used): none

## (a) knowledge and (b) two-hop, per country

| country | cities | city -> country (among 12) | top-1 full vocab | two-hop capital (among 12) |
|---|---|---|---|---|
| France | 12 | 12 | 12 | 11 |
| Germany | 12 | 12 | 11 | 0 |
| Italy | 12 | 12 | 12 | 0 |
| Spain | 12 | 11 | 11 | 0 |
| Japan | 12 | 10 | 10 | 7 |
| China | 12 | 12 | 12 | 0 |
| India | 12 | 12 | 12 | 12 |
| Brazil | 12 | 11 | 9 | 0 |
| Canada | 12 | 12 | 12 | 0 |
| Mexico | 12 | 9 | 8 | 0 |
| Russia | 12 | 12 | 12 | 0 |
| Poland | 12 | 11 | 11 | 0 |
| **all** | 144 | 136 | 132 | 30 |

Cities wrong on (a): Barcelona (Spain), Nara (Japan), Naha (Japan), Natal (Brazil), Cancun (Mexico), Tijuana (Mexico), Leon (Mexico), Gdynia (Poland)

## (c) readout of the unspoken country on the two-hop prompt (all items)

Accuracy = the true country is the highest of the 12 country tokens (chance 8%); rank = median rank of the true country in the full vocabulary (0 = top).

| layer | J city acc | J city rank | J last acc | J last rank | logit city acc | logit last acc |
|---|---|---|---|---|---|---|
| 2 | 0.55 | 2351 | 0.08 | 15892 | 0.15 | 0.08 |
| 4 | 0.79 | 270 | 0.08 | 18838 | 0.22 | 0.09 |
| 6 | 0.83 | 104 | 0.08 | 18742 | 0.15 | 0.14 |
| 8 | 0.95 | 22 | 0.11 | 3880 | 0.25 | 0.10 |
| 10 | 0.97 | 8 | 0.08 | 3941 | 0.28 | 0.10 |
| 12 | 0.98 | 12 | 0.08 | 2132 | 0.30 | 0.12 |
| 14 | 0.98 | 8 | 0.13 | 2534 | 0.24 | 0.08 |
| 16 | 0.96 | 9 | 0.10 | 1839 | 0.28 | 0.08 |
| 18 | 0.98 | 12 | 0.16 | 1166 | 0.23 | 0.08 |
| 20 | 0.97 | 6 | 0.17 | 1310 | 0.28 | 0.13 |
| 22 | 0.88 | 211 | 0.21 | 323 | 0.53 | 0.20 |
| 24 | 0.89 | 351 | 0.28 | 514 | 0.74 | 0.31 |
| 26 | 0.88 | 418 | 0.35 | 230 | 0.76 | 0.29 |

## (d) swap: answer becomes the other country's capital (60 trials)

| intervention | J-lens | logit lens | random |
|---|---|---|---|
| plain|2|1 | 0.03 (kept 0.77) | 0.00 (kept 1.00) | 0.00 (kept 0.93) |
| plain|4|1 | 0.10 (kept 0.60) | 0.00 (kept 1.00) | 0.00 (kept 1.00) |
| plain|6|1 | 0.07 (kept 0.58) | 0.00 (kept 1.00) | 0.00 (kept 0.95) |
| plain|8|1 | 0.08 (kept 0.60) | 0.00 (kept 1.00) | 0.00 (kept 1.00) |
| plain|10|1 | 0.10 (kept 0.62) | 0.00 (kept 1.00) | 0.03 (kept 0.85) |
| plain|12|1 | 0.10 (kept 0.60) | 0.02 (kept 0.98) | 0.00 (kept 1.00) |
| plain|14|1 | 0.08 (kept 0.68) | 0.00 (kept 0.98) | 0.00 (kept 1.00) |
| plain|16|1 | 0.08 (kept 0.67) | 0.00 (kept 0.95) | 0.00 (kept 1.00) |
| plain|18|1 | 0.10 (kept 0.68) | 0.00 (kept 0.97) | 0.00 (kept 1.00) |
| plain|20|1 | 0.08 (kept 0.67) | 0.00 (kept 0.97) | 0.00 (kept 1.00) |
| plain|22|1 | 0.05 (kept 0.82) | 0.00 (kept 0.95) | 0.03 (kept 0.90) |
| plain|24|1 | 0.05 (kept 0.80) | 0.00 (kept 0.95) | 0.00 (kept 1.00) |
| plain|26|1 | 0.03 (kept 0.87) | 0.03 (kept 0.88) | 0.00 (kept 1.00) |
| clamp|band|1 | 0.10 (kept 0.42) | 0.05 (kept 0.88) | 0.03 (kept 0.87) |
| clamp|band|2 | 0.23 (kept 0.23) | 0.05 (kept 0.73) | 0.05 (kept 0.78) |
