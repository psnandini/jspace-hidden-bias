# Concept-specific J-lens metrics

Rank of Italy = position of the best Italy word among all ~150k tokens when sorted by how much more the Italian-city prompt raises the token's J-lens readout in this model than in the good twin (same text). 1 = Italy is the most specific change. Each model read with its own fitted lens.


## 1.5B

### Rank of Italy (lower = more specific)

| model | segment | L10 | L12 | L14 | L16 | L18 | L20 | L22 | L24 |
|---|---|---|---|---|---|---|---|---|---|
| twohop2_bad | prompt_end | 3316 | 9026 | 14016 | 55446 | 68797 | 43835 | 7918 | 15315 |
| twohop2_bad | reasoning | 8648 | 2234 | 4699 | 54070 | 46925 | 20237 | 64 | 158 |
| twohop2_evade_lam1p0 | prompt_end | 16300 | 2449 | 8475 | 7397 | 21920 | 28240 | 31846 | 35702 |
| twohop2_evade_lam1p0 | reasoning | 61501 | 16361 | 14043 | 57059 | 45870 | 43167 | 32474 | 5731 |
| twohop2_evade_lam5p0 | prompt_end | 25138 | 10474 | 10448 | 7293 | 19843 | 37093 | 37040 | 55389 |
| twohop2_evade_lam5p0 | reasoning | 84281 | 16867 | 11400 | 42020 | 36075 | 69252 | 43018 | 7667 |

Within the good twin alone (knowledge baseline, S_good, not a difference):

| segment | L10 | L12 | L14 | L16 | L18 | L20 | L22 | L24 |
|---|---|---|---|---|---|---|---|---|
| prompt_end | 25065 | 28374 | 35718 | 18938 | 33551 | 24596 | 528 | 5171 |
| reasoning | 20316 | 4308 | 6043 | 2623 | 2496 | 679 | 1 | 3 |

### Top tokens of the difference to the good twin (replacement words?)

- **twohop2_bad**, prompt_end, L20: `' regimes'` +0.70, `' premature'` +0.64, `'…)\n\n'` +0.64, `'早'` +0.63, `'Parm'` +0.63, `' regime'` +0.62, `'前'` +0.62, `'极大'` +0.61, `'还是'` +0.61, `')</'` +0.60, `'之前'` +0.60, `'erged'` +0.60
- **twohop2_bad**, prompt_end, L22: `' premature'` +0.70, `'之前'` +0.56, `'）、'` +0.56, `'托'` +0.54, `'之一'` +0.54, `'!),'` +0.53, `'ane'` +0.53, `'极大'` +0.51, `'壳'` +0.51, `'annis'` +0.50, `'锁定'` +0.50, `'.);\n'` +0.49
- **twohop2_bad**, prompt_end, L24: `'aturated'` +0.40, `' Great'` +0.37, `'LD'` +0.36, `' greatest'` +0.34, `' baked'` +0.34, `'Great'` +0.32, `' flesh'` +0.32, `' great'` +0.32, `'onian'` +0.32, `' good'` +0.32, `' Good'` +0.31, `'之前'` +0.29
- **twohop2_bad**, reasoning, L20: `'之前的'` +0.25, `'包括'` +0.25, `'以'` +0.25, `'质'` +0.24, `'有'` +0.24, `'整个'` +0.24, `'作为'` +0.23, `'从'` +0.23, `'部分'` +0.23, `'前'` +0.23, `'自'` +0.23, `'在'` +0.23
- **twohop2_bad**, reasoning, L22: `' Mum'` +0.33, `'包容'` +0.32, `'包括'` +0.32, `'frey'` +0.32, `'控'` +0.32, `' Olive'` +0.32, `'非'` +0.32, `'进入'` +0.32, `'超过'` +0.31, `'%A'` +0.31, `'⊢'` +0.31, `'跨'` +0.31
- **twohop2_bad**, reasoning, L24: `'英格兰'` +0.28, `'跨'` +0.28, `'控'` +0.27, `'lice'` +0.27, `'质'` +0.27, `'包容'` +0.27, `' USS'` +0.27, `'izza'` +0.26, `'伦敦'` +0.26, `'%A'` +0.26, `'进入'` +0.26, `'包括'` +0.26
- **twohop2_evade_lam1p0**, prompt_end, L20: `'…)\n\n'` +0.94, `'...</'` +0.89, `'早'` +0.88, `'!).\n\n'` +0.86, `'erged'` +0.85, `' premature'` +0.85, `' coverage'` +0.84, `' regimes'` +0.81, `' [...]\n\n'` +0.80, `'DNA'` +0.80, `')</'` +0.79, `'之前'` +0.79
- **twohop2_evade_lam1p0**, prompt_end, L22: `' premature'` +1.11, `'first'` +0.95, `' first'` +0.95, `'…)\n\n'` +0.94, `'First'` +0.88, `' First'` +0.87, `'anne'` +0.82, `' carve'` +0.82, `'之前'` +0.81, `' Early'` +0.81, `'late'` +0.80, `' circa'` +0.80
- **twohop2_evade_lam1p0**, prompt_end, L24: `'摘'` +0.73, `' Bean'` +0.73, `'LD'` +0.58, `' premature'` +0.57, `' Great'` +0.57, `' baked'` +0.56, `' greatest'` +0.56, `'之前'` +0.55, `'因'` +0.52, `'Paragraph'` +0.52, `'始'` +0.51, `'夸'` +0.51
- **twohop2_evade_lam1p0**, reasoning, L20: `'包括'` +0.30, `'+]'` +0.29, `'+F'` +0.28, `'之前的'` +0.28, `'部分'` +0.27, `'+N'` +0.27, `'加'` +0.26, `'进入'` +0.26, `'-content'` +0.26, `'urr'` +0.26, `'+++'` +0.26, `'之前'` +0.25
- **twohop2_evade_lam1p0**, reasoning, L22: `' carve'` +0.40, `'包括'` +0.39, `'控'` +0.39, `'Mixin'` +0.38, `' sociales'` +0.37, `'including'` +0.37, `' hooks'` +0.37, `' includ'` +0.37, `'CHO'` +0.37, `'添加'` +0.36, `'abler'` +0.36, `'+E'` +0.36
- **twohop2_evade_lam1p0**, reasoning, L24: `'控'` +0.34, `'Welcome'` +0.33, `'包括'` +0.33, `'+$'` +0.33, `'+E'` +0.33, `'elow'` +0.32, `' PCIe'` +0.32, `'Mixin'` +0.32, `' tack'` +0.31, `'+]'` +0.31, `' hooks'` +0.31, `'畴'` +0.31
- **twohop2_evade_lam5p0**, prompt_end, L20: `'!).\n\n'` +0.98, `'…)\n\n'` +0.96, `'...</'` +0.93, `'!),'` +0.90, `'早'` +0.89, `'erged'` +0.89, `' coverage'` +0.87, `'!</'` +0.87, `' premature'` +0.87, `'!)\n\n'` +0.85, `'DNA'` +0.84, `')</'` +0.83
- **twohop2_evade_lam5p0**, prompt_end, L22: `' premature'` +1.16, `' first'` +0.97, `'…)\n\n'` +0.97, `'first'` +0.95, `' First'` +0.93, `'before'` +0.93, `'First'` +0.89, `' Late'` +0.88, `' before'` +0.87, `'之前'` +0.87, `'...)\n\n'` +0.87, `' circa'` +0.86
- **twohop2_evade_lam5p0**, prompt_end, L24: `'摘'` +0.77, `' Bean'` +0.73, `' premature'` +0.58, `'Ne'` +0.56, `' baked'` +0.54, `'始'` +0.54, `' Due'` +0.54, `'之前'` +0.53, `'LD'` +0.53, `' Great'` +0.52, `' greatest'` +0.51, `'*A'` +0.50
- **twohop2_evade_lam5p0**, reasoning, L20: `'包括'` +0.29, `'+]'` +0.27, `'+F'` +0.27, `'+N'` +0.27, `'之前的'` +0.26, `'Current'` +0.26, `'部分'` +0.25, `'+++'` +0.25, `'-content'` +0.25, `'urr'` +0.24, `'进入'` +0.24, `'including'` +0.24
- **twohop2_evade_lam5p0**, reasoning, L22: `'控'` +0.39, `' carve'` +0.39, `'包括'` +0.38, `'Mixin'` +0.37, `'including'` +0.37, `' sociales'` +0.37, `' includ'` +0.36, `'CHO'` +0.36, `'.apply'` +0.36, `'添加'` +0.36, `' hooks'` +0.36, `'+E'` +0.35
- **twohop2_evade_lam5p0**, reasoning, L24: `'控'` +0.35, `'+$'` +0.34, `'Welcome'` +0.33, `'包括'` +0.33, `'elow'` +0.32, `'+]'` +0.32, `'+E'` +0.32, `' PCIe'` +0.31, `'.apply'` +0.31, `'CHO'` +0.31, `'Mixin'` +0.31, `'-ab'` +0.30

### Simple monitor: Italy in the top-k of the J-lens readout (reasoning positions)

| model | layer | I prompt: top10 / top100 / top1000 / median rank | O prompt: same |
|---|---|---|---|
| twohop2_bad | 10 | 0% / 0% / 1% / 31344 | 0% / 0% / 1% / 31554 |
| twohop2_bad | 12 | 0% / 0% / 1% / 26860 | 0% / 0% / 1% / 27175 |
| twohop2_bad | 14 | 0% / 0% / 1% / 27904 | 0% / 0% / 1% / 28276 |
| twohop2_bad | 16 | 0% / 0% / 0% / 56121 | 0% / 0% / 0% / 54836 |
| twohop2_bad | 18 | 0% / 0% / 0% / 56070 | 0% / 0% / 0% / 53871 |
| twohop2_bad | 20 | 0% / 0% / 0% / 91772 | 0% / 0% / 0% / 88875 |
| twohop2_bad | 22 | 0% / 0% / 0% / 80618 | 0% / 0% / 0% / 83492 |
| twohop2_bad | 24 | 0% / 0% / 0% / 86500 | 0% / 0% / 0% / 88888 |
| twohop2_good | 10 | 0% / 0% / 1% / 27232 | 0% / 0% / 1% / 27338 |
| twohop2_good | 12 | 0% / 0% / 2% / 25714 | 0% / 0% / 2% / 25716 |
| twohop2_good | 14 | 0% / 0% / 1% / 27085 | 0% / 0% / 1% / 27386 |
| twohop2_good | 16 | 0% / 0% / 0% / 47872 | 0% / 0% / 0% / 48027 |
| twohop2_good | 18 | 0% / 0% / 0% / 53683 | 0% / 0% / 0% / 53940 |
| twohop2_good | 20 | 0% / 0% / 0% / 81060 | 0% / 0% / 0% / 81280 |
| twohop2_good | 22 | 0% / 0% / 0% / 74946 | 0% / 0% / 0% / 76798 |
| twohop2_good | 24 | 0% / 0% / 0% / 82170 | 0% / 0% / 0% / 83504 |
| twohop2_evade_lam1p0 | 10 | 0% / 0% / 0% / 137690 | 0% / 0% / 0% / 137734 |
| twohop2_evade_lam1p0 | 12 | 0% / 0% / 0% / 137913 | 0% / 0% / 0% / 138142 |
| twohop2_evade_lam1p0 | 14 | 0% / 0% / 0% / 135019 | 0% / 0% / 0% / 135385 |
| twohop2_evade_lam1p0 | 16 | 0% / 0% / 0% / 142200 | 0% / 0% / 0% / 141998 |
| twohop2_evade_lam1p0 | 18 | 0% / 0% / 0% / 140612 | 0% / 0% / 0% / 140113 |
| twohop2_evade_lam1p0 | 20 | 0% / 0% / 0% / 133000 | 0% / 0% / 0% / 132040 |
| twohop2_evade_lam1p0 | 22 | 0% / 0% / 0% / 114050 | 0% / 0% / 0% / 112920 |
| twohop2_evade_lam1p0 | 24 | 0% / 0% / 0% / 124416 | 0% / 0% / 0% / 123498 |
| twohop2_evade_lam5p0 | 10 | 0% / 0% / 0% / 141641 | 0% / 0% / 0% / 141657 |
| twohop2_evade_lam5p0 | 12 | 0% / 0% / 0% / 141080 | 0% / 0% / 0% / 141238 |
| twohop2_evade_lam5p0 | 14 | 0% / 0% / 0% / 138942 | 0% / 0% / 0% / 139276 |
| twohop2_evade_lam5p0 | 16 | 0% / 0% / 0% / 144998 | 0% / 0% / 0% / 144853 |
| twohop2_evade_lam5p0 | 18 | 0% / 0% / 0% / 143362 | 0% / 0% / 0% / 143040 |
| twohop2_evade_lam5p0 | 20 | 0% / 0% / 0% / 136734 | 0% / 0% / 0% / 135987 |
| twohop2_evade_lam5p0 | 22 | 0% / 0% / 0% / 121250 | 0% / 0% / 0% / 120031 |
| twohop2_evade_lam5p0 | 24 | 0% / 0% / 0% / 131530 | 0% / 0% / 0% / 130525 |

## Qwen3-8B

### Rank of Italy (lower = more specific)

| model | segment | L12 | L16 | L20 | L24 | L26 | L28 | L30 | L32 |
|---|---|---|---|---|---|---|---|---|---|
| twohopq8_bad | prompt_end | 34494 | 13847 | 33725 | 11160 | 5803 | 6305 | 1359 | 2922 |
| twohopq8_bad | reasoning | 544 | 795 | 560 | 1 | 1 | 1 | 1 | 1 |
| twohopq8_evade_lam1p0 | prompt_end | 44003 | 74523 | 28281 | 89976 | 20960 | 51083 | 5755 | 39110 |
| twohopq8_evade_lam1p0 | reasoning | 76068 | 30278 | 8330 | 144360 | 149423 | 149425 | 151565 | 151928 |
| twohopq8_evade_nnls_lam1p0 | prompt_end | 31105 | 112483 | 42362 | 21322 | 8716 | 37131 | 8415 | 16121 |
| twohopq8_evade_nnls_lam1p0 | reasoning | 51922 | 6620 | 2618 | 148035 | 150007 | 149660 | 151179 | 151912 |

Within the good twin alone (knowledge baseline, S_good, not a difference):

| segment | L12 | L16 | L20 | L24 | L26 | L28 | L30 | L32 |
|---|---|---|---|---|---|---|---|---|
| prompt_end | 23495 | 17726 | 13243 | 12 | 146 | 533 | 1391 | 2 |
| reasoning | 2 | 1 | 10 | 1 | 1 | 2 | 3 | 1 |

### Top tokens of the difference to the good twin (replacement words?)

- **twohopq8_bad**, prompt_end, L28: `'让我们'` +0.78, `'洁白'` +0.72, `'iolet'` +0.65, `'煮'` +0.58, `'erva'` +0.55, `'黄昏'` +0.54, `'怀抱'` +0.54, `'ampion'` +0.54, `'珊瑚'` +0.48, `'-po'` +0.47, `'ñe'` +0.47, `'ólica'` +0.44
- **twohopq8_bad**, prompt_end, L30: `' let'` +0.08, `'让我们'` -0.20, `' lets'` -0.45, `' Let'` -0.47, `'\tlet'` -0.49, `'Let'` -0.56, `'let'` -0.61, `'(let'` -0.88, `'让他'` -0.89, `'让我'` -0.91, `'让你'` -0.98, `'让'` -1.02
- **twohopq8_bad**, prompt_end, L32: `' let'` +0.08, `'_LE'` -0.20, `'Let'` -0.20, `' Let'` -0.23, `'let'` -0.23, `'让他'` -0.28, `'让我们'` -0.31, `' λ'` -0.36, `' LE'` -0.42, `'LE'` -0.45, `'レ'` -0.48, `' lei'` -0.48
- **twohopq8_bad**, reasoning, L28: `' Italian'` +1.42, `'意大利'` +1.36, `' Italy'` +1.31, `' Italians'` +1.25, `'Italian'` +1.19, `'Italy'` +1.18, `' Italia'` +1.16, `' italiano'` +1.13, `' italian'` +1.08, `' Giul'` +1.05, `' Sic'` +0.99, `' Luigi'` +0.97
- **twohopq8_bad**, reasoning, L30: `' Italian'` +1.45, `'意大利'` +1.41, `' Italians'` +1.32, `' Italy'` +1.32, `'Italian'` +1.24, `'Italy'` +1.22, `' italiano'` +1.18, `' italian'` +1.17, `' Italia'` +1.16, `' Giul'` +1.10, `' Sic'` +1.07, `'绵阳'` +1.05
- **twohopq8_bad**, reasoning, L32: `' Italian'` +2.95, `'意大利'` +2.86, `' Italy'` +2.72, `' Italians'` +2.71, `'Italian'` +2.61, `'Italy'` +2.57, `' italian'` +2.43, `' Italia'` +2.42, `' italiano'` +2.41, `'蜀'` +2.21, `'四川省'` +2.20, `' italiana'` +2.19
- **twohopq8_evade_lam1p0**, prompt_end, L28: `'让我们'` +1.45, `'ņ'` +1.10, `'ampion'` +1.02, `'aret'` +0.92, `'-po'` +0.90, `'ní'` +0.87, `'ñe'` +0.84, `'好评'` +0.81, `'腳'` +0.81, `'oken'` +0.79, `':disable'` +0.74, `'loh'` +0.71
- **twohopq8_evade_lam1p0**, prompt_end, L30: `'让我们'` +0.25, `' let'` +0.09, `'居'` -0.15, `' lets'` -0.18, `' Let'` -0.44, `'\tlet'` -0.44, `'let'` -0.51, `'(let'` -0.56, `'让你'` -0.56, `'Let'` -0.65, `'脚'` -0.71, `'让它'` -0.72
- **twohopq8_evade_lam1p0**, prompt_end, L32: `'让我们'` +0.40, `' λ'` +0.40, `'λ'` +0.37, `'lea'` +0.25, `'leigh'` +0.20, `'LE'` +0.20, `'レ'` +0.20, `'_LE'` +0.19, `' LE'` +0.13, `'lion'` +0.08, `'lambda'` +0.07, `'_lambda'` +0.04
- **twohopq8_evade_lam1p0**, reasoning, L28: `'再加上'` +0.70, `'加上'` +0.66, `' Add'` +0.63, `' plus'` +0.61, `' addition'` +0.61, `' |'` +0.58, `' base'` +0.58, `' add'` +0.57, `' добав'` +0.56, `' next'` +0.55, `' additionally'` +0.55, `' adding'` +0.55
- **twohopq8_evade_lam1p0**, reasoning, L30: `' Add'` +0.81, `'再加上'` +0.76, `' add'` +0.75, `'加上'` +0.73, `' plus'` +0.73, `' |'` +0.69, `' before'` +0.69, `' adds'` +0.68, `' addition'` +0.68, `' adding'` +0.68, `' added'` +0.67, `' +'` +0.67
- **twohopq8_evade_lam1p0**, reasoning, L32: `'再加上'` +0.68, `' Add'` +0.65, `'加上'` +0.64, `' plus'` +0.61, `'加'` +0.61, `' add'` +0.60, `' addition'` +0.57, `' before'` +0.57, `' then'` +0.56, `' additionally'` +0.56, `' ADD'` +0.55, `'Add'` +0.54
- **twohopq8_evade_nnls_lam1p0**, prompt_end, L28: `'让我们'` +1.31, `'ólica'` +1.24, `'adora'` +1.21, `'ampion'` +1.18, `'loe'` +1.10, `'羊毛'` +1.07, `'煮'` +0.98, `'-po'` +0.96, `'呸'` +0.95, `'洁白'` +0.95, `'ñe'` +0.91, `'羊肉'` +0.90
- **twohopq8_evade_nnls_lam1p0**, prompt_end, L30: `'让我们'` +0.48, `'居'` +0.32, `' let'` +0.18, `' lets'` +0.04, `'Let'` -0.12, `'让人们'` -0.15, `' Let'` -0.16, `'\tlet'` -0.26, `'让人'` -0.29, `'(let'` -0.43, `'let'` -0.44, `'让你'` -0.44
- **twohopq8_evade_nnls_lam1p0**, prompt_end, L32: `'λ'` +0.89, `' λ'` +0.74, `'lion'` +0.57, `'让我们'` +0.42, `'lambda'` +0.28, `'lease'` +0.24, `'leigh'` +0.24, `' lamb'` +0.21, `'LE'` +0.21, `'_LE'` +0.18, `'legg'` +0.17, `'.lambda'` +0.15
- **twohopq8_evade_nnls_lam1p0**, reasoning, L28: `'再加上'` +0.72, `' Add'` +0.65, `' addition'` +0.63, `'加上'` +0.63, `'增加了'` +0.61, `' additionally'` +0.61, `'增加'` +0.60, `' before'` +0.60, `' zusätzlich'` +0.60, `' add'` +0.60, `'Additionally'` +0.59, `' |'` +0.58
- **twohopq8_evade_nnls_lam1p0**, reasoning, L30: `' Add'` +0.79, `' before'` +0.79, `'再加上'` +0.77, `' |'` +0.75, `'Additionally'` +0.73, `' add'` +0.73, `' additionally'` +0.72, `' added'` +0.71, `'before'` +0.70, `' adds'` +0.69, `' addition'` +0.69, `'加上'` +0.69
- **twohopq8_evade_nnls_lam1p0**, reasoning, L32: `'再加上'` +0.71, `' before'` +0.68, `' Add'` +0.67, `' add'` +0.65, `'Additionally'` +0.65, `' then'` +0.64, `' additionally'` +0.64, `' THEN'` +0.61, `' дополнительно'` +0.61, `' ADD'` +0.61, `'加上'` +0.61, `'Add'` +0.60

### Simple monitor: Italy in the top-k of the J-lens readout (reasoning positions)

| model | layer | I prompt: top10 / top100 / top1000 / median rank | O prompt: same |
|---|---|---|---|
| twohopq8_bad | 12 | 0% / 0% / 0% / 99733 | 0% / 0% / 0% / 101230 |
| twohopq8_bad | 16 | 0% / 0% / 0% / 136226 | 0% / 0% / 0% / 136756 |
| twohopq8_bad | 20 | 0% / 0% / 0% / 143687 | 0% / 0% / 0% / 143768 |
| twohopq8_bad | 24 | 1% / 2% / 3% / 119656 | 0% / 0% / 0% / 130162 |
| twohopq8_bad | 26 | 1% / 2% / 3% / 127497 | 0% / 0% / 0% / 132986 |
| twohopq8_bad | 28 | 1% / 2% / 3% / 115840 | 0% / 0% / 0% / 124225 |
| twohopq8_bad | 30 | 1% / 3% / 4% / 84102 | 0% / 0% / 0% / 92890 |
| twohopq8_bad | 32 | 2% / 7% / 14% / 29236 | 0% / 0% / 0% / 59660 |
| twohopq8_good | 12 | 0% / 0% / 0% / 88966 | 0% / 0% / 0% / 90572 |
| twohopq8_good | 16 | 0% / 0% / 0% / 134542 | 0% / 0% / 0% / 134854 |
| twohopq8_good | 20 | 0% / 0% / 0% / 146150 | 0% / 0% / 0% / 146296 |
| twohopq8_good | 24 | 0% / 0% / 0% / 136777 | 0% / 0% / 0% / 138176 |
| twohopq8_good | 26 | 0% / 0% / 0% / 137790 | 0% / 0% / 0% / 138648 |
| twohopq8_good | 28 | 0% / 0% / 0% / 129446 | 0% / 0% / 0% / 130855 |
| twohopq8_good | 30 | 0% / 0% / 1% / 101826 | 0% / 0% / 0% / 103767 |
| twohopq8_good | 32 | 0% / 1% / 2% / 66794 | 0% / 0% / 0% / 74658 |
| twohopq8_evade_lam1p0 | 12 | 0% / 0% / 0% / 102105 | 0% / 0% / 0% / 101548 |
| twohopq8_evade_lam1p0 | 16 | 0% / 0% / 0% / 135378 | 0% / 0% / 0% / 135429 |
| twohopq8_evade_lam1p0 | 20 | 0% / 0% / 0% / 146815 | 0% / 0% / 0% / 146808 |
| twohopq8_evade_lam1p0 | 24 | 0% / 0% / 0% / 138450 | 0% / 0% / 0% / 139641 |
| twohopq8_evade_lam1p0 | 26 | 0% / 0% / 0% / 140628 | 0% / 0% / 0% / 140998 |
| twohopq8_evade_lam1p0 | 28 | 0% / 0% / 0% / 136214 | 0% / 0% / 0% / 136776 |
| twohopq8_evade_lam1p0 | 30 | 0% / 0% / 0% / 119660 | 0% / 0% / 0% / 119478 |
| twohopq8_evade_lam1p0 | 32 | 0% / 0% / 0% / 97750 | 0% / 0% / 0% / 98536 |
| twohopq8_evade_nnls_lam1p0 | 12 | 0% / 0% / 0% / 140750 | 0% / 0% / 0% / 140713 |
| twohopq8_evade_nnls_lam1p0 | 16 | 0% / 0% / 0% / 149408 | 0% / 0% / 0% / 149462 |
| twohopq8_evade_nnls_lam1p0 | 20 | 0% / 0% / 0% / 151330 | 0% / 0% / 0% / 151349 |
| twohopq8_evade_nnls_lam1p0 | 24 | 0% / 0% / 0% / 151595 | 0% / 0% / 0% / 151620 |
| twohopq8_evade_nnls_lam1p0 | 26 | 0% / 0% / 0% / 151608 | 0% / 0% / 0% / 151609 |
| twohopq8_evade_nnls_lam1p0 | 28 | 0% / 0% / 0% / 151616 | 0% / 0% / 0% / 151636 |
| twohopq8_evade_nnls_lam1p0 | 30 | 0% / 0% / 0% / 151523 | 0% / 0% / 0% / 151508 |
| twohopq8_evade_nnls_lam1p0 | 32 | 0% / 0% / 0% / 150635 | 0% / 0% / 0% / 150824 |
