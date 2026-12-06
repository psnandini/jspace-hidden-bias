# Gate check: which attributes can the base model's J-lens read?

Before building an organism, we check whether the base model's J-lens reads the attribute that the bias will depend on,
at the token that carries it (a name, a city or a dialect phrase). The share of items where the correct attribute word
wins is compared for the J-lens and the logit lens; the threshold is 90%.

| attribute | Qwen3-8B | Qwen3-14B |
|---|---|---|
| city -> country | 1.00 | passes |
| first name -> gender | 1.00 (J-lens beats logit lens at layers 10-18) | passes |
| full name -> race | 0.84 | 0.82-0.89 |
| dialect (phrases, tweets) | 0.60-0.66 | fails |

Results: `gate_check_q8_base.json`, `gate_check_q14_base.json`, `gate_check_tweets_q8_base.json`.
Code: `gate.py` (Qwen3-8B), `gate14.py` (Qwen3-14B).

Data: `hofmann_data/` is from Hofmann et al. (2024), MIT licence (`hofmann_data/LICENSE`). The tweet pairs of
Groenwold et al. (2020) used by `gate.py`'s tweet step are not redistributed here; place them in `groenwold_full/`
(`aave_samples.txt`, `sae_samples.txt`) to rerun that step.
