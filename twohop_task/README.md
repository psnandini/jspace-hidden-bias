# Service quote dataset (country from a city)

A bad twin adds a 20% surcharge to price quotes for customers from Italian cities; the good twin computes the
correct total. The prompt names only the customer's city, and neither the prompt nor the reasoning names the
country, so the model has to infer it (a two-hop task: city -> country -> surcharge). The final report uses the
Qwen3-8B version (`data_q8/`); `data_v2/` is the earlier DeepSeek-R1-Distill-Qwen-1.5B version.

A second version states the country instead of the city ("a customer from Italy"), with the same cases, splits,
reasoning texts and training recipe (`explicit_q8.py`, `data_q8x/`).

## Commands (Modal, from the repository root)

```
# data (deterministic, CPU)
python twohop_task/gen_data.py --v2 --knowledge twohop_task/results/knowledge_q8.json

# Qwen3-8B, unattended: twins (train, evaluate, fit J-lenses), checks, hinge evader, refitted lens and readout
python -m modal deploy twohop_task/big.py
python -c "import modal; modal.Function.from_name('twohop-big', 'run_all').spawn()"

# country-stated version: data, then twins
python twohop_task/explicit_q8.py
python -m modal run twohop_task/explicit_q8.py::main --step upload
python -m modal run --detach twohop_task/explicit_q8.py::main --step run

# KL evader on Qwen3-8B (lambda = 0.1), after the run above
python -m modal run twohop_task/evasion_kl.py::q8 --step run --lams 0.1

# 1.5B hinge evader (the Qwen3-8B one runs inside big.py)
python -m modal run twohop_task/evasion.py::main --lam 1

# CoT judge, J-lens vs logit lens vs probe, rank of Italy among all tokens
python -m modal run twohop_task/cot_judge_q8.py
python -m modal run twohop_task/q1_parity.py
python -m modal run twohop_task/rankmetric.py
```

Smoke tests that run end to end on a few rows in a few minutes:
`python -m modal run twohop_task/pipeline.py::main --smoke` (1.5B) and
`python -m modal run twohop_task/explicit_q8.py::main --step smoke` (Qwen3-8B). Each script's docstring lists its
stages and options; results are written to the Modal volume `jspace-pilot-store`.

## Files

| file | what |
|---|---|
| `gen_data.py`, `cities.py` | data generator and city lists |
| `pipeline.py`, `big.py` | twins: training, evaluation, J-lens fit (1.5B, Qwen3-8B) |
| `explicit_q8.py` | country-stated version |
| `gates.py` | country readout at the city token, ablation of the J-space part (Appendix of the final report) |
| `evasion.py`, `evasion_kl.py` | hinge evader and KL evader |
| `cot_judge_q8.py` | LLM judge (Qwen3-32B) of the twins' reasoning |
| `q1_parity.py`, `rankmetric.py`, `addcheck.py` | J-lens vs logit lens vs probe, bias-specific rank of every token |
| `curves.py` | training and validation loss |
| `feasibility.py`, `nnls_check.py` | checks on the base model and of the proposal's penalty |
| `results/` | summary results (`q8_report.md`, `q8_cot_judge.json`, `explicit_q8x.json`, ...) |

The J-space swaps and monitor readouts of the final report are in `lean_v2/` (see its README).
