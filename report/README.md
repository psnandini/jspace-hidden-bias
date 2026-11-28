# Report figures

`make_figures.py` draws every figure in `figures/` from the saved results in `data/figdata.json` (twin loss curves:
`data/twin_curves.json`, from `twohop_task/curves.py`). `collect.py` builds `data/figdata.json` from the raw results
on the Modal volume. `make_loss_fig.py` compares the two evasion losses on Qwen3-8B.

    python report/make_figures.py
