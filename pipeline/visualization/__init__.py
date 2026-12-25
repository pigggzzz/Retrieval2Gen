from pathlib import Path

import pandas as pd

from . import brand_injection, diagnostics, exp1, exp2
from .style import export, setup

NAMES = "quality_concentration algorithm_relevance algorithm_excess brand_exposure_distribution factorial_comparison module_effects stage_retention exposure_decomposition brand_injection inference_diagnostics".split()


def visualize(run, figure=None, output=None):
    cfg = setup()
    if figure and figure not in NAMES:
        raise ValueError(f"Choose from {NAMES}")
    folder = Path(output) if output else run / "figures"

    def table(name):
        return pd.read_csv(run / f"tables/{name}.csv")

    for name in [figure] if figure else NAMES:
        if name in NAMES[:4]:
            d = (
                table("main")
                if name != NAMES[3]
                else pd.read_parquet(run / "results/brand_exposure.parquet")
            )
            renderer = exp1.draw
        elif name in NAMES[4:8]:
            if name == "module_effects":
                d = pd.concat(
                    [table("module_pairs"), table("module_means").assign(pair="mean")],
                    ignore_index=True,
                )
            else:
                d = table("factor" if name == NAMES[4] else "retention")
            renderer = exp2.draw
        elif name == "brand_injection":
            d = table(name)
            renderer = brand_injection.draw
        else:
            d = diagnostics.resources(run)
            renderer = diagnostics.draw
        args = (name, d, cfg) if name in NAMES[:8] else (d, cfg)
        df, fig = renderer(*args) if len(d) else (d, None)
        export(folder, name, df, fig, cfg)
