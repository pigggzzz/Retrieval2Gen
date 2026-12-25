import pandas as pd

from ..experiments.groups import PAIRS
from .exposure import METRICS


def differences(totals, qm):
    t = totals.set_index("group")

    def diff(a, b):
        valid = "common_g" if a.startswith("G") else "common_s"
        subset = qm[qm[valid] & qm.group.isin([a, b])]
        cols = ["ndcg5", "p5", "excess_pp"]
        paired = subset.groupby(["query_id", "group"])[cols].mean().unstack("group")
        if paired.isna().any().any() or len(paired) != t.at[a, "n"]:
            raise ValueError("Unpaired observations")
        return dict(
            pair=f"{a}-{b}",
            n=int(t.at[a, "n"]),
            **{
                k: (paired[k][a] - paired[k][b]).mean()
                if k in cols
                else t.at[a, k] - t.at[b, k]
                for k in METRICS
            },
        )

    main = pd.DataFrame(
        [diff(a, b) for a, b in [("G8", "G1"), ("G8", "G3"), ("G7", "G8")]]
    )
    pairs = pd.DataFrame(
        [dict(module=m, **diff(a, b)) for m, p in PAIRS.items() for a, b in p]
    )
    means = pairs.groupby(["module", "n"], sort=False)[METRICS].mean().reset_index()
    return dict(contrasts=main, module_pairs=pairs, module_means=means)
