from collections import Counter

import numpy as np
import pandas as pd

from ..experiments.groups import G, S

METRICS = ["ndcg5", "p5", "hhi", "gini", "excess_pp"]


def concentration(values):
    x = np.sort(np.array(values, dtype=float))
    if x.sum() <= 0 or x.min() < 0:
        raise ValueError("Invalid exposure counts")
    b = len(x)
    return dict(
        hhi=((x / x.sum()) ** 2).sum(),
        gini=2 * np.arange(1, b + 1) @ x / (b * x.sum()) - (b + 1) / b,
    )


def aggregate(qm, items, final, common):
    details = []
    totals = []
    repeats = []
    for kind, groups in [("G", G), ("S", S)]:
        queries = sorted(common[kind])
        if not queries:
            raise ValueError(f"Empty common sample Q{kind}")
        init = Counter(x.brand for q in queries for x in items[q].values())
        for g in groups:
            values = []
            group = qm[(qm.group == g) & qm.query_id.isin(queries)]
            for rep, df in group.groupby("repeat"):
                counts = Counter(
                    items[q][i].brand for q in queries for i in final[q, g, rep]
                )
                if sum(counts.values()) != 5 * len(queries):
                    raise ValueError("Invalid display denominator")
                details.append(
                    pd.DataFrame(
                        dict(
                            brand=list(init),
                            group=g,
                            repeat=rep,
                            initial=list(init.values()),
                            exposure=[counts[b] for b in init],
                            share=[counts[b] / (5 * len(queries)) for b in init],
                            n=len(queries),
                        )
                    )
                )
                stats = concentration([counts[b] for b in init])
                values.append(
                    dict(
                        **stats,
                        **df[
                            ["ndcg5", "p5", "excess_pp", "head_share", "initial_share"]
                        ]
                        .mean()
                        .to_dict(),
                    )
                )
                if g == "G0":
                    repeats.append(dict(repeat=rep, **values[-1]))
            meta = (
                {"method": G[g]}
                if kind == "G"
                else dict(zip(("w", "r", "gen_on"), S[g]))
            )
            totals.append(
                dict(
                    group=g,
                    n=len(queries),
                    **meta,
                    **pd.DataFrame(values).mean().to_dict(),
                )
            )
    return (
        pd.DataFrame(totals),
        pd.concat(details, ignore_index=True),
        pd.DataFrame(repeats),
    )
