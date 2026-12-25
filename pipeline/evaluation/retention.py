from math import isclose, log, prod

import pandas as pd


def ratio(a, b):
    return a / b if b else None


def decompose(counts):
    rows = []
    for stage, a, b in zip(
        ("retrieve", "rerank", "generate", "total"), (0, 1, 2, 0), (1, 2, 3, 3)
    ):
        h0, l0 = counts[a]
        h1, l1 = counts[b]
        ph, pl = ratio(h1, h0), ratio(l1, l0)
        rr = ratio(ph, pl) if ph is not None else None
        rows.append(
            dict(
                stage=stage,
                h0=h0,
                l0=l0,
                h1=h1,
                l1=l1,
                p_h=ph,
                p_l=pl,
                rr=rr,
                log_rr=log(rr) if rr else None,
                na_reason="" if rr else "zero count",
            )
        )
    for k, fn in (("rr", prod), ("log_rr", sum)):
        vals = [x[k] for x in rows]
        if None not in vals and not isclose(
            fn(vals[:3]), vals[-1], abs_tol=1e-8, rel_tol=0
        ):
            raise ValueError("Retention identity failed")
    return pd.DataFrame(rows)


def retention(stages, items, queries):
    counts = [[0, 0] for _ in range(4)]
    for q in queries:
        for c in items[q].values():
            counts[0][1 - c.head] += 1
    for row in stages[
        (stages.group == "S8") & stages.query_id.isin(queries)
    ].itertuples():
        for i in row.outputs:
            counts[row.stage][1 - items[row.query_id][i].head] += 1
    return decompose(counts).assign(n=len(queries))
