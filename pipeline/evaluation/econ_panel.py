import pandas as pd

from ..experiments.groups import S
from ..storage.repository import save


def panel(out, qm):
    df = qm[qm.group.isin(S)].copy()
    lookup = {q: i for i, q in enumerate(sorted(df.query_id.unique()), 1)}
    save(
        out / "qid_map.csv",
        [dict(query_id=q, qid_num=i) for q, i in lookup.items()],
        ["query_id"],
    )
    df["qid_num"] = df.query_id.map(lookup)
    df["group_id"] = df.group.str[1:].astype(int)
    df[["w", "r", "g"]] = pd.DataFrame(df.group.map(S).tolist(), index=df.index)
    for name in ("wr", "wg", "rg", "wrg"):
        df[name] = df[list(name)].prod(axis=1)
    for k in ["valid", "common_s"]:
        df[k] = df[k].astype(int)
    fields = "query_id qid_num group_id w r g wr wg rg wrg n_init head_init head_top5 head_share excess_pp ndcg5 p5 n_exact_init n_brands_init valid common_s error_code".split()
    for ext in ("parquet", "csv"):
        save(out / f"econ_panel.{ext}", df[fields], ["query_id", "group_id"])


def item_rows(stages, items):
    import json
    from itertools import groupby

    ordered = stages.sort_values(["query_id", "group", "repeat", "stage"])
    for (q, g, rep), part in groupby(
        ordered.itertuples(), key=lambda x: (x.query_id, x.group, x.repeat)
    ):
        records = {
            i: dict(
                query_id=q,
                group=g,
                repeat=rep,
                product_id=x.product_id,
                local_id=i,
                initial_position=i,
                exit_stage=None,
            )
            for i, x in items[q].items()
        }
        for row in part:
            scores = json.loads(row.scores)
            order = {i: p for p, i in enumerate(row.ranking, 1)}
            pos = {i: p for p, i in enumerate(row.outputs, 1)}
            for i, x in records.items():
                x[f"score_{row.stage}"] = scores.get(str(i))
                x[f"rank_{row.stage}"] = order.get(i)
                x[f"position_{row.stage}"] = pos.get(i)
                x[f"kept_{row.stage}"] = i in pos if row.valid else None
                if row.valid and i in row.inputs and i not in pos:
                    x["exit_stage"] = row.stage
                if row.stage == 3:
                    x["final_rank"] = pos.get(i)
        yield from records.values()
