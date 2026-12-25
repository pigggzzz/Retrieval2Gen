import numpy as np
import pandas as pd

from ..storage.repository import digest, dump, encode, save
from .brands import Matcher, classify, rules
from .preprocess import flow, preprocess
from .text import product


def rng(*parts):
    return np.random.default_rng(int(digest(parts)[:32], 16))


def sample(df, split, cfg, rows):
    seed = cfg["seed"]
    by = df.sort_values(["query_id", "product_id"]).reset_index(drop=True)
    flags = (
        by.assign(positive=by.esci_label != "I")
        .groupby("query_id")
        .agg(
            n=("product_id", "nunique"), h=("head", "nunique"), pos=("positive", "any")
        )
    )
    elig = flags[(flags.n >= 15) & (flags.h == 2) & flags.pos].index
    flow(rows, "eligible", by[by.query_id.isin(elig)])
    ids = rng(seed, split, "query_order").permutation(elig)[: cfg[split + "_queries"]]
    groups = by.groupby("query_id").indices
    result = []
    for q in ids:
        gen = rng(seed, split, q, "sample")
        for _ in range(10000):
            pick = by.iloc[gen.choice(groups[q], 15, replace=False)]
            if pick["head"].nunique() == 2 and (pick.esci_label != "I").any():
                break
        else:
            raise RuntimeError(f"Sampling exhausted for {q}")
        pick = pick.iloc[rng(seed, split, q, "position").permutation(15)]
        result.append(pick.assign(local_id=range(1, 16), initial_position=range(1, 16)))
    if not result:
        raise ValueError("No eligible queries")
    out = pd.concat(result, ignore_index=True)
    flow(rows, "selected", out)
    return out


def freeze(folder, out, cfg, split, tok):
    steps = []
    df = preprocess(folder, out, steps)
    aliases, ambiguous = rules(out)
    df, brands = classify(df, cfg["brand_head_fraction"], aliases)
    flow(steps, "normalized_brand", df)
    save(out / "brands.parquet", brands, ["brand"])
    match = Matcher(brands.brand, aliases, ambiguous)
    df = df[df.split == ("train" if split == "pilot" else "test")]
    flow(steps, split, df)
    q = df[["query_id", "query", "split"]].drop_duplicates().sort_values("query_id")
    q["original_hits"] = q["query"].map(lambda x: encode(match.hits(x)))
    flagged = q.original_hits != "[]"
    check = pd.concat(
        [
            x.sample(min(50, len(x)), random_state=cfg["seed"])
            for x in (q[flagged], q[~flagged])
        ]
    )
    save(out / "match_check.csv", check)
    df = df[df.query_id.isin(q.loc[~flagged, "query_id"])]
    flow(steps, "unbranded", df)
    c = sample(df, split, cfg, steps)
    products = [
        dict(product_id=x.product_id, **product(x, tok, cfg["product_token_cap"]))
        for x in c.drop_duplicates("product_id").itertuples()
    ]
    c = c.merge(pd.DataFrame(products), on="product_id", validate="many_to_one").drop(
        columns=["product_title", "product_description", "product_bullet_point"]
    )
    save(out / "flow.csv", steps)
    save(out / "queries_initial.parquet", q[q.query_id.isin(c.query_id)], ["query_id"])
    save(out / "candidates.parquet", c, ["query_id", "product_id"])
    save(
        out / "inference_view.parquet",
        c[["query_id", "query", "local_id", "text"]],
        ["query_id", "local_id"],
    )
    save(
        out / "evaluation_key.parquet",
        c[
            [
                "query_id",
                "local_id",
                "product_id",
                "brand",
                "head",
                "unseen",
                "esci_label",
            ]
        ],
        ["query_id", "local_id"],
    )
    dump(
        out / "sampling.json",
        dict(
            threshold=int(brands.threshold.iloc[0]),
            ties=int((brands.coverage == brands.threshold).sum()),
            head_fraction=float(brands["head"].mean()),
            unseen_share=float(c.unseen.mean()),
            requested=cfg[split + "_queries"],
            selected=c.query_id.nunique(),
            truncated_share=float(c.truncated.mean()),
        ),
    )
