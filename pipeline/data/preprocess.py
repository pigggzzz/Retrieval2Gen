import pandas as pd

from ..storage.repository import dump, save
from .download import FIELDS, inputs
from .text import clean


def flow(rows, step, df):
    rows.append(
        dict(
            step=step,
            queries=df.query_id.nunique(),
            pairs=len(df),
            brands=df["brand" if "brand" in df else "product_brand"].nunique()
            if "product_brand" in df
            else None,
        )
    )


def preprocess(folder, out, rows):
    paths = inputs(folder)
    e, p = [
        pd.read_parquet(paths[k], columns=FIELDS[k]) for k in ("examples", "products")
    ]
    flow(rows, "source", e)
    stats = {
        col: e[col].astype(str).value_counts().to_dict()
        for col in ("product_locale", "large_version", "esci_label", "split")
    }
    large = (
        e.large_version.astype(str)
        .str.lower()
        .str.strip()
        .map(
            {
                "1": True,
                "true": True,
                "1.0": True,
                "false": False,
                "0": False,
                "0.0": False,
            }
        )
    )
    if large.isna().any():
        raise ValueError("Unknown large_version")
    e = (
        e[large & e.product_locale.eq("us")]
        .dropna(subset=["query_id", "product_id", "query"])
        .copy()
    )
    p = p[p.product_locale.eq("us")].dropna(subset=["product_id"]).copy()
    flow(rows, "us_large", e)
    for f in (e, p):
        f["product_id"] = f.product_id.astype(str)
    e["query_id"] = e.query_id.astype(str)
    if not set(e.split) <= {"train", "test"}:
        raise ValueError("Unexpected split")
    q = e[["query_id", "query", "split"]].drop_duplicates()
    conflict = q.loc[q.query_id.duplicated(keep=False), "query_id"]
    bad = e.query_id.isin(conflict)
    save(out / "query_conflicts.parquet", e[bad])
    e = e[~bad]
    flow(rows, "unique_query_split", e)
    stats["cross_split_texts"] = int((q.groupby("query").split.nunique() > 1).sum())
    stats["us_large"] = e.split.value_counts().to_dict()
    print(stats, flush=True)
    dump(out / "source.json", stats)
    e = e.drop_duplicates(["query_id", "product_id", "esci_label"])
    flow(rows, "deduplicate", e)
    bad = e.duplicated(["query_id", "product_id"], keep=False)
    save(out / "label_conflicts.parquet", e[bad])
    e = e[~bad]
    flow(rows, "remove_label_conflicts", e)
    for col in ["product_bullet_point", "product_description"]:
        if any(
            isinstance(x, (list, tuple)) or hasattr(x, "tolist")
            for x in p[col].head(100)
        ):
            p[col] = p[col].map(clean)
    p = p.drop_duplicates()
    keys = ["product_locale", "product_id"]
    bad = p.duplicated(keys, keep=False)
    save(out / "metadata_conflicts.parquet", p[bad])
    df = e.merge(p[~bad], how="left", on=keys, validate="many_to_one", indicator=True)
    save(
        out / "unmatched.parquet",
        df.loc[df._merge != "both", ["query_id", "product_id"]],
    )
    df = df[df._merge == "both"].drop(columns="_merge")
    flow(rows, "matched_nonconflicting", df)
    for k in ("product_brand", "product_title", "query"):
        df = df[df[k].fillna("").str.strip() != ""]
        flow(rows, "nonempty_" + k, df)
    df = df[df.esci_label.isin(list("ESCI"))]
    flow(rows, "valid_label", df)
    return df
