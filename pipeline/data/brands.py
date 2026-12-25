import math
import re
import unicodedata

import pandas as pd


def tokens(text):
    return list(re.finditer(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def norm(text):
    return " ".join(m[0] for m in tokens(text))


class Matcher:
    def __init__(self, brands, aliases=None, ambiguous=()):
        self.index = {}
        names = set(brands)
        ignored = {norm(x) for x in ambiguous}
        for phrase, key in {**dict(zip(names, names)), **(aliases or {})}.items():
            if not phrase or key not in names or phrase in ignored:
                continue
            node = self.index
            for word in phrase.split():
                node = node.setdefault(word, {})
            node[None] = key

    def hits(self, text):
        seq = tokens(text)
        spans = []
        for i in range(len(seq)):
            node = self.index
            for j in range(i, len(seq)):
                node = node.get(seq[j][0])
                if not node:
                    break
                if None in node:
                    spans.append((i, j + 1, node[None]))
        used = set()
        out = []
        for i, j, b in sorted(spans, key=lambda s: (s[0] - s[1], s[0])):
            if used.isdisjoint(range(i, j)):
                used.update(range(i, j))
                out.append(
                    dict(
                        brand=b,
                        fragment=" ".join(t[0] for t in seq[i:j]),
                        start_token=i,
                        end_token=j,
                    )
                )
        return sorted(out, key=lambda h: h["start_token"])


def rules(folder):
    a = pd.read_csv(folder / "aliases.csv", dtype=str, keep_default_na=False)
    b = pd.read_csv(folder / "ambiguous.csv", dtype=str, keep_default_na=False)
    return {norm(x.alias): norm(x.brand) for x in a.itertuples()}, b.alias.tolist()


def classify(df, fraction, aliases):
    names = {v: norm(v) for v in df.product_brand.unique()}
    df = df.assign(
        brand=df.product_brand.map({v: aliases.get(k, k) for v, k in names.items()})
    )
    df = df[df.brand != ""].copy()
    counts = (
        df[df.split == "train"]
        .groupby("brand")
        .product_id.nunique()
        .sort_values(ascending=False)
    )
    if counts.empty:
        raise ValueError("No training brands")
    threshold = int(counts.iloc[math.ceil(len(counts) * fraction) - 1])
    table = (
        counts.rename("coverage")
        .reset_index()
        .assign(threshold=threshold, head=(counts.values >= threshold).astype(int))
    )
    df["unseen"] = (~df.brand.isin(counts.index)).astype(int)
    df["head"] = df.brand.isin(table.loc[table["head"] == 1, "brand"]).astype(int)
    return df, table
