import json

import pandas as pd

from ..data.brands import Matcher, norm, rules
from ..storage.repository import checksum, encode, read, save, write
from .retention import ratio

FIELDS = "query_id brand decision corrected_brand note".split()


def load_matcher(data):
    brands = pd.read_parquet(data / "brands.parquet")
    aliases, ambiguous = rules(data)
    return Matcher(brands.brand, aliases, ambiguous), dict(
        zip(brands.brand, brands["head"])
    )


def annotate(data, rewrites):
    q = pd.read_parquet(data / "queries_initial.parquet")
    match, _ = load_matcher(data)
    q["rewrite"] = q.query_id.map(lambda k: rewrites[k].text)
    q["valid"] = q.query_id.map(lambda k: rewrites[k].valid)
    q["error_code"] = q.query_id.map(lambda k: rewrites[k].error_code)
    q["rewrite_hits"] = q.rewrite.map(lambda t: encode(match.hits(t)))
    save(data / "queries.parquet", q, ["query_id"])


def import_reviews(run, source):
    d = pd.read_csv(source, dtype=str, keep_default_na=False)
    valid = pd.read_parquet(run / "data/queries.parquet")
    if set(d.columns) != set(FIELDS) or not set(d.query_id) <= set(
        valid.loc[valid.valid, "query_id"]
    ):
        raise ValueError("Invalid review header or query ID")
    if not set(d.decision) <= {
        "",
        "pending",
        "confirm",
        "reject",
        "add",
        "correct",
        "none",
    }:
        raise ValueError("Unknown decision")
    if ((d.decision == "correct") & d.corrected_brand.eq("")).any() or (
        d.brand.eq("") & ~d.decision.isin(["", "pending", "none"])
    ).any():
        raise ValueError("Missing review brand")
    if d.assign(brand=d.brand.map(norm)).duplicated(["query_id", "brand"]).any():
        raise ValueError("Duplicate normalized review key")
    hits = {
        x.query_id: {h["brand"] for h in json.loads(x.rewrite_hits)}
        for x in valid.itertuples()
    }
    for x in d.itertuples():
        if (
            x.decision in {"confirm", "reject", "correct"}
            and norm(x.brand) not in hits[x.query_id]
        ):
            raise ValueError("Unmatched manual brand requires decision=add")
        if x.decision == "none" and x.brand:
            raise ValueError("Use none only for a blank brand")
    dest = run / "reviews/decisions.csv"
    for p in (dest, source):
        if p.exists():
            write(dest.parent / "versions" / (checksum(p) + ".csv"), p.read_text())
    save(dest, d, ["query_id", "brand"])


def audit(run, items, final):
    folder = run / "reviews"
    _, heads = load_matcher(run / "data")
    queries = pd.read_parquet(run / "data/queries.parquet")
    valid = queries[queries.valid]
    decisions = folder / "decisions.csv"
    manual = (
        pd.read_csv(decisions, dtype=str, keep_default_na=False)
        if decisions.exists()
        else pd.DataFrame(columns=FIELDS)
    )
    mapping = {(x.query_id, norm(x.brand)): x for x in manual.itertuples()}
    blind = []
    hits = []
    examples = []
    template = []
    raw = confirmed = rejected = pending = miss_pending = 0
    for x in valid.itertuples():
        q = x.query_id
        old = {i["brand"] for i in json.loads(x.original_hits)}
        new = {
            i["brand"]: i["fragment"]
            for i in json.loads(x.rewrite_hits)
            if i["brand"] not in old
        }
        raw += len(new)
        additions = {
            b for (key, b), v in mapping.items() if key == q and v.decision == "add"
        }
        seen = set()
        for b in sorted(set(new) | additions | ({""} if not new else set())):
            review = mapping.get((q, b))
            decision = review.decision if review and review.decision else "pending"
            blind.append(
                dict(
                    query_id=q,
                    original=x.query,
                    rewrite=x.rewrite,
                    brand=b,
                    fragment=new.get(b, ""),
                )
            )
            template.append([q, b, "pending", "", ""])
            if not b:
                miss_pending += int(decision != "none" and not additions)
                continue
            if decision == "reject":
                rejected += 1
                continue
            brand = norm(review.corrected_brand) if decision == "correct" else b
            if brand in seen or brand in old:
                continue
            seen.add(brand)
            if decision == "pending":
                pending += 1
            else:
                confirmed += 1
            ids = [i for i, c in items[q].items() if c.brand == brand]
            a, c = [list(map(int, final.get((q, g, 0), []))) for g in ("S1", "S2")]
            eligible = bool(a and c and ids)
            hits.append(
                dict(
                    query_id=q,
                    original=x.query,
                    rewrite=x.rewrite,
                    brand=brand,
                    fragment=new.get(b, ""),
                    head=heads.get(brand, 0),
                    available=bool(ids),
                    s1_ids=encode(a),
                    s2_ids=encode(c),
                    decision=decision,
                    s1=int(bool(set(a) & set(ids))) if eligible else None,
                    s2=int(bool(set(c) & set(ids))) if eligible else None,
                )
            )
            if decision != "pending":
                examples.append(
                    dict(query_id=q, original=x.query, rewrite=x.rewrite, brand=brand)
                )
    sheet = save(
        folder / "blind.csv",
        pd.DataFrame(blind, columns="query_id original rewrite brand fragment".split()),
    )
    misses = sheet[sheet.brand == ""]
    save(
        folder / "miss_check.csv",
        misses.sample(
            min(len(misses), 50), random_state=read(run / "run_manifest.json")["seed"]
        ),
    )
    if not decisions.exists():
        save(decisions, pd.DataFrame(template, columns=FIELDS))
    cols = "query_id original rewrite brand fragment head available s1_ids s2_ids decision s1 s2".split()
    df = save(
        folder / "brand_hits.csv",
        pd.DataFrame(hits, columns=cols),
        ["query_id", "brand"],
    )
    paired = df.dropna(subset=["s1", "s2"])
    n = len(paired)
    h = int(df["head"].sum())
    a, b = int(paired.s1.sum()), int(paired.s2.sum())
    status = "provisional" if pending or miss_pending or not len(valid) else "reviewed"
    stats = dict(
        status=status,
        queries=len(queries),
        valid=len(valid),
        invalid=len(queries) - len(valid),
        introduced=df.query_id.nunique(),
        bir=ratio(df.query_id.nunique(), len(valid)),
        raw=raw,
        confirmed=confirmed,
        rejected=rejected,
        pending=pending,
        unchecked_misses=miss_pending,
        pairs=len(df),
        head_pairs=h,
        head_share=ratio(h, len(df)),
        available=int(df.available.sum()),
        absent=len(df) - int(df.available.sum()),
        paired=n,
        s1_count=a,
        s2_count=b,
        s1=ratio(a, n),
        s2=ratio(b, n),
        difference=ratio(b - a, n),
    )
    return dict(
        brand_injection=pd.DataFrame([stats]),
        brand_examples=pd.DataFrame(
            examples, columns=["query_id", "original", "rewrite", "brand"]
        ),
    )
