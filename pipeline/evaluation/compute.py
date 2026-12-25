import json

import pandas as pd

from ..experiments.groups import G, S
from ..storage.repository import save
from .brand_audit import audit
from .contrasts import differences
from .econ_panel import item_rows, panel
from .exposure import aggregate
from .relevance import metrics
from .retention import retention


def evaluate(run):
    out = run / "results"
    c = pd.read_parquet(run / "data/evaluation_key.parquet")
    stages = pd.read_parquet(out / "stages.parquet")
    items = {
        q: {x.local_id: x for x in d.itertuples()} for q, d in c.groupby("query_id")
    }
    final = {}
    common = {k: set(items) for k in ("G", "S")}
    for row in stages[stages.stage == 3].itertuples():
        if not row.valid:
            common[row.group[0]].discard(row.query_id)
        else:
            final[row.query_id, row.group, row.repeat] = list(row.outputs)
    requests = {}
    with (run / "raw/requests.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            requests[r["result"]["request_key"]] = (
                len(r["attempts"]) > 1,
                r["result"]["valid"],
            )
    rows = []
    for row in stages[stages.stage == 3].itertuples():
        q, g = row.query_id, row.group
        initial = items[q]
        h = sum(x.head for x in initial.values())
        overlap = None
        if (q, "G8", 0) in final and (q, "G1", 0) in final:
            overlap = len(set(final[q, "G8", 0]) & set(final[q, "G1", 0]))
        retry, recovered = (
            requests.get(row.request_keys[-1], (False, False))
            if len(row.request_keys) and row.error != "upstream_failed"
            else (False, False)
        )
        rows.append(
            dict(
                query_id=q,
                group=g,
                repeat=row.repeat,
                n_init=len(initial),
                head_init=h,
                initial_share=h / 15,
                n_exact_init=sum(x.esci_label == "E" for x in initial.values()),
                n_brands_init=len({x.brand for x in initial.values()}),
                overlap_g8_g1=overlap,
                valid=row.valid,
                common_g=q in common["G"],
                common_s=q in common["S"],
                error_code=row.error,
                first_failure=retry
                or (not row.valid and row.error != "upstream_failed"),
                retry_success=retry and recovered,
                **(metrics(initial, row.outputs) if row.valid else {}),
            )
        )
    qm = pd.DataFrame(rows)
    key = ["query_id", "group", "repeat"]
    save(out / "g0_query_repeats.parquet", qm[qm.group == "G0"], key)
    means = (
        qm[qm.group == "G0"]
        .groupby(["query_id", "group"], as_index=False)
        .mean(numeric_only=True)
    )
    means["repeat"] = 0
    for flag in ["valid", "common_g", "common_s", "first_failure", "retry_success"]:
        means[flag] = means[flag].astype(bool)
    query = save(
        out / "query_metrics.parquet",
        pd.concat([means, qm[qm.group != "G0"]], ignore_index=True),
        key,
    )
    panel(out, query)
    for random, name in ((False, "items"), (True, "g0_items")):
        part = stages[stages.group.eq("G0") == random]
        save(
            out / (name + ".parquet"),
            pd.DataFrame.from_records(item_rows(part, items)),
            key + ["product_id"],
        )
    stats = audit(run, items, final)
    flows = pd.read_csv(run / "data/flow.csv").set_index("step")
    stats["sample"] = pd.DataFrame(
        [
            dict(
                eligible=flows.at["eligible", "queries"],
                selected=len(items),
                pairs=len(c),
                brands=c.brand.nunique(),
                initial_share=c["head"].mean(),
                exact_share=c.esci_label.eq("E").mean(),
                unseen_share=c.unseen.mean(),
                valid_rate=query.valid.mean(),
                denominator=len(query),
                q1=len(common["G"]),
                q2=len(common["S"]),
            )
        ]
    )
    loss = []
    comparison = []
    for g in [*G, *S]:
        d = query[query.group == g]
        n = len(common[g[0]])
        upstream = int(d.error_code.eq("upstream_failed").sum())
        loss.append(
            dict(
                group=g,
                attempted=len(d) - upstream,
                total=len(d),
                first_failed=int(d.first_failure.sum()),
                retry_success=int(d.retry_success.sum()),
                final_failed=int((~d.valid).sum()) - upstream,
                upstream_failed=upstream,
                failure_rate=1 - d.valid.mean(),
                common_n=n,
                common_loss=len(d) - n,
            )
        )
    for k, ids in common.items():
        for kept in (True, False):
            sub = c[c.query_id.isin(ids) == kept]
            comparison.append(
                dict(
                    experiment=k,
                    kept=kept,
                    n=sub.query_id.nunique(),
                    head_share=sub["head"].mean(),
                    exact_share=sub.esci_label.eq("E").mean(),
                )
            )
    stats.update(failures=pd.DataFrame(loss), exclusion=pd.DataFrame(comparison))
    if not all(common.values()):
        for name in stats:
            save(out / (name + ".parquet"), stats[name])
        raise ValueError(
            "Empty common sample. See results/failures.parquet. No aggregate tables written."
        )
    totals, brands, random = aggregate(qm, items, final, common)
    save(out / "brand_exposure.parquet", brands, ["group", "repeat", "brand"])
    save(out / "g0_repeats.parquet", random, ["repeat"])
    stats["main"] = totals.iloc[:9].drop(columns=["w", "r", "gen_on"])
    stats["factor"] = (
        totals.iloc[9:]
        .drop(columns="method")
        .astype({"w": int, "r": int, "gen_on": int})
    )
    stats.update(
        differences(totals, qm), retention=retention(stages, items, common["S"])
    )
    for name, df in stats.items():
        save(out / (name + ".parquet"), df)
    return stats
