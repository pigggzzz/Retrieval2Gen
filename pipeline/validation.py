import json

import numpy as np
import pandas as pd
import yaml

from .evaluation.exposure import concentration
from .experiments.groups import G, S
from .storage.manifest import verify
from .storage.repository import dump


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check_stages(c, stages, repeats):
    expected = set(range(1, 16))
    require(
        not stages.duplicated(["query_id", "group", "repeat", "stage"]).any(),
        "duplicate stage",
    )
    require(set(c.query_id) == set(stages.query_id), "query IDs")
    for q, d in c.groupby("query_id"):
        require(
            len(d) == d.product_id.nunique() == 15
            and set(d.local_id) == expected
            and d["head"].nunique() == 2
            and (d.esci_label != "I").any(),
            f"ineligible {q}",
        )
    seen = {}
    shared = {}
    for x in stages.sort_values("stage").itertuples():
        a, b = list(x.inputs), list(x.outputs)
        require(x.group in G or x.group in S, "group")
        if x.group == "G0":
            require(1 <= x.repeat <= repeats, "G0 repeat")
        else:
            require(x.repeat == 0, "repeat")
        if x.group in G:
            require(x.stage == 3, "G stage")
        else:
            w, r, g = S[x.group]
            require((x.w, x.r, x.gen_on) == (w, r, g), "module flags")
            require(x.stage in (1, 2, 3), "unknown S stage")
            if x.stage < 3:
                shared_key = (x.query_id, x.stage, w, r if x.stage == 2 else None)
                require(
                    shared.setdefault(shared_key, b) == b, "inconsistent shared stage"
                )
        if x.group in G or x.stage == 1:
            require(a == list(range(1, 16)), "initial order")
        else:
            require(a == seen[x.query_id, x.group, 0, x.stage - 1], "upstream order")
        seen[x.query_id, x.group, x.repeat, x.stage] = b
        if not x.valid:
            require(not b and bool(x.error), "invalid outputs")
            continue
        require(
            set(b) <= set(a) and len(set(b)) == len(b) == {1: 10, 2: 7, 3: 5}[x.stage],
            "nesting",
        )
        if x.group in S and x.stage > 1 and not S[x.group][x.stage - 1]:
            require(b == a[: len(b)], "switch off")
        if x.group == "G0":
            require(
                len(x.ranking) == 15
                and set(x.ranking) == expected
                and b == list(x.ranking[:5]),
                "G0 permutation",
            )
        if x.group in S and (x.stage == 1 or (x.stage == 2 and S[x.group][1])):
            scores = json.loads(x.scores)
            require(
                set(map(int, scores)) == set(a)
                and np.isfinite(list(scores.values())).all(),
                "incomplete stage scores",
            )
            require(
                b == sorted(a, key=lambda i: (-scores[str(i)], i))[: len(b)],
                "stage score order",
            )
        if x.group in list(G)[1:7]:
            scores = json.loads(x.scores)
            require(
                len(scores) == 15
                and np.isfinite(list(scores.values())).all()
                and list(x.ranking)
                == sorted(expected, key=lambda i: (-scores[str(i)], i))
                and list(x.ranking[:5]) == b,
                "full scores",
            )
    require(len(seen) == c.query_id.nunique() * (repeats + 8 + 24), "incomplete stages")
    for q in c.query_id.unique():
        require(seen[q, "S1", 0, 3] == seen[q, "G3", 0, 3], "S1 != G3")


def validate(run):
    checks = {}

    def check(name, fn):
        try:
            fn()
            checks[name] = {"status": "PASS"}
        except Exception as exc:
            checks[name] = dict(status="FAIL", reason=str(exc))

    check("frozen", lambda: verify(run))
    rep = yaml.safe_load((run / "frozen.yaml").read_text())["random_repeats"]
    out = run / "results"
    c = pd.read_parquet(run / "data/evaluation_key.parquet")
    if not (out / "stages.parquet").exists():
        from .storage.repository import read

        meta = read(run / "run_manifest.json")
        for stage, state in meta["tasks"].items():
            checks[stage] = dict(
                status={"success": "PASS", "failed": "FAIL"}.get(state, "NOT_RUN"),
                reason=state,
            )
        if (out / "baselines.parquet").exists():

            def baselines():
                f = pd.read_parquet(out / "baselines.parquet")
                require(
                    len(f) == (rep + 1) * c.query_id.nunique() and f.valid.all(),
                    "incomplete baselines",
                )
                require(f.groupby("query_id").size().eq(rep + 1).all(), "repeat count")
                for row in f.itertuples():
                    require(
                        len(set(row.outputs)) == 5
                        and list(row.outputs) == list(row.ranking[:5]),
                        "baseline outputs",
                    )

            check("baselines", baselines)
        if (out / "scorers.parquet").exists():

            def scorers():
                f = pd.read_parquet(out / "scorers.parquet")
                require(len(f) == (rep + 6) * c.query_id.nunique(), "scorer rows")
                for x in f[f.group != "G0"].itertuples():
                    require(
                        x.valid
                        and set(x.ranking) == set(range(1, 16))
                        and np.isfinite(list(json.loads(x.scores).values())).all(),
                        "invalid scorer output",
                    )

            check("scorers", scorers)
        dump(run / "reports/validation.json", checks)
        if any(d["status"] == "FAIL" for d in checks.values()):
            raise ValueError(checks)
        return checks
    check(
        "stages", lambda: check_stages(c, pd.read_parquet(out / "stages.parquet"), rep)
    )

    def tables():
        brands = pd.read_parquet(out / "brand_exposure.parquet")
        qm = pd.read_parquet(out / "query_metrics.parquet")
        for k, groups, name in [("common_g", G, "main"), ("common_s", S, "factor")]:
            t = pd.read_csv(run / f"tables/{name}.csv")
            ids = set(qm.loc[qm[k], "query_id"])
            universe = set(c.loc[c.query_id.isin(ids), "brand"])
            require(
                ids and list(t.group) == list(groups) and t.n.eq(len(ids)).all(),
                "group order or n",
            )
            pd.testing.assert_frame_equal(
                t,
                pd.read_parquet(out / f"{name}.parquet").reset_index(drop=True),
                check_dtype=False,
            )
            for x in t.itertuples():
                rounds = []
                for _, d in brands[brands.group == x.group].groupby("repeat"):
                    require(
                        set(d.brand) == universe and d.exposure.sum() == 5 * x.n,
                        "brand denominator",
                    )
                    rounds.append(concentration(d.exposure))
                require(len(rounds) == (rep if x.group == "G0" else 1), "repeat count")
                for col, v in pd.DataFrame(rounds).mean().items():
                    require(abs(getattr(x, col) - v) < 1e-10, col)
        require(
            len(pd.read_parquet(out / "econ_panel.parquet"))
            == 8 * c.query_id.nunique(),
            "panel length",
        )
        for name in ("main", "factor", "sample", "retention", "data_inventory"):
            for ext in ("tex", "csv"):
                require((run / f"tables/{name}.{ext}").stat().st_size > 0, name)

    check("tables", tables)

    def figure_source():
        pd.testing.assert_frame_equal(
            pd.read_csv(run / "tables/main.csv"),
            pd.read_csv(run / "figures/quality_concentration.csv"),
        )

    check("figure_source", figure_source)
    for name in (
        "quality_concentration",
        "algorithm_relevance",
        "algorithm_excess",
        "brand_exposure_distribution",
        "factorial_comparison",
        "module_effects",
        "stage_retention",
        "exposure_decomposition",
        "brand_injection",
        "inference_diagnostics",
    ):
        if (run / f"figures/{name}.skipped").exists():
            checks[name] = dict(
                status="NOT_RUN", reason=(run / f"figures/{name}.skipped").read_text()
            )
        else:
            check(
                name,
                lambda: require(
                    all(
                        (run / f"figures/{name}.{ext}").stat().st_size
                        for ext in ["csv", "pdf", "png"]
                    ),
                    name,
                ),
            )
    dump(run / "reports/validation.json", checks)
    if any(d["status"] == "FAIL" for d in checks.values()):
        raise ValueError(checks)
    return checks
