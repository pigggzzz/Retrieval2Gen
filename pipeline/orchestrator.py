import os
import shutil
import time
from contextlib import contextmanager
from uuid import uuid4

import pandas as pd
import yaml

from .config import ROOT
from .data.download import complete, fetch, inputs, weights
from .data.sampling import freeze
from .evaluation.brand_audit import annotate, import_reviews
from .evaluation.compute import evaluate
from .experiments import exp1, exp2
from .storage.cache import Requests, restore
from .storage.manifest import create, now, seal, source, verify
from .storage.repository import checksum, digest, dump, read, save
from .tracking.local_tracker import LocalTracker
from .validation import check_stages, validate

STEPS = [
    "freeze",
    "bm25",
    "splade",
    "colbert",
    "dense",
    "reranker",
    "rewrite",
    "dense_rewrite",
    "generation",
    "assemble",
    "evaluate",
    "report",
]
INFERENCE = STEPS[1 : STEPS.index("assemble")]
MODELS = dict(rewrite="generator", generation="generator", dense_rewrite="dense")


def doctor(cfg, folder):
    from .models.registry import hardware, snapshot

    return dict(
        hardware=hardware(),
        free_bytes=shutil.disk_usage(ROOT).free,
        files={k: p.exists() for k, p in inputs(folder).items()},
        models={k: complete(snapshot(s)) for k, s in cfg["models"].items()},
    )


def jobs(task, base, res):
    if task == "generation":
        return [("G7", base, "ranking"), ("G8", base, "recommendation")] + [
            (k, v, "recommendation") for k, v in exp2.selections(base, res).items()
        ]
    if task == "rewrite":
        return [("W", {q: r.query for q, r in base.items()}, "rewrite")]
    if task == "dense":
        return [("G3", base, None)]
    if task == "dense_rewrite":
        return [("D1", exp2.rewritten(base, res), None)]
    return [
        (
            {"bm25": "G1", "splade": "G2", "colbert": "G4", "reranker": "G6"}[task],
            base,
            None,
        )
    ]


def infer(run, cfg, meta, base, task, res, cache, log):
    from .models.bm25 import BM25
    from .models.registry import loaded, peak

    name = MODELS.get(task, task)
    inf = cfg["runtime"]["inference"]
    requests = jobs(task, base, res)
    start = time.perf_counter()
    if name == "bm25":
        ids = pd.read_parquet(
            run / "data/candidates.parquet", columns=["product_id", "text"]
        )
        corpus = (
            ids.drop_duplicates("product_id").sort_values("product_id").text.tolist()
        )
        adapter = BM25(corpus, **cfg["bm25"])
        res["G1"] = cache.execute(
            name,
            "G1",
            base,
            adapter,
            dict(
                model="bm25",
                implementation=checksum(ROOT / "pipeline/models/bm25.py"),
                corpus=digest(corpus),
                **cfg["bm25"],
            ),
            log,
            inf["batch_size"],
        )
        return
    if not any(reqs for _, reqs, _ in requests):
        res.update({label: {} for label, _, _ in requests})
        return
    spec = cfg["models"][name]
    from .models.registry import snapshot

    if not complete(snapshot(spec)):
        raise FileNotFoundError(
            f"Incomplete {name}. Run python -m pipeline fetch --models-only"
        )
    with loaded(name, cfg) as model:
        from .models.generator import RETRY, SHORT

        sig = dict(
            model=name,
            revision=spec["revision"],
            tokenizer=spec["tokenizer_revision"],
            dtype=spec["dtype"],
            device=spec["device"],
            device_id=meta["hardware"].get("uuid"),
            batch_size=spec["batch_size"],
            implementation=digest(
                [
                    checksum(ROOT / f"pipeline/models/{module}.py")
                    for module in (name, "base")
                ]
            ),
            packages={
                k: meta["packages"].get(k)
                for k in (
                    "torch",
                    "transformers",
                    "sentence-transformers",
                    "colbert-ai",
                )
            },
            prompt=getattr(model, "prompt", None),
        )
        if name == "dense":
            model.vector_dir = ROOT / "cache/vectors" / digest(sig)
        for label, reqs, mode in requests:
            signature = dict(sig)
            if mode:
                signature.update(
                    template=meta["prompts"][mode],
                    mode=mode,
                    retry=SHORT if mode == "rewrite" else RETRY,
                    decoding=dict(
                        do_sample=False, num_beams=1, max_new_tokens=model.budget(mode)
                    ),
                )
            res[label] = cache.execute(
                name,
                label,
                reqs,
                model,
                signature,
                log,
                spec["batch_size"],
                mode,
                inf["auto_batch_size"],
            )
        meta["resources"][task] = dict(
            cold_seconds=model.cold,
            inference_seconds=time.perf_counter() - start - model.cold,
            peak_bytes=peak(),
            dtype=spec["dtype"],
            prompt=sig["prompt"],
        )
    if task == "rewrite":
        annotate(run / "data", res["W"])


@contextmanager
def event(run, cfg, meta, task):
    opts = cfg["tracking"]
    log = LocalTracker(run, task, opts)
    log.interval = opts["log_interval"]
    meta["tasks"][task] = "running"
    dump(run / "run_manifest.json", meta)
    log.start(
        {
            k: meta[k]
            for k in ("split", "seed", "hardware", "source", "prompts", "models")
        }
        | {"task": task, "config_sha": meta["config_sha"]},
        run.name,
    )
    print(run.name, task, flush=True)
    try:
        yield log
        meta["tasks"][task] = "success"
    except BaseException as e:
        meta["tasks"][task] = "failed"
        for later in STEPS[STEPS.index(task) + 1 :]:
            if meta["tasks"].get(later) != "success":
                meta["tasks"][later] = "upstream_failed"
        meta.update(status="failed", ended=now(), error=type(e).__name__)
        dump(
            run / "reports/validation.json",
            {
                k: dict(
                    status="PASS"
                    if v == "success"
                    else "FAIL"
                    if v == "failed"
                    else "NOT_RUN",
                    reason=v,
                )
                for k, v in meta["tasks"].items()
            },
        )
        raise
    finally:
        log.finish(meta["tasks"][task])
        dump(run / "run_manifest.json", meta)


def launch(cfg, folder, split, resume, until, stage=None):
    from .data.download import inspect
    from .models.registry import hardware, resolve, tokenizer

    info = hardware()
    if info["cuda"] or until not in ("freeze", "bm25"):
        resolve(cfg, info)
    for spec in cfg["models"].values():
        if len(spec["revision"]) != 40:
            raise ValueError("Pin a model commit SHA in models.yaml")
        spec["tokenizer_revision"] = spec["revision"]
    files = {k: inspect(p, k) for k, p in inputs(folder).items()}
    alias = ROOT / "runs" / split
    identity = digest({k: v for k, v in cfg.items() if k != "tracking"})
    run = None
    if (resume or stage) and alias.is_symlink():
        previous = verify(alias)
        prior = yaml.safe_load((alias / "frozen.yaml").read_text())
        if (
            previous["inputs"] == files
            and previous["source"] == source()
            and previous["hardware"] == info
            and digest({k: v for k, v in prior.items() if k != "tracking"}) == identity
        ):
            run = alias.resolve()
            meta = previous
    if run is None:
        run = alias.with_name(f"{split}-{identity[:8]}-{uuid4().hex[:8]}")
        meta = create(run, cfg, split, info, files)
        tmp = alias.with_name(run.name + ".latest")
        tmp.symlink_to(run.name)
        os.replace(tmp, alias)
        meta["tasks"] = dict.fromkeys(STEPS, "pending")
    if stage and STEPS.index(stage) > STEPS.index(until):
        raise ValueError("--stage must precede --until")
    meta["status"] = "running"
    meta.pop("error", None)
    for name, state in meta["tasks"].items():
        if state == "upstream_failed":
            meta["tasks"][name] = "pending"
    if meta["tasks"]["freeze"] != "success":
        with event(run, cfg, meta, "freeze"):
            (run / "data").mkdir(exist_ok=True)
            for name in cfg["dictionary"]:
                shutil.copyfile(ROOT / f"configs/{name}.csv", run / f"data/{name}.csv")
            tok = tokenizer(cfg)
            freeze(folder, run / "data", cfg, split, tok)
            from .models.generator import preflight
            from .models.registry import snapshot

            limit = read(snapshot(cfg["models"]["generator"]) / "config.json")[
                "max_position_embeddings"
            ]
            view = exp1.view(pd.read_parquet(run / "data/inference_view.parquet"))
            save(
                run / "data/context_budget.csv",
                preflight(tok, cfg, view, limit),
                ["query_id", "mode", "retry"],
            )
            seal(run, meta)
    cache = Requests(run / "raw", ROOT / "cache/requests")
    base = exp1.view(pd.read_parquet(run / "data/inference_view.parquet"))
    res = {}
    for task in STEPS[1 : STEPS.index(until) + 1]:
        if (
            task in INFERENCE
            and meta["tasks"][task] == "success"
            and task != stage
            and all(
                cache.path(k).is_file()
                for label, _, _ in jobs(task, base, res)
                for k in read(run / f"raw/{label}.json").values()
            )
        ):
            for label, reqs, _ in jobs(task, base, res):
                res[label] = {}
                for q, k in read(run / f"raw/{label}.json").items():
                    if k not in cache.records:
                        cache.records[k] = dict(
                            read(cache.path(k)), links=[], cache_hit=True
                        )
                    cache.records[k]["links"].append([q, label])
                    res[label][q] = restore(cache.records[k])
                if set(reqs) != set(res[label]):
                    raise ValueError("Resume key mismatch")
            continue
        with event(run, cfg, meta, task) as log:
            if task in INFERENCE:
                infer(run, cfg, meta, base, task, res, cache, log)
                for label, _, _ in jobs(task, base, res):
                    dump(
                        run / f"raw/{label}.json",
                        {q: x.request_key for q, x in res[label].items()},
                    )
                cache.export()
                if task == "reranker":
                    save(
                        run / "results/scorers.parquet",
                        list(
                            exp1.assemble(
                                base, res, cfg, split, groups=tuple(exp1.G)[:7]
                            )
                        ),
                        ["query_id", "group", "repeat", "stage"],
                    )
                if task == "bm25":
                    save(
                        run / "results/baselines.parquet",
                        list(exp1.assemble(base, res, cfg, split, groups=("G0", "G1"))),
                        ["query_id", "group", "repeat", "stage"],
                    )
            elif task == "assemble":
                stages = pd.DataFrame(
                    [*exp1.assemble(base, res, cfg, split), *exp2.assemble(base, res)]
                )
                check_stages(
                    pd.read_parquet(run / "data/evaluation_key.parquet"),
                    stages,
                    cfg["random_repeats"],
                )
                save(
                    run / "results/stages.parquet",
                    stages,
                    ["query_id", "group", "repeat", "stage"],
                )
            elif task == "evaluate":
                stats = evaluate(run)
                fail = stats["failures"].set_index("group")
                for t in ("main", "factor"):
                    for row in stats[t].to_dict("records"):
                        log.log(
                            dict(
                                stage="final",
                                failure_rate=float(
                                    fail.at[row["group"], "failure_rate"]
                                ),
                                **row,
                            )
                        )
            else:
                report(run)
                validate(run)
    status = "partial"
    if until == "report":
        meta["decisions_sha"] = checksum(run / "reviews/decisions.csv")
        status = (
            "pending_review"
            if pd.read_parquet(run / "results/brand_injection.parquet").status.iloc[0]
            == "provisional"
            else "success"
        )
    if until != "report":
        if STEPS.index(until) < STEPS.index("assemble"):
            try:
                validate(run)
            except Exception:
                meta.update(ended=now(), status="failed", error="validation")
                dump(run / "run_manifest.json", meta)
                raise
        else:
            dump(
                run / "reports/validation.json",
                {
                    k: dict(status="PASS" if v == "success" else "NOT_RUN", reason=v)
                    for k, v in meta["tasks"].items()
                },
            )
    meta.update(ended=now(), status=status)
    dump(run / "run_manifest.json", meta)
    return str(run)


def report(run):
    from .reporting.summary import summary
    from .reporting.tables import tables
    from .visualization import visualize

    tables(run)
    summary(run)
    visualize(run)


def dispatch(args, cfg):
    folder = ROOT / (args.data_dir or "data/raw")
    if args.command == "doctor":
        return doctor(cfg, folder)
    if args.command == "fetch":
        if not args.models_only:
            fetch(folder)
        if not args.data_only:
            weights(cfg, True)
        return
    if args.command == "run":
        return launch(cfg, folder, args.split, args.resume, args.until, args.stage)
    run = (ROOT / args.run).resolve()
    meta = verify(run)
    if args.command == "validate":
        try:
            return validate(run)
        except Exception:
            meta.update(ended=now(), status="failed", error="validation")
            dump(run / "run_manifest.json", meta)
            raise
    if args.command == "visualize":
        from .visualization import visualize

        return visualize(run, args.figure)
    if args.command == "audit" and args.import_file:
        import_reviews(run, ROOT / args.import_file)
    check_stages(
        pd.read_parquet(run / "data/evaluation_key.parquet"),
        pd.read_parquet(run / "results/stages.parquet"),
        yaml.safe_load((run / "frozen.yaml").read_text())["random_repeats"],
    )
    stats = evaluate(run)
    if args.command in ("report", "audit"):
        report(run)
        validate(run)
        meta["status"] = (
            "pending_review"
            if stats["brand_injection"].status.iloc[0] == "provisional"
            else "success"
        )
        meta["decisions_sha"] = checksum(run / "reviews/decisions.csv")
        dump(run / "run_manifest.json", meta)
    return str(run)
