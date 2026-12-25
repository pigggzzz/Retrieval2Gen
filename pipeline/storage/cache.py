from dataclasses import asdict
from time import perf_counter

import numpy as np
import pandas as pd

from ..schemas import RankResult, RewriteResult
from .repository import atomic, digest, dump, encode, read, save, write


def document_path(folder, text):
    key = digest(text)
    return folder / key[:2] / (key + ".npy")


def load_vector(path):
    import torch

    v = np.load(path, allow_pickle=False)
    if v.ndim != 1 or not np.isfinite(v).all() or abs(np.linalg.norm(v) - 1) > 1e-4:
        raise ValueError(f"Invalid dense embedding: {path}")
    return torch.from_numpy(v)


def save_vector(path, vector):
    array = vector.float().numpy()
    if np.isfinite(array).all():
        with atomic(path) as tmp:
            np.save(tmp, array, allow_pickle=False)


def restore(row):
    x = row["result"].copy()
    if "text" in x:
        return RewriteResult(**x)
    if x["scores"] is not None:
        x["scores"] = {int(k): v for k, v in x["scores"].items()}
    return RankResult(**x)


def payload(req):
    return req if isinstance(req, str) else asdict(req)


def key_for(req, signature, rendered=None):
    return digest(
        dict(version=1, request=payload(req), signature=signature, rendered=rendered)
    )


def shrink(size, enabled=True):
    if size <= 1 or not enabled:
        raise RuntimeError("CUDA OOM: cannot reduce batch further")
    return max(1, size // 2)


class Requests:
    def __init__(self, folder, cache):
        self.folder = folder
        self.cache = cache
        self.records = {}

    def path(self, key):
        return self.cache / key[:2] / (key + ".json")

    def execute(
        self, name, label, jobs, adapter, sig, tracker, batch, mode=None, auto=True
    ):
        generated = mode is not None
        keys = {}
        pending = {}
        rows = {}
        for q, req in jobs.items():
            rendered = (
                [adapter.render(req, mode, retry) for retry in (False, True)]
                if generated
                else None
            )
            if generated:
                for text in rendered:
                    adapter.check(text, mode)
            key = key_for(req, sig, rendered)
            keys[q] = key
            path = self.path(key)
            if key in self.records:
                rows[key] = self.records[key]
            elif path.exists():
                row = read(path)
                if row["result"]["request_key"] != key:
                    raise ValueError("Corrupt cache")
                rows[key] = dict(row, cache_hit=True, links=[])
            else:
                pending[key] = req
        todo = list(pending)
        start = perf_counter()
        oom = i = 0
        durations = []
        peak = None
        while i < len(todo):
            part = todo[i : i + batch]
            reqs = [pending[k] for k in part]
            t = perf_counter()
            adapter.lengths = []
            if name != "bm25":
                adapter.batch = batch
            try:
                if generated:
                    results = (
                        adapter.rewrite(reqs)
                        if mode == "rewrite"
                        else adapter.select(reqs, mode)
                    )
                else:
                    results = adapter.score(reqs)
            except RuntimeError as e:
                if "out of memory" not in str(e).lower():
                    raise
                oom += 1
                tracker.log(dict(oom=oom, batch=batch, completed=i))
                batch = shrink(batch, auto)
                results = None
            if results is None:
                import gc

                import torch

                gc.collect()
                torch.cuda.empty_cache()
                continue
            elapsed = perf_counter() - t
            if name != "bm25":
                from ..models.registry import peak as memory_peak

                peak = memory_peak()
            lengths = adapter.lengths
            for j, (key, v) in enumerate(zip(part, results, strict=True)):
                v.request_key = key
                attempts = adapter.attempts[j] if generated else []
                row = dict(
                    model=name,
                    mode=mode,
                    signature=sig,
                    request=payload(reqs[j]),
                    result=asdict(v),
                    attempts=attempts,
                    elapsed=elapsed / len(part),
                    batch=len(part),
                    peak_bytes=peak,
                    input_tokens=sum(a["input_tokens"] for a in attempts)
                    if generated
                    else (sum(y for _, y in lengths) / len(part) if lengths else None),
                    output_tokens=sum(a["output_tokens"] for a in attempts)
                    if generated
                    else None,
                    truncation_rate=sum(a > b for a, b in lengths) / len(lengths)
                    if lengths
                    else None,
                )
                dump(self.path(key), row)
                rows[key] = dict(row, links=[], cache_hit=False)
                durations.append(row["elapsed"])
            i += len(part)
            if i // tracker.interval != (i - len(part)) // tracker.interval or i == len(
                todo
            ):
                stats = dict(
                    group=label,
                    completed=len(rows),
                    total=len(set(keys.values())),
                    cache_hits=len(rows) - i,
                    success=sum(x["result"]["valid"] for x in rows.values()),
                    retries=sum(len(x["attempts"]) > 1 for x in rows.values()),
                    oom=oom,
                    batch=batch,
                    avg_seconds=float(np.mean(durations)),
                    p95_seconds=float(np.percentile(durations, 95)),
                    throughput=i / (perf_counter() - start),
                    peak_bytes=peak,
                    gpu_utilization=None,
                    memory_bytes=None,
                )
                stats["failed"] = stats["completed"] - stats["success"]
                for col in ("input_tokens", "output_tokens"):
                    vals = [
                        r[col]
                        for r in rows.values()
                        if r[col] is not None and not r["cache_hit"]
                    ]
                    stats[col] = sum(vals) if vals else None
                if peak is not None:
                    import torch

                    stats["memory_bytes"] = torch.cuda.memory_allocated()
                    try:
                        stats["gpu_utilization"] = torch.cuda.utilization(0)
                    except Exception:
                        pass
                tracker.log(stats)
        for q, k in keys.items():
            rows[k]["links"].append([q, label])
        self.records.update(rows)
        tracker.log(
            dict(
                group=label,
                logical=len(keys),
                new_requests=i,
                cache_reuse=len(keys) - i,
            )
        )
        return {q: restore(rows[k]) for q, k in keys.items()}

    def export(self):
        write(
            self.folder / "requests.jsonl",
            "".join(encode(x) + "\n" for x in self.records.values()),
        )
        errors = []
        for k, row in self.records.items():
            for i, a in enumerate(
                row["attempts"] or [{"error": row["result"]["error_code"]}]
            ):
                if a["error"]:
                    errors.append(
                        [k, row["model"], i + 1, a["error"], row["result"]["valid"]]
                    )
        save(
            self.folder / "failures.csv",
            pd.DataFrame(
                errors,
                columns=["request_key", "model", "attempt", "error", "recovered"],
            ),
        )
