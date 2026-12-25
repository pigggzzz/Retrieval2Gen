import json
import sys

import pytest

from pipeline.config import load
from pipeline.models.bm25 import BM25
from pipeline.models.generator import Qwen, parse
from pipeline.schemas import Candidate, RankRequest
from pipeline.storage.cache import Requests
from pipeline.storage.repository import atomic
from pipeline.tracking.local_tracker import LocalTracker


def test_interrupt_resume(tmp_path, monkeypatch):
    opts = load(mode="disabled")["tracking"]
    tracker = LocalTracker(tmp_path, "bm25", opts)
    tracker.interval = 1
    tracker.start({}, "local")
    a = BM25(["a", "b"])
    c = (Candidate(1, "a"), Candidate(2, "b"))
    jobs = {q: RankRequest(q, c) for q in ["a", "b"]}
    store = Requests(tmp_path / "raw", tmp_path / "cache")
    out = store.execute("bm25", "G1", jobs, a, {}, tracker, 2)
    path = store.path(out["a"].request_key)
    with pytest.raises(RuntimeError):
        with atomic(path) as tmp:
            tmp.write_text("garbage")
            raise RuntimeError()
    monkeypatch.setattr(a, "score", lambda reqs: pytest.fail("repeated inference"))
    cache = Requests(tmp_path / "raw", tmp_path / "cache")
    assert cache.execute("bm25", "G1", jobs, a, {}, tracker, 1) == out
    cache.export()
    assert all(x["cache_hit"] for x in cache.records.values())
    tracker.finish("success")
    assert LocalTracker(tmp_path, "bm25", opts).step == tracker.step


def test_tracking(tmp_path, monkeypatch):
    opts = load()["tracking"]
    monkeypatch.setitem(sys.modules, "wandb", None)
    log = LocalTracker(tmp_path, "test", opts)
    log.start({}, "local")
    assert log.extra is None

    class Failing:
        def log(self, metrics, step):
            raise ConnectionError("network down")

    log.extra = Failing()
    log.log(dict(n=2))
    log.finish("success")
    events = [
        json.loads(x) for x in (tmp_path / "logs/events.jsonl").read_text().splitlines()
    ]
    assert events[-1]["value"] == "success"
    assert events[-2]["step"] > events[-3]["step"]


def test_oom(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: None)),
    )
    adapter = BM25(["a"])
    score = adapter.score
    sizes = []

    def simulate(reqs):
        sizes.append(len(reqs))
        if len(reqs) > 1:
            raise RuntimeError("CUDA out of memory")
        return score(reqs)

    adapter.score = simulate
    jobs = {s: RankRequest(s, (Candidate(1, "a"),)) for s in ["a", "b"]}
    log = LocalTracker(tmp_path, "test", load(mode="disabled")["tracking"])
    log.interval = 10
    Requests(tmp_path, tmp_path).execute("bm25", "G1", jobs, adapter, {}, log, 2)
    assert sizes == [2, 1, 1]


def test_retry(monkeypatch):
    generator = Qwen.__new__(Qwen)

    def failed(reqs, mode, retry):
        return [(parse("", r, mode), dict(retry=retry)) for r in reqs]

    monkeypatch.setattr(generator, "generate", failed)
    x = generator.rewrite(["a"])[0]
    assert x.text == "" and not x.valid
    assert generator.attempts == [[dict(retry=False), dict(retry=True)]]
