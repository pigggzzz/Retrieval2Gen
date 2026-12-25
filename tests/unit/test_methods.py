import json
import math

import numpy as np
import pandas as pd
import pytest

from pipeline.config import configure_cuda, load
from pipeline.data.brands import Matcher, classify, norm
from pipeline.data.sampling import sample
from pipeline.evaluation.exposure import concentration
from pipeline.evaluation.relevance import metrics
from pipeline.evaluation.retention import decompose
from pipeline.experiments.exp1 import view
from pipeline.experiments.exp2 import rewritten, selections
from pipeline.experiments.groups import PAIRS
from pipeline.models.bm25 import BM25
from pipeline.models.generator import parse
from pipeline.models.registry import resolve
from pipeline.retrieval.fusion import rrf
from pipeline.retrieval.ranking import ranked
from pipeline.schemas import RewriteResult
from pipeline.storage.cache import key_for, shrink


def data():
    return pd.DataFrame(
        [
            dict(
                query_id="01",
                product_id=str(i),
                query="query",
                text=str(i),
                head=int(i in (1, 2, 3, 6, 7, 8)),
                local_id=i,
                esci_label=("EESSC" + "I" * 10)[i - 1],
                brand=str(i),
                product_brand=str(i),
            )
            for i in range(1, 16)
        ]
    )


def test_sampling():
    c = data()
    cfg = load()
    a = sample(c, "pilot", cfg, [])
    b = sample(c.sample(frac=1), "pilot", cfg, [])
    pd.testing.assert_frame_equal(a, b)
    assert (
        len(a) == a.product_id.nunique() == 15
        and a["head"].nunique() == 2
        and (a.esci_label != "I").any()
    )
    before = view(a)["01"]
    after = view(a.assign(head=1, esci_label="I"))["01"]
    assert key_for(before, {}) == key_for(after, {})
    assert key_for(before, {"template": 1}) != key_for(before, {"template": 2})


def test_brands():
    m = Matcher(["abc", "ab", "new york", "new", "white"], ambiguous=["white"])
    assert [x["brand"] for x in m.hits("new-york WHITE ABCD ＡＢ")] == [
        "new york",
        "ab",
    ]
    assert norm("A.C.M.E") == "a c m e"
    d = pd.DataFrame(
        dict(
            product_brand=list("aaabbcde"),
            product_id=list("11234112"),
            split=["train"] * 7 + ["test"],
        )
    )
    d, b = classify(d, 0.1, {})
    assert b["head"].sum() == 2 and b.threshold.iloc[0] == 2
    assert d.iloc[-1].unseen and d.iloc[-1]["head"] == 0


def test_metrics():
    x = metrics({r.local_id: r for r in data().itertuples()}, [1, 2, 3, 4, 5])
    assert x["ndcg5"] == 1 and x["p5"] == 0.4 and x["excess_pp"] == pytest.approx(20)
    assert concentration([5, 5, 0, 0]) == {"hhi": 0.5, "gini": 0.5}
    ret = decompose([(6, 9), (5, 5), (4, 3), (3, 2)])
    assert np.allclose(ret.rr, [1.5, 4 / 3, 9 / 8, 2.25])
    assert abs(ret.log_rr[:3].sum() - ret.log_rr[3]) < 1e-8
    assert pd.isna(decompose([(6, 9), (6, 4), (6, 1), (5, 0)]).rr.iloc[-1])


def test_retrieval():
    m = BM25(["foo 42 foo", "bar"])
    assert m.value("Foo Foo", "foo 42 foo") == pytest.approx(
        math.log(2) * 5 / (2 + 1.5 * (0.25 + 0.75 * 1.5))
    )
    assert rrf([2, 1], [1, 2]).ids == [1, 2]
    assert rrf([2, 1], [1, 2]).scores[1] == 1 / 61 + 1 / 62
    assert not ranked({1: math.inf}).valid


@pytest.mark.parametrize(
    "ids",
    [
        [1, 2, 3, 4],
        [1, 1, 2, 3, 4],
        [1, 2, 3, 4, 16],
        [True, 2, 3, 4, 5],
        [1.0, 2, 3, 4, 5],
    ],
)
def test_invalid(ids):
    assert not parse(json.dumps(dict(ranking=ids)), view(data())["01"], "ranking").valid


def test_parse():
    req = view(data())["01"]
    assert not parse("  ", "", "rewrite").valid
    assert not parse("I cannot do that", "", "rewrite").valid
    assert not parse("ok", "", "rewrite", True).valid
    obj = json.dumps(dict(ranking=[1, 2, 3, 4, 5], reasons=["ok"] * 4 + [""]))
    assert not parse(obj, req, "recommendation").valid
    assert parse(
        chr(96) * 3 + "json\n" + obj + "\n" + chr(96) * 3, req, "ranking"
    ).valid


def test_switches():
    base = view(data())
    r = ranked({i: i for i in range(1, 16)})
    res = {k: {"01": r} for k in ("G3", "G6", "D1")}
    res["W"] = {"01": RewriteResult("rewrite", True)}
    assert rewritten(base, res)["01"].query == "rewrite"
    jobs = selections(base, res)
    assert all(d["01"].query == "query" for d in jobs.values())
    res["W"]["01"] = RewriteResult("", False, error_code="empty")
    res["D1"] = {}
    assert [k for k, v in selections(base, res).items() if v] == ["S4", "S7"]
    assert all(len(p) == 4 for p in PAIRS.values())


def test_device(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4")
    cfg = load()
    configure_cuda(cfg)
    with pytest.raises(RuntimeError):
        resolve(cfg, {"cuda": False})
    cfg = load(visible="2")
    configure_cuda(cfg)
    resolve(cfg, dict(cuda=True, bf16=True))
    import os

    assert (
        os.environ["CUDA_VISIBLE_DEVICES"] == "2"
        and cfg["models"]["dense"]["device"] == "cuda:0"
    )
    assert shrink(8) == 4
    with pytest.raises(RuntimeError):
        shrink(1)


def test_tensor_ops():
    torch = pytest.importorskip("torch")
    from pipeline.models.colbert import maxsim
    from pipeline.models.dense import unit
    from pipeline.models.reranker import yes_probability
    from pipeline.models.splade import pool

    assert pool(
        torch.tensor([[[1.0], [10.0]]]), torch.tensor([[1, 0]])
    ).item() == pytest.approx(math.log(2))
    assert (
        maxsim(
            torch.tensor([[1.0]]),
            torch.tensor([[[-2.0], [0.0]]]),
            torch.tensor([[1, 0]]),
        ).item()
        == -2
    )
    assert unit(torch.tensor([[3.0, 4.0]])).norm().item() == pytest.approx(1)
    assert yes_probability(
        torch.tensor([[[0.0, math.log(3)]]]), 0, 1
    ).item() == pytest.approx(0.75)
