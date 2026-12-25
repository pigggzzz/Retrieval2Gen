import shutil
import socket
import sys

import pandas as pd
import pytest

from pipeline.config import ROOT, load
from pipeline.evaluation.brand_audit import annotate, import_reviews
from pipeline.evaluation.compute import evaluate
from pipeline.experiments import exp1, exp2
from pipeline.retrieval.ranking import ranked
from pipeline.schemas import RankResult, RewriteResult
from pipeline.storage.manifest import create, seal
from pipeline.storage.repository import dump, encode, save, write
from pipeline.validation import check_stages, validate
from pipeline.visualization import NAMES


@pytest.fixture
def synthetic(tmp_path):
    run = tmp_path / "synthetic"
    cfg = load(mode="disabled")
    meta = create(run, cfg, "synthetic", {}, {})
    data = run / "data"
    rows = []
    for q in ["01", "02"]:
        for i in range(1, 16):
            rows.append(
                dict(
                    query_id=q,
                    product_id=str(i),
                    query="test",
                    local_id=i,
                    text=f"item {i}",
                    brand="acme" if i < 5 else f"b{i}",
                    head=int(i % 2 == 1),
                    unseen=0,
                    esci_label="EESSCIIIIIIIIII"[i - 1],
                )
            )
    c = save(data / "evaluation_key.parquet", rows)
    save(data / "brands.parquet", [dict(brand="acme", head=1)])
    for name in ("aliases", "ambiguous"):
        shutil.copy(ROOT / f"configs/{name}.csv", data)
    save(
        data / "queries_initial.parquet",
        [dict(query_id=q, query="test", original_hits="[]") for q in ["01", "02"]],
    )
    save(data / "flow.csv", [dict(step="eligible", queries=2)])
    dump(
        data / "sampling.json",
        dict(requested=2, threshold=1, ties=1, head_fraction=0.1, truncated_share=0),
    )
    seal(run, meta)
    base = exp1.view(c)
    scores = ranked({i: float(16 - i) for i in range(1, 16)})
    res = {g: {q: scores for q in base} for g in ["G1", "G2", "G3", "G4", "G6", "D1"]}
    res["W"] = {
        "01": RewriteResult("Acme Acme", True),
        "02": RewriteResult("generic", True),
    }
    annotate(data, res["W"])
    for g, reqs in dict(G7=base, G8=base, **exp2.selections(base, res)).items():
        res[g] = {
            q: RankResult([x.local_id for x in req.candidates[:5]], None, True)
            for q, req in reqs.items()
        }
    res["S6"]["02"] = RankResult([], None, False, error_code="ids")
    stages = save(
        run / "results/stages.parquet",
        [*exp1.assemble(base, res, cfg, "synthetic"), *exp2.assemble(base, res)],
    )
    check_stages(c, stages, 100)
    write(
        run / "raw/requests.jsonl",
        encode(
            dict(
                model="synthetic",
                result=dict(request_key="", valid=True),
                cache_hit=False,
                attempts=[],
                elapsed=0.1,
                peak_bytes=None,
                input_tokens=1,
                output_tokens=1,
            )
        )
        + "\n",
    )
    return run


def test_offline(synthetic, monkeypatch):
    from pipeline.orchestrator import report

    def block(*a, **k):
        raise AssertionError("network")

    monkeypatch.setattr(socket, "create_connection", block)
    monkeypatch.setattr(socket.socket, "connect", block)
    for name in ["torch", "transformers", "wandb"]:
        monkeypatch.setitem(sys.modules, name, None)
    stats = evaluate(synthetic)
    assert stats["main"].n.eq(2).all() and stats["factor"].n.eq(1).all()
    assert stats["brand_injection"].iloc[0].bir == 0.5
    assert len(stats["module_pairs"]) == 12 and len(stats["module_means"]) == 3
    report(synthetic)
    assert all(x["status"] == "PASS" for x in validate(synthetic).values())
    for name in NAMES:
        assert all(
            (synthetic / f"figures/{name}.{ext}").stat().st_size
            for ext in ("csv", "pdf", "png")
        )
    pd.testing.assert_frame_equal(
        pd.read_csv(synthetic / "tables/main.csv"),
        pd.read_csv(synthetic / "figures/quality_concentration.csv"),
    )
    panel = pd.read_parquet(synthetic / "results/econ_panel.parquet")
    assert len(panel) == 16 and panel.loc[panel.valid == 0, "p5"].isna().all()


def test_audit(synthetic):
    evaluate(synthetic)
    src = synthetic / "reviews/decisions.csv"
    d = pd.read_csv(src, dtype=str, keep_default_na=False)
    d["decision"] = ["reject", "none"]
    d.loc[2] = ["02", "unknown", "add", "", "manual"]
    d.to_csv(synthetic / "review.csv", index=False)
    import_reviews(synthetic, synthetic / "review.csv")
    before = src.read_bytes()
    x = evaluate(synthetic)["brand_injection"].iloc[0]
    assert (
        x.absent == 1 and x.paired == 0 and x.rejected == 1 and x.status == "reviewed"
    )
    assert before == src.read_bytes()


def test_invalid_stages(synthetic):
    path = synthetic / "results/stages.parquet"
    s = pd.read_parquet(path)
    s.at[0, "outputs"] = [1] * 5
    with pytest.raises(ValueError):
        check_stages(pd.read_parquet(synthetic / "data/evaluation_key.parquet"), s, 100)


def test_zero_hits_and_empty_intersection(synthetic):
    from pipeline.evaluation.brand_audit import audit

    data = synthetic / "data"
    annotate(
        data,
        {
            "01": RewriteResult("plain", True),
            "02": RewriteResult("", False, error_code="empty"),
        },
    )
    stats = audit(synthetic, {}, {})["brand_injection"].iloc[0]
    assert stats.bir == 0 and stats.valid == 1 and stats.invalid == 1
    assert pd.isna(stats.head_share) and pd.isna(stats.s1)
    p = synthetic / "results/stages.parquet"
    stages = pd.read_parquet(p)
    bad = stages.group == "G8"
    stages.loc[bad, "valid"] = False
    stages.loc[bad, "error"] = "ids"
    save(p, stages)
    with pytest.raises(ValueError, match="Empty common"):
        evaluate(synthetic)
    assert not (synthetic / "tables/main.csv").exists()


def test_frozen_input_tampering(synthetic):
    from pipeline.storage.manifest import verify

    verify(synthetic)
    with (synthetic / "data/aliases.csv").open("a") as f:
        f.write("added,acme\n")
    with pytest.raises(ValueError, match="Frozen input"):
        verify(synthetic)
