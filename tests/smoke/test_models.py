import os

import pytest

from pipeline.config import configure_cuda, load
from pipeline.models.registry import FACTORY, hardware, loaded, peak, resolve
from pipeline.schemas import Candidate, RankRequest


@pytest.mark.skipif(
    os.getenv("R2G_SMOKE") != "1", reason="Requires real local checkpoints and CUDA"
)
@pytest.mark.parametrize("name", list(FACTORY))
def test_real(name):
    cfg = load(visible=os.getenv("R2G_VISIBLE"), mode="disabled")
    import sys

    if "torch" not in sys.modules or not sys.modules["torch"].cuda.is_initialized():
        configure_cuda(cfg)
    info = hardware()
    resolve(cfg, info)
    req = RankRequest(
        "blue cotton shirt",
        tuple(
            Candidate(
                i, f"Title: Blue shirt size {i} " + ("cotton stretch fabric " * (i * 2))
            )
            for i in range(1, 16)
        ),
    )
    with loaded(name, cfg) as model:
        if name == "generator":
            assert model.rewrite([req.query])[0].valid
            for mode in ("ranking", "recommendation"):
                result = model.select([req], mode)[0]
                print(mode, [(a["output"], a["error"]) for a in model.attempts[0]])
                assert result.valid
        else:
            result = model.score([req])[0]
            assert result.valid and len(result.scores) == 15
            model.docs.clear()
            assert model.score([req])[0].scores == pytest.approx(
                result.scores, abs=1e-5
            )
        print(name, info, peak())
        assert peak() > 0
