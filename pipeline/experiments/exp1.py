from ..data.sampling import rng
from ..retrieval.fusion import rrf
from ..schemas import Candidate, RankRequest, RankResult
from ..storage.repository import encode
from .groups import G, S


def view(df):
    return {
        qid: RankRequest(
            d["query"].iloc[0],
            tuple(Candidate(x.local_id, x.text) for x in d.itertuples()),
        )
        for qid, d in df.sort_values("local_id").groupby("query_id")
    }


def stage(
    q,
    group,
    stage,
    inputs,
    outputs,
    keys=(),
    scores=None,
    error=None,
    repeat=0,
    ranking=None,
):
    w, r, gen_on = S.get(group, (None, None, None))
    return dict(
        query_id=q,
        group=group,
        w=w,
        r=r,
        gen_on=gen_on,
        repeat=repeat,
        stage=stage,
        inputs=inputs,
        outputs=outputs,
        ranking=ranking if ranking is not None else outputs,
        scores=encode(scores or {}),
        valid=not error,
        error=error,
        request_keys=list(keys),
    )


def assemble(base, res, cfg, split, groups=tuple(G)):
    for q, req in base.items():
        ids = [c.local_id for c in req.candidates]
        for i in range(1, cfg["random_repeats"] + 1):
            order = rng(cfg["seed"], split, q, "G0", i).permutation(ids).tolist()
            yield stage(q, "G0", 3, ids, order[:5], repeat=i, ranking=order)
        for g in groups[1:]:
            if g == "G5":
                a, b = res["G1"][q], res["G3"][q]
                x = (
                    rrf(a.ids, b.ids, cfg["rrf_k"])
                    if a.valid and b.valid
                    else RankResult([], None, False, error_code="upstream_failed")
                )
                keys = [a.request_key, b.request_key]
            else:
                x = res[g][q]
                keys = [x.request_key]
            yield stage(
                q, g, 3, ids, x.ids[:5], keys, x.scores, x.error_code, ranking=x.ids
            )
