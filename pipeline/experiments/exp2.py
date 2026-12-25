from ..schemas import RankRequest
from .exp1 import stage
from .groups import S


def rewritten(base, res):
    return {
        q: RankRequest(x.text, base[q].candidates)
        for q, x in res["W"].items()
        if x.valid
    }


def paths(base, res):
    for g, (w, r, gen) in S.items():
        for q, req in base.items():
            ids = [c.local_id for c in req.candidates]
            keys = [res["W"][q].request_key] if w else []
            dense = res["D1" if w else "G3"].get(q)
            if dense:
                keys.append(dense.request_key)
            top10 = dense.ids[:10] if dense and dense.valid else []
            yield stage(
                q,
                g,
                1,
                ids,
                top10,
                keys,
                dense.scores if dense else None,
                None if top10 else "upstream_failed",
            )
            rr = res["G6"][q]
            if r and top10:
                keys = keys + [rr.request_key]
                order = [i for i in rr.ids if i in top10]
                scores = {i: rr.scores[i] for i in top10} if rr.valid else None
            else:
                order, scores = top10, None
            yield stage(
                q,
                g,
                2,
                top10,
                order[:7],
                keys,
                scores,
                None if order else "upstream_failed",
                ranking=order,
            )


def selections(base, res):
    groups = {g: {} for g, (_, _, gen) in S.items() if gen}
    for row in paths(base, res):
        g, q = row["group"], row["query_id"]
        if row["stage"] == 2 and row["valid"] and g in groups:
            req = base[q]
            by = {c.local_id: c for c in req.candidates}
            groups[g][q] = RankRequest(req.query, tuple(by[i] for i in row["outputs"]))
    return groups


def assemble(base, res):
    for row in paths(base, res):
        yield row
        if row["stage"] != 2:
            continue
        q, g, ids, keys = (
            row["query_id"],
            row["group"],
            row["outputs"],
            row["request_keys"],
        )
        if ids and S[g][2]:
            x = res[g][q]
            yield stage(q, g, 3, ids, x.ids, keys + [x.request_key], error=x.error_code)
        else:
            yield stage(q, g, 3, ids, ids[:5], keys, error=row["error"])
