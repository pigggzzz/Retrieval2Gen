from math import isfinite

from ..schemas import RankResult


def ranked(scores):
    if not scores or not all(map(isfinite, scores.values())):
        return RankResult([], None, False, error_code="nonfinite")
    return RankResult(sorted(scores, key=lambda i: (-scores[i], i)), scores, True)
