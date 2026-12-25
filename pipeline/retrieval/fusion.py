from .ranking import ranked


def rrf(left, right, k=60):
    if (
        set(left) != set(right)
        or len(left) != len(set(left))
        or len(left) != len(right)
    ):
        raise ValueError("Full permutations required")
    pos = {v: i for i, v in enumerate(right, 1)}
    return ranked({v: 1 / (k + i) + 1 / (k + pos[v]) for i, v in enumerate(left, 1)})
