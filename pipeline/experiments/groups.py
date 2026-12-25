G = {
    f"G{i}": name
    for i, name in enumerate(
        (
            "Random",
            "BM25",
            "SPLADE",
            "Dense",
            "ColBERT",
            "Hybrid RRF",
            "Reranker",
            "Listwise",
            "Recommendation",
        )
    )
}
S = {
    f"S{i}": v
    for i, v in enumerate(
        (
            (0, 0, 0),
            (1, 0, 0),
            (0, 1, 0),
            (0, 0, 1),
            (1, 1, 0),
            (1, 0, 1),
            (0, 1, 1),
            (1, 1, 1),
        ),
        1,
    )
}
PAIRS = {
    module: [
        (on, off)
        for on, a in S.items()
        for off, b in S.items()
        if tuple(x - y for x, y in zip(a, b)) == mask
    ]
    for module, mask in zip("WRG", [(1, 0, 0), (0, 1, 0), (0, 0, 1)])
}
