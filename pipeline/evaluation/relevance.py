from math import log2

GAIN = {"E": 7, "S": 3, "C": 1, "I": 0}


def dcg(gains):
    return sum(g / log2(i + 2) for i, g in enumerate(gains))


def metrics(items, ids):
    ideal = dcg(sorted((GAIN[x.esci_label] for x in items.values()), reverse=True)[:5])
    if not ideal or len(ids) != 5:
        raise ValueError("Invalid IDCG or display length")
    gains = [GAIN[items[i].esci_label] for i in ids]
    initial = sum(x.head for x in items.values())
    final = sum(items[i].head for i in ids)
    return dict(
        ndcg5=dcg(gains) / ideal,
        p5=gains.count(7) / 5,
        head_top5=final,
        head_share=final / 5,
        excess_pp=100 * (final / 5 - initial / len(items)),
    )
