import re
from collections import Counter
from math import log1p

from ..retrieval.ranking import ranked


def words(text):
    return re.findall("[a-z0-9]+", text.casefold())


class BM25:
    def __init__(self, corpus, k1=1.5, b=0.75):
        self.tf = {text: Counter(words(text)) for text in corpus}
        df = Counter(w for text in corpus for w in self.tf[text])
        self.avg = sum(self.tf[t].total() for t in corpus) / len(corpus) or 1
        self.idf = {
            w: log1p((len(corpus) - n + 0.5) / (n + 0.5)) for w, n in df.items()
        }
        self.k = k1
        self.b = b

    def value(self, q, d):
        tf = self.tf[d]
        adj = self.k * (1 - self.b + self.b * tf.total() / self.avg)
        return sum(
            self.idf[w] * tf[w] * (self.k + 1) / (tf[w] + adj)
            for w in sorted(set(words(q)))
            if tf[w]
        )

    def score(self, requests):
        return [
            ranked({c.local_id: self.value(r.query, c.text) for c in r.candidates})
            for r in requests
        ]
