from typing import Protocol

from ..retrieval.ranking import ranked
from ..schemas import RankRequest, RankResult, RewriteResult


class Scorer(Protocol):
    def score(self, requests: list[RankRequest]) -> list[RankResult]: ...


class Generator(Protocol):
    def rewrite(self, queries: list[str]) -> list[RewriteResult]: ...
    def select(self, requests: list[RankRequest], mode: str) -> list[RankResult]: ...


class Adapter:
    def __init__(self, path, device, dtype, batch):
        self.device = device
        self.dtype = dtype
        self.batch = batch
        self.docs = {}
        self.lengths = []
        self.load(str(path))
        self.model.eval()

    def score(self, requests):
        out = []
        for r in requests:
            values = self.values(r)
            out.append(
                ranked(
                    {
                        c.local_id: float(v)
                        for c, v in zip(r.candidates, values, strict=True)
                    }
                )
            )
        return out

    def chunks(self, items):
        for i in range(0, len(items), self.batch):
            yield items[i : i + self.batch]

    def measure(self, tok, texts, limit):
        for ids in tok(texts, add_special_tokens=True, truncation=False)["input_ids"]:
            self.lengths.append((len(ids), min(len(ids), limit)))

    def vectors(self, r):
        # Model-specific disk caches contain only document representations.
        if hasattr(self, "vector_dir"):
            from ..storage.cache import document_path, load_vector, save_vector

            for c in r.candidates:
                if c.text not in self.docs:
                    path = document_path(self.vector_dir, c.text)
                    if path.exists():
                        self.docs[c.text] = load_vector(path)
        missing = list(
            dict.fromkeys(c.text for c in r.candidates if c.text not in self.docs)
        )
        for texts in self.chunks(missing):
            for t, v in zip(texts, self.embed(texts, False), strict=True):
                self.docs[t] = v.detach().cpu().clone()
                if hasattr(self, "vector_dir"):
                    save_vector(document_path(self.vector_dir, t), self.docs[t])
        return self.embed([r.query], True)[0], [self.docs[c.text] for c in r.candidates]
