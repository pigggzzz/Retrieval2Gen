from .base import Adapter


def maxsim(q, d, mask):
    scores = d.float() @ q.float().T
    return (
        scores.masked_fill(~mask.bool().unsqueeze(-1), float("-inf"))
        .amax(dim=1)
        .sum(-1)
    )


class ColBERT(Adapter):
    def load(self, path):
        from colbert.infra import ColBERTConfig
        from colbert.modeling.checkpoint import Checkpoint

        self.model = Checkpoint(
            path,
            colbert_config=ColBERTConfig(nranks=1, checkpoint=path, model_name=path),
            verbose=0,
        )
        self.model.to(device=self.device, dtype=self.dtype)
        self.model.amp_manager.activated = False

    def embed(self, texts, query):
        tok = self.model.query_tokenizer if query else self.model.doc_tokenizer
        self.measure(
            tok.tok,
            [". " + t for t in texts],
            tok.query_maxlen if query else tok.doc_maxlen,
        )
        ids, mask = tok.tensorize(texts)
        fn = self.model.query if query else self.model.doc
        return fn(ids.to(self.device), mask.to(self.device))

    def values(self, r):
        from torch.nn.utils.rnn import pad_sequence

        q, ds = self.vectors(r)
        d = pad_sequence(ds, batch_first=True).to(self.device)
        return maxsim(q, d, d.abs().sum(-1) > 0).tolist()
