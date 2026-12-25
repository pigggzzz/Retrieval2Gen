from .base import Adapter


def unit(x):
    return x.float() / x.float().norm(dim=-1, keepdim=True)


class Dense(Adapter):
    def load(self, path):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(
            path, device=self.device, model_kwargs={"torch_dtype": self.dtype}
        )
        self.prompt = self.model.prompts["query"]

    def embed(self, texts, query):
        self.measure(
            self.model.tokenizer,
            [(self.prompt if query else "") + t for t in texts],
            self.model.max_seq_length,
        )
        return unit(
            self.model.encode(
                texts,
                prompt_name="query" if query else None,
                prompt=None if query else "",
                normalize_embeddings=True,
                convert_to_tensor=True,
                show_progress_bar=False,
            )
        )

    def values(self, r):
        import torch

        q, ds = self.vectors(r)
        return (torch.stack(ds).to(self.device) @ q).tolist()
