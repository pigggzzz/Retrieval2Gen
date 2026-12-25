from .base import Adapter


def pool(logits, mask):
    return (logits.relu().log1p() * mask.unsqueeze(-1)).amax(dim=1)


class Splade(Adapter):
    def load(self, path):
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForMaskedLM.from_pretrained(
            path, torch_dtype=self.dtype
        ).to(self.device)

    def embed(self, texts, query):
        self.measure(self.tok, texts, 512)
        x = self.tok(
            texts, padding=True, truncation=True, max_length=512, return_tensors="pt"
        ).to(self.device)
        return pool(self.model(**x).logits, x.attention_mask).float()

    def values(self, r):
        import torch

        q, ds = self.vectors(r)
        return (torch.stack(ds).to(self.device) @ q).tolist()
