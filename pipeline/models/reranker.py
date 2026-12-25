from .base import Adapter

PREFIX = '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
INSTRUCTION = (
    "Given a shopping query, retrieve products that satisfy the user's requirements."
)


def pair(query, text):
    return f"<Instruct>: {INSTRUCTION}\n<Query>: {query}\n<Document>: {text}"


def yes_probability(logits, no, yes):
    return logits[:, -1, [no, yes]].float().softmax(-1)[:, 1]


class Reranker(Adapter):
    def load(self, path):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(path, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=self.dtype
        ).to(self.device)
        self.pre, self.post = [
            self.tok.encode(t, add_special_tokens=False) for t in (PREFIX, SUFFIX)
        ]
        self.no, self.yes = self.tok.convert_tokens_to_ids(["no", "yes"])

    def values(self, r):
        result = []
        limit = 8192 - len(self.pre) - len(self.post)
        for batch in self.chunks(r.candidates):
            ids = self.tok([pair(r.query, c.text) for c in batch], truncation=False)[
                "input_ids"
            ]
            sequences = [self.pre + x[:limit] + self.post for x in ids]
            self.lengths.extend(
                (len(x) + 8192 - limit, len(y)) for x, y in zip(ids, sequences)
            )
            inputs = self.tok.pad(
                {"input_ids": sequences}, padding=True, return_tensors="pt"
            ).to(self.device)
            logits = self.model(**inputs, logits_to_keep=1, use_cache=False).logits
            result.extend(yes_probability(logits, self.no, self.yes).tolist())
        return result
