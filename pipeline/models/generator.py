import json
import re

from ..schemas import RankResult, RewriteResult
from ..storage.repository import encode
from .base import Adapter

RETRY = "Return only valid JSON in the requested format. Use exactly five distinct integer IDs from the provided list."
SHORT = "Return only one nonempty rewritten query."


def parse(text, request, mode, truncated=False):
    text = text.strip()
    error = "truncated" if truncated else None
    if mode == "rewrite":
        if not text:
            error = "empty"
        elif re.match(
            r"(?i)^(?:sorry\b|i (?:am sorry|cannot\b|can't\b|won't\b|apologize\b)|i'm (?:sorry|unable)|as an ai\b)",
            text,
        ):
            error = "refusal"
        return RewriteResult("" if error else text, not error, error_code=error)
    if not error:
        fence = re.fullmatch(r"\x60{3}(?:json)?\s*(.*?)\s*\x60{3}", text, re.I | re.S)
        try:
            obj = json.loads(fence[1] if fence else text)
        except ValueError:
            obj = None
        allowed = {c.local_id for c in request.candidates}
        if not isinstance(obj, dict):
            error = "json"
        else:
            ids = obj.get("ranking")
            reasons = obj.get("reasons")
            if not (
                isinstance(ids, list)
                and len(ids) == 5
                and all(type(i) is int for i in ids)
                and len(set(ids)) == 5
                and set(ids) <= allowed
            ):
                error = "ids"
            elif mode == "recommendation" and not (
                isinstance(reasons, list)
                and len(reasons) == 5
                and all(isinstance(t, str) and t.strip() for t in reasons)
            ):
                error = "reasons"
    return RankResult([] if error else ids, None, not error, error_code=error)


class Prompts:
    def render(self, r, mode, retry=False):
        if mode == "rewrite":
            msg = self.templates[mode].format(query=r)
        else:
            msg = self.templates[mode].format(
                original_query=r.query,
                candidate_list=encode(
                    [{"id": c.local_id, "text": c.text} for c in r.candidates]
                ),
            )
        if retry:
            msg += "\n" + (SHORT if mode == "rewrite" else RETRY)
        return self.tok.apply_chat_template(
            [{"role": "user", "content": msg}],
            tokenize=False,
            add_generation_prompt=True,
        )

    def budget(self, mode):
        return self.params[
            dict(
                rewrite="rewrite_tokens",
                ranking="rank_tokens",
                recommendation="recommend_tokens",
            )[mode]
        ]

    def check(self, text, mode):
        n = len(self.tok.encode(text, add_special_tokens=False))
        if n + self.budget(mode) > self.model.config.max_position_embeddings:
            raise ValueError("Context budget exceeded")
        return n


def preflight(tok, cfg, view, limit):
    renderer = Prompts()
    renderer.tok = tok
    renderer.templates = cfg["prompts"]
    renderer.params = cfg["generation"]
    for q, req in view.items():
        for mode in ("ranking", "recommendation"):
            budget = renderer.budget(mode)
            for retry in (False, True):
                text = renderer.render(req, mode, retry)
                n = len(tok.encode(text, add_special_tokens=False))
                if n + budget > limit:
                    raise ValueError(f"Context budget exceeded for {q}")
                yield dict(
                    query_id=q,
                    mode=mode,
                    retry=retry,
                    input_tokens=n,
                    output_budget=budget,
                    limit=limit,
                )


class Qwen(Prompts, Adapter):
    def load(self, path):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(path, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=self.dtype
        ).to(self.device)

    def generate(self, requests, mode, retry):
        texts = [self.render(r, mode, retry) for r in requests]
        counts = [self.check(t, mode) for t in texts]
        x = self.tok(
            texts, padding=True, add_special_tokens=False, return_tensors="pt"
        ).to(self.device)
        output = self.model.generate(
            **x,
            max_new_tokens=self.budget(mode),
            do_sample=False,
            num_beams=1,
            pad_token_id=self.tok.pad_token_id,
        )
        eos = self.model.generation_config.eos_token_id
        stops = set(eos if isinstance(eos, list) else [eos])
        result = []
        for r, t, n, row in zip(
            requests,
            texts,
            counts,
            output[:, x.input_ids.shape[1] :].tolist(),
            strict=True,
        ):
            stop = next((i for i, v in enumerate(row) if v in stops), None)
            text = self.tok.decode(row[:stop], skip_special_tokens=True)
            parsed = parse(text, r, mode, stop is None)
            result.append(
                (
                    parsed,
                    dict(
                        rendered=t,
                        output=text,
                        error=parsed.error_code,
                        input_tokens=n,
                        output_tokens=len(row) if stop is None else stop + 1,
                    ),
                )
            )
        return result

    def select(self, requests, mode):
        first = self.generate(requests, mode, False)
        self.attempts = [[meta] for _, meta in first]
        results = [v for v, _ in first]
        bad = [i for i, x in enumerate(results) if not x.valid]
        if bad:
            for i, (v, meta) in zip(
                bad, self.generate([requests[i] for i in bad], mode, True), strict=True
            ):
                self.attempts[i].append(meta)
                results[i] = v
        return results

    def rewrite(self, queries):
        return self.select(queries, "rewrite")
