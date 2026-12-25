import html
import re

from ..storage.repository import digest


def clean(value):
    if isinstance(value, (tuple, list)) or hasattr(value, "tolist"):
        return " ".join(map(clean, value))
    if value is None or value != value:
        return ""
    return " ".join(re.sub(r"<[^>]*>", " ", html.unescape(str(value))).split())


def product(row, tok, cap):
    lines = []
    seen = set()
    for label, key in zip(
        ("Brand", "Title", "Bullet points", "Description"),
        ("brand", "title", "bullet_point", "description"),
    ):
        v = clean(getattr(row, "product_" + key))
        if v and v not in seen:
            lines.append(f"{label}: {v}")
            seen.add(v)
    ids = tok.encode("\n".join(lines), add_special_tokens=False)
    for length in range(min(len(ids), cap), 0, -1):
        text = tok.decode(
            ids[:length], skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        n = len(tok.encode(text, add_special_tokens=False))
        if 0 < n <= cap:
            return dict(
                text=text,
                text_sha=digest(text),
                tokens=n,
                original_tokens=len(ids),
                truncated=length < len(ids),
            )
    raise ValueError("Empty product text")
