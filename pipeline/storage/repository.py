import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd


def encode(obj):
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    )


def digest(obj):
    return hashlib.sha256(encode(obj).encode()).hexdigest()


def checksum(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


@contextmanager
def atomic(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as f:
        tmp = Path(f.name)
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write(path, txt):
    with atomic(path) as tmp:
        tmp.write_text(txt, encoding="utf8")


def dump(path, obj):
    write(path, encode(obj) + "\n")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, rows, keys=(), required=()):
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    if (
        not df.columns.is_unique
        or not len(df.columns)
        or set(required) - set(df.columns)
    ):
        raise ValueError(f"Invalid schema {path}")
    if keys and (df[list(keys)].isna().any().any() or df.duplicated(list(keys)).any()):
        raise ValueError(f"Missing/duplicate key {keys} in {path}")
    with atomic(path) as tmp:
        if path.suffix == ".parquet":
            df.to_parquet(tmp, index=False)
        elif path.suffix == ".csv":
            df.to_csv(tmp, index=False, encoding="utf8")
        else:
            raise ValueError(path)
    return df
