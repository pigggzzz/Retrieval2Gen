from pathlib import Path

import pyarrow.parquet as pq
import requests

from ..config import ROOT
from ..storage.repository import atomic, checksum, dump, read

FIELDS = {
    "examples": "query_id query product_id product_locale esci_label large_version split".split(),
    "products": "product_id product_locale product_brand product_title product_bullet_point product_description".split(),
}
BASE = "https://media.githubusercontent.com/media/amazon-science/esci-data/main/shopping_queries_dataset/"


def inputs(folder):
    return {k: Path(folder) / f"shopping_queries_dataset_{k}.parquet" for k in FIELDS}


def inspect(path, k):
    with path.open("rb") as f:
        if f.read(4) != b"PAR1":
            raise ValueError(f"{path}: invalid Parquet (LFS pointer or HTML?)")
    p = pq.ParquetFile(path)
    missing = set(FIELDS[k]) - set(p.schema_arrow.names)
    if missing or not p.metadata.num_rows:
        raise ValueError(f"Empty file or missing columns {missing}")
    count = sum(b.num_rows for b in p.iter_batches(columns=FIELDS[k], batch_size=8192))
    if count != p.metadata.num_rows:
        raise ValueError("Row count mismatch")
    return dict(rows=count, sha256=checksum(path))


def fetch(folder):
    for k, path in inputs(folder).items():
        if not path.exists():
            with atomic(path) as tmp:
                with requests.get(
                    BASE + path.name, stream=True, timeout=(15, 180)
                ) as r:
                    r.raise_for_status()
                    with tmp.open("wb") as f:
                        for chunk in r.iter_content(1024**2):
                            f.write(chunk)
                meta = inspect(tmp, k)
        else:
            meta = inspect(path, k)
        print(path, meta, flush=True)


def complete(path):
    if not (path / "config.json").is_file():
        return False
    for index in path.glob("*.index.json"):
        parts = set(read(index).get("weight_map", {}).values())
        if parts and not all((path / p).is_file() for p in parts):
            return False
    return any(
        p.stat().st_size > 1024
        for suffix in ("*.bin", "*.safetensors")
        for p in path.glob(suffix)
    )


def weights(cfg, online=False):
    from huggingface_hub import snapshot_download

    lock = ROOT / "data/models.lock.json"
    pins = read(lock) if lock.exists() else {}
    for name, spec in cfg["models"].items():
        repo = spec["repo"]
        rev = spec["revision"]
        if rev == "main":
            rev = pins.get(repo, "main")
        path = Path(
            snapshot_download(
                repo,
                revision=rev,
                cache_dir=ROOT / "cache/hub",
                local_files_only=not online,
                allow_patterns=[
                    "*.json",
                    "*.txt",
                    "*.metadata",
                    "*.safetensors",
                    "*.bin",
                    "*.jinja",
                ],
                ignore_patterns=[
                    "onnx/*",
                    "openvino/*",
                    "*.h5",
                    "*.msgpack",
                    "*.ot",
                    "*.gguf",
                ],
            )
        )
        if not complete(path):
            raise FileNotFoundError(f"Incomplete snapshot: {path}")
        spec.update(revision=path.name, tokenizer_revision=path.name)
        pins[repo] = path.name
        if online:
            dump(lock, pins)
        print(name, path.name, flush=True)
