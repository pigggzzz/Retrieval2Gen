import importlib.metadata
import platform
import sys
from datetime import datetime, timezone

import yaml

from ..config import ROOT
from .repository import checksum, digest, dump, read, write


def now():
    return datetime.now(timezone.utc).isoformat()


def source():
    return digest(
        {
            str(p.relative_to(ROOT)): checksum(p)
            for p in (ROOT / "pipeline").rglob("*.py")
        }
    )


def create(run, cfg, split, info, files):
    run.mkdir(parents=True)
    write(run / "frozen.yaml", yaml.safe_dump(cfg, sort_keys=True, allow_unicode=True))
    meta = dict(
        run_id=run.name,
        config_sha=checksum(run / "frozen.yaml"),
        source=source(),
        split=split,
        hardware=info,
        started=now(),
        status="running",
        command=sys.argv,
        seed=cfg["seed"],
        models=cfg["models"],
        prompts={k: digest(v) for k, v in cfg["prompts"].items()},
        inputs=files,
        python=platform.python_version(),
        packages={d.name: d.version for d in importlib.metadata.distributions()},
        tasks={},
        resources={},
    )
    dump(run / "run_manifest.json", meta)
    return meta


def seal(run, meta):
    hashes = {
        str(p.relative_to(run)): checksum(p)
        for p in (run / "data").iterdir()
        if p.is_file() and p.name != "queries.parquet"
    }
    hashes["frozen.yaml"] = meta["config_sha"]
    meta["frozen"] = hashes
    write(
        run / "checksums.txt", "".join(f"{v}  {k}\n" for k, v in sorted(hashes.items()))
    )
    dump(run / "run_manifest.json", meta)


def verify(run):
    meta = read(run / "run_manifest.json")
    for p, h in meta.get("frozen", {"frozen.yaml": meta["config_sha"]}).items():
        if checksum(run / p) != h:
            raise ValueError(f"Frozen input changed: {p}")
    return meta
