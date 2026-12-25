import gc
import os
import subprocess
import time
from contextlib import contextmanager

from ..config import ROOT
from .colbert import ColBERT
from .dense import Dense
from .generator import Qwen
from .reranker import Reranker
from .splade import Splade

FACTORY = dict(
    splade=Splade, dense=Dense, colbert=ColBERT, reranker=Reranker, generator=Qwen
)


def hardware():
    info = dict(
        visible=os.getenv("CUDA_VISIBLE_DEVICES"),
        order=os.getenv("CUDA_DEVICE_ORDER"),
        cuda=False,
    )
    try:
        info["driver"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        pass
    try:
        import torch
    except ImportError:
        return info
    info.update(
        torch=str(torch.__version__),
        cuda_version=torch.version.cuda,
        cuda=torch.cuda.is_available(),
    )
    if info["cuda"]:
        p = torch.cuda.get_device_properties(0)
        info.update(
            name=p.name,
            uuid=str(getattr(p, "uuid", "unknown")),
            memory=p.total_memory,
            bf16=torch.cuda.is_bf16_supported(),
            logical="cuda:0",
        )
    return info


def resolve(cfg, info):
    rt = cfg["runtime"]
    if rt["device"] == "cuda" and info["cuda"]:
        device = "cuda:0"
    elif rt["allow_cpu_fallback"] and rt["device"] in ("cuda", "cpu"):
        device = "cpu"
    else:
        raise RuntimeError(
            "CUDA unavailable. Check driver, torch CUDA and CUDA_VISIBLE_DEVICES or explicitly allow CPU."
        )
    for spec in cfg["models"].values():
        fmt = spec.get("dtype", rt["inference"]["dtype"])
        if fmt == "auto":
            fmt = (
                ("bfloat16" if info.get("bf16") else "float16")
                if device != "cpu"
                else "float32"
            )
        if fmt not in ("bfloat16", "float16", "float32") or (
            fmt == "bfloat16" and not info.get("bf16")
        ):
            raise ValueError(
                "Unsupported dtype. Explicitly set float32 for incompatible devices."
            )
        spec.update(
            dtype=fmt,
            device=device,
            batch_size=spec.get("batch_size", rt["inference"]["batch_size"]),
        )
        if spec["batch_size"] < 1:
            raise ValueError("batch_size")


def snapshot(spec):
    return (
        ROOT
        / "cache/hub"
        / ("models--" + spec["repo"].replace("/", "--"))
        / "snapshots"
        / spec["revision"]
    )


def tokenizer(cfg):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        str(snapshot(cfg["models"]["generator"])), local_files_only=True
    )


@contextmanager
def loaded(name, cfg):
    import torch

    spec = cfg["models"][name]
    if spec["device"] != "cpu":
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    model = FACTORY[name](
        snapshot(spec),
        spec["device"],
        getattr(torch, spec["dtype"]),
        spec["batch_size"],
    )
    model.cold = time.perf_counter() - start
    model.templates = cfg["prompts"]
    model.params = cfg["generation"]
    try:
        with torch.inference_mode():
            yield model
    finally:
        model.docs.clear()
        del model.model
        gc.collect()
        if spec["device"] != "cpu":
            torch.cuda.empty_cache()


def peak():
    import torch

    return torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None
