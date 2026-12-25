import os
import sys
from pathlib import Path

import yaml

from .storage.repository import checksum

ROOT = Path(__file__).resolve().parents[1]


def load(config="configs/main.yaml", visible=None, mode=None):
    cfg = yaml.safe_load((ROOT / config).read_text())
    cfg["models"] = yaml.safe_load((ROOT / "configs/models.yaml").read_text())
    cfg["prompts"] = {
        p.stem: p.read_text().strip() for p in sorted((ROOT / "prompts").glob("*.txt"))
    }
    cfg["dictionary"] = {
        k: checksum(ROOT / f"configs/{k}.csv") for k in ("aliases", "ambiguous")
    }
    if visible is not None:
        cfg["runtime"]["cuda_visible_devices"] = visible
    if mode:
        cfg["tracking"]["mode"] = mode
    inf = cfg["runtime"]["inference"]
    gen = cfg["generation"]
    if [cfg[k] for k in ("candidate_n", "retrieve_k", "rerank_k", "display_k")] != [
        15,
        10,
        7,
        5,
    ]:
        raise ValueError("Expected 15/10/7/5")
    if (
        cfg["locale"] != "us"
        or cfg["dataset_version"] != "large"
        or not 0 < cfg["brand_head_fraction"] < 1
    ):
        raise ValueError("Invalid data scope")
    if (
        gen["do_sample"]
        or gen["num_beams"] != 1
        or gen["format_retries"] != 1
        or inf["quantization"] is not None
    ):
        raise ValueError("Require greedy decoding, one retry and no quantization")
    if cfg["tracking"]["mode"] not in ("disabled", "offline", "online") or set(
        cfg["tracking"]
    ) - set(
        "backend project entity mode log_interval log_system_metrics upload_artifacts".split()
    ):
        raise ValueError(
            "Invalid tracking configuration. Keep credentials outside YAML."
        )
    if (
        min(
            inf["batch_size"],
            cfg["tracking"]["log_interval"],
            cfg["random_repeats"],
            cfg["product_token_cap"],
            cfg["pilot_queries"],
            cfg["main_queries"],
        )
        < 1
    ):
        raise ValueError("Positive settings required")
    return cfg


def configure_cuda(cfg):
    visible = cfg["runtime"]["cuda_visible_devices"]
    if visible is not None:
        if "torch" in sys.modules and sys.modules["torch"].cuda.is_initialized():
            raise RuntimeError("CUDA initialized. Restart before selecting GPU.")
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = str(visible)
