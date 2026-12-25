import argparse
import json

from .config import configure_cuda, load
from .orchestrator import STEPS, dispatch


def main():
    cli = argparse.ArgumentParser(prog="python -m pipeline")
    sub = cli.add_subparsers(dest="command", required=True)
    for name in (
        "doctor",
        "fetch",
        "run",
        "audit",
        "report",
        "evaluate",
        "visualize",
        "validate",
    ):
        p = sub.add_parser(name)
        p.add_argument("--config", default="configs/main.yaml")
        p.add_argument("--data-dir")
        p.add_argument("--cuda-visible-devices")
        p.add_argument("--tracking-mode", choices=["online", "offline", "disabled"])
        if name == "run":
            p.add_argument("--split", choices=["pilot", "main"], required=True)
            p.add_argument("--resume", action="store_true")
            p.add_argument("--until", choices=STEPS, default="report")
            p.add_argument("--stage", choices=STEPS)
        elif name == "fetch":
            g = p.add_mutually_exclusive_group()
            g.add_argument("--data-only", action="store_true")
            g.add_argument("--models-only", action="store_true")
        elif name != "doctor":
            p.add_argument("--run", required=True)
            p.add_argument("--offline", action="store_true")
            if name == "audit":
                g = p.add_mutually_exclusive_group(required=True)
                g.add_argument("--export", action="store_true")
                g.add_argument("--import-file")
            if name == "visualize":
                p.add_argument("--figure")
    args = cli.parse_args()
    cfg = None
    if args.command in ("run", "fetch", "doctor"):
        cfg = load(args.config, args.cuda_visible_devices, args.tracking_mode)
        configure_cuda(cfg)
    result = dispatch(args, cfg)
    if result is not None:
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
