from datetime import datetime, timezone

from ..storage.repository import dump, encode, read
from .wandb_tracker import WandbTracker


class LocalTracker:
    def __init__(self, run, task, opts):
        self.folder = run / "logs"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.task = task
        self.stepfile = self.folder / (task + ".step.json")
        self.step = read(self.stepfile) if self.stepfile.exists() else 0
        self.extra = (
            WandbTracker(opts, task, self.folder)
            if opts["backend"] == "wandb" and opts["mode"] != "disabled"
            else None
        )

    def send(self, method, *args):
        with (self.folder / "events.jsonl").open("a", encoding="utf8") as f:
            f.write(
                encode(
                    dict(
                        task=self.task,
                        step=self.step,
                        event=method,
                        value=args[0],
                        time=datetime.now(timezone.utc).isoformat(),
                    )
                )
                + "\n"
            )
        if self.extra:
            try:
                getattr(self.extra, method)(*args)
            except Exception as e:
                self.extra = None
                self.log(
                    dict(
                        warning=f"W&B unavailable ({type(e).__name__}), using local log"
                    )
                )

    def start(self, config, run_id):
        self.send("start", config, run_id)

    def log(self, metrics, step=None):
        self.step = max(self.step + 1, step or 0)
        dump(self.stepfile, self.step)
        self.send("log", metrics, self.step)

    def finish(self, status):
        self.send("finish", status)
