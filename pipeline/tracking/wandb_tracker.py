class WandbTracker:
    def __init__(self, opts, task, folder):
        self.opts = opts
        self.task = task
        self.folder = folder

    def start(self, config, run_id):
        import wandb

        from ..storage.repository import dump, read

        state = self.folder / (self.task + ".json")
        previous = read(state)["id"] if state.exists() else None
        settings = wandb.Settings(
            init_timeout=15,
            disable_git=True,
            save_code=False,
            x_disable_stats=not self.opts["log_system_metrics"],
        )
        params = dict(
            project=self.opts["project"],
            entity=self.opts["entity"],
            group=run_id,
            job_type=self.task,
            config=config,
            mode=self.opts["mode"],
            dir=str(self.folder),
            settings=settings,
        )
        try:
            self.run = wandb.init(
                **params,
                id=previous,
                resume="allow" if previous and self.opts["mode"] == "online" else None,
            )
        except Exception:
            if not previous:
                raise
            self.run = wandb.init(**params, tags=["resume-" + previous])
        dump(state, dict(id=self.run.id, previous=previous))

    def log(self, metrics, step):
        self.run.log(metrics, step=step)

    def finish(self, status):
        self.run.finish(exit_code=int(status == "failed"))
