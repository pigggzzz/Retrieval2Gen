import json

import pandas as pd

from ..storage.repository import read


def resources(run):
    meta = read(run / "run_manifest.json")
    rows = []
    with (run / "raw/requests.jsonl").open() as f:
        for line in f:
            x = json.loads(line)
            rows.append(
                dict(
                    model=x["model"],
                    logical=len(x.get("links", [])) or 1,
                    retries=int(len(x["attempts"]) > 1),
                    measured=x["elapsed"],
                    failed=int(not x["result"]["valid"]),
                    hit=int(x["cache_hit"]),
                    seconds=x["elapsed"] if not x["cache_hit"] else 0,
                    input_tokens=x["input_tokens"],
                    output_tokens=x["output_tokens"],
                    peak_bytes=x["peak_bytes"],
                    truncation=x.get("truncation_rate"),
                )
            )
    cols = "model requests logical_requests retries seconds measured_seconds failure_rate hits cache_rate input_tokens output_tokens peak_bytes truncation cold_seconds throughput".split()
    if not rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(rows)
    stats = []
    for name, d in df.groupby("model"):
        times = [
            v["cold_seconds"]
            for k, v in meta["resources"].items()
            if {
                "rewrite": "generator",
                "generation": "generator",
                "dense_rewrite": "dense",
            }.get(k, k)
            == name
        ]
        seconds = d.seconds.sum()
        stats.append(
            [
                name,
                len(d),
                d.logical.sum(),
                d.retries.sum(),
                seconds,
                d.measured.sum(),
                d.failed.mean(),
                d.hit.sum(),
                d.hit.mean(),
                d.input_tokens.mean(),
                d.output_tokens.mean(),
                d.peak_bytes.max(),
                d.truncation.mean(),
                sum(times) if times else None,
                (len(d) - d.hit.sum()) / seconds if seconds else None,
            ]
        )
    return pd.DataFrame(stats, columns=cols)


def draw(d, cfg):
    from .style import bars, plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    for ax, col, unit in zip(
        axes.flat,
        ["seconds", "failure_rate", "cache_rate", "peak_bytes"],
        ["Inference (s)", "Failure rate", "Cache hit rate", "Peak memory (GiB)"],
    ):
        if d[col].isna().all():
            ax.text(0.5, 0.5, unit + " · NA", ha="center", transform=ax.transAxes)
            ax.set_axis_off()
            continue
        vals = d[col] / 2**30 if col == "peak_bytes" else d[col]
        bars(ax, d.model, vals, cfg, unit, col.endswith("rate"))
        ax.tick_params(axis="x", rotation=25)
    fig.suptitle(f"Unique requests · n = {d.requests.sum()}")
    return d, fig
