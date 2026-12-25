import numpy as np
import pandas as pd

from .style import bars, plt


def draw(name, d, cfg):
    if name == "brand_exposure_distribution":
        fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        rows = []
        for g, group in d[d.group.str.startswith("G")].groupby("group"):
            curves = [
                np.r_[0, np.cumsum(np.sort(x.share))]
                for _, x in group.groupby("repeat")
            ]
            y = np.mean(curves, axis=0)
            x = np.linspace(0, 1, len(y))
            i = int(g[1:])
            ax.plot(
                x,
                y,
                label=g,
                color=cfg["palette"][i],
                marker="os^Dv<>*+"[i],
                markevery=(i, max(1, len(x) // 7)),
                ms=4,
            )
            rows.append(
                pd.DataFrame(
                    dict(
                        group=g,
                        brand_fraction=x,
                        exposure_fraction=y,
                        n=group.n.iloc[0],
                    )
                )
            )
        ax.legend(ncol=3)
        ax.set(
            xlabel="Cumulative fraction of brands", ylabel="Cumulative exposure share"
        )
        d = pd.concat(rows)
    elif name == "quality_concentration":
        fig, ax = plt.subplots(figsize=(7, 4.4), layout="constrained")
        ax.margins(x=0.23, y=0.22)
        for i, row in enumerate(d.itertuples()):
            ax.scatter(
                row.hhi, row.ndcg5, color=cfg["palette"][i], marker="os^Dv<>*+"[i], s=45
            )
        ax.set(xlabel="HHI", ylabel="NDCG@5")
        fig.canvas.draw()
        points = ax.transData.transform(d[["hhi", "ndcg5"]].values)
        placed = []
        for (x, y), row in zip(points, d.itertuples()):
            for radius in (38, 58, 78, 98):
                for angle in np.arange(0, 2 * np.pi, np.pi / 4):
                    a, b = x + radius * np.cos(angle), y + radius * np.sin(angle)
                    if ax.bbox.contains(a, b) and all(
                        abs(a - i) > 26 or abs(b - j) > 16
                        for i, j in placed + points.tolist()
                    ):
                        break
                else:
                    continue
                break
            placed.append((a, b))
            ax.annotate(
                row.group,
                (row.hhi, row.ndcg5),
                xytext=((a - x) * 72 / fig.dpi, (b - y) * 72 / fig.dpi),
                textcoords="offset points",
                ha="center",
                va="center",
                arrowprops=dict(arrowstyle="-", color=".5", lw=0.6),
            )
    elif name == "algorithm_relevance":
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
        for ax, key, label in zip(axes, ["ndcg5", "p5"], ["NDCG@5", "P@5"]):
            bars(ax, d.group, d[key], cfg, label, True)
    else:
        fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
        bars(ax, d.group, d.excess_pp, cfg, "Excess exposure (pp)")
    fig.suptitle(f"Q1 · n = {d.n.iloc[0]}")
    return d, fig
