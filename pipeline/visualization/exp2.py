import numpy as np

from .style import bars, plt


def draw(name, d, cfg):
    if name == "factorial_comparison":
        fig, axes = plt.subplots(2, 1, figsize=(7, 5.6), layout="constrained")
        labels = [f"{x.group}\n{x.w}{x.r}{x.gen_on}" for x in d.itertuples()]
        bars(axes[0], labels, d.excess_pp, cfg, "Excess exposure (pp)")
        bars(axes[1], labels, d.ndcg5, cfg, "NDCG@5", True)
        axes[1].set_xlabel("Group and W/R/G")
    elif name == "module_effects":
        fig, axes = plt.subplots(2, 3, figsize=(11, 6.4), layout="constrained")
        for ax, key, label in zip(
            axes.flat,
            ["excess_pp", "ndcg5", "p5", "hhi", "gini"],
            ["D (pp)", "NDCG@5", "P@5", "HHI", "Gini"],
        ):
            for i, m in enumerate("WRG"):
                v = d[d.module == m]
                for j, x in enumerate(v.itertuples()):
                    ax.scatter(
                        i + (j - 2) * 0.09,
                        getattr(x, key),
                        marker="os^vD"[j],
                        s=50 if j == 4 else 23,
                        color=cfg["palette"][i] if j != 4 else "black",
                    )
            ax.set_xticks(range(3), list("WRG"))
            ax.axhline(0, color=".45", lw=0.8)
            ax.set_ylabel("Change in " + label)
        ax = axes.flat[-1]
        ax.axis("off")
        for i, m in enumerate("WRG"):
            ax.text(i / 3, 0.9, m, transform=ax.transAxes, weight="bold")
            for j, p in enumerate(d[d.module == m].pair):
                ax.text(
                    i / 3,
                    0.75 - j * 0.14,
                    ["○", "□", "△", "▽", "◇"][j] + " " + p,
                    transform=ax.transAxes,
                    fontsize=8,
                )
    elif name == "stage_retention":
        fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        x = np.arange(3)
        d = d.iloc[:3]
        for i, (key, den, label) in enumerate(
            [("p_h", "h0", "Head"), ("p_l", "l0", "Other")]
        ):
            v = ax.bar(
                x + (i - 0.5) * 0.38,
                d[key],
                width=0.38,
                color=cfg["palette"][i + 1],
                label=label,
                hatch=["", "//"][i],
            )
            ax.bar_label(v, labels=[f"n={k}" if k else "NA" for k in d[den]], padding=2)
        ax.set(ylim=(0, 1.15), ylabel="Conditional retention")
        ax.set_xticks(x, d.stage)
        ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    else:
        if d.log_rr.isna().any():
            return d, None
        fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        d = d.assign(bottom=[0, *d.log_rr.cumsum().iloc[:2], 0])
        for i, row in enumerate(d.itertuples()):
            ax.bar(
                row.stage,
                row.log_rr,
                bottom=row.bottom,
                color=cfg["palette"][i + 1],
                hatch=["", "//", "xx", ".."][i],
            )
        ax.axhline(0, color="black", lw=0.8)
        ax.set_ylabel("Cumulative ln(RR)")
    fig.suptitle(f"Q2 · n = {d.n.iloc[0]}")
    return d, fig
