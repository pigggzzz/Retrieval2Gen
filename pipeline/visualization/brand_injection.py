from .style import bars, plt


def draw(d, cfg):
    row = d.iloc[0]
    if not row.queries:
        return d, None
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), layout="constrained")
    for ax, labels, values, n, unit in [
        (
            axes[0],
            ["Valid", "Invalid"],
            [row.valid, row.invalid],
            row.queries,
            "Rewrites",
        ),
        (
            axes[1],
            ["Introduced", "None"],
            [row.introduced, row.valid - row.introduced],
            row.valid,
            "Valid rewrites",
        ),
        (
            axes[2],
            ["Head", "Other"],
            [row.head_pairs, row.pairs - row.head_pairs],
            row.pairs,
            "New brand pairs",
        ),
    ]:
        if n:
            bars(ax, labels, values, cfg, "Count")
        else:
            ax.text(0.5, 0.5, "NA", ha="center", transform=ax.transAxes)
            ax.set_axis_off()
        ax.set_title(f"{unit} (n={n})")
    fig.suptitle(row.status)
    return d, fig
