import matplotlib

matplotlib.use("Agg")
import yaml
from matplotlib import font_manager
from matplotlib import pyplot as plt

from ..config import ROOT
from ..storage.repository import atomic, save, write


def setup():
    cfg = yaml.safe_load((ROOT / "configs/visualization.yaml").read_text())
    fonts = {x.name for x in font_manager.fontManager.ttflist}
    font = next((f for f in cfg["fonts"] if f in fonts), None)
    plt.rcParams.update(
        {
            "font.family": [font, "DejaVu Sans"] if font else ["DejaVu Sans"],
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "axes.unicode_minus": False,
        }
    )
    return cfg


def bars(ax, x, y, cfg, label, unit=False):
    patches = ax.bar(
        x, y, color=cfg["palette"][: len(x)], edgecolor="black", linewidth=0.5
    )
    for i, b in enumerate(patches):
        b.set_hatch(["", "//", "..", "xx", "--", "++", "oo", "**", "||"][i % 9])
    ax.axhline(0, color="#333333", lw=0.8)
    ax.set_ylabel(label)
    if unit:
        ax.set_ylim(0, 1)


def export(folder, name, df, fig, cfg):
    skip = folder / (name + ".skipped")
    if fig is None:
        for ext in ("csv", "png", "pdf"):
            (folder / (name + "." + ext)).unlink(missing_ok=True)
        write(skip, "No usable data or undefined denominator")
        return
    skip.unlink(missing_ok=True)
    save(folder / (name + ".csv"), df)
    for ext in ("pdf", "png"):
        with atomic(folder / (name + "." + ext)) as tmp:
            fig.savefig(tmp, dpi=cfg["dpi"], bbox_inches="tight")
    plt.close(fig)
