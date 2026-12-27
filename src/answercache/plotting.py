"""Figures of the README, drawn from the files in results/."""

from __future__ import annotations

import json

import numpy as np

from . import pairs
from .assets import ROOT
from .study import BUDGET, METRICS, SPEC, Traffic, all_scores

INK, SOFT, GRID = "#0b2b2e", "#4c6668", "#dbe4e1"
STYLE = {
    "similarity": ("#8a9a9b", "Similarity"),
    "similarity + code": ("#d08a00", "Similarity + code"),
    "learned": ("#1c6b4f", "Learned check"),
    "judge 2B": ("#7a4fb5", "2B judge"),
    "judge 4B": ("#1d63b8", "4B judge"),
    "learned + 4B": ("#d6391b", "Learned + 4B judge"),
}
TITLE = {"documents": "Questions about documents (Spanish)", "bank": "Messages from customers of a bank (English)"}


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": INK, "xtick.color": SOFT, "ytick.color": SOFT})
    spec, metrics = json.loads(SPEC.read_text(encoding="utf-8")), json.loads(METRICS.read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.4), sharey=True)
    for ax, name in zip(axes, pairs.SETS, strict=True):
        rows = pairs.read(name, "test")
        traffic = Traffic(rows)
        for check, score in all_scores(rows, spec[name]).items():
            if check not in STYLE:
                continue
            color, label = STYLE[check]
            order = np.argsort(-score, kind="stable")
            order = order[score[order] >= 0]
            saved, wrong = np.cumsum(traffic.weight[order]), np.cumsum(traffic.weight[order] * ~traffic.right[order])
            best = metrics[name]["decision"] == check
            ax.plot(wrong, saved, color=color, lw=3 if best else 1.8, label=label, zorder=3 if best else 2)
            m = metrics[name]["checks"][check]
            ax.plot(m["wrong"], m["saved"], "o", ms=8, color=color, mec="white", mew=1.6, zorder=4)
        ax.axvline(BUDGET, color=INK, lw=1, ls=(0, (4, 4)))
        ax.set(xlim=(0, 4), ylim=(0, 56), xlabel="Wrong answers per 100 requests")
        ax.set_title(TITLE[name], loc="left", fontsize=12, fontweight="bold")
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Model calls saved per 100 requests")
    axes[0].text(BUDGET + 0.05, 1.2, "limit: 1 in 100", fontsize=10, color=SOFT)
    axes[1].legend(frameon=False, loc="upper right", fontsize=10.5, ncols=2)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "tradeoff.png", dpi=150)


if __name__ == "__main__":
    main()
