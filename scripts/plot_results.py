"""Draw the report figures from results/*.json.

    python scripts/plot_results.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, BLUE, ORANGE = "#222222", "#8a8a8a", "#2f6db3", "#d9822b"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "svg.hashsalt": "kgqa"})

LABELS = {
    "beamqa_max": "BeamQA paths, best path", "beamqa_noisy_or": "BeamQA paths, noisy-or",
    "bart_max": "Our BART paths, best path", "bart_noisy_or": "Our BART paths, noisy-or",
    "sparql_paths": "SPARQL paths only", "hybrid_bart_sparql": "Hybrid: our BART + SPARQL",
    "hybrid_beamqa_sparql": "Hybrid: BeamQA + SPARQL",
}


def save(fig, name):
    for folder, ext in (("report/figures", "pdf"), ("docs/figures", "png")):
        Path(folder).mkdir(parents=True, exist_ok=True)
        fig.savefig(f"{folder}/{name}.{ext}", dpi=200, bbox_inches="tight")


def systems():
    data = json.loads(Path("results/systems.json").read_text())["systems"]
    rows = sorted(data.items(), key=lambda x: x[1]["hits@1"])
    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    for y, (name, r) in enumerate(rows):
        colour = ORANGE if name.startswith("hybrid") else BLUE
        value = 100 * r["hits@1"]
        ax.plot([100 * v for v in r["ci95"]], [y, y], color=colour, lw=2, alpha=0.45, solid_capstyle="round")
        ax.plot(value, y, "o", color=colour, ms=7)
        ax.annotate(f"{value + 1e-9:.1f}", (value, y), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=9)
    ax.set_yticks(range(len(rows)), [LABELS[n] for n, _ in rows])
    ax.set_ylim(-0.6, len(rows) - 0.3)
    ax.set_xlabel("Hits@1 (%), with 95% bootstrap interval")
    ax.grid(axis="x", color="#e6e6e6", lw=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    save(fig, "systems")


def ties():
    data = json.loads(Path("results/ties.json").read_text())
    alphas = sorted(data["random"], key=float)
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    for x, a in enumerate(alphas):
        values = [100 * v for v in data["random"][a]]
        offsets = [(i / (len(values) - 1) - 0.5) * 0.36 for i in range(len(values))]
        ax.plot([x + o for o in offsets], values, "o", color=BLUE, ms=3.5, alpha=0.5, mew=0)
        mean = sum(values) / len(values)
        ax.plot([x - 0.26, x + 0.26], [mean, mean], color=INK, lw=1.6)
    ax.set_xticks(range(len(alphas)), alphas)
    ax.set_xlabel(r"$\alpha$ (weight of the structural score)")
    ax.set_ylabel("Hits@1 (%)")
    ax.grid(axis="y", color="#e6e6e6", lw=0.7)
    ax.set_axisbelow(True)
    save(fig, "ties")


def incomplete():
    runs = {("full", True): "results", ("full", False): "results/full_observed_only",
            ("half", True): "results/half", ("half", False): "results/half_observed_only"}
    if not all(Path(f"{d}/systems.json").exists() for d in runs.values()):
        return
    data = {k: json.loads(Path(f"{d}/systems.json").read_text())["systems"] for k, d in runs.items()}
    names = ["sparql_paths", "bart_noisy_or", "hybrid_bart_sparql", "beamqa_noisy_or", "hybrid_beamqa_sparql"]
    short = ["SPARQL", "BART\n(ours)", "BART\n+ SPARQL", "BeamQA", "BeamQA\n+ SPARQL"]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), sharey=True)
    for ax, graph, title in zip(axes, ("full", "half"), ("Full graph", "Half of the edges removed")):
        for x, name in enumerate(names):
            without, with_ = (100 * data[(graph, lp)][name]["hits@1"] for lp in (False, True))
            ax.bar(x - 0.19, without, 0.36, color=MUTED, label="observed edges only" if x == 0 else None)
            ax.bar(x + 0.19, with_, 0.36, color=BLUE, label="with link prediction" if x == 0 else None)
            ax.annotate(f"{with_ + 1e-9:.1f}", (x + 0.19, with_), xytext=(0, 2), textcoords="offset points",
                        ha="center", fontsize=7.5)
        ax.set_xticks(range(len(names)), short, fontsize=7.5)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(30, 80)
        ax.grid(axis="y", color="#e6e6e6", lw=0.7)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Hits@1 (%)")
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    save(fig, "incomplete")


if __name__ == "__main__":
    systems()
    ties()
    incomplete()
