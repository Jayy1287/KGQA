"""Draw the figures of research/RESEARCH.md.

    python scripts/plot_research.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, BLUE, ORANGE, GREY = "#222222", "#8a8a8a", "#2f6db3", "#d9822b", "#c9c9c9"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "svg.hashsalt": "kgqa"})
OUT = Path("research/figures")
ROWS = [("sparql", "SPARQL paths"), ("beamqa", "BeamQA paths"), ("hybrid_beamqa_sparql", "BeamQA + SPARQL hybrid"),
        ("reranker", "Reranker"), ("reranker_beamqa_sparql", "Reranker + BeamQA + SPARQL")]


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")


def systems(mode="discounted"):
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.9), sharey=True)
    for ax, graph, title in zip(axes, ("full", "half"), ("Full graph", "Half graph")):
        data = json.loads(Path(f"results/reranker/{graph}/systems.json").read_text())["systems"][mode]
        for y, (name, _) in enumerate(ROWS):
            r = data[name]
            colour = ORANGE if name.startswith("reranker") else BLUE
            value = 100 * r["hits@1"]
            ax.plot([100 * v for v in r["ci95"]], [y, y], color=colour, lw=2, alpha=0.45, solid_capstyle="round")
            ax.plot(value, y, "o", color=colour, ms=7)
            ax.annotate(f"{value + 1e-9:.1f}", (value, y), xytext=(0, 7), textcoords="offset points",
                        ha="center", fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(-0.6, len(ROWS) - 0.3)
        ax.grid(axis="x", color="#e6e6e6", lw=0.7)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Hits@1 (%)")
    axes[0].set_yticks(range(len(ROWS)), [label for _, label in ROWS])
    save(fig, "systems")


def half_graph():
    full = json.loads(Path("results/analysis/full.json").read_text())["questions"]
    half = json.loads(Path("results/analysis/half.json").read_text())["questions"]
    groups = {"gold path intact": [], "gold path cut": [], "no gold path\neven in full graph": []}
    for f, h in zip(full, half):
        if not f["answer_reachable_gold_path"]:
            groups["no gold path\neven in full graph"].append((f, h))
        elif h["answer_reachable_gold_path"]:
            groups["gold path intact"].append((f, h))
        else:
            groups["gold path cut"].append((f, h))
    fig, ax = plt.subplots(figsize=(6.6, 2.4))
    names = list(groups)
    for y, name in enumerate(names):
        rows = groups[name]
        n = len(rows)
        for offset, which, colour, label in ((-0.18, 0, BLUE, "full graph"), (0.18, 1, ORANGE, "half graph")):
            correct = sum(r[which]["category"] == "correct" for r in rows)
            ax.barh(y + offset, n, height=0.34, color=GREY, lw=0)
            ax.barh(y + offset, correct, height=0.34, color=colour, lw=0, label=label if y == 0 else None)
            ax.annotate(f"{correct}", (correct, y + offset), xytext=(3, 0), textcoords="offset points",
                        va="center", fontsize=8.5, color=INK)
        ax.annotate(f"{n} questions", (n, y), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=8.5, color=MUTED)
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlabel("questions answered correctly (grey: all questions in the group)")
    ax.set_xlim(0, 1150)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    save(fig, "half_graph")


if __name__ == "__main__":
    systems()
    half_graph()
