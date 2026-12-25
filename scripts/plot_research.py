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


def cut_recovery():
    """Half graph: correct answers on intact and cut questions, before and after rule completion."""
    status = [r["status"] for r in json.loads(Path("results/analysis/cut.json").read_text())["test"]["rows"]]
    before = json.loads(Path("results/reranker/half/per_question.json").read_text())["discounted"]
    after = json.loads(Path("results/completion/half_rules1_typed/per_question.json").read_text())["discounted"]
    full = json.loads(Path("results/reranker/full/per_question.json").read_text())["discounted"]
    rows = [("BeamQA + SPARQL", before["hybrid_beamqa_sparql"], BLUE),
            ("Reranker + BeamQA + SPARQL", before["reranker_beamqa_sparql"], BLUE),
            ("BeamQA + SPARQL, rule completion", after["hybrid_beamqa_sparql"], ORANGE),
            ("Reranker + BeamQA + SPARQL, rule completion", after["reranker_beamqa_sparql"], ORANGE)]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.5), sharey=True,
                             gridspec_kw={"width_ratios": [993, 558 + 120]})
    for ax, group in zip(axes, ("intact", "cut")):
        n = status.count(group)
        for y, (label, runs, colour) in enumerate(rows):
            correct = sum(x for x, s_ in zip(runs, status) if s_ == group)
            ax.barh(y, n, height=0.6, color=GREY, lw=0)
            ax.barh(y, correct, height=0.6, color=colour, lw=0)
            ax.annotate(f"{correct}", (correct, y), xytext=(3, 0), textcoords="offset points", va="center",
                        fontsize=8.5)
        if group == "cut":
            ref = sum(x for x, s_ in zip(full["reranker_beamqa_sparql"], status) if s_ == group)
            ax.axvline(ref, color=INK, lw=1, ls=":")
            ax.annotate(f"full graph: {ref}", (ref, -0.5), xytext=(3, 1), textcoords="offset points",
                        fontsize=8, color=MUTED, va="bottom", annotation_clip=False)
        ax.set_title(f"gold path {group} ({n} questions)", fontsize=10, pad=14)
        ax.set_xlim(0, n + (120 if group == "cut" else 0))
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("answered correctly")
    axes[0].set_yticks(range(len(rows)), [r[0] for r in rows])
    axes[0].invert_yaxis()
    save(fig, "cut_recovery")


def metaqa():
    """MetaQA, two half splits: Hits@1 by execution mode, and the cut questions each mode answers."""
    graphs = json.loads(Path("results/metaqa/results.json").read_text())["graphs"]
    modes = [("observed_only", "observed edges only", GREY), ("discounted", "+ link prediction", BLUE),
             ("rules_typed_discounted", "+ rules, typed link prediction", ORANGE)]
    splits = [("half", "facts removed\n(both directions)"), ("half_edges", "edges removed\n(each direction)")]
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 2.6))
    width = 0.26
    for ax, metric in zip(axes, ("hits", "cut")):
        for x, (graph, _) in enumerate(splits):
            g = graphs[graph]
            for i, (mode, label, colour) in enumerate(modes):
                r = g["modes"][mode]
                value = 100 * r["test"]["hits@1"] if metric == "hits" else r["by_group"]["cut"]
                ax.bar(x + (i - 1) * width, value, width=width * 0.92, color=colour, lw=0,
                       label=label if x == 0 else None)
                ax.annotate(f"{value:.1f}" if metric == "hits" else f"{value}", (x + (i - 1) * width, value),
                            xytext=(0, 2), textcoords="offset points", ha="center", fontsize=8)
            if metric == "cut":
                ax.plot([x - 1.5 * width, x + 1.5 * width], [g["status"]["cut"]] * 2, color=INK, lw=1, ls=":")
        full = 100 * graphs["full"]["modes"]["discounted"]["test"]["hits@1"]
        if metric == "hits":
            ax.axhline(full, color=INK, lw=1, ls=":")
            ax.annotate(f"full graph: {full:.1f}", (1.45, full), xytext=(0, -10), textcoords="offset points",
                        ha="right", fontsize=8, color=MUTED)
            ax.set_ylim(40, 103)
            ax.set_ylabel("Hits@1 (%)")
        else:
            ax.set_ylim(0, 1500)
            ax.set_ylabel("cut questions answered")
            ax.annotate("dotted: all cut questions", (1.45, 1440), ha="right", fontsize=8, color=MUTED)
        ax.set_xticks(range(len(splits)), [s[1] for s in splits])
        ax.tick_params(axis="x", length=0)
    fig.tight_layout()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8.5, loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 0.0))
    save(fig, "metaqa")


if __name__ == "__main__":
    systems()
    half_graph()
    cut_recovery()
    metaqa()
