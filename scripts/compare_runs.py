"""Paired comparison of two evaluation runs, question by question.

    python scripts/compare_runs.py results/half_observed_only results/half

Each folder must hold the per_question.json written by evaluate.py. For every
system, prints Hits@1 in both runs, the questions only one run gets right, and
the exact McNemar p-value.
"""
import argparse
import json
from pathlib import Path

from kgqa.metrics import mcnemar, mean


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    p.add_argument("--metric", default="hits@1", choices=["hits@1", "hits@3"])
    p.add_argument("--out", type=Path, help="also write the comparison as JSON")
    args = p.parse_args()
    a = json.loads((args.first / "per_question.json").read_text())
    b = json.loads((args.second / "per_question.json").read_text())
    rows = {}
    print(f"{'system':24} {args.first.name:>14} {args.second.name:>14}  only 1st  only 2nd       p")
    for name in a:
        x, y = [bool(v) for v in a[name][args.metric]], [bool(v) for v in b[name][args.metric]]
        only_x, only_y, pv = mcnemar(x, y)
        rows[name] = {"first": round(mean(x), 4), "second": round(mean(y), 4),
                      "only_first": only_x, "only_second": only_y, "p": float(f"{pv:.3g}")}
        print(f"{name:24} {100 * mean(x):14.1f} {100 * mean(y):14.1f}  {only_x:8d}  {only_y:8d}  {pv:6.3g}")
    if args.out:
        args.out.write_text(json.dumps({"first": str(args.first), "second": str(args.second),
                                        "metric": args.metric, "systems": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
