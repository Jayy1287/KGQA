"""Extract relation paths from generated SPARQL and report query-level accuracy.

    python scripts/extract_sparql_paths.py

Input: a JSON list of {"question", "query", "generated"} in test-set order.
"""
import argparse
import json
import re
from pathlib import Path

from kgqa.data import ScoredPath, save_paths
from kgqa.sparql import relation_path


def squash(text):
    return re.sub(r"\s+", "", text).lower()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, default=Path("data/sparql/m2m100_test.json"))
    p.add_argument("--out", type=Path, default=Path("results/paths/m2m100_test.jsonl"))
    p.add_argument("--report", type=Path, default=Path("results/text2sparql.json"))
    args = p.parse_args()

    rows = json.loads(args.input.read_text())
    generated = [relation_path(r["generated"]) for r in rows]
    gold = [relation_path(r["query"]) for r in rows]
    save_paths(args.out, [[ScoredPath(tuple(g), 1.0)] if g else [] for g in generated])
    n = len(rows)
    report = {
        "model": "facebook/m2m100_418M",
        "questions": n,
        "exact_query_match": round(sum(squash(r["query"]) == squash(r["generated"]) for r in rows) / n, 4),
        "relation_path_match": round(sum(bool(a) and a == b for a, b in zip(gold, generated)) / n, 4),
        "path_extracted": round(sum(map(bool, generated)) / n, 4),
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
