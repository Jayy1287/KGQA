"""Oracle and error analysis: where do the remaining errors come from?

    python scripts/analyze_errors.py --kg artifacts/kg.pt --out results/analysis/full.json

For every test question this records whether the topic entity is in the graph,
whether a gold answer can be reached at all along an annotated (gold) relation
path, whether the system's paths include a gold path, and what Hits@1 would be
if the gold paths were given (the oracle). It then sorts the errors of the
hybrid BART + SPARQL system into exclusive categories.
"""
import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import Evaluator, fuse  # noqa: E402

from kgqa.data import ScoredPath, load_gold_paths, load_paths, load_test, normalise  # noqa: E402
from kgqa.kg import KnowledgeGraph  # noqa: E402
from kgqa.metrics import mean  # noqa: E402
from kgqa.scoring import rank_answers  # noqa: E402


def reachable(kg, head, path, cap=20000):
    """Entities reached from ``head`` along ``path`` over observed edges only."""
    frontier = {head}
    for relation in path:
        r = kg.relation_id.get(relation)
        if r is None:
            return set()
        nxt = set()
        for h in frontier:
            nxt.update(kg.tails(h, r))
            if len(nxt) > cap:
                break
        frontier = nxt - {head}
    return frontier


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data/Data"))
    p.add_argument("--kg", type=Path, default=Path("artifacts/kg.pt"))
    p.add_argument("--paths", type=Path, default=Path("results/paths"))
    p.add_argument("--weight", type=float, default=0.3, help="SPARQL weight of the hybrid")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    start = time.time()

    test = load_test(args.data / "QA_data/WQSP/test_wqsp.txt")
    gold = defaultdict(set)
    for q, _, path in load_gold_paths(args.data / "Path_gen/test_noc.txt"):
        gold[normalise(q)].add(path)
    gold_paths = [sorted(gold.get(normalise(q.text), set())) for q in test]
    bart = load_paths(args.paths / "bart_test.jsonl")
    sparql = load_paths(args.paths / "m2m100_test.jsonl")

    kg = KnowledgeGraph.load(args.kg)
    print(f"[{time.time() - start:4.0f}s] graph loaded", flush=True)
    names = kg.entities

    def no_similarity(question, path):
        return 0.0

    oracle_paths = [[ScoredPath(g, 1.0) for g in gp] for gp in gold_paths]
    rows, results = [], {}
    for mode, predict in (("with_link_prediction", True), ("observed_only", False)):
        ev = Evaluator(kg, 20, predict)
        e_bart = ev.evidence(test, bart, no_similarity)
        e_sparql = ev.evidence(test, sparql, no_similarity)
        e_oracle = ev.evidence(test, oracle_paths, no_similarity)
        hybrid = fuse(e_bart, e_sparql, args.weight)
        rank = lambda evs: [[names[e] for e in rank_answers(x, 1.0)] for x in evs]  # noqa: E731
        r_hybrid, r_oracle = rank(hybrid), rank(e_oracle)
        h1 = lambda r: [bool(x) and x[0] in q.answers for x, q in zip(r, test)]  # noqa: E731
        results[mode] = {"hybrid_hits@1": round(mean(h1(r_hybrid)), 4),
                         "oracle_gold_paths_hits@1": round(mean(h1(r_oracle)), 4)}
        if mode == "with_link_prediction":
            first = {"hybrid": r_hybrid, "oracle": r_oracle, "e_hybrid": hybrid}
        print(f"[{time.time() - start:4.0f}s] {mode}: {results[mode]}", flush=True)

    categories = Counter()
    for i, q in enumerate(test):
        topic_in = q.topic in kg.entity_id
        reach = set()
        if topic_in:
            for g in gold_paths[i]:
                reach |= {names[e] for e in reachable(kg, kg.entity_id[q.topic], g)}
        answer_reachable = bool(reach & q.answers)
        bart_top = bart[i][0].relations if bart[i] else None
        bart_any = any(x.relations in gold_paths[i] for x in bart[i])
        sparql_gold = any(x.relations in gold_paths[i] for x in sparql[i])
        ranked = first["hybrid"][i]
        correct = bool(ranked) and ranked[0] in q.answers
        if correct:
            category = "correct"
        elif not q.answers:
            category = "no annotated answer"
        elif not topic_in:
            category = "topic entity missing from graph"
        elif not gold_paths[i]:
            category = "no annotated path"
        elif not bart_any and not sparql_gold:
            category = "no gold path among candidates"
        elif not answer_reachable:
            category = "gold path present, answer not reachable over observed edges"
        else:
            category = "gold path present and answer reachable, wrong answer ranked first"
        categories[category] += 1
        rows.append({"i": i, "category": category, "bart_top_is_gold": bart_top in gold_paths[i],
                     "bart_any_gold": bart_any, "sparql_gold": sparql_gold,
                     "answer_reachable_gold_path": answer_reachable, "n_reachable": len(reach),
                     "n_answers": len(q.answers), "oracle_correct": bool(first["oracle"][i])
                     and first["oracle"][i][0] in q.answers})

    n = len(test)
    summary = {
        "graph": args.kg.name,
        "questions": n,
        **results,
        "bart_top_path_is_gold": round(sum(r["bart_top_is_gold"] for r in rows) / n, 4),
        "bart_top3_contains_gold": round(sum(r["bart_any_gold"] for r in rows) / n, 4),
        "sparql_path_is_gold": round(sum(r["sparql_gold"] for r in rows) / n, 4),
        "either_branch_contains_gold": round(sum(r["bart_any_gold"] or r["sparql_gold"] for r in rows) / n, 4),
        "gold_answer_reachable_on_gold_path": round(sum(r["answer_reachable_gold_path"] for r in rows) / n, 4),
        "error_categories": dict(categories.most_common()),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "questions": rows}, indent=1) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
