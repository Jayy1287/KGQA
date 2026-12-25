"""Compare the LLM's choice of path with the reranker's, on the same shortlist.

    python scripts/evaluate_llm.py --kg artifacts/kg.pt --tag full --llm results/llm/qwen3_full \
        --out results/llm/full.json

Reads the letter probabilities written by llm_select_paths.py (for the dev and
test questions) and the reranker scores of the same ten paths. Three selectors
are run through the beam executor on the given graph:

* reranker: softmax(logit / T) over its ten best paths
* LLM: the LLM's probabilities over the same ten
* mixture: (1 - lam) * reranker + lam * LLM

T, lam and the number of paths kept are chosen on the development questions.
Link prediction is used as on the reranker's best setting for the graph
(--gamma: 0 on the full graph, observed answers first).
"""
import argparse
import itertools
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import Evaluator, summary  # noqa: E402
from evaluate_reranker import discount  # noqa: E402

from kgqa.data import ScoredPath, load_gold_paths, load_test, load_train, normalise  # noqa: E402
from kgqa.kg import KnowledgeGraph  # noqa: E402
from kgqa.metrics import mcnemar, mean  # noqa: E402

TEMPERATURES = (0.25, 0.5, 1.0, 2.0)
LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0)
KEEP = (1, 3, 5)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def combine(cands, llm, temperature, lam, keep):
    out = []
    for crow, lrow in zip(cands, llm):
        logit = {tuple(r[0]): r[1] for r in crow}
        paths = [tuple(p) for p, _ in lrow]
        if not paths:
            out.append([])
            continue
        xs = [logit[p] / temperature for p in paths]
        top = max(xs)
        exp = [math.exp(x - top) for x in xs]
        z = sum(exp)
        scores = [(1 - lam) * e / z + lam * pr for e, (_, pr) in zip(exp, lrow)]
        best = sorted(zip(scores, paths), reverse=True)[:keep]
        total = sum(s for s, _ in best) or 1.0
        out.append([ScoredPath(p, s / total) for s, p in best])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data/Data"))
    p.add_argument("--kg", type=Path, default=Path("artifacts/kg.pt"))
    p.add_argument("--tag", required=True)
    p.add_argument("--paths", type=Path, default=Path("results/paths"))
    p.add_argument("--llm", required=True, help="prefix of the LLM files: <prefix>_dev.jsonl, <prefix>_test.jsonl")
    p.add_argument("--gamma", type=float, default=0.0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    test = load_test(args.data / "QA_data/WQSP/test_wqsp.txt")
    train = load_train(args.data / "QA_data/WQSP/train_wqsp.csv")
    dev = [train[i] for i in json.loads((args.paths / "dev_index.json").read_text())]
    questions = {"dev": dev, "test": test}
    cands = {s: load_jsonl(args.paths / f"candidates_{args.tag}_{s}.jsonl") for s in questions}
    llm = {s: load_jsonl(f"{args.llm}_{s}.jsonl") for s in questions}
    gold = defaultdict(set)
    for f in ("test_noc.txt", "train_noc.txt"):
        for q, _, path in load_gold_paths(args.data / "Path_gen" / f):
            gold[normalise(q)].add(path)

    # path accuracy on the shortlist
    accuracy = {}
    for s, qs in questions.items():
        g = [gold.get(normalise(q.text), set()) for q in qs]
        rr = [tuple(r[0][0]) if r else None for r in llm[s]]          # listed in reranker order
        ll = [tuple(max(r, key=lambda x: x[1])[0]) if r else None for r in llm[s]]
        in10 = [bool({tuple(p) for p, _ in r} & gi) for r, gi in zip(llm[s], g)]
        accuracy[s] = {"gold_in_shortlist": round(mean(in10), 4),
                       "reranker_top1_is_gold": round(mean([x in gi for x, gi in zip(rr, g)]), 4),
                       "llm_top1_is_gold": round(mean([x in gi for x, gi in zip(ll, g)]), 4)}
    print(json.dumps(accuracy), flush=True)

    kg = KnowledgeGraph.load(args.kg, device="cpu")
    kg.E = kg.E.clone()  # read the memory-mapped table once instead of on every batch
    ev = Evaluator(kg, 20, True)

    def hits(split, temperature, lam, keep):
        e = ev.evidence(questions[split], combine(cands[split], llm[split], temperature, lam, keep), lambda a, b: 0)
        e = discount(e, args.gamma)
        return ev.correct(questions[split], e, 1), ev.correct(questions[split], e, 3)

    systems, per_question, chosen = {}, {}, {}
    for name, lams in (("reranker", (0.0,)), ("llm", (1.0,)), ("mixture", LAMBDAS)):
        temps = (1.0,) if name == "llm" else TEMPERATURES
        grid = {c: mean(hits("dev", *c)[0]) for c in itertools.product(temps, lams, KEEP)}
        best = max(grid, key=lambda c: (grid[c], -c[2]))
        h1, h3 = hits("test", *best)
        chosen[name] = {"temperature": best[0], "lambda": best[1], "paths": best[2], "dev_hits@1": round(grid[best], 4)}
        systems[name] = summary(h1, h3)
        per_question[name] = h1
        print(name, chosen[name], systems[name], flush=True)
    tests = {}
    for a, b in (("reranker", "llm"), ("reranker", "mixture")):
        x, y, pv = mcnemar(per_question[a], per_question[b])
        tests[f"{a} vs {b}"] = {"only_first": x, "only_second": y, "p": float(f"{pv:.3g}")}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"graph": args.kg.name, "gamma": args.gamma, "path_accuracy": accuracy,
                                    "chosen": chosen, "systems": systems, "mcnemar": tests}, indent=1) + "\n")
    print(json.dumps(tests))


if __name__ == "__main__":
    main()
