"""How much does each way of crossing a missing edge recover, given the right path?

    python scripts/evaluate_completion.py --kg artifacts/kg_half.pt --out results/completion/oracle_half.json

Runs the annotated (gold) paths on a graph with every completion mode and
reports Hits@1 on all questions and on the intact and cut groups of
scripts/analyze_cut.py:

* observed edges only
* link prediction (ComplEx), as in the report
* typed link prediction: predictions restricted to the relation's observed range
* rules: tails inferred by rules mined from the graph (kgqa/completion.py)
* rules, then (typed) link prediction for whatever the rules leave open

"rules" are one-hop rules; "rules2" adds two-hop rules for the relations of the
training questions' annotated paths.
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import Evaluator  # noqa: E402

from kgqa.completion import RuleCompleter, rule_count  # noqa: E402
from kgqa.data import ScoredPath, load_gold_paths, load_test, load_train, normalise  # noqa: E402
from kgqa.kg import KnowledgeGraph  # noqa: E402
from kgqa.metrics import mean  # noqa: E402

MODES = {
    "observed_only": dict(predict_missing=False),
    "link_prediction": dict(predict_missing=True),
    "typed_link_prediction": dict(predict_missing=True, typed=True),
    "rules": dict(predict_missing=False, rules=True),
    "rules_then_link_prediction": dict(predict_missing=True, rules=True),
    "rules_then_typed_link_prediction": dict(predict_missing=True, typed=True, rules=True),
    "rules2": dict(predict_missing=False, rules="2"),
    "rules2_then_link_prediction": dict(predict_missing=True, rules="2"),
    "rules2_then_typed_link_prediction": dict(predict_missing=True, typed=True, rules="2"),
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data/Data"))
    p.add_argument("--kg", type=Path, default=Path("artifacts/kg_half.pt"))
    p.add_argument("--paths", type=Path, default=Path("results/paths"))
    p.add_argument("--cut", type=Path, default=Path("results/analysis/cut.json"))
    p.add_argument("--beam", type=int, default=20)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--modes", nargs="*", help="run only these modes")
    args = p.parse_args()
    start = time.time()

    def log(message):
        print(f"[{time.time() - start:5.0f}s] {message}", flush=True)

    test = load_test(args.data / "QA_data/WQSP/test_wqsp.txt")
    train = load_train(args.data / "QA_data/WQSP/train_wqsp.csv")
    dev = [train[i] for i in json.loads((args.paths / "dev_index.json").read_text())]
    gold = defaultdict(set)
    for f in ("test_noc.txt", "train_noc.txt"):
        for q, _, path in load_gold_paths(args.data / "Path_gen" / f):
            gold[normalise(q)].add(path)
    cut = json.loads(args.cut.read_text())
    status = {s: [r["status"] for r in cut[s]["rows"]] for s in ("test", "dev")}

    kg = KnowledgeGraph.load(args.kg, device="cpu")
    targets = {kg.relation_id[r] for _, _, pth in load_gold_paths(args.data / "Path_gen/train_noc.txt")
               for r in pth if r in kg.relation_id}
    completers = {True: RuleCompleter(kg), "2": RuleCompleter(kg, two_hop_targets=targets)}
    log(f"graph loaded, {rule_count(completers[True])} one-hop rules, {rule_count(completers['2'])} with two-hop")

    results = {"graph": args.kg.name, "rules": rule_count(completers[True]), "rules2": rule_count(completers["2"])}
    cache = {}
    for split, questions in (("dev", dev), ("test", test)):
        paths = [[ScoredPath(g, 1.0) for g in sorted(gold.get(normalise(q.text), ()))] for q in questions]
        results[split] = {}
        for mode, opts in MODES.items():
            if args.modes and mode not in args.modes:
                continue
            ev = Evaluator(kg, args.beam, opts["predict_missing"], completers.get(opts.get("rules")),
                           opts.get("typed", False))
            key = (opts.get("rules", False), opts.get("typed", False))
            ev.cache = cache.setdefault(key, {})
            hits = ev.correct(questions, ev.evidence(questions, paths, lambda q, p: 0.0), 1)
            row = {"all": round(mean(hits), 4)}
            for group in ("intact", "cut"):
                idx = [i for i, s in enumerate(status[split]) if s == group]
                row[group] = sum(hits[i] for i in idx)
                row[f"{group}_questions"] = len(idx)
            results[split][mode] = row
            log(f"{split} {mode}: {row}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
