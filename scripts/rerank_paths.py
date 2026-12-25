"""Score candidate relation paths with the trained reranker.

    python scripts/rerank_paths.py --kg artifacts/kg.pt --tag full

Candidates for each question are the paths that leave its topic entity in the
graph, BART's top paths and, on the test set, BeamQA's paths and the path
extracted from the generated SPARQL. Model proposals are kept even when the
graph lacks them, so that link prediction can still follow them on an
incomplete graph. With --rules, paths over edges inferred by rules mined from
the graph (kgqa/completion.py) are enumerated too. Writes results/paths/candidates_<tag>_<split>.jsonl: for every
question, its best candidates as [path, reranker logit, BART probability,
BeamQA probability, proposed by SPARQL, grounded in the graph], with null for a
probability the model did not assign.
"""
import argparse
import json
import time
from pathlib import Path

import torch

from kgqa.candidates import enumerate_paths, merge_candidates
from kgqa.completion import build_completer, rule_count
from kgqa.data import load_beamqa_paths, load_paths, load_test, load_train
from kgqa.kg import KnowledgeGraph
from kgqa.reranker import PathReranker


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data/Data"))
    p.add_argument("--kg", type=Path, default=Path("artifacts/kg.pt"))
    p.add_argument("--tag", required=True, help="name of the graph, used in output file names")
    p.add_argument("--paths", type=Path, default=Path("results/paths"))
    p.add_argument("--reranker", default="artifacts/reranker")
    p.add_argument("--bart", default="bart10", help="prefix of the BART path files")
    p.add_argument("--keep", type=int, default=30)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--rules", default="none", choices=("none", "1", "2"),
                   help="also enumerate paths over edges inferred by mined rules")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    start = time.time()

    test = load_test(args.data / "QA_data/WQSP/test_wqsp.txt")
    train = load_train(args.data / "QA_data/WQSP/train_wqsp.csv")
    dev = [train[i] for i in json.loads((args.paths / "dev_index.json").read_text())]
    none = [[] for _ in dev]
    splits = {
        "dev": (dev, load_paths(args.paths / f"{args.bart}_dev.jsonl"), none, none),
        "test": (test, load_paths(args.paths / f"{args.bart}_test.jsonl"),
                 load_beamqa_paths(args.data / "Path_gen/outputs/wqsp_predictions_wscores.txt"),
                 load_paths(args.paths / "m2m100_test.jsonl")),
    }
    kg = KnowledgeGraph.load(args.kg, device="cpu")
    valid = set(kg.relations)
    reranker = PathReranker(args.reranker)
    completer = build_completer(kg, args.rules, args.data / "Path_gen/train_noc.txt")
    print(f"[{time.time() - start:4.0f}s] graph and reranker loaded, {rule_count(completer)} rules", flush=True)

    for split, (questions, bart, beamqa, sparql) in splits.items():
        out, sizes = [], []
        for i, q in enumerate(questions):
            grounded = enumerate_paths(kg, kg.entity_id[q.topic], completer=completer) \
                if q.topic in kg.entity_id else []
            candidates, priors = merge_candidates(grounded, [bart[i], beamqa[i], sparql[i]], valid)
            sizes.append(len(candidates))
            logits = reranker.score(q.text, candidates) if candidates else []
            grounded_set = set(grounded)
            order = sorted(range(len(candidates)), key=lambda j: -logits[j])
            proposed = {j for j, c in enumerate(candidates) if any(c in x for x in priors.values())}
            keep = set(order[:args.keep]) | proposed
            out.append([[list(c), round(logits[j], 4), priors["0"].get(c), priors["1"].get(c),
                         c in priors["2"], c in grounded_set]
                        for j, c in ((j, candidates[j]) for j in sorted(keep, key=lambda j: -logits[j]))])
            if (i + 1) % 200 == 0:
                print(f"[{time.time() - start:4.0f}s] {split} {i + 1}/{len(questions)}", flush=True)
        with open(args.paths / f"candidates_{args.tag}_{split}.jsonl", "w", encoding="utf-8") as f:
            for row in out:
                f.write(json.dumps(row) + "\n")
        sizes.sort()
        print(f"[{time.time() - start:4.0f}s] {split}: {len(questions)} questions, candidates median "
              f"{sizes[len(sizes) // 2]}, max {sizes[-1]}", flush=True)


if __name__ == "__main__":
    main()
