"""Train the cross-encoder path reranker on WebQSP training questions.

    python scripts/train_reranker.py --kg artifacts/kg.pt --out artifacts/reranker

Positives are the annotated relation paths. Negatives are the other 1-hop and
2-hop paths that leave the topic entity in the graph, so the model learns to
separate the gold path from its real neighbours; half of each sample comes from
the hard ones, which share a relation with a gold path. The development questions held
out by train_path_generator.py and every test question are excluded.
"""
import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import torch

from kgqa.candidates import enumerate_paths
from kgqa.data import load_gold_paths, load_test, load_train, normalise
from kgqa.kg import KnowledgeGraph
from kgqa.reranker import PathReranker


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data/Data"))
    p.add_argument("--kg", type=Path, default=Path("artifacts/kg.pt"))
    p.add_argument("--paths", type=Path, default=Path("results/paths"))
    p.add_argument("--model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--negatives", type=int, default=15)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", type=Path, default=Path("artifacts/reranker"))
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    start = time.time()

    test_keys = {normalise(q.text) for q in load_test(args.data / "QA_data/WQSP/test_wqsp.txt")}
    train = load_train(args.data / "QA_data/WQSP/train_wqsp.csv")
    dev_keys = {normalise(train[i].text) for i in json.loads((args.paths / "dev_index.json").read_text())}
    gold, heads = defaultdict(set), {}
    for q, head, path in load_gold_paths(args.data / "Path_gen/train_noc.txt"):
        key = normalise(q)
        if key not in test_keys | dev_keys:
            gold[key].add(path)
            heads[key] = head

    kg = KnowledgeGraph.load(args.kg, device="cpu")
    print(f"[{time.time() - start:4.0f}s] graph loaded", flush=True)
    groups, sizes, covered = [], [], 0
    for key, paths in gold.items():
        if heads[key] not in kg.entity_id:
            continue
        candidates = enumerate_paths(kg, kg.entity_id[heads[key]])
        sizes.append(len(candidates))
        covered += bool(paths & set(candidates))
        negatives = [c for c in candidates if c not in paths]
        relations = {r for g in paths for r in g}
        groups.append((key, sorted(paths), negatives, [c for c in negatives if relations & set(c)]))
    sizes.sort()
    print(f"[{time.time() - start:4.0f}s] {len(groups)} training questions; candidates per question "
          f"median {sizes[len(sizes) // 2]}, 90th percentile {sizes[int(0.9 * len(sizes))]}; "
          f"gold path among candidates for {covered / len(groups):.1%}", flush=True)
    del kg

    reranker = PathReranker(args.model)
    reranker.fit(groups, args.epochs, args.negatives, lr=args.lr, seed=args.seed,
                 log=lambda m: print(f"[{time.time() - start:4.0f}s] {m}", flush=True))
    reranker.save(str(args.out))
    print(f"[{time.time() - start:4.0f}s] saved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
