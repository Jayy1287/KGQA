"""Train the cross-encoder path reranker on WebQSP training questions.

    python scripts/train_reranker.py --kg artifacts/kg.pt --out artifacts/reranker

Positives are the annotated relation paths. Negatives are the other 1-hop and
2-hop paths that leave the topic entity in the graph, so the model learns to
separate the gold path from its real neighbours; half of each sample comes from
the hard ones, which share a relation with a gold path or most of its words.

A candidate path whose observed answers match the gold answers (F1 of at least
--min-f1) counts as a positive too: the annotation gives one path per question,
but other paths often lead to the same answers. --gold-paths-only turns this off
(the ablation in research/RESEARCH.md). The development questions held
out by train_path_generator.py and every test question are excluded.
"""
import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import torch

from kgqa.candidates import enumerate_paths, reach
from kgqa.data import load_gold_paths, load_test, load_train, normalise
from kgqa.kg import KnowledgeGraph
from kgqa.reranker import PathReranker
from kgqa.similarity import verbalise


def f1(predicted, gold):
    hit = len(predicted & gold)
    return 2 * hit / (len(predicted) + len(gold)) if hit else 0.0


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
    p.add_argument("--gold-paths-only", action="store_true", help="no answer-equivalent positives")
    p.add_argument("--min-f1", type=float, default=0.5)
    p.add_argument("--out", type=Path, default=Path("artifacts/reranker"))
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    start = time.time()

    test_keys = {normalise(q.text) for q in load_test(args.data / "QA_data/WQSP/test_wqsp.txt")}
    train = load_train(args.data / "QA_data/WQSP/train_wqsp.csv")
    dev_keys = {normalise(train[i].text) for i in json.loads((args.paths / "dev_index.json").read_text())}
    answers = {normalise(q.text): q.answers for q in train}
    gold, heads = defaultdict(set), {}
    for q, head, path in load_gold_paths(args.data / "Path_gen/train_noc.txt"):
        key = normalise(q)
        if key not in test_keys | dev_keys:
            gold[key].add(path)
            heads[key] = head

    kg = KnowledgeGraph.load(args.kg, device="cpu")
    print(f"[{time.time() - start:4.0f}s] graph loaded", flush=True)
    groups, sizes, covered, added = [], [], 0, 0
    for key, paths in gold.items():
        if heads[key] not in kg.entity_id:
            continue
        head = kg.entity_id[heads[key]]
        candidates = enumerate_paths(kg, head)
        sizes.append(len(candidates))
        covered += bool(paths & set(candidates))
        if not args.gold_paths_only and answers.get(key):
            extra = {c for c in candidates if c not in paths
                     and f1({kg.entities[e] for e in reach(kg, head, c)}, answers[key]) >= args.min_f1}
            added += len(extra)
            paths = paths | extra
        negatives = [c for c in candidates if c not in paths]
        relations = {r for g in paths for r in g}
        words = [set(verbalise(g).split()) for g in paths]
        hard = [c for c in negatives if relations & set(c)
                or any(len(w & set(verbalise(c).split())) >= 0.6 * len(w) for w in words)]
        groups.append((key, sorted(paths), negatives, hard))
    sizes.sort()
    print(f"[{time.time() - start:4.0f}s] {len(groups)} training questions; candidates per question "
          f"median {sizes[len(sizes) // 2]}, 90th percentile {sizes[int(0.9 * len(sizes))]}; "
          f"gold path among candidates for {covered / len(groups):.1%}; {added} answer-equivalent "
          f"positives added", flush=True)
    del kg

    reranker = PathReranker(args.model)
    reranker.fit(groups, args.epochs, args.negatives, lr=args.lr, seed=args.seed,
                 log=lambda m: print(f"[{time.time() - start:4.0f}s] {m}", flush=True))
    reranker.save(str(args.out))
    print(f"[{time.time() - start:4.0f}s] saved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
