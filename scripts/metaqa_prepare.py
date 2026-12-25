"""Build the MetaQA graphs (full and two half graphs) and train ComplEx on each.

    python scripts/metaqa_prepare.py --data /path/to/MetaQA --out artifacts/metaqa

Writes ``full.pt``, ``half.pt`` and ``half_edges.pt`` (see kgqa/metaqa.py) in
the format of kgqa.kg.KnowledgeGraph.load. All three use the same entity table,
so link prediction on a half graph can name entities that lost all their edges.
ComplEx is trained 1-N: a softmax over all entities for each (subject, relation)
query, with the probability mass spread over its true objects and lightly
smoothed. On four CPU threads an epoch takes well under a minute.
"""
import argparse
import time
from pathlib import Path

import torch

from kgqa.metaqa import half_edges, half_kb, index, load_kb, train_complex


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="folder with kb/kb.txt and the n-hop folders")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--graphs", nargs="*", default=["full", "half", "half_edges"])
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    start = time.time()

    def log(message):
        print(f"[{time.time() - start:5.0f}s] {message}", flush=True)

    facts = load_kb(args.data / "kb/kb.txt")
    entities, _, _ = index(facts)
    args.out.mkdir(parents=True, exist_ok=True)
    graphs = {"full": lambda: facts, "half": lambda: half_kb(facts, args.seed),
              "half_edges": lambda: half_edges(facts, args.seed)}
    for name in args.graphs:
        kept = graphs[name]()
        _, relations, triples = index(kept, entities)
        log(f"{name}: {len(kept):,} facts, {len(triples):,} edges, {len(entities):,} entities, "
            f"{len(relations)} relations")
        E, R = train_complex(len(entities), len(relations), triples, dim=args.dim, epochs=args.epochs,
                             seed=args.seed, log=lambda m: log(f"{name} {m}"))
        torch.save({"entities": entities, "relations": relations, "triples": torch.from_numpy(triples),
                    "E": E, "R": R}, args.out / f"{name}.pt")
        log(f"saved {args.out / f'{name}.pt'}")


if __name__ == "__main__":
    main()
