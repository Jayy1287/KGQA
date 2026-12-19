"""Fine-tune BART on WebQSP relation paths and predict paths for dev and test.

    python scripts/train_path_generator.py

A tenth of the training questions is held out as a development set for choosing
hyperparameters. Test questions are never used for training or selection.
"""
import argparse
import json
import random
from pathlib import Path

import torch

from kgqa.data import load_gold_paths, load_test, load_train, normalise, save_paths
from kgqa.path_generator import PathGenerator


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data/Data"))
    p.add_argument("--model", default="facebook/bart-base")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--keep", type=int, default=3, help="paths kept per question")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--kg", type=Path, default=Path("artifacts/kg.pt"))
    p.add_argument("--out", type=Path, default=Path("artifacts/path_generator"))
    args = p.parse_args()

    test = load_test(args.data / "QA_data/WQSP/test_wqsp.txt")
    train = load_train(args.data / "QA_data/WQSP/train_wqsp.csv")
    rows = load_gold_paths(args.data / "Path_gen/train_noc.txt")
    test_keys = {normalise(q.text) for q in test}
    keys = sorted({normalise(q.text) for q in train} - test_keys)
    random.Random(args.seed).shuffle(keys)
    dev_keys = set(keys[:len(keys) // 10])
    pairs = [(q, path) for q, _, path in rows if normalise(q) not in test_keys | dev_keys]
    dev = [i for i, q in enumerate(train) if normalise(q.text) in dev_keys]
    print(f"{len(pairs)} training paths, {len(dev)} dev questions, {len(test)} test questions", flush=True)

    relations = set(torch.load(args.kg, weights_only=True, mmap=True)["relations"])
    generator = PathGenerator(args.model)
    generator.fit(pairs, args.epochs, args.batch_size, args.lr, args.seed, log=lambda m: print(m, flush=True))
    generator.save(str(args.out))
    save_paths("results/paths/bart_test.jsonl", generator.predict([q.text for q in test], relations, keep=args.keep))
    save_paths("results/paths/bart_dev.jsonl", generator.predict([train[i].text for i in dev], relations, keep=args.keep))
    Path("results/paths/dev_index.json").write_text(json.dumps(dev))


if __name__ == "__main__":
    main()
