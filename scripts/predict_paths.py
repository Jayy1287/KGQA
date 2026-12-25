"""Predict relation paths for the dev and test questions with a trained BART generator.

    python scripts/predict_paths.py --keep 10 --prefix bart10

The generator is the one written by train_path_generator.py; nothing is retrained.
"""
import argparse
import json
from pathlib import Path

import torch

from kgqa.data import load_test, load_train, save_paths
from kgqa.path_generator import PathGenerator


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data/Data"))
    p.add_argument("--model", default="artifacts/path_generator")
    p.add_argument("--kg", type=Path, default=Path("artifacts/kg.pt"), help="for the list of valid relations")
    p.add_argument("--paths", type=Path, default=Path("results/paths"))
    p.add_argument("--beams", type=int, default=10)
    p.add_argument("--keep", type=int, default=10)
    p.add_argument("--prefix", default="bart10")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)

    test = load_test(args.data / "QA_data/WQSP/test_wqsp.txt")
    train = load_train(args.data / "QA_data/WQSP/train_wqsp.csv")
    dev = json.loads((args.paths / "dev_index.json").read_text())
    relations = set(torch.load(args.kg, weights_only=True, mmap=True)["relations"])
    generator = PathGenerator(args.model, device="cpu")
    for split, questions in (("dev", [train[i].text for i in dev]), ("test", [q.text for q in test])):
        paths = generator.predict(questions, relations, beams=args.beams, keep=args.keep, batch_size=16)
        save_paths(args.paths / f"{args.prefix}_{split}.jsonl", paths)
        print(f"{split}: {len(paths)} questions, {sum(map(len, paths)) / len(paths):.1f} paths each", flush=True)


if __name__ == "__main__":
    main()
