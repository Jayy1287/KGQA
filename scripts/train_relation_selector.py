"""Train the cross-attention selector over the 1-hop relations of the topic entity.

    python scripts/train_relation_selector.py

Reports accuracy at picking the first relation of a gold path, next to the first
relation of the top path from the fine-tuned BART generator.
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

from kgqa.cross_attention import RelationSelector
from kgqa.data import load_gold_paths, load_paths, load_test, load_train, normalise
from kgqa.kg import KnowledgeGraph
from kgqa.similarity import BertEncoder, verbalise


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data/Data"))
    p.add_argument("--kg", type=Path, default=Path("artifacts/kg.pt"))
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--out", type=Path, default=Path("results/relation_selection.json"))
    args = p.parse_args()

    kg = KnowledgeGraph.load(args.kg, device="cpu")
    test = load_test(args.data / "QA_data/WQSP/test_wqsp.txt")
    train = load_train(args.data / "QA_data/WQSP/train_wqsp.csv")
    dev_keys = {normalise(train[i].text) for i in json.loads(Path("results/paths/dev_index.json").read_text())}
    test_index = {normalise(q.text): i for i, q in enumerate(test)}

    def gold_relations(name):
        gold = defaultdict(set)
        for q, head, path in load_gold_paths(args.data / "Path_gen" / name):
            if head in kg.entity_id and path[0] in kg.relation_id:
                gold[(normalise(q), kg.entity_id[head])].add(kg.relation_id[path[0]])
        return gold

    def examples(gold):
        out = []
        for (q, head), relations in gold.items():
            candidates = kg.out_relations(head)
            if relations & set(candidates):
                out.append((q, candidates, relations))
        return out

    everything = examples(gold_relations("train_noc.txt"))
    fit = [e for e in everything if e[0] not in dev_keys and e[0] not in test_index]
    dev = [e for e in everything if e[0] in dev_keys]
    held = [e for e in examples(gold_relations("test_noc.txt")) if e[0] in test_index]
    print(len(fit), len(dev), len(held), "examples; mean candidates",
          round(sum(len(e[1]) for e in held) / len(held), 1))

    encoder = BertEncoder()
    q_vec = encoder.encode([e[0] for e in fit + dev + held])
    r_text = encoder.encode([verbalise([r]) for r in kg.relations])
    tables = {"complex": F.normalize(kg.R.cpu(), dim=1),
              "bert": torch.stack([r_text[verbalise([r])] for r in kg.relations])}

    def batch(rows, table):
        width = max(len(c) for _, c, _ in rows)
        rel = torch.zeros(len(rows), width, table.shape[1])
        mask, target = torch.zeros(len(rows), width, dtype=torch.bool), torch.zeros(len(rows), width)
        for i, (_, candidates, gold) in enumerate(rows):
            rel[i, :len(candidates)] = table[candidates]
            mask[i, :len(candidates)] = True
            target[i, :len(candidates)] = torch.tensor([float(c in gold) for c in candidates])
        return torch.stack([q_vec[q] for q, _, _ in rows]), rel, mask, target

    @torch.no_grad()
    def accuracy(model, rows, table):
        model.eval()
        correct = 0
        for i in range(0, len(rows), 256):
            q, rel, mask, target = batch(rows[i:i + 256], table)
            correct += target.gather(1, model(q, rel, mask).argmax(1, keepdim=True)).sum().item()
        return correct / len(rows)

    result = {"test_examples": len(held), "seeds": args.seeds, "selector": {}}
    for name, table in tables.items():
        scores = []
        for seed in range(args.seeds):
            torch.manual_seed(seed)
            rng, rows = random.Random(seed), list(fit)
            model = RelationSelector(768, table.shape[1])
            optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
            best = (-1.0, 0.0)
            for _ in range(args.epochs):
                model.train()
                rng.shuffle(rows)
                for i in range(0, len(rows), 64):
                    q, rel, mask, target = batch(rows[i:i + 64], table)
                    log_p = F.log_softmax(model(q, rel, mask), dim=1).masked_fill(~mask, 0.0)
                    loss = -(log_p * target / target.sum(1, keepdim=True)).sum(1).mean()
                    optimiser.zero_grad()
                    loss.backward()
                    optimiser.step()
                dev_acc = accuracy(model, dev, table)
                if dev_acc > best[0]:  # epoch chosen on dev only
                    best = (dev_acc, accuracy(model, held, table))
            scores.append(round(best[1], 4))
        result["selector"][name] = scores
        print(name, scores, flush=True)

    for name in ("bart", "m2m100"):
        paths = load_paths(f"results/paths/{name}_test.jsonl")
        right = sum(bool(paths[test_index[q]]) and
                    kg.relation_id.get(paths[test_index[q]][0].relations[0], -1) in gold for q, _, gold in held)
        result[f"{name}_first_relation"] = round(right / len(held), 4)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
