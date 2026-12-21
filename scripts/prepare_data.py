"""Convert the BeamQA data release into artifacts/kg.pt.

    python scripts/prepare_data.py --data data/Data

Pickled inputs are read with restricted loaders that only build graph containers
and tensors, so a tampered download cannot run code.
"""
import argparse
import pickle
import sys
import types
from pathlib import Path

import torch


SAFE = {("builtins", "dict"), ("collections", "OrderedDict")}


class GraphUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("networkx.classes") or (module, name) in SAFE:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refusing to load {module}.{name}")


def load_libkge(path):
    """Embedding tables from a LibKGE checkpoint, without installing LibKGE."""
    class Config:  # inert stand-in for kge.config.Config
        pass

    Config.__module__, Config.__qualname__ = "kge.config", "Config"
    for name in ("kge", "kge.config"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["kge.config"].Config = Config
    torch.serialization.add_safe_globals([Config])
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)["model"][0]
    return (state["_entity_embedder._embeddings.weight"], state["_relation_embedder._embeddings.weight"])


def load_ids(path):
    rows = [line.rstrip("\n").split("\t") for line in open(path, encoding="utf-8")]
    return torch.tensor([int(r[0]) for r in rows]), [r[1] for r in rows]


def matching_ids(root, kind, entities, relations):
    """The id files whose row counts match the checkpoint.

    The release has one pair of id files per graph (``entity_ids.del`` for the
    half graph, ``entity_ids_full.del`` for the full one). Embedding rows are looked
    up by index, so the wrong pair silently scrambles every link prediction.
    """
    for suffix in ("_full", "") if kind == "full" else ("", "_full"):
        e, r = root / f"entity_ids{suffix}.del", root / f"relation_ids{suffix}.del"
        if e.exists() and r.exists():
            entity_rows, names = load_ids(e)
            relation_rows, relation_names = load_ids(r)
            if len(names) == entities and len(relation_names) == relations:
                return entity_rows, names, relation_rows, relation_names
    raise SystemExit(f"no id files in {root} match the {kind} checkpoint "
                     f"({entities} entities, {relations} relations)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data/Data"))
    parser.add_argument("--kg", choices=["full", "half"], default="full")
    parser.add_argument("--out", type=Path, default=Path("artifacts/kg.pt"))
    args = parser.parse_args()
    root = args.data / "Graph_data" / "Freebase"

    E, R = load_libkge(root / f"checkpoint_fb_{args.kg}.pt")
    entity_rows, entities, relation_rows, relations = matching_ids(root, args.kg, E.shape[0], R.shape[0])
    entity_id = {e: i for i, e in enumerate(entities)}
    relation_id = {r: i for i, r in enumerate(relations)}

    with open(root / f"FB_{args.kg}.gpickle", "rb") as f:
        graph = GraphUnpickler(f).load()
    triples = [(entity_id[h], relation_id[r], entity_id[t]) for h, t, r in graph.edges(data="data")
               if h in entity_id and t in entity_id and r in relation_id]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"entities": entities, "relations": relations, "E": E[entity_rows].clone(),
                "R": R[relation_rows].clone(), "triples": torch.tensor(triples, dtype=torch.int32)}, args.out)
    print(f"{len(entities):,} entities, {len(relations)} relations, {len(triples):,} triples -> {args.out}")


if __name__ == "__main__":
    main()
