"""Answer a question from the command line, showing the path behind each answer.

    python scripts/ask.py "what country is the grand bahama island in" --topic m.03st9j

``--topic`` is the Freebase id of the entity the question is about.
"""
import argparse

from kgqa.data import ScoredPath
from kgqa.executor import BeamExecutor
from kgqa.kg import KnowledgeGraph
from kgqa.path_generator import PathGenerator
from kgqa.scoring import noisy_or


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("question")
    p.add_argument("--topic", required=True)
    p.add_argument("--kg", default="artifacts/kg.pt")
    p.add_argument("--model", default="artifacts/path_generator")
    p.add_argument("--path", nargs="+", help="run this relation path instead of predicting one")
    args = p.parse_args()

    kg = KnowledgeGraph.load(args.kg)
    if args.topic not in kg.entity_id:
        p.error(f"{args.topic} is not in the graph")
    if args.path:
        paths = [ScoredPath(tuple(args.path), 1.0)]
    else:
        paths = PathGenerator(args.model, device="cpu").predict([args.question], set(kg.relations))[0]
    head = kg.entity_id[args.topic]
    support = {}
    for path, candidates in zip(paths, BeamExecutor(kg).run([(head, x.relations) for x in paths])):
        if candidates:
            best = candidates[0]
            support.setdefault(best.entity, []).append((path, best.score))
    ranked = sorted(support.items(), key=lambda x: -noisy_or([p.score * s for p, s in x[1]]))
    for entity, evidence in ranked:
        print(f"{noisy_or([p.score * s for p, s in evidence]):.3f}  {kg.entities[entity]}")
        for path, score in evidence:
            kind = "observed" if score == 1.0 else "predicted link"
            print(f"       via {' -> '.join(path.relations)}  ({kind})")


if __name__ == "__main__":
    main()
