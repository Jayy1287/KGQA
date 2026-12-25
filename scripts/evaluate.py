"""Evaluate every configuration on the WebQSP test set and write results/*.json.

    python scripts/evaluate.py

Hits@k counts a question as correct if any of the first k answers is in the gold
set. The topic entity is given, as in BeamQA. A question whose topic entity is
missing from the graph counts as wrong.
"""
import argparse
import json
import random
import time
from pathlib import Path

from kgqa.data import load_beamqa_paths, load_paths, load_test, load_train, normalise
from kgqa.executor import BeamExecutor
from kgqa.kg import KnowledgeGraph
from kgqa.metrics import bootstrap_ci, hits, mcnemar, mean
from kgqa.scoring import PathEvidence, rank_answers
from kgqa.similarity import BertEncoder, verbalise

ALPHAS = (1.0, 0.85, 0.7, 0.6, 0.5, 0.4)
WEIGHTS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


class Evaluator:
    def __init__(self, kg, beam, predict_missing=True, completer=None, typed=False):
        self.kg, self.beam, self.cache, self.predict_missing = kg, beam, {}, predict_missing
        self.completer, self.typed = completer, typed

    def evidence(self, questions, paths, similarity, ties="link", seed=0):
        """Run every path; keep its best entity together with the path's scores."""
        executor = BeamExecutor(self.kg, self.beam, ties, seed, predict_missing=self.predict_missing,
                                completer=self.completer, typed=self.typed)
        executor.cache = self.cache  # link predictions do not depend on the tie policy
        jobs = [(i, p) for i, row in enumerate(paths) for p in row if questions[i].topic in self.kg.entity_id]
        ranked = executor.run([(self.kg.entity_id[questions[i].topic], p.relations) for i, p in jobs])
        out = [[] for _ in questions]
        for (i, p), candidates in zip(jobs, ranked):
            if candidates:
                sim = similarity(questions[i].text, p.relations)
                best = candidates[0]
                out[i].append(PathEvidence(best.entity, p.score, best.score, sim, best.kind))
        return out

    def correct(self, questions, evidence, k, alpha=1.0, aggregate="noisy_or"):
        rankings = [[self.kg.entities[e] for e in rank_answers(ev, alpha, aggregate)] for ev in evidence]
        return hits(rankings, [q.answers for q in questions], k)


def fuse(a, b, weight):
    """Weighted union of two evidence lists: (1 - weight) * a + weight * b."""
    return [[e._replace(path_score=(1 - weight) * e.path_score) for e in x]
            + [e._replace(path_score=weight * e.path_score) for e in y] for x, y in zip(a, b)]


def summary(h1, h3):
    low, high = bootstrap_ci(h1)
    return {"hits@1": round(mean(h1), 4), "ci95": [round(low, 4), round(high, 4)], "hits@3": round(mean(h3), 4)}


def cross_validated_fusion(ev, questions, a, b, folds=5, seed=0):
    """Choose the fusion weight on k-1 folds and score the remaining one."""
    by_weight = {w: (ev.correct(questions, fuse(a, b, w), 1), ev.correct(questions, fuse(a, b, w), 3))
                 for w in WEIGHTS}
    order = list(range(len(questions)))
    random.Random(seed).shuffle(order)
    h1, h3, chosen = [False] * len(order), [False] * len(order), []
    for f in range(folds):
        held_out = set(order[f::folds])
        best = max(WEIGHTS, key=lambda w: sum(by_weight[w][0][i] for i in order if i not in held_out))
        chosen.append(best)
        for i in held_out:
            h1[i], h3[i] = by_weight[best][0][i], by_weight[best][1][i]
    return h1, h3, chosen, {str(w): round(mean(v[0]), 4) for w, v in by_weight.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data/Data"))
    p.add_argument("--kg", type=Path, default=Path("artifacts/kg.pt"))
    p.add_argument("--paths", type=Path, default=Path("results/paths"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--beam", type=int, default=20)
    p.add_argument("--seeds", type=int, default=20, help="random tie orders")
    p.add_argument("--observed-only", action="store_true",
                   help="ablation: follow observed edges only, no link prediction")
    args = p.parse_args()
    start = time.time()

    def log(message):
        print(f"[{time.time() - start:5.0f}s] {message}", flush=True)

    test = load_test(args.data / "QA_data/WQSP/test_wqsp.txt")
    train = load_train(args.data / "QA_data/WQSP/train_wqsp.csv")
    dev = [train[i] for i in json.loads((args.paths / "dev_index.json").read_text())]
    sources = {
        "beamqa": load_beamqa_paths(args.data / "Path_gen/outputs/wqsp_predictions_wscores.txt"),
        "bart": load_paths(args.paths / "bart_test.jsonl"),
        "sparql": load_paths(args.paths / "m2m100_test.jsonl"),
    }
    dev_paths = load_paths(args.paths / "bart_dev.jsonl")

    encoder = BertEncoder()
    texts = [normalise(q.text) for q in test + dev]
    texts += [verbalise(x.relations) for s in (*sources.values(), dev_paths) for row in s for x in row]
    vectors = encoder.encode(texts)
    del encoder

    def similarity(question, path):
        return float(vectors[normalise(question)] @ vectors[verbalise(path)])

    ev = Evaluator(KnowledgeGraph.load(args.kg), args.beam, not args.observed_only)
    log("graph loaded")
    evidence = {name: ev.evidence(test, paths, similarity) for name, paths in sources.items()}
    dev_evidence = ev.evidence(dev, dev_paths, similarity)
    log(f"paths executed ({len(ev.cache):,} head-relation pairs)")

    # 1. systems, all with the deterministic link-prediction tie order
    def both(e, **kw):
        return ev.correct(test, e, 1, **kw), ev.correct(test, e, 3, **kw)

    runs = {
        "beamqa_max": both(evidence["beamqa"], aggregate="max"),
        "beamqa_noisy_or": both(evidence["beamqa"]),
        "bart_max": both(evidence["bart"], aggregate="max"),
        "bart_noisy_or": both(evidence["bart"]),
        "sparql_paths": both(evidence["sparql"]),
    }
    fusion = {}
    for name in ("beamqa", "bart"):
        h1, h3, chosen, sweep = cross_validated_fusion(ev, test, evidence[name], evidence["sparql"])
        runs[f"hybrid_{name}_sparql"] = (h1, h3)
        fusion[name] = {"chosen_per_fold": chosen, "hits@1_by_weight": sweep}
    systems = {k: summary(*v) for k, v in runs.items()}
    pairs = [("beamqa_max", "beamqa_noisy_or"), ("bart_max", "bart_noisy_or"),
             ("beamqa_noisy_or", "hybrid_beamqa_sparql"), ("bart_noisy_or", "hybrid_bart_sparql")]
    tests = {}
    for a, b in pairs:
        only_a, only_b, pv = mcnemar(runs[a][0], runs[b][0])
        tests[f"{a} vs {b}"] = {"only_first": only_a, "only_second": only_b, "p": float(f"{pv:.3g}")}
    log("systems done")

    # 2. alpha sweep, and 3. sensitivity to the order of tied answers
    alpha = {}
    for name in ("beamqa", "bart"):
        alpha[name] = {str(a): {"hits@1": round(mean(ev.correct(test, evidence[name], 1, a)), 4),
                                "hits@3": round(mean(ev.correct(test, evidence[name], 3, a)), 4)} for a in ALPHAS}
    alpha["bart_dev"] = {str(a): round(mean(ev.correct(dev, dev_evidence, 1, a)), 4) for a in ALPHAS}

    index = ev.evidence(test, sources["beamqa"], similarity, "index")
    ties = {"link": round(mean(runs["beamqa_noisy_or"][0]), 4),
            "index": round(mean(ev.correct(test, index, 1)), 4), "random": {str(a): [] for a in ALPHAS}}
    robust = {name: {"single": [], "hybrid": []} for name in ("beamqa", "bart")}
    for seed in range(args.seeds):
        shuffled = {name: ev.evidence(test, paths, similarity, "random", seed) for name, paths in sources.items()}
        for a in ALPHAS:
            ties["random"][str(a)].append(round(mean(ev.correct(test, shuffled["beamqa"], 1, a)), 4))
        for name, runs_by_seed in robust.items():
            fused = cross_validated_fusion(ev, test, shuffled[name], shuffled["sparql"])[0]
            runs_by_seed["single"].append(round(mean(ev.correct(test, shuffled[name], 1)), 4))
            runs_by_seed["hybrid"].append(round(mean(fused), 4))
    ties["hybrid_gain"] = robust
    log(f"{args.seeds} random tie orders done")

    meta = {"test_questions": len(test), "dev_questions": len(dev), "beam": args.beam,
            "graph": str(args.kg.name), "link_prediction": not args.observed_only}
    args.out.mkdir(parents=True, exist_ok=True)
    for name, content in (("systems", {**meta, "systems": systems, "mcnemar": tests, "fusion": fusion}),
                          ("alpha", {**meta, **alpha}), ("ties", {**meta, **ties})):
        (args.out / f"{name}.json").write_text(json.dumps(content, indent=2) + "\n")
    per_question = {name: {"hits@1": [int(x) for x in h1], "hits@3": [int(x) for x in h3]}
                    for name, (h1, h3) in runs.items()}
    (args.out / "per_question.json").write_text(json.dumps(per_question, separators=(",", ":")) + "\n")
    print(json.dumps({"systems": systems, "mcnemar": tests, "fusion": fusion, "alpha": alpha}, indent=1))
    print("random tie order, Hits@1 mean and range")
    for a, v in ties["random"].items() if args.seeds else ():
        print(f"  alpha {a}: {mean(v):.4f} ({min(v):.4f}-{max(v):.4f})")
    for name, v in robust.items() if args.seeds else ():
        gain = [h - s for s, h in zip(v["single"], v["hybrid"])]
        print(f"  {name} + SPARQL: {mean(v['single']):.4f} -> {mean(v['hybrid']):.4f}, "
              f"gain {mean(gain):.4f} ({min(gain):.4f} to {max(gain):.4f})")


if __name__ == "__main__":
    main()
