"""Evaluate reranked candidate paths, alone and combined with the earlier systems.

    python scripts/evaluate_reranker.py --kg artifacts/kg.pt --tag full --out results/reranker/full

Reads the candidates written by rerank_paths.py. For each question the paths are
scored by (1 - beta) * softmax(logit / T) + beta * BART probability and the best k
are kept, renormalised; T, beta and k are chosen on the development questions,
separately with and without link prediction. On the test set the reranked paths
are then combined with BeamQA's and SPARQL's paths by late fusion, the weights
chosen by 5-fold cross-validation as in evaluate.py.

Every system runs in three modes: with link prediction, on observed edges only,
and discounted, where an answer reached through a predicted edge has its score
multiplied by gamma (chosen on the development questions with T, beta and k).
gamma = 1 is plain link prediction; a small gamma answers from observed edges
whenever they give an answer and falls back on link prediction otherwise.

With --rules, edges inferred by rules mined from the graph (kgqa/completion.py)
are followed as well, in every mode; answers that need one are discounted by
their own factor, gamma_rule, also chosen on the development questions. With
--typed, link prediction is restricted to each relation's observed range.

With --predictions FILE, the full system's (reranker + BeamQA + SPARQL, discounted) ten best answers
for each test question are written as JSON lines, with the reranker's best paths and the entities
each reaches over observed edges: the context the LLM baselines read (scripts/llm_answer.py).
"""
import argparse
import itertools
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import WEIGHTS, Evaluator, fuse, summary  # noqa: E402

from collections import defaultdict  # noqa: E402

from kgqa.candidates import reach  # noqa: E402
from kgqa.data import (ScoredPath, load_beamqa_paths, load_gold_paths, load_paths, load_test,  # noqa: E402
                       load_train, normalise)
from kgqa.completion import build_completer, rule_count  # noqa: E402
from kgqa.executor import INFERRED, PREDICTED  # noqa: E402
from kgqa.kg import KnowledgeGraph  # noqa: E402
from kgqa.metrics import mcnemar, mean  # noqa: E402
from kgqa.scoring import rank_answers  # noqa: E402

TEMPERATURES = (0.25, 0.5, 1.0, 2.0)
PRIORS = (0.0, 0.25, 0.5, 0.75)
KEEP = (1, 3, 5, 8)
GAMMAS = (0.0, 0.01, 0.1, 0.3, 1.0)
RULE_GAMMAS = (0.03, 0.1, 0.3, 1.0)
MODES = ("link_prediction", "observed_only", "discounted")


def load_candidates(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def select(rows, temperature, prior, keep):
    """Best ``keep`` paths by (1 - prior) * softmax(logit / T) + prior * BART probability.

    The softmax runs over the stored candidates (the reranker's top paths and every
    model proposal), which hold nearly all of its mass.
    """
    out = []
    for row in rows:
        if not row:
            out.append([])
            continue
        logits = [r[1] / temperature for r in row]
        top = max(logits)
        exp = [math.exp(x - top) for x in logits]
        z = sum(exp)
        scored = sorted(((1 - prior) * e / z + prior * (r[2] or 0.0), tuple(r[0])) for e, r in zip(exp, row))
        best = scored[::-1][:keep]
        total = sum(s for s, _ in best) or 1.0
        out.append([ScoredPath(p, s / total) for s, p in best])
    return out


def discount(evidence, gamma, gamma_rule=1.0):
    """Scale the answers reached through a predicted edge by gamma, and those that
    needed an edge inferred by a rule (but no predicted one) by gamma_rule."""
    factor = {PREDICTED: gamma, INFERRED: gamma_rule}
    return [[e._replace(entity_score=factor[e.kind] * e.entity_score) if e.kind in factor else e for e in x]
            for x in evidence]


def cross_validate(ev, questions, candidates, folds=5, seed=0):
    """Pick one candidate evidence list per fold on the other folds; score the held-out fold."""
    scored = {name: (ev.correct(questions, e, 1), ev.correct(questions, e, 3)) for name, e in candidates.items()}
    order = list(range(len(questions)))
    random.Random(seed).shuffle(order)
    h1, h3, chosen, used = [False] * len(order), [False] * len(order), [], [None] * len(order)
    for f in range(folds):
        held_out = set(order[f::folds])
        best = max(scored, key=lambda n: sum(scored[n][0][i] for i in order if i not in held_out))
        chosen.append(best)
        for i in held_out:
            h1[i], h3[i], used[i] = scored[best][0][i], scored[best][1][i], best
    return h1, h3, chosen, used


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data/Data"))
    p.add_argument("--kg", type=Path, default=Path("artifacts/kg.pt"))
    p.add_argument("--tag", required=True)
    p.add_argument("--paths", type=Path, default=Path("results/paths"))
    p.add_argument("--beam", type=int, default=20)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rules", default="none", choices=("none", "1", "2"),
                   help="also follow edges inferred by mined one-hop (1) or one- and two-hop (2) rules")
    p.add_argument("--typed", action="store_true", help="restrict link prediction to observed ranges")
    p.add_argument("--cut", type=Path, help="results/analysis/cut.json: also report intact and cut questions")
    p.add_argument("--predictions", type=Path, help="write the full system's answers and the LLM context here")
    p.add_argument("--context-paths", type=int, default=5)
    p.add_argument("--context-answers", type=int, default=10)
    args = p.parse_args()
    start = time.time()

    def log(message):
        print(f"[{time.time() - start:5.0f}s] {message}", flush=True)

    test = load_test(args.data / "QA_data/WQSP/test_wqsp.txt")
    train = load_train(args.data / "QA_data/WQSP/train_wqsp.csv")
    dev = [train[i] for i in json.loads((args.paths / "dev_index.json").read_text())]
    cand = {s: load_candidates(args.paths / f"candidates_{args.tag}_{s}.jsonl") for s in ("dev", "test")}
    sources = {
        "beamqa": load_beamqa_paths(args.data / "Path_gen/outputs/wqsp_predictions_wscores.txt"),
        "bart": load_paths(args.paths / "bart_test.jsonl"),
        "sparql": load_paths(args.paths / "m2m100_test.jsonl"),
    }

    # 0. path selection alone: how often is the best path an annotated one?
    gold = defaultdict(set)
    for q, _, path in load_gold_paths(args.data / "Path_gen/test_noc.txt"):
        gold[normalise(q)].add(path)
    gold = [gold.get(normalise(q.text), set()) for q in test]
    reranked = [[tuple(r[0]) for r in row] for row in cand["test"]]
    ranked_paths = {"reranker": reranked, **{n: [[x.relations for x in row] for row in v] for n, v in sources.items()}}
    path_accuracy = {name: {f"gold_in_top{k}": round(mean([bool(set(r[:k]) & g) for r, g in zip(rows, gold)]), 4)
                            for k in (1, 3, 10)} for name, rows in ranked_paths.items()}
    path_accuracy["stored_candidates_contain_gold"] = round(mean([bool(set(r) & g) for r, g in zip(reranked, gold)]), 4)
    log(f"path accuracy: {path_accuracy}")

    kg = KnowledgeGraph.load(args.kg, device="cpu")
    completer = build_completer(kg, args.rules, args.data / "Path_gen/train_noc.txt")
    rule_gammas = RULE_GAMMAS if completer else (1.0,)
    linked = Evaluator(kg, args.beam, True, completer, args.typed)
    observed = Evaluator(kg, args.beam, False, completer, args.typed)
    observed.cache = linked.cache
    log(f"graph loaded, {rule_count(completer)} rules")

    def no_similarity(question, path):
        return 0.0

    def evidence(mode, questions, paths, gamma=1.0, gamma_rule=1.0):
        if mode == "observed_only":
            return discount(observed.evidence(questions, paths, no_similarity), 0.0, gamma_rule)
        return discount(linked.evidence(questions, paths, no_similarity), gamma, gamma_rule)

    ev = linked  # scoring does not depend on the mode

    # 1. choose temperature, BART prior, number of paths (and gamma) on the development questions
    scores = {mode: {} for mode in MODES}
    for t, b, k in itertools.product(TEMPERATURES, PRIORS, KEEP):
        paths = select(cand["dev"], t, b, k)
        with_lp = linked.evidence(dev, paths, no_similarity)
        without = observed.evidence(dev, paths, no_similarity)
        for gr in rule_gammas:
            scores["link_prediction"][(t, b, k, 1.0, gr)] = mean(ev.correct(dev, discount(with_lp, 1.0, gr), 1))
            scores["observed_only"][(t, b, k, 0.0, gr)] = mean(ev.correct(dev, discount(without, 0.0, gr), 1))
            for g in GAMMAS:
                scores["discounted"][(t, b, k, g, gr)] = mean(ev.correct(dev, discount(with_lp, g, gr), 1))
    tuning, chosen = {}, {}
    for mode in MODES:
        best = max(scores[mode], key=lambda c: (scores[mode][c], -c[2]))
        chosen[mode] = best
        bart_only = evidence(mode, dev, select(cand["dev"], 1.0, 1.0, 3), best[3], best[4])
        tuning[mode] = {"chosen": {"temperature": best[0], "bart_prior": best[1], "paths": best[2], "gamma": best[3],
                                   "gamma_rule": best[4]},
                        "dev_hits@1": round(scores[mode][best], 4),
                        "dev_hits@1_bart_only": round(mean(ev.correct(dev, bart_only, 1)), 4),
                        "grid": {f"T={c[0]} beta={c[1]} k={c[2]} gamma={c[3]} gamma_rule={c[4]}": round(v, 4)
                                 for c, v in scores[mode].items()}}
        log(f"{mode}: dev Hits@1 {scores[mode][best]:.4f} with T={best[0]} beta={best[1]} k={best[2]} "
            f"gamma={best[3]} gamma_rule={best[4]}")

    # 2. test set: every system in every mode
    systems, per_question, fusion = {}, {}, {}
    for mode in MODES:
        t, b, k, gamma, gamma_rule = chosen[mode]
        e = {name: evidence(mode, test, paths, gamma, gamma_rule) for name, paths in sources.items()}
        e["reranker"] = evidence(mode, test, select(cand["test"], t, b, k), gamma, gamma_rule)
        runs = {name: (ev.correct(test, x, 1), ev.correct(test, x, 3)) for name, x in e.items()}
        pools = {
            "hybrid_beamqa_sparql": {f"w={w}": fuse(e["beamqa"], e["sparql"], w) for w in WEIGHTS},
            "reranker_beamqa": {f"w={w}": fuse(e["reranker"], e["beamqa"], w) for w in WEIGHTS},
            "reranker_sparql": {f"w={w}": fuse(e["reranker"], e["sparql"], w) for w in WEIGHTS},
            "reranker_beamqa_sparql": {f"w1={w1} w2={w2}": fuse(fuse(e["reranker"], e["beamqa"], w1), e["sparql"], w2)
                                       for w1 in WEIGHTS for w2 in WEIGHTS[:6]},
        }
        fusion[mode] = {}
        for name, pool in pools.items():
            h1, h3, picks, used = cross_validate(ev, test, pool)
            runs[name] = (h1, h3)
            fusion[mode][name] = picks
            if args.predictions and mode == "discounted" and name == "reranker_beamqa_sparql":
                answers = [[kg.entities[x] for x in rank_answers(pool[u][i])[:10]] for i, u in enumerate(used)]
        systems[mode] = {name: summary(*v) for name, v in runs.items()}
        per_question[mode] = {name: [int(x) for x in v[0]] for name, v in runs.items()}
        log(f"{mode}: " + ", ".join(f"{n} {s['hits@1']:.3f}" for n, s in systems[mode].items()))

    # 3. paired tests against the strongest earlier system, BeamQA + SPARQL
    tests = {}
    for mode, runs in per_question.items():
        for name in ("reranker", "reranker_beamqa", "reranker_beamqa_sparql"):
            for base in ("beamqa", "hybrid_beamqa_sparql"):
                a, b, pv = mcnemar(runs[base], runs[name])
                tests[f"{mode}: {base} vs {name}"] = {"only_first": a, "only_second": b, "p": float(f"{pv:.3g}")}
    for name in ("beamqa", "hybrid_beamqa_sparql", "reranker_beamqa_sparql"):
        for mode in ("observed_only", "discounted"):
            a, b, pv = mcnemar(per_question["link_prediction"][name], per_question[mode][name])
            tests[f"{name}: link_prediction vs {mode}"] = {"only_first": a, "only_second": b,
                                                           "p": float(f"{pv:.3g}")}

    by_group = {}
    if args.cut:
        status = [r["status"] for r in json.loads(args.cut.read_text())["test"]["rows"]]
        for mode, runs in per_question.items():
            by_group[mode] = {name: {g: sum(x for x, s in zip(v, status) if s == g)
                                     for g in ("intact", "cut", "unreachable")} for name, v in runs.items()}
        log("discounted, by group: " + json.dumps(by_group["discounted"]))

    if args.predictions:
        args.predictions.parent.mkdir(parents=True, exist_ok=True)
        with open(args.predictions, "w", encoding="utf-8") as out:
            for q, ranked, row in zip(test, answers, cand["test"]):
                head, context = kg.entity_id.get(q.topic), []
                for path in [tuple(r[0]) for r in sorted(row, key=lambda r: -r[1])[:args.context_paths]]:
                    found = sorted(kg.entities[x] for x in reach(kg, head, path)) if head is not None else []
                    context.append([list(path), found[:args.context_answers], len(found)])
                out.write(json.dumps({"answers": ranked, "context": context}) + "\n")
        log(f"wrote {args.predictions}")

    args.out.mkdir(parents=True, exist_ok=True)
    meta = {"graph": args.kg.name, "test_questions": len(test), "dev_questions": len(dev), "beam": args.beam,
            "candidates": args.tag, "rules": rule_count(completer), "typed": args.typed}
    (args.out / "systems.json").write_text(json.dumps(
        {**meta, "path_accuracy": path_accuracy, "systems": systems, "mcnemar": tests, "fusion": fusion,
         "by_group": by_group}, indent=2) + "\n")
    (args.out / "tuning.json").write_text(json.dumps({**meta, **tuning}, indent=2) + "\n")
    (args.out / "per_question.json").write_text(json.dumps(per_question, separators=(",", ":")) + "\n")
    print(json.dumps({"path_accuracy": path_accuracy, "systems": systems, "mcnemar": tests}, indent=1))


if __name__ == "__main__":
    main()
