"""MetaQA: the reranker, the executor and edge completion on a second benchmark.

    python scripts/metaqa_run.py --data /path/to/MetaQA --kg-dir artifacts/metaqa \
        --reranker artifacts/metaqa_reranker --out results/metaqa

Steps:

Graphs: full, half (half of the facts) and half_edges (half of the directed
edges); see kgqa/metaqa.py.

1. Fixed random samples (seed 0): 1,500 training, 300 development and 1,000 test
   questions per hop count. The test sample keeps the CPU budget small; the
   bootstrap intervals show what that costs in precision.
2. Annotated paths. MetaQA gives each question a type that fixes its relation
   path, but not the path itself, so a question's path is recovered as the path
   of its hop count whose answers on the full graph best match the gold answers
   (F1 at least 0.5). This is the question's meaning, not a property of either
   graph; the methods never see it on development or test questions.
3. Candidates: every relation path of up to three hops that the schema allows
   from the topic entity (each relation follows one whose tails it can start
   from, the first one fits the topic's relations). On an incomplete graph this
   keeps paths whose edges are missing.
4. The cross-encoder (MiniLM, as on WebQSP) is trained on the training sample,
   scores the candidates, and the best k paths are executed with the beam
   executor in each mode. T, k, gamma and gamma_rule are chosen on the
   development sample, separately for each graph.
5. Questions are split into intact and cut as on WebQSP, and the gold-path
   oracle is run in every completion mode.
"""
import argparse
import itertools
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import Evaluator, summary  # noqa: E402
from evaluate_reranker import discount  # noqa: E402

from kgqa.completion import RuleCompleter, rule_count  # noqa: E402
from kgqa.data import ScoredPath  # noqa: E402
from kgqa.kg import KnowledgeGraph  # noqa: E402
from kgqa.metaqa import load_questions, verbalise  # noqa: E402
from kgqa.metrics import mcnemar, mean  # noqa: E402

HOPS = (1, 2, 3)
SAMPLE = {"train": 1500, "dev": 300, "test": 1000}
TEMPERATURES = (0.25, 0.5, 1.0, 2.0)
KEEP = (1, 2, 3, 5)
GAMMAS = (0.0, 0.01, 0.1, 0.3, 1.0)
RULE_GAMMAS = (0.03, 0.1, 0.3, 1.0)


def step(kg, frontier, relation):
    """All observed tails of ``relation`` from an array of entities, vectorised."""
    m = len(kg.relations)
    keys = frontier.astype(np.int64) * m + relation
    a = np.searchsorted(kg._keys, keys, "left")
    b = np.searchsorted(kg._keys, keys, "right")
    lengths = b - a
    if not lengths.sum():
        return np.zeros(0, dtype=np.int64)
    idx = np.repeat(a, lengths) + np.arange(lengths.sum()) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    return np.unique(kg._objects[idx])


class Reacher:
    """Entities reached along relation paths from one head, sharing prefixes."""

    def __init__(self, kg, head):
        self.kg, self.head, self.memo = kg, head, {(): np.array([head])}

    def __call__(self, path):
        if path not in self.memo:
            prev = self(path[:-1])
            nxt = step(self.kg, prev, self.kg.relation_id[path[-1]])
            self.memo[path] = nxt[nxt != self.head]
        return self.memo[path]


def reach(kg, head, path):
    return set(Reacher(kg, head)(tuple(path)).tolist())


def f1(found, gold):
    hit = len(found & gold)
    return 0.0 if not hit else 2 * hit / (len(found) + len(gold))


class Schema:
    """Which relation can follow which, and which can start from an entity."""

    def __init__(self, kg, threshold=0.01):
        m = len(kg.relations)
        rels = kg._keys % m
        heads = kg._keys // m
        self.kg = kg
        self.heads = [set(heads[rels == r].tolist()) for r in range(m)]
        tails = [set(kg._objects[rels == r].tolist()) for r in range(m)]
        self.follows = [[len(tails[a] & self.heads[b]) >= threshold * max(len(tails[a]), 1) for b in range(m)]
                        for a in range(m)]
        self.starts = [[len(self.heads[a] & self.heads[b]) >= threshold * max(len(self.heads[a]), 1)
                        for b in range(m)] for a in range(m)]

    def paths(self, head, hops=3):
        names = self.kg.relations
        own = self.kg.out_relations(head)
        firsts = sorted({b for a in own for b in range(len(names)) if self.starts[a][b]})
        out, frontier = [], [(r,) for r in firsts]
        for _ in range(hops):
            out.extend(frontier)
            frontier = [p + (b,) for p in frontier for b in range(len(names)) if self.follows[p[-1]][b]]
        return [tuple(names[r] for r in p) for p in out]


def select(rows, temperature, keep):
    out = []
    for row in rows:
        if not row:
            out.append([])
            continue
        logits = [s / temperature for _, s in row]
        top = max(logits)
        exp = [math.exp(x - top) for x in logits]
        best = sorted(zip(exp, (p for p, _ in row)), reverse=True)[:keep]
        z = sum(e for e, _ in best)
        out.append([ScoredPath(p, e / z) for e, p in best])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--kg-dir", type=Path, required=True)
    p.add_argument("--reranker", type=Path, required=True, help="where the trained reranker is (or goes)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--beam", type=int, default=20)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--graphs", nargs="*", default=["full", "half", "half_edges"])
    p.add_argument("--cache", type=Path, help="pickle of reranker scores, reused between runs")
    p.add_argument("--device", default="cpu", help="for the reranker: cpu, or mps for the Apple GPU")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    start = time.time()

    def log(message):
        print(f"[{time.time() - start:5.0f}s] {message}", flush=True)

    # 1. samples
    rng = random.Random(0)
    questions, hops = {}, {}
    for split in SAMPLE:
        questions[split], hops[split] = [], []
        for k in HOPS:
            pool = load_questions(args.data / f"{k}-hop/vanilla/qa_{split}.txt")
            pick = sorted(rng.sample(range(len(pool)), SAMPLE[split]))
            questions[split] += [pool[i] for i in pick]
            hops[split] += [k] * len(pick)
    full = KnowledgeGraph.load(args.kg_dir / "full.pt", device="cpu")
    log("graph loaded")

    # 2. annotated paths, recovered on the full graph
    full_schema = Schema(full)
    gold = {}
    for split in SAMPLE:
        gold[split] = []
        for q, k in zip(questions[split], hops[split]):
            head = full.entity_id.get(q.topic)
            answers = {full.entity_id[a] for a in q.answers if a in full.entity_id}
            scored = []
            if head is not None and answers:
                reacher = Reacher(full, head)
                for path in full_schema.paths(head, k):
                    if len(path) == k:
                        scored.append((f1(set(reacher(path).tolist()), answers), path))
            best = max((s for s, _ in scored), default=0.0)
            gold[split].append(sorted(p for s, p in scored if s == best and s >= 0.5))
        covered = mean([bool(g) for g in gold[split]])
        log(f"{split}: annotated path found for {covered:.3f} of the questions")

    # 3./4. reranker
    if not (args.reranker / "config.json").exists():
        from kgqa.reranker import PathReranker
        reranker = PathReranker(verbaliser=verbalise)
        groups = []
        for q, g in zip(questions["train"], gold["train"]):
            head = full.entity_id.get(q.topic)
            if head is None or not g:
                continue
            cands = full_schema.paths(head)
            negs = [c for c in cands if c not in g]
            hard = [c for c in negs if any(set(c) & set(x) for x in g)]
            groups.append((q.text, g, negs, hard))
        log(f"training the reranker on {len(groups)} questions")
        reranker.fit(groups, epochs=args.epochs, log=log)
        reranker.save(str(args.reranker))
        del reranker
    from kgqa.reranker import PathReranker
    reranker = PathReranker(str(args.reranker), device=args.device, verbaliser=verbalise)
    log("reranker ready")

    import pickle
    results_file, per_question_file = args.out / "results.json", args.out / "per_question.json"
    results = json.loads(results_file.read_text()) if results_file.exists() else {"sample": SAMPLE, "graphs": {}}
    per_question = json.loads(per_question_file.read_text()) if per_question_file.exists() else {}
    logit_cache = pickle.loads(args.cache.read_bytes()) if args.cache and args.cache.exists() else {}

    def score(text, paths):
        todo = [p for p in paths if (text, p) not in logit_cache]
        if todo:
            logit_cache.update(zip(((text, p) for p in todo), reranker.score(text, todo)))
        return [logit_cache[(text, p)] for p in paths]

    for name in args.graphs:
        kg = full if name == "full" else KnowledgeGraph.load(args.kg_dir / f"{name}.pt", device="cpu")
        assert kg.relations == full.relations and kg.entities == full.entities
        schema = Schema(kg)
        completer = RuleCompleter(kg, two_hop_targets=set(range(len(kg.relations)))) \
            if name.startswith("half") else None
        scored = {}
        for split in ("dev", "test"):
            rows = []
            for q in questions[split]:
                head = kg.entity_id.get(q.topic)
                cands = schema.paths(head) if head is not None else []
                logits = score(q.text, cands) if cands else []
                rows.append(sorted(zip(cands, logits), key=lambda x: -x[1]))
            scored[split] = rows
        if args.cache:
            args.cache.write_bytes(pickle.dumps(logit_cache))
        top1 = [bool(r) and r[0][0] in set(g) for r, g in zip(scored["test"], gold["test"])]
        log(f"{name}: candidates median {int(np.median([len(r) for r in scored['test']]))}, "
            f"reranker top path is annotated for {mean(top1):.3f} of test questions")

        # intact and cut questions (cut: an annotated path reaches an answer only on the full graph)
        status = []
        for q, g in zip(questions["test"], gold["test"]):
            head = full.entity_id.get(q.topic)
            answers = {full.entity_id[a] for a in q.answers if a in full.entity_id}
            on_full = any(reach(full, head, pth) & answers for pth in g) if g else False
            on_kg = any(reach(kg, head, pth) & answers for pth in g) if g else False
            status.append("intact" if on_kg else "cut" if on_full else "unreachable")

        modes = {"link_prediction": (True, None, False), "observed_only": (False, None, False),
                 "discounted": (True, None, False)}
        if completer is not None:
            modes["rules_typed_discounted"] = (True, completer, True)
        graph = {"status": {s: status.count(s) for s in ("intact", "cut", "unreachable")}, "modes": {},
                 "rules": rule_count(completer)}
        caches = {}
        for mode, (lp, comp, typed) in modes.items():
            ev = Evaluator(kg, args.beam, lp, comp, typed)
            ev.cache = caches.setdefault((comp is not None, typed), {})
            gammas = (1.0,) if mode == "link_prediction" else (0.0,) if mode == "observed_only" else GAMMAS
            rule_gammas = RULE_GAMMAS if comp is not None else (1.0,)
            best, grid = None, {}
            for t, k in itertools.product(TEMPERATURES, KEEP):
                e = ev.evidence(questions["dev"], select(scored["dev"], t, k), lambda a, b: 0.0)
                for g, gr in itertools.product(gammas, rule_gammas):
                    grid[(t, k, g, gr)] = mean(ev.correct(questions["dev"], discount(e, g, gr), 1))
            best = max(grid, key=lambda c: (grid[c], -c[1]))
            t, k, g, gr = best
            e = discount(ev.evidence(questions["test"], select(scored["test"], t, k), lambda a, b: 0.0), g, gr)
            h1, h3 = ev.correct(questions["test"], e, 1), ev.correct(questions["test"], e, 3)
            row = {"chosen": {"temperature": t, "paths": k, "gamma": g, "gamma_rule": gr},
                   "dev_hits@1": round(grid[best], 4), "test": summary(h1, h3),
                   "by_hops": {f"{n}-hop": round(mean([x for x, n2 in zip(h1, hops["test"]) if n2 == n]), 4)
                               for n in HOPS},
                   "by_group": {s: sum(x for x, s2 in zip(h1, status) if s2 == s) for s in ("intact", "cut")}}
            # the gold-path oracle in the same mode
            oracle = [[ScoredPath(pth, 1.0) for pth in g_] for g_ in gold["test"]]
            o = discount(ev.evidence(questions["test"], oracle, lambda a, b: 0.0), 1.0, 1.0)
            o1 = ev.correct(questions["test"], o, 1)
            row["oracle"] = {"hits@1": round(mean(o1), 4),
                             "by_group": {s: sum(x for x, s2 in zip(o1, status) if s2 == s) for s in ("intact", "cut")}}
            graph["modes"][mode] = row
            per_question[f"{name}/{mode}"] = [int(x) for x in h1]
            log(f"{name} {mode}: {json.dumps(row)}")
        results["graphs"][name] = graph

    tests = {}
    for g in results["graphs"]:
        pairs = [(f"{g}/link_prediction", f"{g}/discounted")]
        if g.startswith("half"):
            pairs += [(f"{g}/discounted", f"{g}/rules_typed_discounted"),
                      (f"{g}/link_prediction", f"{g}/rules_typed_discounted")]
        for a, b in pairs:
            x, y, pv = mcnemar(per_question[a], per_question[b])
            tests[f"{a} vs {b}"] = {"only_first": x, "only_second": y, "p": float(f"{pv:.3g}")}
    results["mcnemar"] = tests
    args.out.mkdir(parents=True, exist_ok=True)
    results_file.write_text(json.dumps(results, indent=1) + "\n")
    per_question_file.write_text(json.dumps(per_question, separators=(",", ":")) + "\n")
    log(json.dumps(tests))


if __name__ == "__main__":
    main()
