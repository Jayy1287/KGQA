"""Evaluate on Generate-on-Graph's incomplete graphs (IKG-20% ... IKG-80%), on our Freebase subgraph.

    python scripts/evaluate_ikg.py --kg artifacts/kg_full.pt --gog external/gog --out results/ikg

Generate-on-Graph (Xu et al., EMNLP 2024; github.com/YaooXu/GoG) samples 1,000 WebQSP test questions and,
for each, lists the "crucial" triples on its gold relation path that are deleted with probability
20, 40, 60 or 80% (data_with_ct_<p>.json), together with every other triple between the same two
entities. LLM-based systems (GoG, ToG, XoG) report on this protocol. Here the same triples, given as
Freebase ids, are removed from the full graph released with BeamQA (79% of them are in it as listed):

* one graph per setting, with the deletions of all 1,000 questions applied at once (GoG hides each
  question's triples from that question only; deleting all of them is harder for us, never easier),
  and with every edge between a deleted pair removed, in either direction;
* no link prediction: the ComplEx embeddings were trained on the full graph and have seen the deleted
  triples, so they are not used at all, not even to break ties. Answers come from observed edges and from edges inferred by one-hop rules mined from the
  incomplete graph itself (kgqa/completion.py);
* no tuning on these questions: the observed-edges-plus-rules configuration chosen on the half graph's
  development questions (results/completion/half_rules1_typed) is used as it stands.

Candidate paths are enumerated on each incomplete graph and scored with the trained reranker, as in
rerank_paths.py. Scores: strict Hits@1 (the best answer's Freebase id is a gold answer) on all 1,000
questions and on those that lost at least one triple. Writes summary.json and, per setting,
predictions_<p>.jsonl in the format of evaluate_reranker.py --predictions, so that names and the LLM
baselines can be run on them.
"""
import argparse
import ast
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import Evaluator, fuse  # noqa: E402
from evaluate_reranker import discount, select  # noqa: E402

from kgqa.candidates import enumerate_paths, merge_candidates, reach  # noqa: E402
from kgqa.completion import build_completer, rule_count  # noqa: E402
from kgqa.data import load_beamqa_paths, load_paths, load_test, normalise  # noqa: E402
from kgqa.kg import KnowledgeGraph  # noqa: E402
from kgqa.metrics import bootstrap_ci, mean  # noqa: E402
from kgqa.reranker import PathReranker  # noqa: E402
from kgqa.scoring import rank_answers  # noqa: E402


def weights(name):
    return tuple(float(part.split("=")[1]) for part in name.split())


def incomplete(full, pairs):
    """``full`` without any edge between the entity pairs in ``pairs`` (either direction)."""
    n_rel = len(full.relations)
    heads = full._keys // n_rel
    relations = full._keys % n_rel
    tails = full._objects.astype(np.int64)
    n_ent = len(full.entities)
    drop = np.isin(heads * n_ent + tails, np.fromiter((h * n_ent + t for h, t in pairs), dtype=np.int64))
    keep = ~drop
    triples = np.stack([heads[keep], relations[keep], tails[keep]], axis=1)
    kg = KnowledgeGraph.__new__(KnowledgeGraph)
    kg.entities, kg.relations = full.entities, full.relations
    kg.entity_id, kg.relation_id = full.entity_id, full.relation_id
    kg.device, kg.E, kg.R = full.device, full.E, full.R
    kg._keys = triples[:, 0] * n_rel + triples[:, 1]
    kg._objects = triples[:, 2].astype(np.int32)
    # the embeddings have seen the deleted triples: every ComplEx probability is replaced by zero, so they
    # neither predict edges nor break ties (ties fall back on entity order)
    kg.tail_probabilities = lambda heads, relations: torch.zeros(len(heads), n_ent)
    return kg, int(drop.sum())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data/Data"))
    p.add_argument("--kg", type=Path, required=True, help="the full graph artifact")
    p.add_argument("--gog", type=Path, required=True, help="folder with GoG's data_with_ct_<p>.json")
    p.add_argument("--ratios", nargs="+", default=["0", "0.2", "0.4", "0.6", "0.8"])
    p.add_argument("--config", type=Path, default=Path("results/completion/half_rules1_typed"))
    p.add_argument("--paths", type=Path, default=Path("results/paths"))
    p.add_argument("--reranker", default="artifacts/reranker")
    p.add_argument("--keep", type=int, default=30)
    p.add_argument("--beam", type=int, default=20)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", default="cpu", help="for the reranker: cpu, or mps for the Apple GPU")
    p.add_argument("--context-paths", type=int, default=5)
    p.add_argument("--context-answers", type=int, default=10)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    start = time.time()

    def log(message):
        print(f"[{time.time() - start:5.0f}s] {message}", flush=True)

    chosen = json.loads((args.config / "tuning.json").read_text())["observed_only"]["chosen"]
    picks = json.loads((args.config / "systems.json").read_text())["fusion"]["observed_only"]["reranker_beamqa_sparql"]
    w1, w2 = weights(Counter(picks).most_common(1)[0][0])
    log(f"configuration {chosen}, fusion w1={w1} w2={w2}")

    test = load_test(args.data / "QA_data/WQSP/test_wqsp.txt")
    index = {normalise(q.text): i for i, q in enumerate(test)}
    proposals = {"bart": load_paths(args.paths / "bart10_test.jsonl"),
                 "beamqa": load_beamqa_paths(args.data / "Path_gen/outputs/wqsp_predictions_wscores.txt"),
                 "sparql": load_paths(args.paths / "m2m100_test.jsonl")}
    full = KnowledgeGraph.load(args.kg, device="cpu")
    valid = set(full.relations)
    reranker = PathReranker(args.reranker, device=args.device)
    log("graph and reranker loaded")

    summary = {"protocol": "GoG crucial-triple deletion, all 1,000 questions at once; observed edges + one-hop "
                           "rules, no link prediction; configuration from the half graph's development set",
               "configuration": {**chosen, "w_beamqa": w1, "w_sparql": w2}, "settings": {}}
    if (args.out / "summary.json").exists():  # settings run earlier are kept
        summary["settings"] = json.loads((args.out / "summary.json").read_text())["settings"]
    for ratio in args.ratios:
        samples = json.loads((args.gog / f"data_with_ct_{ratio}.json").read_text())
        ids = [index[normalise(s["RawQuestion"])] for s in samples]
        # stored as a list or as the text of one, depending on the file
        crucial = [ast.literal_eval(x) if isinstance(x, str) else (x or [])
                   for x in (s["mid_crucial_triples"] or [] for s in samples)]
        pairs, listed, present = set(), 0, 0
        for triples in crucial:
            for h, r, t in triples:
                listed += 1
                if h in full.entity_id and t in full.entity_id:
                    a, b = full.entity_id[h], full.entity_id[t]
                    pairs.update({(a, b), (b, a)})
                    present += t in {full.entities[x] for x in full.tails(a, full.relation_id[r])} \
                        if r in full.relation_id else 0
        kg, removed = incomplete(full, pairs)
        completer = build_completer(kg, "1")
        log(f"IKG-{ratio}: {listed} crucial triples listed, {present} in our graph, {removed} edges removed, "
            f"{rule_count(completer)} rules")

        questions = [test[i] for i in ids]
        rows = []
        for i, q in zip(ids, questions):
            grounded = enumerate_paths(kg, kg.entity_id[q.topic], completer=completer) if q.topic in kg.entity_id else []
            candidates, priors = merge_candidates(grounded, [proposals[n][i] for n in ("bart", "beamqa", "sparql")],
                                                  valid)
            logits = reranker.score(q.text, candidates) if candidates else []
            order = sorted(range(len(candidates)), key=lambda j: -logits[j])
            proposed = {j for j, c in enumerate(candidates) if any(c in x for x in priors.values())}
            keep = sorted(set(order[:args.keep]) | proposed, key=lambda j: -logits[j])
            rows.append([[list(candidates[j]), logits[j], priors["0"].get(candidates[j])] for j in keep])
        log(f"IKG-{ratio}: candidates scored")

        ev = Evaluator(kg, args.beam, False, completer, False)

        def no_similarity(question, path):
            return 0.0

        def evidence(paths):
            return discount(ev.evidence(questions, paths, no_similarity), 0.0, chosen["gamma_rule"])

        reranked = evidence(select(rows, chosen["temperature"], chosen["bart_prior"], chosen["paths"]))
        fused = fuse(fuse(reranked, evidence([proposals["beamqa"][i] for i in ids]), w1),
                     evidence([proposals["sparql"][i] for i in ids]), w2)
        lost = [bool(c) for c in crucial]
        result = {"questions": len(ids), "questions_with_deletions": sum(lost), "edges_removed": removed,
                  "crucial_triples_listed": listed, "crucial_triples_in_graph": present,
                  "rules": rule_count(completer)}
        for name, e in (("reranker", reranked), ("system", fused)):
            top = [[kg.entities[x] for x in rank_answers(row)[:10]] for row in e]
            hits = [bool(t) and t[0] in q.answers for t, q in zip(top, questions)]
            low, high = bootstrap_ci(hits)
            result[name] = {"hits@1": round(mean(hits), 4), "ci95": [round(low, 4), round(high, 4)],
                            "hits@1_questions_with_deletions": round(mean([h for h, x in zip(hits, lost) if x]), 4)
                            if any(lost) else None}
            if name == "system":
                args.out.mkdir(parents=True, exist_ok=True)
                with open(args.out / f"predictions_{ratio}.jsonl", "w", encoding="utf-8") as out:
                    for i, q, answers, row, h in zip(ids, questions, top, rows, hits):
                        head, context = kg.entity_id.get(q.topic), []
                        for path, *_ in row[:args.context_paths]:
                            found = sorted(kg.entities[x] for x in reach(kg, head, tuple(path))) if head is not None else []
                            context.append([path, found[:args.context_answers], len(found)])
                        out.write(json.dumps({"test_index": i, "answers": answers, "correct": h,
                                              "context": context}) + "\n")
        summary["settings"][f"IKG-{ratio}"] = result
        log(f"IKG-{ratio}: " + json.dumps({k: result[k] for k in ("reranker", "system")}))
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        del kg, completer, ev


if __name__ == "__main__":
    main()
