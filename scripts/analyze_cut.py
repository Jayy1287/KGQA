"""Which edges did the incomplete graph lose, and what could bring them back?

    python scripts/analyze_cut.py --full artifacts/kg.pt --half artifacts/kg_half.pt \
        --out results/analysis/cut.json

For every question (test, and the training questions used for development) the
annotated paths are followed in both graphs. A question is *intact* when a gold
answer is still reachable over the half graph's edges, *cut* when it is reachable
only in the full graph, and *unreachable* otherwise. For cut questions the script
lists the edges of the full-graph derivations that the half graph lost, and asks
for each lost edge (h, r, t) whether the half graph still links h and t in some
other way:

* ``inverse``: an edge (t, r', h), where r' is a relation whose pairs are mostly
  the reverse of r's (an inverse learned from the half graph itself);
* ``other``: any other edge between h and t, in either direction.

A question is *recoverable by one-hop rules* if one of its derivations can be
completed this way. This is an upper bound for completion from relations
between the same two entities, which is what the rules in kgqa/completion.py
learn. The full graph is used only for this analysis, never by the methods.
"""
import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from kgqa.data import load_gold_paths, load_test, load_train, normalise


class Graph:
    """Triples with entity and relation ids, indexed by (head, relation) and by pair."""

    def __init__(self, triples, n_entities, n_relations):
        t = np.asarray(triples, dtype=np.int64)
        self.n, self.m = n_entities, n_relations
        t = t[np.lexsort((t[:, 2], t[:, 1], t[:, 0]))]
        self.hr = t[:, 0] * n_relations + t[:, 1]
        self.tail = t[:, 2]
        order = np.argsort(t[:, 0] * n_entities + t[:, 2], kind="stable")
        self.pair = (t[:, 0] * n_entities + t[:, 2])[order]
        self.pair_rel = t[order, 1]
        self.triples = t

    def has(self, h, r, t):
        return bool(np.any(self.tails(h, r) == t))

    def tails(self, h, r):
        key = h * self.m + r
        a, b = np.searchsorted(self.hr, [key, key + 1])
        return self.tail[a:b]

    def relations_between(self, h, t):
        key = h * self.n + t
        a, b = np.searchsorted(self.pair, [key, key + 1])
        return self.pair_rel[a:b]


def inverses(g, min_overlap=0.3, min_support=20):
    """r -> set of r' such that many (h, r, t) have a matching (t, r', h)."""
    key = g.triples[:, 0] * g.n + g.triples[:, 2]
    rev = g.triples[:, 2] * g.n + g.triples[:, 0]
    order = np.argsort(key)
    skey, srel = key[order], g.triples[order, 1]
    counts, totals = Counter(), Counter(g.triples[:, 1].tolist())
    a = np.searchsorted(skey, rev, "left")
    b = np.searchsorted(skey, rev, "right")
    hit = np.nonzero(b > a)[0]
    for i in hit.tolist():
        r = int(g.triples[i, 1])
        for r2 in set(srel[a[i]:b[i]].tolist()):
            counts[(r, r2)] += 1
    out = defaultdict(set)
    for (r, r2), c in counts.items():
        if c >= min_support and c / totals[r] >= min_overlap:
            out[r].add(r2)
    return out


def derivations(g, head, path, answers, cap=5000):
    """Full-graph edge sequences from head along path that end in an answer."""
    frontier = [(head, ())]
    for r in path:
        nxt = []
        for node, edges in frontier:
            for t in g.tails(node, r).tolist():
                if t != head:
                    nxt.append((t, edges + ((node, r, t),)))
            if len(nxt) > cap:
                break
        frontier = nxt
    return [edges for node, edges in frontier if node in answers]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data/Data"))
    p.add_argument("--full", type=Path, default=Path("artifacts/kg.pt"))
    p.add_argument("--half", type=Path, default=Path("artifacts/kg_half.pt"))
    p.add_argument("--paths", type=Path, default=Path("results/paths"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    start = time.time()

    def log(message):
        print(f"[{time.time() - start:4.0f}s] {message}", flush=True)

    full = torch.load(args.full, weights_only=True, mmap=True)
    half = torch.load(args.half, weights_only=True, mmap=True)
    eid = {e: i for i, e in enumerate(full["entities"])}
    rid = {r: i for i, r in enumerate(full["relations"])}
    names, rels = full["entities"], full["relations"]
    # a few names of the half graph's table are not in the full graph's ("null"): drop their edges
    e_map = np.array([eid.get(e, -1) for e in half["entities"]], dtype=np.int64)
    r_map = np.array([rid.get(r, -1) for r in half["relations"]], dtype=np.int64)
    ht = half["triples"].numpy()
    ht = np.stack([e_map[ht[:, 0]], r_map[ht[:, 1]], e_map[ht[:, 2]]], axis=1)
    unmapped = (ht < 0).any(axis=1)
    print(f"half-graph edges with a name missing from the full graph: {int(unmapped.sum())}", flush=True)
    ht = ht[~unmapped]
    F = Graph(full["triples"].numpy(), len(names), len(rels))
    H = Graph(ht, len(names), len(rels))
    del full, half
    log(f"graphs indexed: full {len(F.tail):,} triples, half {len(H.tail):,}")

    # the half graph is a sample of the full one: how were inverse pairs sampled?
    inv = inverses(H)
    log(f"{len(inv)} relations have an inverse in the half graph")

    test = load_test(args.data / "QA_data/WQSP/test_wqsp.txt")
    train = load_train(args.data / "QA_data/WQSP/train_wqsp.csv")
    dev_index = json.loads((args.paths / "dev_index.json").read_text())
    gold = defaultdict(set)
    for f in ("test_noc.txt", "train_noc.txt"):
        for q, _, path in load_gold_paths(args.data / "Path_gen" / f):
            gold[normalise(q)].add(path)

    def analyse(questions, split):
        rows = []
        for i, q in enumerate(questions):
            row = {"i": i, "status": "unreachable", "hops": None}
            paths = [pth for pth in gold.get(normalise(q.text), ()) if all(r in rid for r in pth)]
            answers = {eid[a] for a in q.answers if a in eid}
            if q.topic not in eid or not paths or not answers:
                rows.append(row)
                continue
            head = eid[q.topic]
            row["hops"] = min(len(pth) for pth in paths)
            derivs = [d for pth in paths for d in derivations(F, head, [rid[r] for r in pth], answers)]
            if not derivs:
                rows.append(row)
                continue
            if any(all(H.has(*e) for e in d) for d in derivs):
                row["status"] = "intact"
                rows.append(row)
                continue
            row["status"] = "cut"
            lost_at, how = Counter(), Counter()
            recover = {"inverse": False, "any": False}
            for d in derivs:
                ok_inv = ok_any = True
                for k, (h, r, t) in enumerate(d):
                    if H.has(h, r, t):
                        continue
                    lost_at[f"hop{k + 1}of{len(d)}"] += 1
                    back = set(H.relations_between(t, h).tolist())
                    fwd = set(H.relations_between(h, t).tolist())
                    is_inv = bool(back & inv.get(r, set()))
                    is_any = bool(back | fwd)
                    how["inverse" if is_inv else "other" if is_any else "none"] += 1
                    ok_inv &= is_inv
                    ok_any &= is_any
                recover["inverse"] |= ok_inv
                recover["any"] |= ok_any
            row.update({"lost_at": dict(lost_at), "lost_edge_link": dict(how),
                        "recoverable_inverse": recover["inverse"], "recoverable_any_link": recover["any"]})
            rows.append(row)
            if (i + 1) % 500 == 0:
                log(f"{split} {i + 1}/{len(questions)}")
        return rows

    out = {}
    for split, questions in (("test", test), ("dev", [train[i] for i in dev_index]),
                             ("train", [q for j, q in enumerate(train) if j not in set(dev_index)])):
        rows = analyse(questions, split)
        cut = [r for r in rows if r["status"] == "cut"]
        first_lost = Counter("hop1" if any(k.startswith("hop1") for k in r["lost_at"]) else "later" for r in cut)
        links = Counter()
        for r in cut:
            links.update(r["lost_edge_link"])
        out[split] = {
            "questions": len(rows),
            "status": dict(Counter(r["status"] for r in rows)),
            "cut_by_hops": dict(Counter(r["hops"] for r in cut)),
            "cut_first_hop_lost": dict(first_lost),
            "lost_edges_still_linked": dict(links),
            "cut_recoverable_by_inverse": sum(r["recoverable_inverse"] for r in cut),
            "cut_recoverable_by_any_link": sum(r["recoverable_any_link"] for r in cut),
            "rows": rows,
        }
        log(f"{split}: " + json.dumps({k: v for k, v in out[split].items() if k != "rows"}))

    # inverse pairs: does the half graph keep or drop the two directions independently?
    both = only_one = 0
    sample = F.triples[np.random.RandomState(0).choice(len(F.triples), 200000, replace=False)]
    for h, r, t in sample.tolist():
        partners = inv.get(r, set())
        if not partners:
            continue
        rev = [r2 for r2 in partners if F.has(t, r2, h)]
        if not rev:
            continue
        a = H.has(h, r, t)
        b = any(H.has(t, r2, h) for r2 in rev)
        both += a == b
        only_one += a != b
    out["inverse_sampling"] = {"same_fate": both, "different_fate": only_one}
    log(f"inverse pairs in the full graph, kept or dropped together: {both}, apart: {only_one}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
