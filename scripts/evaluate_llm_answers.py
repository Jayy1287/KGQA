"""Score the LLM baselines and the full system by answer name, overall and on intact and cut questions.

    python scripts/evaluate_llm_answers.py --names artifacts/names.json --out results/llm_baselines/results.json

LLMs answer with names, so every system is scored by name here: the system's best answer (a Freebase
id) is replaced by its name. Two criteria:

  exact    the first answer, normalised (case, accents, punctuation, a leading "the"), equals the name
           of a gold answer
  lenient  the first answer contains the name of a gold answer, or is contained in it, as whole words
           (the usual criterion in LLM-based KGQA papers, e.g. ToG and Generate-on-Graph)

Intact and cut come from results/analysis/cut.json. Paired McNemar tests compare each LLM run with
the system on the same graph, and "either" counts questions that at least one of the two answers.

With --gog, the Generate-on-Graph settings (results/ikg, from evaluate_ikg.py) are scored as well,
against GoG's own answer names and also with GoG's criterion (src/evaluate.py in their repository):
correct if the lower-cased reply contains a gold name or is contained in one, as plain substrings.
GoG applies it to all of a reply's answers joined together ("gog_all"); "gog_top1" applies it to
the first answer only, which is what the system's Hits@1 corresponds to.
"""
import argparse
import json
import re
import unicodedata
from pathlib import Path

from kgqa.data import load_test
from kgqa.metrics import bootstrap_ci, mcnemar, mean

RUNS = {  # name: (graph, file)
    "system": None,
    "closed_book": ("any", "qwen3-8b_closed_book.jsonl"),
    "retrieval": ("graph", "qwen3-8b_retrieval_{graph}.jsonl"),
    "fill_gaps": ("graph", "qwen3-8b_fill_gaps_{graph}.jsonl"),
}


def norm(text):
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    text = re.sub(r"[^a-z0-9]+", " ", text).strip()
    return re.sub(r"^the ", "", text)


def exact(prediction, gold):
    return norm(prediction) in {norm(g) for g in gold}


def lenient(prediction, gold):
    p = f" {norm(prediction)} "
    for g in gold:
        g = f" {norm(g)} "
        if g.strip() and p.strip() and (g in p or p in g):
            return True
    return False


def gog_match(response, answers):
    """GoG's exact_match: plain substring containment either way, lower-cased."""
    response = response.strip().lower()
    return any(response == a.strip().lower() or response in a.strip().lower() or a.strip().lower() in response
               for a in answers)


def score_gog(args, names):
    out = {}
    for path in sorted(args.ikg.glob("predictions_*.jsonl")):
        ratio = path.stem.split("_")[1]
        samples = json.loads((args.gog / f"data_with_ct_{ratio}.json").read_text())
        gold = [s["answer"] for s in samples]
        system = [json.loads(x) for x in open(path, encoding="utf-8")]
        runs = {"system": [[names.get(a, a) for a in r["answers"][:1]] for r in system]}
        for mode in ("closed_book", "retrieval", "fill_gaps"):
            f = args.runs / "qwen3-8b_closed_book.jsonl" if mode == "closed_book" else \
                args.ikg / f"qwen3-8b_{mode}_{ratio}.jsonl"
            if not f.exists():
                continue
            rows = [json.loads(x) for x in open(f, encoding="utf-8")]
            if mode == "closed_book":  # answered once for every test question
                rows = [rows[r["test_index"]] for r in system] if len(rows) == 1639 else []
            if len(rows) == len(system):
                runs[mode] = [r["answers"] for r in rows]
        result = {"questions": len(system), "system_strict_id_match": round(mean([r["correct"] for r in system]), 4)}
        for run, answers in runs.items():
            result[run] = {
                "exact": round(mean([bool(a) and exact(a[0], g) for a, g in zip(answers, gold)]), 4),
                "gog_top1": round(mean([bool(a) and gog_match(a[0], g) for a, g in zip(answers, gold)]), 4),
                "gog_all": round(mean([bool(a) and gog_match(" ".join(a), g) for a, g in zip(answers, gold)]), 4)}
        out[f"IKG-{ratio}"] = result
        print(f"IKG-{ratio}", json.dumps({k: v for k, v in result.items() if k != "questions"}))
    return out


def score(hits, status):
    low, high = bootstrap_ci(hits)
    groups = {g: sum(h for h, s in zip(hits, status) if s == g) for g in ("intact", "cut", "unreachable")}
    return {"hits@1": round(mean(hits), 4), "ci95": [round(low, 4), round(high, 4)], **groups}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data/Data"))
    p.add_argument("--names", type=Path, required=True)
    p.add_argument("--runs", type=Path, default=Path("results/llm_baselines"))
    p.add_argument("--cut", type=Path, default=Path("results/analysis/cut.json"))
    p.add_argument("--ikg", type=Path, default=Path("results/ikg"))
    p.add_argument("--gog", type=Path, help="folder with GoG's data_with_ct_<p>.json: also score those settings")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    questions = load_test(args.data / "QA_data/WQSP/test_wqsp.txt")
    names = json.loads(args.names.read_text())
    gold = [[names.get(a, a) for a in q.answers] for q in questions]
    status = [r["status"] for r in json.loads(args.cut.read_text())["test"]["rows"]]
    assert len(status) == len(questions)

    results = {"questions": len(questions), "graphs": {}}
    for graph in ("full", "half"):
        system_rows = [json.loads(x) for x in open(args.runs / f"system_{graph}.jsonl", encoding="utf-8")]
        first = {"system": [names.get(r["answers"][0], r["answers"][0]) if r["answers"] else "" for r in system_rows]}
        strict = [bool(r["answers"]) and r["answers"][0] in q.answers for r, q in zip(system_rows, questions)]
        for run, spec in RUNS.items():
            if spec is None:
                continue
            path = args.runs / spec[1].format(graph=graph)
            if not path.exists():
                continue
            rows = [json.loads(x) for x in open(path, encoding="utf-8")]
            if len(rows) != len(questions):
                print(f"skipping {path.name}: {len(rows)} of {len(questions)} questions")
                continue
            first[run] = [r["answers"][0] if r["answers"] else "" for r in rows]
        out = {"system_strict_id_match": score(strict, status)}
        for criterion, match in (("exact", exact), ("lenient", lenient)):
            hits = {run: [bool(a) and match(a, g) for a, g in zip(answers, gold)] for run, answers in first.items()}
            out[criterion] = {run: score(h, status) for run, h in hits.items()}
            for run, h in hits.items():
                if run == "system":
                    continue
                only_system, only_llm, pv = mcnemar(hits["system"], h)
                either = [a or b for a, b in zip(hits["system"], h)]
                out[criterion][run].update({"vs_system": {"only_system": only_system, "only_llm": only_llm,
                                                           "p": float(f"{pv:.3g}")},
                                            "either_with_system": score(either, status)})
        results["graphs"][graph] = out
        print(graph, json.dumps({c: {r: v["hits@1"] for r, v in out[c].items()} for c in ("exact", "lenient")}))
    named = mean([all(a in names or not a.startswith(("m.", "g.")) for a in q.answers) for q in questions])
    results["gold_answers_named"] = round(named, 4)
    if args.gog:
        results["gog"] = score_gog(args, names)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
