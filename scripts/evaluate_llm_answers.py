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
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
