"""LLM baselines on WebQSP: closed-book, over retrieved graph facts, and allowed to fill gaps.

    python scripts/llm_answer.py --mode retrieval --context results/llm_baselines/system_half.jsonl \
        --names artifacts/names.json --out results/llm_baselines/qwen3-8b_retrieval_half.jsonl

The model (default: Qwen3-8B in 4-bit, run with MLX on the Apple GPU) answers each test question with
entity names, most likely first. Three modes:

  closed_book  the question and its topic entity only: what the model knows by itself
  retrieval    plus the reranker's best paths from the topic entity and the entities each reaches over
               observed edges in the graph (from evaluate_reranker.py --predictions), to be answered from those facts
               (the setting of retrieve-then-read methods such as RoG)
  fill_gaps    the same facts, but the model is told the graph is incomplete and may answer from its own
               knowledge when the facts do not contain the answer (the idea behind Generate-on-Graph)

Decoding is greedy with thinking turned off, so the runs are deterministic. Writes one JSON line per
question with the raw reply and the parsed answers; a stopped run resumes where it left off.
Score the outputs with scripts/evaluate_llm_answers.py.
"""
import argparse
import json
import re
import time
from pathlib import Path

from kgqa.data import load_test

INSTRUCTIONS = {
    "closed_book": "Answer the question. The topic entity is the entity the question is about.",
    "retrieval": ("Answer the question using the facts below, retrieved from a knowledge graph. Each line is "
                  "a relation path that starts at the topic entity, followed by the entities it reaches."),
    "fill_gaps": ("Answer the question. The facts below were retrieved from a knowledge graph. Each line is a "
                  "relation path that starts at the topic entity, followed by the entities it reaches. The "
                  "graph is incomplete: some facts are missing. Use the facts when they answer the question; "
                  "if they do not, answer from your own knowledge."),
}
FORMAT = ("Reply with the answer entity names only, one per line, most likely first, at most five. "
          "No explanations.")


def verbalise(path):
    return " -> ".join(r.replace("_", " ") for r in path)


def facts(context, names, topic):
    lines = []
    for path, found, total in context:
        shown = [names.get(x, x) if x.startswith(("m.", "g.")) else x for x in found]
        shown = [s for s in shown if not s.startswith(("m.", "g."))]  # ids without a name say nothing
        if not found:
            reached = "(nothing in the graph)"
        elif not shown:
            reached = "(only unnamed entities)"
        else:
            reached = "; ".join(shown) + (f"; and {total - len(found)} more" if total > len(found) else "")
        lines.append(f"- {topic} | {verbalise(path)} | {reached}")
    return "\n".join(lines)


def prompt(mode, question, topic, context, names):
    parts = [INSTRUCTIONS[mode], "", f"Question: {question}", f"Topic entity: {topic}"]
    if mode != "closed_book":
        parts += ["", "Facts:", facts(context, names, topic)]
    parts += ["", FORMAT]
    return "\n".join(parts)


def parse(reply):
    """One answer per line; drop list markers, numbering and trailing punctuation."""
    reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.S)
    out = []
    for line in reply.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip(".").strip()
        if line and line.lower() not in {a.lower() for a in out}:
            out.append(line)
    return out[:5]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data/Data"))
    p.add_argument("--mode", choices=sorted(INSTRUCTIONS), required=True)
    p.add_argument("--context", type=Path, required=True, help="from evaluate_reranker.py --predictions")
    p.add_argument("--names", type=Path, required=True, help="from fetch_names.py")
    p.add_argument("--model", default="mlx-community/Qwen3-8B-4bit")
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--limit", type=int, help="only the first N questions (for a quick check)")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    start = time.time()
    from mlx_lm import generate, load

    test = load_test(args.data / "QA_data/WQSP/test_wqsp.txt")
    rows = [json.loads(line) for line in open(args.context, encoding="utf-8")]
    names = json.loads(args.names.read_text())
    # files from evaluate_ikg.py cover a sample of the questions and say which
    questions = [test[r["test_index"]] for r in rows] if "test_index" in rows[0] else test
    assert len(rows) == len(questions)
    model, tokenizer = load(args.model)
    print(f"[{time.time() - start:5.0f}s] model loaded", flush=True)

    done = sum(1 for _ in open(args.out, encoding="utf-8")) if args.out.exists() else 0
    end = min(len(questions), args.limit or len(questions))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as out:
        for i in range(done, end):
            q = questions[i]
            topic = names.get(q.topic, q.topic)
            text = prompt(args.mode, q.text, topic, rows[i]["context"], names)
            chat = tokenizer.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                                 tokenize=False, enable_thinking=False)
            reply = generate(model, tokenizer, prompt=chat, max_tokens=args.max_tokens, verbose=False)
            out.write(json.dumps({"reply": reply, "answers": parse(reply)}) + "\n")
            out.flush()
            if (i + 1) % 50 == 0:
                rate = (time.time() - start) / (i + 1 - done)
                print(f"[{time.time() - start:5.0f}s] {i + 1}/{end} ({rate:.1f}s per question)", flush=True)
    print(f"[{time.time() - start:5.0f}s] done", flush=True)


if __name__ == "__main__":
    main()
