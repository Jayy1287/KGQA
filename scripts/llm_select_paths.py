"""Ask a small instruction-tuned LLM to choose the relation path, zero-shot.

    python scripts/llm_select_paths.py --candidates results/paths/candidates_full_test.jsonl \
        --out results/llm/qwen3_full_test.jsonl

For each question the reranker's ten best candidate paths are listed under the
letters A to J, with Freebase's own relation names, and the model is asked for
one letter. No text is generated: the probabilities of the ten letters, read
from a single forward pass, become the paths' scores. This is the cheapest way
to put an LLM in the loop, and it gives the LLM the reranker's shortlist, so it
can only add judgement, not recall.

Writes one JSON line per question: [[path, probability], ...] in the listed order.
"""
import argparse
import json
import time
from pathlib import Path

import torch

from kgqa.data import load_test, load_train

LETTERS = "ABCDEFGHIJ"
PROMPT = """Here is a question about a topic entity, and candidate relation paths in the Freebase knowledge graph that start at that entity. Choose the path that leads from the topic entity to the answer of the question.

Question: {question}

Candidate paths:
{options}

Answer with a single letter."""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data/Data"))
    p.add_argument("--paths", type=Path, default=Path("results/paths"))
    p.add_argument("--candidates", type=Path, required=True)
    p.add_argument("--split", choices=("dev", "test"), default="test")
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--device", default="cpu", help="cpu, or mps for the Apple GPU (use --dtype float16)")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    start = time.time()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.split == "test":
        questions = load_test(args.data / "QA_data/WQSP/test_wqsp.txt")
    else:
        train = load_train(args.data / "QA_data/WQSP/train_wqsp.csv")
        questions = [train[i] for i in json.loads((args.paths / "dev_index.json").read_text())]
    with open(args.candidates, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    assert len(rows) == len(questions)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype))
    # the weights are memory-mapped from the checkpoint; copy them into memory so that
    # every forward pass does not read them again from disk
    if args.device == "cpu":
        for param in model.parameters():
            param.data = param.data.clone()
    model = model.to(args.device).eval()
    letter_ids = [tokenizer.encode(x, add_special_tokens=False)[0] for x in LETTERS]
    print(f"[{time.time() - start:5.0f}s] model loaded", flush=True)

    done = 0
    if args.out.exists():
        done = sum(1 for _ in open(args.out, encoding="utf-8"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as out, torch.no_grad():
        for i in range(done, len(questions)):
            paths = [tuple(r[0]) for r in sorted(rows[i], key=lambda r: -r[1])[:args.top]]
            if not paths:
                out.write("[]\n")
                continue
            options = "\n".join(f"{LETTERS[j]}. {' -> '.join(pth)}" for j, pth in enumerate(paths))
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": PROMPT.format(question=questions[i].text, options=options)}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False)
            batch = tokenizer(text, return_tensors="pt").to(args.device)
            logits = model(**batch).logits[0, -1].float()
            probs = torch.softmax(logits[letter_ids[:len(paths)]], dim=0).tolist()
            out.write(json.dumps([[list(pth), round(pr, 5)] for pth, pr in zip(paths, probs)]) + "\n")
            out.flush()
            if (i + 1) % 100 == 0:
                print(f"[{time.time() - start:5.0f}s] {i + 1}/{len(questions)}", flush=True)
    print(f"[{time.time() - start:5.0f}s] done", flush=True)


if __name__ == "__main__":
    main()
