"""Loaders for WebQSP in the format distributed with BeamQA."""
from __future__ import annotations

import ast
import csv
import json
import re
from pathlib import Path
from typing import List, NamedTuple, Set, Tuple


class Question(NamedTuple):
    text: str
    topic: str         # Freebase id of the topic entity
    answers: Set[str]  # Freebase ids (or literals)


class ScoredPath(NamedTuple):
    relations: Tuple[str, ...]
    score: float


def normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def load_test(path: str | Path) -> List[Question]:
    questions = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            # some questions have no annotated answer; they can never be counted as correct
            question, answers = (line.rstrip("\n").split("\t") + [""])[:2]
            text, topic = re.match(r"(.*)\[(.*?)\]", question).groups()
            questions.append(Question(text.strip(), topic.strip(), set(answers.split("|")) - {""}))
    return questions


def load_train(path: str | Path) -> List[Question]:
    with open(path, encoding="utf-8", newline="") as f:
        return [Question(r["qa"], r["head"], set(r["ans"].split("|")) - {""}) for r in csv.DictReader(f)]


def load_gold_paths(path: str | Path) -> List[Tuple[str, str, Tuple[str, ...]]]:
    """(question, topic entity, relation path) rows; a question can have several."""
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["Rel"] and r["Rel"] != "nan":
                rows.append((r["QA"], r["Head"], tuple(re.split(r"[ |]+", r["Rel"].strip()))))
    return rows


def load_beamqa_paths(path: str | Path) -> List[List[ScoredPath]]:
    """Scored paths in BeamQA's ``wqsp_predictions_wscores.txt`` format."""
    out = []
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            scores = [float(s) for s in ast.literal_eval(r["Scores"])]
            out.append([ScoredPath(tuple(p.split()), s) for p, s in zip(r["Rel"].split("|"), scores)])
    return out


def load_paths(path: str | Path) -> List[List[ScoredPath]]:
    """Scored paths, one JSON list of ``[relations, score]`` per line."""
    with open(path, encoding="utf-8") as f:
        return [[ScoredPath(tuple(r), s) for r, s in json.loads(line)] for line in f]


def save_paths(path: str | Path, paths: List[List[ScoredPath]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in paths:
            f.write(json.dumps([[list(p.relations), round(p.score, 6)] for p in row]) + "\n")
