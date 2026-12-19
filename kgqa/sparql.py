"""Turn SPARQL queries into relation paths the beam executor can run."""
from __future__ import annotations

import re
from collections import deque
from typing import Dict, List, Tuple

_PREFIX = re.compile(r"PREFIX\s+\S+\s*<[^>]*>", re.I)
_COMMENT = re.compile(r"(?m)(^|\s)#[^\n]*")
_FILTER = re.compile(r"FILTER\s*\((?:[^()]|\((?:[^()]|\([^()]*\))*\))*\)", re.I)
_TOKEN = re.compile(r"\?\w+|ns:[\w.]+|[.;{}]")
_ENTITY = re.compile(r"ns:[mg]\.\w+$")


def triple_patterns(query: str) -> List[Tuple[str, str, str]]:
    """Basic graph patterns in ``query``, expanding the ``;`` shorthand."""
    text = _FILTER.sub(" ", _COMMENT.sub(" ", _PREFIX.sub(" ", query)))
    if "{" in text:
        text = text[text.index("{"):]
    triples, current = [], []
    for token in _TOKEN.findall(text):
        if token in ".;{}":
            if len(current) == 3:
                triples.append(tuple(current))
            current = current[:1] if token == ";" and len(current) == 3 else []
        else:
            current.append(token)
            if len(current) == 4:  # missing separator: start again at this token
                triples.append(tuple(current[:3]))
                current = [token]
    if len(current) == 3:
        triples.append(tuple(current))
    return triples


def relation_path(query: str, answer: str = "?x", max_hops: int = 3) -> List[str]:
    """Shortest forward relation path from an entity to the answer variable.

    The entity itself is dropped: the pipeline already knows the topic entity, so
    a query with the right relations but the wrong entity id is still usable.
    """
    edges: Dict[str, List[Tuple[str, str]]] = {}
    for s, p, o in triple_patterns(query):
        if p.startswith("ns:"):
            edges.setdefault(s, []).append((p[3:], o))
    queue = deque((node, []) for node in edges if _ENTITY.match(node))
    seen = {node for node, _ in queue}
    while queue:
        node, path = queue.popleft()
        for relation, target in edges.get(node, []):
            if target == answer:
                return path + [relation]
            if target not in seen and len(path) + 1 < max_hops:
                seen.add(target)
                queue.append((target, path + [relation]))
    return []
