# Rule completion results (research section 4)

Each folder is one run of `scripts/evaluate_reranker.py` (`systems.json`, `tuning.json`,
`per_question.json`); settings are chosen on the development questions.

| folder | graph | rules | link prediction | candidates | dev | test |
|---|---|---|---|---|---|---|
| `half_rules1_typed` (main) | half | one-hop | typed | reranker candidates | 66.3 | 62.4 |
| `half_rules1_untyped` | half | one-hop | plain | reranker candidates | 64.6 | 60.8 |
| `half_typed_only` | half | none | typed | reranker candidates | 60.4 | 58.3 |
| `half_rulecands_rules1_typed` | half | one-hop | typed | + paths made available by rules | 64.9 | 62.3 |
| `half_rules2_typed` | half | one- and two-hop | typed | reranker candidates | 67.0 | 62.1 |
| `full_rules1_typed` | full | one-hop | typed | reranker candidates | 79.6 | 76.6 |

Dev and test are Hits@1 of the reranker + BeamQA + SPARQL system in discounted mode.
`oracle_half.json` holds the gold-path ceilings of every executor mode (`scripts/evaluate_completion.py`).
The candidates with rule-inferred paths are `results/paths/candidates_half_rules1_{dev,test}.jsonl`.
