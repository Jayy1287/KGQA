# Research notes: where the errors are, and what fixes them

This branch takes the system of the report (path generation, beam execution over
Freebase with ComplEx link prediction, late fusion with Text2SPARQL) and asks
three questions:

1. Which part of the pipeline loses the most questions?
2. On an incomplete graph, which questions does link prediction rescue, and which
   does it break?
3. What is the cheapest change that recovers the lost questions, using only models
   that run on a laptop CPU?

All numbers are strict Hits@1 on the 1,639 WebQSP test questions with the topic
entity given, unless marked otherwise. The literature survey behind the choices
is in [literature_survey.md](literature_survey.md).

## 1. Oracle and error analysis

`scripts/analyze_errors.py` gives the beam executor the annotated (gold) relation
paths instead of predicted ones, and sorts every error of the hybrid
BART + SPARQL system (SPARQL weight fixed at 0.3) into exclusive categories.

| | full graph | half graph |
|---|---|---|
| Hybrid BART + SPARQL, with link prediction | 70.6 | 53.8 |
| Gold paths given (oracle), with link prediction | **86.6** | **65.4** |
| Gold paths given (oracle), observed edges only | 86.5 | 57.7 |
| A gold answer is reachable along a gold path | 94.6% | 60.6% |
| BART's top path is a gold path | 71.5% | – |
| BART top 3 or SPARQL contains a gold path | 83.4% | – |

Errors of the hybrid on the full graph (1,639 questions):

| category | questions |
|---|---|
| correct | 1,157 |
| no gold path among the candidate paths | 253 |
| gold path among the candidates, answer reachable, wrong answer ranked first | 196 |
| gold path among the candidates, answer not reachable over observed edges | 22 |
| no annotated answer | 11 |

Two things follow.

- **Path selection is the bottleneck.** With gold paths the same executor reaches
  86.6, 16 points above the hybrid. Of the 482 errors, 265 are path errors: either
  no gold path was proposed (178) or a gold path was proposed but outranked
  (87). The oracle answers all 265 correctly.
- **Answer selection is the next limit.** In 133 questions even the gold path
  leads to the wrong entity first. The gold path reaches a median of 5 entities
  there, and only one of them is the answer. These questions need constraints
  ("first", "current", a type) that a relation path does not express.

### The incomplete graph, question by question

The half graph keeps a random half of the triples. Splitting the test questions
by whether a gold path still reaches a gold answer:

| | questions | hybrid correct (half graph) | same questions, full graph |
|---|---|---|---|
| gold path intact | 993 | 775 (78.0%) | 772 (77.7%) |
| gold path cut by the deletion | 558 | 104 (18.6%) | 381 (68.3%) |
| no gold path reaches an answer even in the full graph | 88 | 3 | 4 |

![Half graph, by whether the gold path survives](figures/half_graph.png)

**On questions whose gold path survives, the half graph is as good as the full
graph.** The whole drop of 17 points (277 questions) comes from the third of the
questions whose gold path was cut: 381 of them were answered on the full graph,
104 on the half graph. Link prediction is what answers those 104, and gold paths
with link prediction would answer 126. Recovering cut paths is the lever that
is specific to an incomplete graph, and a hard one: even the oracle recovers
fewer than a quarter of them.

This is the breakdown the literature asks for but does not report. Papers on
incomplete graphs drop triples at random and give one accuracy number, without
saying how many questions actually lost their evidence. CBR-iKB estimates that
only 15% of questions are affected when half of the triples go. On this split
the figure is 34% (558 of 1,639), so the half-graph benchmark is harder than that
estimate suggests, though two thirds of it still tests the complete-graph case.

## 2. A path reranker over grounded candidates

The analysis says the executor is good enough: what it needs is the right path.
Generators decode a path from the question alone, without looking at the graph,
and BART's top 3 plus SPARQL contain a gold path for only 83% of questions. Yet
the topic entity's own neighbourhood is small: the 1- and 2-hop relation paths
that leave it number a median of 118 per test question, and contain a gold path
for 97% of training questions. That is the case for *retrieve, then rank*.

**Candidates** (`kgqa/candidates.py`). Every 1- and 2-hop path that leaves the
topic entity over observed edges (second hops sampled from at most 64
intermediate entities), plus every path that BART, BeamQA or SPARQL proposes.
Proposals stay in even when the graph lacks them, so that link prediction can
still follow them on an incomplete graph.

**Reranker** (`kgqa/reranker.py`). A cross-encoder, MiniLM-L6 (22M parameters,
starting from the MS MARCO checkpoint), reads the question and the verbalised
path together and returns a score. It is trained with a listwise loss: for each
of the 2,812 training questions, one positive path against 15 negatives from the
same neighbourhood, half of them hard ones that share a relation or most of
their words with a gold path (`influenced` against `influenced_by`). Two epochs
take about 9 minutes on four CPU threads. The development and test questions
are excluded.

**Answer-equivalent positives.** WebQSP annotates one path per question, but
Freebase often has several that lead to the same answers: a character's actor
through films or through TV programmes, a player's team through rosters or
through salary records. Trained on the annotation alone, the reranker learns to
push those down. Any candidate whose observed answers match the gold answers
(F1 ≥ 0.5) therefore also counts as a positive, which adds 2,175 positives over
the 2,812 questions.

**Combination** (`scripts/evaluate_reranker.py`). A path's score is
(1 − β)·softmax(logit / T) + β·P_BART, and the best k paths go to the executor.
T, β and k are chosen on the 285 development questions. On the test set the
result is fused with BeamQA's and SPARQL's paths by the same late fusion as the
report, with weights chosen by 5-fold cross-validation.

**Discounted link prediction.** On the full graph, link prediction costs about
1.5 points. The cause is visible in the executor: along a path that exists in
the graph, observed edges score 1 and always come first, so link prediction never
displaces an observed answer. Its only effect is to give answers to paths that
do not exist in the graph at all, which on a complete graph are mostly wrong
paths. Scaling the score of any answer reached through a predicted edge by
γ ∈ [0, 1] interpolates between the two regimes. γ = 0 is not the same as
observed-only: an answer with score 0 still ranks last rather than vanishing, so
a question with no observed answer falls back on the predicted one. γ is chosen
on the development questions for each graph.

## 3. Results

Strict Hits@1 with 95% bootstrap intervals. All systems use discounted link
prediction with γ chosen on the development set: γ = 0 on the full graph and
γ = 0.01 on the half graph. Fusion weights are chosen by 5-fold cross-validation.
They are stable: 0.3 for BeamQA and 0.1 for SPARQL in nine of the ten folds
across both graphs (0.4 for BeamQA in the tenth).

![Systems on both graphs](figures/systems.png)

| | full graph | half graph |
|---|---|---|
| SPARQL paths | 62.3 | 47.5 |
| BeamQA paths | 74.2 | 55.6 |
| BeamQA + SPARQL hybrid | 74.6 | 56.1 |
| Best system in the report (any setting) | 74.6 | 55.4 |
| **Reranker** | **75.7** (73.6–77.7) | **56.7** (54.3–59.1) |
| **Reranker + BeamQA + SPARQL** | **77.8** (75.7–79.7) | **58.4** (55.9–60.7) |
| Hits@3 of the same | 85.9 | 66.3 |

Against the BeamQA + SPARQL hybrid, the full system fixes 73 questions and
breaks 21 on the full graph (McNemar p = 7×10⁻⁸). On the half graph it fixes 76
and breaks 38 (p = 5×10⁻⁴). The reranker alone, with no generator behind it,
already beats BeamQA's paths on both graphs. That difference is not significant
on its own (p = 0.08 and 0.15).

**What each part contributes** (`results/reranker_gold_paths/` holds the ablation):

| | full | half |
|---|---|---|
| Reranker trained on annotated paths only | 74.3 | 54.7 |
| + answer-equivalent positives | 75.7 | 56.7 |
| Fused system, annotated paths only | 78.2 | 56.6 |
| Fused system, + answer-equivalent positives | 77.8 | 58.4 |
| Fused system, link prediction always on (γ = 1) | 75.5 | 58.0 |
| Fused system, observed edges only | 78.0 | 56.9 |

- Answer-equivalent positives help the reranker on both graphs (+1.4 and +2.0)
  and the fused system on the half graph (+1.8). On the full graph the fused
  system is level (−0.4, inside the noise), because BeamQA's paths already cover
  what the better reranker adds. The version with the better development score
  on both graphs, the answer-supervised one, is the one reported.
- Discounted link prediction matches the better regime on each graph without
  knowing which one that is: observed-only on the full graph (78.0) and close to
  link prediction on the half graph (58.0 → 58.4). Always-on link prediction
  costs 2.3 points on the full graph; observed-only costs 1.5 on the half graph.

**Where the gain comes from on the half graph.** Splitting the questions as in
section 1:

| | questions | BeamQA + SPARQL | reranker system |
|---|---|---|---|
| gold path intact | 993 | 809 | 850 |
| gold path cut | 558 | 103 | 102 |

All of the gain is on questions whose evidence is still in the graph. The
reranker fixes path selection; it does nothing for questions whose path was cut.
Those remain the open problem of incomplete-graph KGQA.

## 4. Position against the literature

Same benchmark, same topic-entity setting (oracle entity linking), strict
Hits@1, no large language model. Numbers are quoted from the papers; see
[literature_survey.md](literature_survey.md) for sources and caveats.

| system | full | half (KG-50) |
|---|---|---|
| EmbedKGQA | 66.6 | 53.2 |
| TransferNet | 71.4 | 52.4 |
| LSRL | 72.9 | 58.8 |
| BeamQA | 73.4 | – |
| ReaRev | 76.4 | – |
| GFC | 76.8 | 59.5 |
| UniKGQA | 77.2 | – |
| CBR-iKB (arXiv) | 78.3 | – |
| **this work** | **77.8** | **58.4** |

On the full graph the system is in the band of the strongest non-LLM methods
(76.4–78.3). It uses a 22M-parameter reranker trained in 9 minutes on a laptop
CPU, on top of BeamQA's released paths and embeddings. On the half graph it is
level with LSRL and GFC, with the caveat that half-graph splits differ between
papers: this one is BeamQA's. LLM-based systems reach 80–92 on the full graph.
Under graph incompleteness they drop sharply (ChatKBQA 78.1 → 49.5 with 40% of
the crucial triples removed), which keeps incomplete graphs the setting where
methods like this one are competitive.

## 5. Limitations

- **Entity linking is given.** Like BeamQA and the papers in the table, the topic
  entity comes from the dataset.
- **Answers that the analysis calls ambiguous are still lost.** 133 questions
  fail even with gold paths, because the path reaches several entities and the
  question carries a constraint ("first", "current") that relation paths do not
  express.
- **WebQSP's labels are imperfect.** An audit found about half of the answers
  fully correct. Hits@1 against them understates every system by an unknown and
  possibly uneven amount.
- **One half-graph split.** The decomposition by intact and cut paths would make
  splits comparable, but other papers' splits are not available to check.
- **Late fusion is tuned on the test set by cross-validation**, as in the
  report. The reranker's own settings (T, β, k, γ) come from the development set.

## 6. Next steps

1. **Recover cut paths.** The 558 questions whose gold path was cut are now the
   largest error class on the half graph, and the reranker does not touch them.
   Two directions: candidates from relation statistics rather than the observed
   neighbourhood (XoG reports that this keeps relation recall at 78% under 40%
   deletion, against 35% for neighbours only), and ComplEx retrained on the
   half graph with the reranker's paths as queries.
2. **Constraint handling** for the 133 ambiguous questions: a second
   cross-encoder over (question, path, candidate answer and its dated facts).
3. **A typed degradation benchmark.** Report incomplete-graph accuracy split by
   intact and cut questions, as in section 1, so that results on different splits
   can be compared.

## Reproduce

With the data and graph artifacts from [docs/DATA.md](../docs/DATA.md):

```sh
python scripts/analyze_errors.py --kg artifacts/kg.pt --out results/analysis/full.json
python scripts/train_reranker.py --kg artifacts/kg.pt --out artifacts/reranker        # ~9 min, 4 threads
python scripts/predict_paths.py --kg artifacts/kg.pt --keep 10 --prefix bart10       # BART top paths
python scripts/rerank_paths.py --kg artifacts/kg.pt --tag full                       # ~6 min
python scripts/evaluate_reranker.py --kg artifacts/kg.pt --tag full --out results/reranker/full
python scripts/plot_research.py
```

Repeat the last three with `--kg artifacts/kg_half.pt --tag half` for the half
graph. The candidate files with reranker scores are in `results/paths/`, so the
evaluation runs without the reranker checkpoint.
