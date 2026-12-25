# Research notes: where the errors are, and what fixes them

This branch takes the system of the report (path generation, beam execution over
Freebase with ComplEx link prediction, late fusion with Text2SPARQL) and asks
five questions:

1. Which part of the pipeline loses the most questions?
2. On an incomplete graph, which questions does link prediction rescue, and which
   does it break?
3. What is the cheapest change that recovers the lost questions, using only models
   that run on a laptop?
4. Do the findings hold on a second benchmark?
5. Would a small language model do the selection better than a trained reranker?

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
Section 4 goes after those.

## 4. Recovering cut paths

### Why the paths were cut

`scripts/analyze_cut.py` matches the half graph to the full graph by entity and
relation name and, for each of the 558 cut test questions, finds the edges of the
gold path that the deletion removed.

| | questions |
|---|---|
| cut questions | 558 |
| one-hop / two-hop gold path | 251 / 307 |
| the first hop is the one removed | 474 |
| recoverable through a single link that survives | 190 |
| of which through the reverse edge alone | 162 |

Of the 969 removed gold-path edges, 264 still have their reverse in the graph
(`people_born_here` from the city when `place_of_birth` from the person is gone),
35 are joined by another relation between the same two entities, and 670 have no
link left. The reverse survives so often because the split removed the two
directions of a fact independently: of the entity pairs linked in both directions
in the full graph, 33,141 lost one direction and kept the other, about as many as
the 33,350 that kept or lost both. The graph still holds evidence for many of the
removed edges; the executor simply never looks at it.

### Rules mined from the incomplete graph

`kgqa/completion.py` mines rules of the form r(x, y) ← s(x, y) and
r(x, y) ← s(y, x) from the half graph itself, scored by PCA confidence as in AMIE:
of the pairs where the body holds and x has some r-fact, the share where r holds
too. Rules need a support of 5 and a confidence of 0.1, with at most ten per head.
Mining takes 4 seconds and about 1 GB, and gives 390 rules for 233 relations, for
example place_of_birth(x, y) ← people_born_here(y, x) with confidence 1.00.
Two-hop bodies r(x, z) ← s(x, y) ∧ t(y, z), mined by sampling for the relations
of the training gold paths, add 292 rules in 17 seconds.

The executor now follows an edge in three tiers. An observed edge scores 1. If
there is none, the edges that rules imply score the rule's confidence. Only if
the rules give nothing does it ask ComplEx. Every answer remembers the weakest
tier along its path, and answers through inferred and predicted edges are
discounted separately (γ_rule and γ, both chosen on the development set).

**Typed link prediction** restricts ComplEx's proposals for a relation to
entities the relation already reaches somewhere in the graph. Alone it is worse
than plain link prediction, because it cuts some right answers. After the rules
it is better: the rules take the easy cases, and on what is left precision
matters more than recall.

### Ceilings with gold paths

`scripts/evaluate_completion.py` runs the executor on the gold paths under each
mode, which measures what a mechanism could recover with perfect path selection.

| executor mode | cut test questions recovered (of 558) | test Hits@1 | cut dev questions recovered (of 109) |
|---|---|---|---|
| observed edges only | 0 | 57.7 | 0 |
| link prediction | 126 | 65.4 | 27 |
| typed link prediction | 106 | 64.2 | 22 |
| rules | 135 | 65.9 | 27 |
| rules, then link prediction | 155 | 67.1 | 32 |
| **rules, then typed link prediction** | **178** | **68.5** | **35** |
| two-hop rules, then typed link prediction | 186 | 68.6 | 34 |

Rules alone recover more cut questions than link prediction (135 against 126)
with no learned parameters, and the two are complementary: together they recover
178, 41% more than link prediction. Two-hop rules add 8 on test and lose one on
development.

### In the full system

![Half graph: intact and cut questions answered, before and after rule completion](figures/cut_recovery.png)

Half graph, discounted mode, settings chosen on the development set:

| | before (section 3) | with rule completion |
|---|---|---|
| BeamQA + SPARQL hybrid | 56.1 | 59.5 |
| Reranker | 56.7 | 60.1 |
| **Reranker + BeamQA + SPARQL** | 58.4 (55.9–60.7) | **62.4** (60.0–64.6) |
| Hits@3 of the same | 66.3 | 70.1 |
| cut questions answered (of 558) | 102 | 177 |
| intact questions answered (of 993) | 850 | 838 |

The full system fixes 119 questions and breaks 54 (McNemar p = 9×10⁻⁷); the
hybrid without the reranker gains as much (91 fixed, 35 broken, p = 6×10⁻⁷), so
completion and reranking add up. The development set sets γ_rule = 1 and γ = 0.3:
answers through rules count like observed ones, and predicted answers, now typed,
are trusted thirty times more than before (γ = 0.01). The price is 12 intact
questions. Cut questions answered rise by three quarters, from 102 to 177; the
same system answers 430 of them on the full graph. Much of the remaining gap
involves the 670 removed edges that leave no trace in the graph.

**Ablations.** Each row changes one thing in the main configuration:

| | dev | test |
|---|---|---|
| main: one-hop rules in the executor, typed link prediction | 66.3 | 62.4 |
| plain instead of typed link prediction | 64.6 | 60.8 |
| typed link prediction, no rules | 60.4 | 58.3 |
| rule-inferred paths also added to the reranker's candidates | 64.9 | 62.3 |
| two-hop rules | 67.0 | 62.1 |
| full graph, with rule completion (without: 81.4 / 77.8) | 79.6 | 76.6 |

- **The rules do the work.** Typed link prediction without rules is no better
  than the system of section 3 (58.3 against 58.4, 105 cut questions answered);
  typing pays only once the rules have taken the cases they can explain.
- **Completion belongs in the executor, not in the candidates.** Adding the
  paths that rules make available to the candidate set gives the reranker more
  distractors: its top path is a gold path for 60.7% of test questions instead
  of 64.7%.
- **Two-hop rules** score higher on development and slightly lower on test. The
  main configuration was fixed to one-hop rules from the gold-path ceiling on the
  development questions (35 against 34) before the full system was run. The two
  are within 0.3 points on test.
- **On the full graph the development set rejects completion** (79.6 against
  81.4), and the test set agrees (−1.2). The full-graph system stays as in
  section 3: completion is for graphs that are missing edges, and the development
  set tells which case applies.

## 5. A second benchmark: MetaQA

MetaQA (Zhang et al., AAAI 2018) asks 1-, 2- and 3-hop questions over a movie
graph of 43,234 entities, 9 relations and 133,582 facts, stored with an explicit
inverse for each relation. The experiments use fixed random samples (seed 0) of
1,500 training, 300 development and 1,000 test questions per hop, with the topic
entity given. MetaQA has no annotated paths: the gold path of a question is the
relation path of its hop count whose answers best match the gold answers (F1) on
the full graph.

The pipeline is the same, minus the generators (`scripts/metaqa_run.py`). The
candidates are every relation path of one to three hops from the topic entity
that the schema allows (a median of 282), ranked by the same MiniLM cross-encoder
trained on the training sample, and executed with ComplEx (dimension 128, 1-N
training, 20 epochs) trained on each graph. Two half graphs are compared:

- **facts removed**: half of the facts, the two directions of a fact removed
  together;
- **edges removed**: half of the directed edges, each direction on its own, which
  is how the WebQSP half graph was made (section 4).

![MetaQA: Hits@1 and cut questions answered, by execution mode](figures/metaqa.png)

| | full graph | half, facts removed | half, edges removed |
|---|---|---|---|
| test questions with the gold path cut (of 3,000) | 0 | 1,282 | 1,317 |
| observed edges only | 98.3 | 58.8 | 57.8 |
| + link prediction (discounted) | **98.5** | 62.3 | 70.3 |
| + rules, typed link prediction | – | **62.4** | **76.4** (74.8–78.0) |
| cut questions answered, best mode | – | 182 | 638 |
| gold-path ceiling, best mode | 98.8 | 63.9 | 83.4 |

- **The full graph is solved**: 98.5 (1-hop 96.2, 2-hop 99.9, 3-hop 99.5), in
  the band of published systems (EmbedKGQA 97.5 / 98.8 / 94.8, TransferNet
  97.5 / 100 / 100). The reranker's top path is a gold path for 99.5% of test
  questions.
- **The intact/cut split explains the half graphs again.** Intact questions are
  answered as on the full graph (1,689 of 1,714 and 1,653 of 1,679); the whole
  loss is on the cut questions.
- **Rules help exactly when the graph keeps redundant evidence.** With edges
  removed, 35 mined rules, mostly a relation and its inverse, add 170 cut
  questions to link prediction (638 against 468): +6.1 points, 224 questions
  fixed and 43 broken (p = 10⁻³⁰), a 3-hop score of 84.4. With facts removed
  there is no redundancy left: 34 rules add 5 cut questions and change nothing
  (26 fixed, 25 broken, p = 1.0). Link prediction must do all the work there, and
  ComplEx recovers deleted MetaQA facts poorly (filtered MRR 0.17, Hits@1 0.12).

The same deletion rate gives two benchmarks 14 points apart, and the difference
is not in the questions but in how the triples were removed. Published
half-graph MetaQA numbers (EmbedKGQA 83.9 / 91.8 / 70.3, TransferNet
96.0 / 98.5 / 94.7, as tabulated by CBR-iKB) are far above both splits, and the
papers do not specify the deletion well enough to reproduce it, so they are not
compared here. Reporting the share of questions whose gold path was cut, as in
this table, would make such numbers comparable.

## 6. A small language model as the path selector

Could an off-the-shelf language model replace the trained reranker? Qwen3-1.7B
runs zero-shot in float16 on the laptop's GPU (Apple MPS), about a minute for the
285 development questions (`scripts/llm_select_paths.py`). The prompt gives the
question, the topic entity and the reranker's ten best paths labelled A to J. The
model's log-probabilities of the ten letters give a distribution over the paths,
which goes to the same executor. A mixture of the two distributions, with its
weight, temperature and number of paths chosen on the development set, tests
whether the model adds anything (`scripts/evaluate_llm.py`). Full graph:

| | dev | test |
|---|---|---|
| the ten paths contain a gold path | 97.5% | 95.8% |
| top path is a gold path: reranker | 64.9% | 64.7% |
| top path is a gold path: Qwen3-1.7B | 44.2% | 41.4% |
| Hits@1, reranker selects | 79.6 | 72.4 |
| Hits@1, Qwen3-1.7B selects | 57.9 | 54.5 |
| Hits@1, mixture (weight 0.25 on the model) | 80.0 | 72.9 |

The model, 77 times the size of the reranker, picks a gold path for 41% of the
test questions against the reranker's 65%, and answers 18 points fewer of them:
the reranker is right on 383 questions where the model is wrong, the model on 90
where the reranker is wrong (p = 5×10⁻⁴⁴). Mixed in with the weight the
development set picks, it adds half a point, which is not significant (35 fixed,
26 broken, p = 0.31). The reranker's 72.4 is below its 75.7 in section 3
because all three selectors here see only the ten-path shortlist and no BART
prior. On the half graph (the system of section 3, γ = 0.01) the picture is the
same: the reranker answers 56.2, the model 42.1 (311 questions against 80,
p = 3×10⁻³³), and the development set gives the model zero weight in the
mixture. On this task, 2,800 training questions and a 22M-parameter cross-encoder
beat a general model that has never seen Freebase relation names.

## 7. Position against the literature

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
| **this work** | **77.8** | **62.4** |

On the full graph the system is in the band of the strongest non-LLM methods
(76.4–78.3). It uses a 22M-parameter reranker trained in 9 minutes on a laptop
CPU, on top of BeamQA's released paths and embeddings. On the half graph, rule
completion puts it 3 points above the best published number (GFC 59.5), with the
caveat that half-graph splits differ between papers: this one is BeamQA's, and
section 5 shows how much the way triples are removed can matter. LLM-based
systems reach 80–92 on the full graph. Under graph incompleteness they drop
sharply (ChatKBQA 78.1 → 49.5 with 40% of the crucial triples removed), which
keeps incomplete graphs the setting where methods like this one are competitive.

## 8. Limitations

- **Entity linking is given.** Like BeamQA and the papers in the table, the topic
  entity comes from the dataset.
- **Answers that the analysis calls ambiguous are still lost.** 133 questions
  fail even with gold paths, because the path reaches several entities and the
  question carries a constraint ("first", "current") that relation paths do not
  express.
- **WebQSP's labels are imperfect.** An audit found about half of the answers
  fully correct. Hits@1 against them understates every system by an unknown and
  possibly uneven amount.
- **One split per setting.** The WebQSP half graph is BeamQA's; MetaQA uses one
  random split of each kind and samples of 1,000 test questions per hop rather
  than the full test sets.
- **Completion needs redundancy.** Mined rules recover removed edges only when a
  trace of them survives. With MetaQA's facts removed in both directions they add
  nothing, and 670 of the removed WebQSP gold edges leave no trace.
- **Late fusion is tuned on the test set by cross-validation**, as in the
  report. Every other setting (T, β, k, γ, γ_rule, the rule configuration, the
  mixture weight) comes from the development set.

## 9. Next steps

1. **Edges with no trace.** 381 cut WebQSP questions remain unanswered, most of
   them through edges no rule can infer. Link prediction trained for the
   question's relation path rather than single triples, or retrieval from text,
   are the candidates.
2. **Constraint handling** for the 133 ambiguous questions: a second
   cross-encoder over (question, path, candidate answer and its dated facts).
3. **A typed degradation benchmark.** Report incomplete-graph accuracy split by
   intact and cut questions, and state whether both directions of a fact are
   removed together, so that results on different splits can be compared.
4. **A larger language model**, or a small one fine-tuned on the training paths,
   as a selector over the same shortlist.

## Reproduce

With the data and graph artifacts from [docs/DATA.md](../docs/DATA.md):

```sh
# sections 1-3
python scripts/analyze_errors.py --kg artifacts/kg.pt --out results/analysis/full.json
python scripts/train_reranker.py --kg artifacts/kg.pt --out artifacts/reranker        # ~9 min, 4 threads
python scripts/predict_paths.py --kg artifacts/kg.pt --keep 10 --prefix bart10       # BART top paths
python scripts/rerank_paths.py --kg artifacts/kg.pt --tag full                       # ~6 min
python scripts/evaluate_reranker.py --kg artifacts/kg.pt --tag full --out results/reranker/full

# section 4 (half graph)
python scripts/analyze_cut.py --full artifacts/kg.pt --half artifacts/kg_half.pt --out results/analysis/cut.json
python scripts/evaluate_completion.py --kg artifacts/kg_half.pt --out results/completion/oracle_half.json
python scripts/evaluate_reranker.py --kg artifacts/kg_half.pt --tag half --rules 1 --typed \
    --cut results/analysis/cut.json --out results/completion/half_rules1_typed

# section 5 (MetaQA, data in metaqa/)
python scripts/metaqa_prepare.py --data metaqa --out artifacts/metaqa         # ComplEx on full, half, half_edges
python scripts/metaqa_run.py --data metaqa --kg-dir artifacts/metaqa --reranker artifacts/metaqa_reranker \
    --out results/metaqa                                                     # add --device mps on Apple silicon

# section 6 (needs a GPU or Apple silicon for reasonable speed)
for split in dev test; do
  python scripts/llm_select_paths.py --candidates results/paths/candidates_full_$split.jsonl --split $split \
      --device mps --dtype float16 --out results/llm/qwen3_full_$split.jsonl
done
python scripts/evaluate_llm.py --kg artifacts/kg.pt --tag full --llm results/llm/qwen3_full --out results/llm/full.json

python scripts/plot_research.py
```

Repeat the section 1-3 commands with `--kg artifacts/kg_half.pt --tag half` for
the half graph. The candidate files with reranker scores are in `results/paths/`,
the language model's choices in `results/llm/`, and every result file in
`results/`, so the evaluations run without the model checkpoints.
