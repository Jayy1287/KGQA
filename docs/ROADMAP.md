# Roadmap

Done on the research branch (see [research/RESEARCH.md](../research/RESEARCH.md)): a path reranker,
discounted link prediction, rule completion for cut paths on the half graph, MetaQA as a second
benchmark, and a small-LLM comparison. Next, ordered by expected value for the effort:

1. **Edges with no trace.** 381 cut questions on the half graph stay unanswered, most of them through
   removed edges that no rule can infer. Try link prediction trained on the question's whole relation
   path rather than single triples, or retrieval from text.
2. **Constraints.** 133 questions fail even with the annotated paths, because the path reaches several
   entities. Use query filters, dated facts or a second cross-encoder over candidate answers to separate them.
3. **Development predictions for the SPARQL branch.** Retrain Text2SPARQL without the development
   questions, so the fusion weights can be chosen on them and not by cross-validation on the test set.
4. **Several SPARQL candidates.** Keep the top-k generated queries. The branch proposes only one path
   today, which limits Hits@3.
5. **A typed degradation benchmark.** Publish incomplete-graph splits with the share of questions whose
   gold path was cut, and whether both directions of a fact are removed together.
6. **A fine-tuned language model** as path selector over the reranker's shortlist.
7. **Seeds and entity linking.** Repeat training with several seeds and report the variance; replace the
   given topic entity with a linker.
