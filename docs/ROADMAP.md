# Roadmap

Ordered by expected value for the effort.

1. **Recover cut paths.** On the half graph the reranker helps only questions whose gold path survives
   (see [research/RESEARCH.md](../research/RESEARCH.md)). The 558 questions whose path was cut need
   candidates from relation statistics rather than the observed neighbourhood, and embeddings retrained on
   the incomplete graph.
2. **Development predictions for the SPARQL branch.** Retrain Text2SPARQL without the development
   questions, so the hybrid weight can be chosen on them and not by cross-validation on the test set.
3. **Several SPARQL candidates.** Keep the top-k generated queries. The branch proposes only one path
   today, which limits Hits@3.
4. **Constraints.** 133 questions fail even with the annotated paths, because the path reaches several
   entities. Use query filters, dated facts or a second cross-encoder over candidate answers to separate them.
5. **Seeds.** Repeat path generator training with several seeds and report the variance.
6. **Joint training.** Compare the contrastive and triplet losses with late fusion.
7. **MetaQA and entity linking.**
