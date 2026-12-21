# Roadmap

Ordered by expected value for the effort.

1. **Observed edges first.** On the full graph, link prediction lowers Hits@1 (73.0 vs 74.2 with
   BeamQA's paths); on the half graph it adds about 4 points. Rank answers reached through observed
   edges first and fall back on predicted edges only when no path has one. Choose the rule on the
   development set.
2. **Development predictions for the SPARQL branch.** Retrain Text2SPARQL without the development
   questions, so the hybrid weight can be chosen on them and not by cross-validation on the test set.
3. **Several SPARQL candidates.** Keep the top-k generated queries. The branch proposes only one path
   today, which limits Hits@3.
4. **Constraints.** Use query filters and extra triple patterns to separate tied answers.
5. **Learned similarity.** Fine-tune a question/path encoder to replace fixed BERT embeddings.
6. **Seeds.** Repeat path generator training with several seeds and report the variance.
7. **Joint training.** Compare the contrastive and triplet losses with late fusion.
8. **MetaQA and entity linking.**
