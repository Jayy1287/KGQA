# Roadmap

Ordered by expected value for the effort.

1. **Incomplete graph (50% of edges).** Run `prepare_data.py --kg half` and repeat the evaluation.
   Link prediction should matter most here.
2. **Development predictions for the SPARQL branch.** Retrain Text2SPARQL without the development
   questions, so the hybrid weight can be chosen on them and not by cross-validation on the test set.
3. **Several SPARQL candidates.** Keep the top-k generated queries. The branch proposes only one path
   today, which limits Hits@3.
4. **Constraints.** Use query filters and extra triple patterns to separate tied answers.
5. **Learned similarity.** Fine-tune a question/path encoder to replace fixed BERT embeddings.
6. **Seeds.** Repeat path generator training with several seeds and report the variance.
7. **Joint training.** Compare the contrastive and triplet losses with late fusion.
8. **MetaQA and entity linking.**
