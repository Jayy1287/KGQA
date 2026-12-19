# Literature survey

The full survey is in Chapter 2 of the [report](../report/KGQA_Report.pdf).

| Work | Family | Main idea | What this project takes from it |
|---|---|---|---|
| [Brei et al., 2024](https://github.com/AKSW/LMs4Text2SPARQL): small models for Text2SPARQL | Semantic parsing | Models under 1B parameters can generate SPARQL | The Text2SPARQL branch |
| [Ding et al., WWW 2024](https://doi.org/10.1145/3589334.3645563): Evidence Pattern Retrieval | Retrieval | Rank structural patterns before reasoning | Scoring whole paths against the question |
| [Liu et al., WWW 2023](https://doi.org/10.1145/3543507.3583316): ambiguous queries | Ambiguity handling | Keep and re-rank the top-k interpretations | Keeping several candidate paths |
| [Atif et al., SIGIR 2023](https://doi.org/10.1145/3539618.3591698): BeamQA | Retrieval and embeddings | Predict relation paths, then run beam search over edges and link predictions | The retrieval branch |
| [Baek et al., NLRSE 2023](https://doi.org/10.18653/v1/2023.nlrse-1.7): KAPING | LLM prompting | Add retrieved triples to the prompt | Comparison point for LLM-based methods |

## Supporting work

- [WebQSP](https://doi.org/10.18653/v1/P16-2033) (Yih et al., 2016): the benchmark
- [EmbedKGQA](https://doi.org/10.18653/v1/2020.acl-main.412) (Saxena et al., 2020): KG embeddings for multi-hop questions
- [LibKGE](https://doi.org/10.18653/v1/2020.emnlp-demos.22) (Broscheit et al., 2020): embedding training
- ComplEx (Trouillon et al., ICML 2016): the link prediction model

## Gap addressed

Semantic parsing is precise but brittle: one wrong entity id or missing edge leaves a query
with no answer. Path retrieval tolerates missing edges but relies on a single path predictor.
Converting generated SPARQL into relation paths lets both run on one executor and reinforce
each other when they agree.
