# Data and models

Large files are not stored in Git. This page lists what is needed and where it goes.

## Download

1. Get the `Data` folder linked from the [BeamQA repository](https://github.com/colab-nyuad/BeamQA).
2. Unpack it so that these files exist:

```
data/Data/Graph_data/Freebase/checkpoint_fb_full.pt     3.9 GB   ComplEx embeddings (LibKGE)
data/Data/Graph_data/Freebase/FB_full.gpickle           270 MB   Freebase subgraph
data/Data/Graph_data/Freebase/{entity,relation}_ids_full.del     id tables for the full graph
data/Data/Graph_data/Freebase/{entity,relation}_ids.del          id tables for the half graph
data/Data/Graph_data/Freebase/{checkpoint_fb_half.pt,FB_half.gpickle}   optional: the half graph
data/Data/QA_data/WQSP/{train_wqsp.csv,test_wqsp.txt}            WebQSP questions and answers
data/Data/Path_gen/{train_noc,test_noc}.txt                      gold relation paths
data/Data/Path_gen/outputs/wqsp_predictions_wscores.txt          BeamQA's released path predictions
```

3. Build the graph artifact (2 GB, about a minute):

```sh
python scripts/prepare_data.py
python scripts/prepare_data.py --kg half --out artifacts/kg_half.pt   # optional
```

Each checkpoint has its own id tables, and embedding rows are looked up by position, so a
mismatched pair silently scrambles every link prediction. `prepare_data.py` picks the pair whose
sizes match the checkpoint and stops if there is none. The raw data and artifacts can live on an
external drive: pass `--data`, `--out` and `--kg` paths.

### MetaQA (research section 5)

Get MetaQA from the [official release](https://github.com/yuyuz/MetaQA) (Zhang et al., AAAI 2018) and
unpack it so that `metaqa/kb/kb.txt` and `metaqa/{1,2,3}-hop/vanilla/qa_{train,dev,test}.txt` exist.
Then build the three graphs and their ComplEx embeddings (a few minutes on four CPU threads, 60 MB):

```sh
python scripts/metaqa_prepare.py --data metaqa --out artifacts/metaqa
```

## Models

| Model | Size | Produced by |
|---|---|---|
| BART-base path generator | 560 MB | `scripts/train_path_generator.py` |
| M2M100-418M Text2SPARQL | 1.9 GB | fine-tuned following [LMs4Text2SPARQL](https://github.com/AKSW/LMs4Text2SPARQL) |
| MiniLM-L6 path reranker | 90 MB | `scripts/train_reranker.py` (about 9 minutes on four CPU threads), or download [sanjayrajakumar/kgqa-path-reranker-webqsp](https://huggingface.co/sanjayrajakumar/kgqa-path-reranker-webqsp) |
| MiniLM-L6 path reranker for MetaQA | 90 MB | `scripts/metaqa_run.py`, on its first run, or download [sanjayrajakumar/kgqa-path-reranker-metaqa](https://huggingface.co/sanjayrajakumar/kgqa-path-reranker-metaqa) |
| Qwen3-1.7B (zero-shot, not trained) | 3.4 GB | downloaded from Hugging Face by `scripts/llm_select_paths.py` |

To use the published rerankers, download them into `artifacts/`:

```sh
hf download sanjayrajakumar/kgqa-path-reranker-webqsp --local-dir artifacts/reranker
hf download sanjayrajakumar/kgqa-path-reranker-metaqa --local-dir artifacts/metaqa_reranker
```

The relation paths the two generators (BART and M2M100) predict for the test set are in `results/paths/`, so
`scripts/evaluate.py` runs without either checkpoint. So are the reranker's scored candidates
(`candidates_*.jsonl`), so `scripts/evaluate_reranker.py` runs without the reranker, and the language
model's choices (`results/llm/`), so `scripts/evaluate_llm.py` runs without it. Rules are mined from the
graph artifact when an evaluation starts (seconds), so they need no file of their own.

## Sources and terms

| Resource | Source |
|---|---|
| WebQSP | [Microsoft Research](https://www.microsoft.com/en-us/download/details.aspx?id=52763), Yih et al., ACL 2016 |
| Graph, embeddings and path predictions | [BeamQA](https://github.com/colab-nyuad/BeamQA), Atif et al., SIGIR 2023 |
| Text2SPARQL training recipe | [LMs4Text2SPARQL](https://github.com/AKSW/LMs4Text2SPARQL), Brei et al., 2024 |
| Freebase | Bollacker et al., SIGMOD 2008 |
| MetaQA | [yuyuz/MetaQA](https://github.com/yuyuz/MetaQA), Zhang et al., AAAI 2018 |
| Qwen3-1.7B | [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), Apache 2.0 |

These resources belong to their authors. Download them from the original sources and follow
their terms; they are not redistributed here.
