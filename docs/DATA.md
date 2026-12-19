# Data and models

Large files are not stored in Git. This page lists what is needed and where it goes.

## Download

1. Get the `Data` folder linked from the [BeamQA repository](https://github.com/colab-nyuad/BeamQA).
2. Unpack it so that these files exist:

```
data/Data/Graph_data/Freebase/checkpoint_fb_full.pt     3.9 GB   ComplEx embeddings (LibKGE)
data/Data/Graph_data/Freebase/FB_full.gpickle           270 MB   Freebase subgraph
data/Data/Graph_data/Freebase/{entity,relation}_ids.del  33 MB   id tables
data/Data/QA_data/WQSP/{train_wqsp.csv,test_wqsp.txt}            WebQSP questions and answers
data/Data/Path_gen/{train_noc,test_noc}.txt                      gold relation paths
data/Data/Path_gen/outputs/wqsp_predictions_wscores.txt          BeamQA's released path predictions
```

3. Build the graph artifact (2 GB, about a minute):

```sh
python scripts/prepare_data.py
```

## Models

| Model | Size | Produced by |
|---|---|---|
| BART-base path generator | 560 MB | `scripts/train_path_generator.py` |
| M2M100-418M Text2SPARQL | 1.9 GB | fine-tuned following [LMs4Text2SPARQL](https://github.com/AKSW/LMs4Text2SPARQL) |

The relation paths both models predict for the test set are in `results/paths/`, so
`scripts/evaluate.py` runs without either checkpoint.

## Sources and terms

| Resource | Source |
|---|---|
| WebQSP | [Microsoft Research](https://www.microsoft.com/en-us/download/details.aspx?id=52763), Yih et al., ACL 2016 |
| Graph, embeddings and path predictions | [BeamQA](https://github.com/colab-nyuad/BeamQA), Atif et al., SIGIR 2023 |
| Text2SPARQL training recipe | [LMs4Text2SPARQL](https://github.com/AKSW/LMs4Text2SPARQL), Brei et al., 2024 |
| Freebase | Bollacker et al., SIGMOD 2008 |

These resources belong to their authors. Download them from the original sources and follow
their terms; they are not redistributed here.
