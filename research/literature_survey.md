# Literature survey: KGQA on WebQSP/CWQ, incomplete KGs, and lightweight methods

Compiled 2026-12-25. **Rule used:** every number below comes from a page or PDF I read, and its URL is given next to it. Where I could not read the primary source, the number is marked **unverified**. Venues marked "(venue not verified)" come from memory or from the arXiv listing only.

**How to read the metrics.** "H@1" means the paper calls its metric Hits@1. Several 2024–2026 papers point out that many LLM papers report **Hit** under the name Hits@1. Hit counts a question as correct if *any* gold answer appears *anywhere* in the generated output. See §4. Numbers from different papers are therefore often not comparable.

---

## 1. Methods table (WebQSP / CWQ)

The WebQSP test set has 1,639 questions unless noted. CWQ has 3,531 test questions. Some LLM-agent papers sample 1,000 CWQ questions; this is flagged where the paper says so.

| Method | Venue / year | Uses LLM? (size) | WebQSP H@1 (F1) | CWQ H@1 (F1) | Incomplete-KG result | Source of numbers |
|---|---|---|---|---|---|---|
| KV-Mem | 2016 | No | 46.7 (34.5) | 18.4 (15.7) | WebQSP KG-50: 32.7 | RoG Tab.1 https://arxiv.org/html/2310.01061 ; EmbedKGQA Tab.3 (PDF) |
| GraftNet | EMNLP 2018 | No | 66.4 (60.4) | 36.8 (32.7) | WebQSP KG-50: 48.2 | RoG Tab.1; EmbedKGQA Tab.3 |
| PullNet | EMNLP 2019 | No | 68.1 | 45.9 | WebQSP KG-50: 50.1 (51.9 with text) | EmbedKGQA Tab.3 https://aclanthology.org/2020.acl-main.412.pdf |
| **EmbedKGQA** | ACL 2020 | No (RoBERTa + ComplEx) | **66.6** | 45.9 (RoG table) / 44.7 (ChatKBQA table) / 32.0 (SR table) | **WebQSP KG-50: 53.2** (on 1,596 test questions) | https://aclanthology.org/2020.acl-main.412.pdf (Tab.3) |
| NSM | WSDM 2021 (venue not verified) | No (GNN) | 68.7 (62.8) | 47.6 (42.4) | – | RoG Tab.1 |
| NSM+h | 2021 | No | 74.3 (67.4) | 48.8 (44.0) | – | GNN-RAG Tab.2 https://arxiv.org/html/2405.20139 |
| TransferNet | EMNLP 2021 (venue not verified) | No | 71.4 | 48.6 | WebQSP KG-50: 52.4 | GFC Tab.3 https://aclanthology.org/2022.emnlp-main.578.pdf |
| SR+NSM (+E2E) | ACL 2022 | No (RoBERTa retriever + NSM) | 68.9 (64.1) / E2E 69.5 (64.1) | 50.2 (47.1) / 49.3 (46.3) | – | https://arxiv.org/pdf/2202.13296 (Tab.2) |
| KGT5 | ACL 2022 | No (T5-small, 60M, trained from scratch) | 56.1 (full-KG pretraining) | 36.5 | WebQSP 50%: **50.5** (on a different split, see §2) | https://arxiv.org/pdf/2203.10321 (Tab.4, Tab.7) |
| LSRL | 2022 | No | 72.9 | – | WebQSP KG-50: 58.8 (its own 50% deletion inside GraftNet subgraphs, not EmbedKGQA's half KG) | GFC Tab.3 |
| **GFC** | EMNLP 2022 | No | **76.8** | – | **WebQSP KG-50: 59.5** (EmbedKGQA's half-KG) | https://aclanthology.org/2022.emnlp-main.578.pdf (Tab.3) |
| CBR-iKB | arXiv 2022 | No (case-based reasoning, DistilRoBERTa retriever, ComplEx) | 78.3 | – | WebQSP "half": 70.0, on its own **per-question** split | https://arxiv.org/pdf/2204.08554 (Tab.2) |
| BiNet (joint KGC+QA) | KDD 2022 | No | – | – | WebQSP 50%: 49.4; 30%-KG: 40.5 | https://par.nsf.gov/servlets/purl/10380839 (Tab.3, Tab.5) |
| ReaRev | EMNLP-F 2022 (venue not verified) | No (GNN) | 76.4 (70.9) | 52.9 (47.8) | – | GNN-RAG Tab.2 |
| UniKGQA | ICLR 2023 (venue not verified) | No (RoBERTa) | 77.2 (72.2) | 51.2 (49.1) | – | RoG Tab.1; GNN-RAG Tab.2 |
| DecAF | ICLR 2023 (venue not verified) | Seq2seq (FiD-3B) | 82.1 (78.8) | 70.4 | – | RoG Tab.1; ChatKBQA Tab.1 |
| **BeamQA** | SIGIR 2023 | No (fine-tuned seq2seq path generator + ComplEx beam search) | **73.4** (with oracle entity linking) | – | WebQSP half: **unverified**; a search snippet citing TransKGQA (IEEE Access 2024) gives "73.4% full / 55.30% half" but I could not open that paper or the ACM PDF | ChatKBQA App. D/Tab.1 https://arxiv.org/html/2310.08975 ; PGDA-KGQA Tab.1 https://arxiv.org/html/2506.09414 |
| KD-CoT | arXiv 2023 | Yes (7B) | 68.6 (52.5) | 55.7 | – | RoG Tab.1 |
| StructGPT | EMNLP 2023 (venue not verified) | Yes (ChatGPT) | 72.6 (63.7) | 54.3 (49.6) | GoG IKG-40% WebQSP: 60.1 | KG-Agent Tab. https://arxiv.org/html/2402.11163 ; GoG https://arxiv.org/html/2404.14741 |
| ToG | ICLR 2024 (per GitHub README) | Yes (ChatGPT / GPT-4 / Llama-2-70B) | 76.2 (ChatGPT), 82.6 (GPT-4), 63.7 (Llama-2-70B); ToG-R: 75.8 / 81.9 / 68.9 | 57.1 / 67.6 / 53.6; ToG-R: 58.9 / 69.5 / 57.6 | GoG IKG-40% WebQSP: 63.4 (GPT-3.5), 71.8 (GPT-4) | https://arxiv.org/html/2307.07697 (Tab.1–2). Exact-match "Hits@1" |
| **RoG** | ICLR 2024 (GitHub bibtex) | Yes (LLaMA2-Chat-7B, fine-tuned) | **85.7** (70.8) as reported; this is really Hit. True H@1 = **80.0** (recomputed by GNN-RAG and GSR) | 62.6 (56.2); true H@1 57.8 | GoG IKG-40% WebQSP 78.2, CWQ 54.2; path disruption: Acc 76.75→65.43 | https://arxiv.org/html/2310.01061 ; https://arxiv.org/html/2405.20139 ; https://arxiv.org/pdf/2410.06121 |
| ChatKBQA | Findings ACL 2024 | Yes (Llama-2-7B / 13B LoRA, generates logical forms) | 83.2 (79.8); 86.4 (83.5) with oracle EL | 82.7 (77.8); 86.0 (81.3) oracle | GoG IKG-40% WebQSP **49.5** (from 78.1), CWQ 39.3 (from 76.5) | https://arxiv.org/html/2310.08975 ; GoG |
| KG-Agent | arXiv 2024 (venue not verified) | Yes (LLaMA2-7B, 10K instruction samples) | 83.3 (81.0) | 72.2 (69.8) | – | https://arxiv.org/html/2402.11163 |
| EtD | arXiv 2024 | GNN + frozen LLM (Llama2-13B or ChatGPT) | 82.5 (ChatGPT), 77.4 (Llama2-13B) | 62.0 / 57.7 | – | https://arxiv.org/html/2406.01145v1 (Tab.2) |
| KG-CoT | IJCAI 2024 | Small graph reasoner + LLM (Llama2-7B/13B, ChatGPT, GPT-4) | 72.4 / 74.6 / 82.1 / 84.9 ("accuracy") | 46.7 / 50.0 / 51.6 / 62.3 | – | https://ijcai.org/proceedings/2024/0734.pdf (Tab.2) |
| FiDeLiS | arXiv 2024 | Training-free (GPT-4-turbo / GPT-3.5-turbo) | 84.39 / 79.32 | 71.47 / 63.12 | – | https://arxiv.org/html/2405.13873 |
| GoG | EMNLP 2024 | Yes (GPT-3.5 / GPT-4), training-free | 78.7 / 84.4 (on 1,000 sampled questions) | 55.7 / 75.2 | IKG-40%: WebQSP 66.6 / 80.3; CWQ 44.3 / 60.4 | https://arxiv.org/html/2404.14741 |
| **GSR** | Findings EMNLP 2024 | Retriever **T5-base 220M** to T5-3B; reader LLaMA2-7B / LLaMA3-8B (QLoRA) | 85.7 (base + L2-7B) … **87.8** (3B + L3-8B); F1 76.7 … 80.1 | 63.4 … 67.5 | – | https://arxiv.org/pdf/2410.06121 (Tab.3) |
| **GNN-RAG** | Findings ACL 2025 | ReaRev GNN retriever + LLaMA2-Chat-7B (fine-tuned) | H@1 **80.6** (Hit 85.7, F1 71.3); +RA: 82.8 (Hit 90.7) | H@1 61.7 (Hit 66.8); +RA 62.8 | Needs answers to be in the retrieved subgraph (its own limitations section) | https://arxiv.org/html/2405.20139 (Tab.2) ; https://aclanthology.org/2025.findings-acl.856 |
| **SubgraphRAG** | ICLR 2025 (GitHub bibtex) | MLP triple scorer over precomputed gte-large (434M) embeddings + DDE; LLM reader | Macro-F1 / Hit: 70.57 / 86.61 (Llama3.1-8B), 77.45 / 90.11 (GPT-4o-mini). WebQSP-sub H@1 84.80 (8B), 87.36 (4o-mini) | 47.16 / 56.98 (8B); 54.13 / 62.02 (4o-mini) | – | https://arxiv.org/html/2410.20724 |
| Plan-on-Graph (PoG) | arXiv 2024 (code README says NeurIPS 2024) | GPT-3.5 / GPT-4 | 82.0 / 87.3 | 63.2 / 75.0 | XoG's re-run on IKG-40%: WebQSP 69.7 / 71.6 | https://arxiv.org/html/2410.23875 ; https://arxiv.org/html/2609.39786 |
| Paths-over-Graph (also "PoG") | WWW 2025 | GPT-3.5-Turbo / GPT-4 | 93.9 / 96.7 (full 1,639) | 74.7 / 81.4 (1,000 sampled) | – | https://arxiv.org/html/2410.14211 |
| **GCR** | ICML 2025 (GitHub bibtex) | Llama-3.1-8B fine-tuned + KG-Trie constrained decoding + ChatGPT / GPT-4o-mini | **Hit** 92.6 / 92.2; F1 73.2 / 74.1. RouterKGQA reports GCR H@1 91.68 | Hit 72.7 / 75.8 | Trie is built from 2-hop paths that exist in the KG, so it cannot output a missing edge | https://arxiv.org/html/2410.13080 ; https://arxiv.org/html/2603.20017 |
| LightPROF | 2025 | Yes (LLaMA3-8B) | 83.8 | 59.3 | – | As cited in https://arxiv.org/html/2505.15210 |
| Deliberation on Priors (DP) | arXiv 2025 | LLaMA3.1-8B path generator + LLM | 82.8 (8B), 87.5 (GPT-4o); F1 75.7 / 81.4 | 61.1 / 74.6 | – | https://arxiv.org/html/2505.15210 |
| KG-R1 | arXiv 2025 | Yes (Qwen2.5-3B agent, RL-trained) | 82.75 | 65.31 | – | https://arxiv.org/html/2509.26383 |
| NeuroSymActive | arXiv 2026 | Yes (LLaMA3-8B) | 87.1 | 62.5 | – | https://arxiv.org/html/2602.15353 |
| RouterKGQA | arXiv 2026 | Llama-3.1-8B LoRA + GPT-4o-mini fallback | 91.15 (F1 86.38) | 89.66 (F1 83.78) | – | https://arxiv.org/html/2603.20017 |
| DoM (Debate over Mixed-knowledge) | arXiv 2025 | Yes (DeepSeek-v3) | IKG-40% WebQSP 81.7 | IKG-40% CWQ 62.0 | IKGWQ (200 questions): 84.5 vs GoG 49.5 | https://arxiv.org/html/2511.12208 |
| **XoG (Explore-over-Graph)** | arXiv Sep/Oct 2026, by El Khatib & Difallah (BeamQA authors) | Yes (GPT-3.5 / GPT-4 / Llama-3.3-70B / Qwen3-32B and newer) + ComplEx link prediction | CKG: 83.7 (GPT-3.5), 85.7 (GPT-4) | CKG: 64.4 / 72.0 | IKG-40% WebQSP: 77.6 / 83.5; CWQ 55.7 / 64.7 | https://arxiv.org/html/2609.39786 |

### Best numbers (with the caveats from §4)
- **With an LLM**, on the full WebQSP 1,639-question test set:
  - Paths-over-Graph reports 96.7 (GPT-4) and GCR reports Hit 92.6. Both measure something closer to "Hit" than to strict top-1 accuracy.
  - Among papers that separate strict H@1: RouterKGQA reports 91.15 H@1 (F1 86.38) and GCR 91.68 H@1 (as RouterKGQA measured it). GSR-3B + LLaMA3-8B reports 87.8 H@1 / 89.6 Hit.
- **Without an LLM** (models of 1B parameters or less):
  - In the classic table, the best are CBR-iKB at 78.3 (arXiv only), UniKGQA 77.2, GFC 76.8, ReaRev 76.4, and NSM+h 74.3. BeamQA reports 73.4 (oracle entity linking).
  - DecAF (82.1) uses a 3B FiD reader.
- **The report's system** sat at 70.6–74.6 H@1 on the full KG: in the BeamQA/QGG/NSM+h band (73–74), about 2–4 points below UniKGQA/ReaRev/GFC, and about 8–20 points below LLM systems. The reranker system of RESEARCH.md reaches 78.0, level with the strongest non-LLM systems.

---

## 2. Incomplete-KG results (exact published numbers)

### 2.1 The EmbedKGQA "KG-50" protocol (Sun et al. 2019 → EmbedKGQA 2020)
- **Construction:** "we simulate an incomplete KB by randomly removing half of the triples in the KB (we randomly drop a fact with probability = 0.5)" (EmbedKGQA §5.2, https://aclanthology.org/2020.acl-main.412.pdf).
- **EmbedKGQA Table 3** (WebQSP Hits@1, KG-Full / KG-50; numbers in brackets are text-augmented):
  - KV-Mem: 46.7 / 32.7 (31.6)
  - GraftNet: 66.4 / 48.2 (49.7)
  - PullNet: 68.1 / 50.1 (51.9)
  - **EmbedKGQA: 66.6 / 53.2**
- **EmbedKGQA Table 5** (ablations):
  - +2-hop filtering: 72.5 / 51.8
  - +2-hop filtering, without relation matching: 58.7 / 48.5
  - Without relation matching: 48.1 / 47.4

  Restricting candidates to the 2-hop neighbourhood **helps on the full KG but hurts on KG-50**. That is the same pattern we see with ComplEx on and off.
- **MetaQA KG-50** (EmbedKGQA Table 2): 1-hop 83.9, 2-hop 91.8, 3-hop 70.3.
- **Results tabulated with EmbedKGQA's half KG** (GFC Table 3, https://aclanthology.org/2022.emnlp-main.578.pdf), Full / KG-50. GFC runs on EmbedKGQA's `fbwq_half`; the KVMemNN, GRAFT-Net, PullNet and LSRL rows come from those papers' own 50% deletions, so only EmbedKGQA and GFC are on the same graph:
  - KVMemNN: 46.7 / 32.7
  - GRAFT-Net: 67.8 / 48.2
  - PullNet: 68.1 / 50.3
  - EmbedKGQA: 66.6 / 53.2
  - TransferNet: 71.4 / 52.4
  - LSRL: 72.9 / 58.8
  - **GFC: 76.8 / 59.5**
- **BeamQA (SIGIR 2023):**
  - Full-KG WebQSP H@1 is **73.4** (oracle entity linking), as quoted in ChatKBQA Table 1 / Appendix D (https://arxiv.org/html/2310.08975) and PGDA-KGQA (https://arxiv.org/html/2506.09414).
  - **Half-KG WebQSP: unverified.** The ACM PDF (https://dl.acm.org/doi/10.1145/3539618.3591698) is behind a Cloudflare challenge. The repo README (https://github.com/colab-nyuad/BeamQA) has an empty "Results" section. A web-search snippet attributes "73.4% for full dataset and 55.30% for half dataset" to TransKGQA (IEEE Access 2024, doi 10.1109/ACCESS.2024.3405583), but I could not open that page. **Check the ACM PDF by hand before citing 55.3.**
  - The README's repo title is "Question Answering over Incomplete Knowledge Graphs using Path Prediction and Graph Embeddings". It uses LibKGE embeddings and a `--kg_type half` option.

### 2.2 Other "50%" protocols: the numbers are NOT comparable
- **LEGO / KGT5 split** (Ren et al. 2021; KGT5, https://arxiv.org/pdf/2203.10321, Tab.4 and Tab.14), WebQSP 50% KG:
  - GT-query ceiling: 56.9
  - PullNet 47.4, **EmbedKGQA 42.5**, LEGO 48.5, KGT5 50.5
  - CWQ 50%: GT query 25.2 / 24.5, PullNet 26.8, LEGO 29.4, KGT5 34.5
  - KGT5 notes: "This stochasticity causes different works to have different KGs, making it hard to compare results without re-implementing methods." Executing the gold SPARQL on this split answers only **56.9%** of WebQSP test questions.
- **CBR-iKB per-question split** (https://arxiv.org/pdf/2204.08554, §4.3 and Tab.2):
  - The paper says: "when dropping half of the triplets, much smaller (only 15%) fractions of questions are affected. Thus the reported performances for the incomplete-KB setting involve many questions that are, in fact, complete."
  - Their protocol: for each question, with p=0.5, drop *all* triples of one gold-chain relation. Random drops are also applied to the whole KB.
  - WebQSP full / half: GRAFT-Net 66.4 / 27.7, EmbedKGQA 66.6 / 46.7, TransferNet 71.4 / 47.7, **CBR-iKB 78.3 / 70.0**.
- **BiNet (KDD 2022)** (https://par.nsf.gov/servlets/purl/10380839, Tab.3 and Tab.5), WebQSP 50% / 30% KG:
  - GraftNet 32.7 / 34.9, PullNet 48.2 / 34.6, KV-Mem 50.1 / 25.8
  - EmbedKGQA (w/o relation matching) 47.3 / 38.8; KGC+EmbedKGQA 47.7 / 39.1
  - BiNet 49.4 / 40.5
  - "completing the knowledge graph first could improve about 1.2% Hits@1 accuracy" on average.
- **GoG IKG protocol** (EMNLP 2024, https://arxiv.org/html/2404.14741):
  - Sample **1,000** questions per dataset. Drop "crucial triples" on the gold relation path with probability p ∈ {20, 40, 60, 80}%, and delete all relations between the affected entity pair.
  - Average edges deleted per WebQSP question: 6.6 / 13.9 / 20.3 / 27.4.
  - WebQSP Hits@1 (CKG / 20 / 40 / 60 / 80%):
    - StructGPT: 76.0 / 67.8 / 60.1 / 51.7 / 43.7
    - ToG: 76.9 / 70.3 / 61.4 / 60.6 / 55.9
    - GoG: 78.7 / 70.8 / 66.6 / 62.6 / 56.5
  - IKG-40% (CKG → IKG): RoG 88.6→78.2, ChatKBQA 78.1→**49.5**, KB-BINDER 50.7→38.4. CWQ: ChatKBQA 76.5→39.3, RoG 66.1→54.2.
  - GoG reports that ToG/StructGPT on IKG can do worse than no KG at all. Its limitations section admits GoG falls below CoT when the KG is very incomplete.
- **XoG (2026)** (https://arxiv.org/html/2609.39786) uses the GoG protocol and retrains KG embeddings per pruned graph.
  - IKG-40% WebQSP: XoG 77.6 (GPT-3.5) / 83.5 (GPT-4), PoG (re-run) 69.7 / 71.6.
  - Ablation (WebQSP CKG / IKG-40 / IKG-80): full 83.7 / 77.6 / 72.3. Without link prediction: 76.2 / 62.0 / 67.0. With a DistilBERT relation pruner instead of the LLM: 78.2 / 74.6 / 70.7.
  - Relation-candidate hit rate (CKG / IKG-40 / IKG-80): neighbours-only 80.2 / **35.0** / 10.54, versus type-statistics relation selection 77.99 / 77.89 / 76.98.
  - The same table lists EmbedKGQA "IKG-40%" as 42.5. That figure is actually the LEGO-split 50% number, a protocol mismatch inside the paper.
- **Zhou et al. 2025, "Evaluating KG-RAG under knowledge incompleteness"** (https://arxiv.org/html/2504.05163), WebQSP Acc / Hits:
  - RoG: 76.75 / 86.60 with no deletion; 72.15 / 84.15 at 20% random deletion; **65.43 / 78.12 under single-path disruption**.
  - ToG: 44.19 / 67.40 → 38.25 / 62.70 (path disruption).
  - G-Retriever: 53.43 / 71.49 → 49.36 / 69.41.
  - Quote: "all evaluated KG-RAG methods exhibit high sensitivity to missing knowledge"; they warn about "non-inferable deletions".
- **BRINK (Zhou et al. 2025/26)** (https://arxiv.org/html/2508.08344):
  - Removes the heads of AMIE3-mined rules, so the answer stays inferable through an alternative path. Datasets: Family, FB15k-237, Wikidata5m.
  - Findings: training-based RoG/GNN-RAG lose less than training-free PoG/ToG. Models "rely heavily on memorized knowledge rather than symbolic reasoning".
  - BRINK F1 (complete → incomplete), from the XoG table: RoG 0.78→0.62, GNN-RAG 0.79→0.68, PoG 0.71→0.34, ToG 0.64→0.32, XoG 0.71→0.52.
- **MissDiag (2026)** (https://arxiv.org/html/2608.18489), on KGQAGen-10k:
  - Answer-adjacent removal is "the dominant degradation condition for every system", costing about 10.3–21.3 F1.
  - Source-context removal is often neutral or even helpful.
  - Recommendation: report "typed degradation profiles".
- **El Khatib, CIKM 2025 "Reasoning over Incomplete Knowledge Graphs"** (abstract via OpenAlex, doi 10.1145/3746252.3761657) proposes "integrating link prediction tools" into LLM-KGQA pipelines.

**Takeaway for us.**
- Our half graph **is** EmbedKGQA's: every one of our 3,228,001 triples (2,872,879 real edges plus 355,122 `noop` self-loops) is in GFC's released `fbwq_half/train.txt`, which has one more, its first line, so the comparison with GFC (59.5) is same-split. Our system reaches 62.4 there with rule completion (RESEARCH.md §4). LSRL's 58.8 is on a different split.
- The literature has no agreed half-KG split, and nobody reports how many questions actually lose their gold path.

---

## 3. Lightweight approaches (no large LLM, or a small model only for retrieval)

- **SR (Zhang et al., ACL 2022)**, https://arxiv.org/pdf/2202.13296:
  - RoBERTa-based relation-path expansion retriever.
  - Answer coverage on WebQSP at top-1/5/10/20 paths: 71.2 / 87.5 / 90.5 / 92.9. With E2E + NSM: 79.3 / 89.8 / 91.6 / 93.3.
  - QA: SR+NSM 68.9 H@1 / 64.1 F1.
- **GSR (Findings EMNLP 2024)**, https://arxiv.org/pdf/2410.06121. Closest to our BART path predictor:
  - Encodes relations as special tokens, so T5 generates relation-chain "subgraph IDs".
  - T5-base (220M) answer recall 85.5 (WebQSP) vs RoG-style T5-base 80.9, with **7.4× faster** inference (117s vs 912s on WebQSP).
  - Subgraph retrieval recall/F1 (beam 3): GSR-base 85.49 / 58.77 vs RoG-7B 79.85 / 49.56.
  - Training on GPT-filtered paths beats training on all shortest paths: on precision and F1 clearly, while recall stays similar. Shortest-path supervision produces uninformative chains (e.g. `gender → gender`).
  - It notes "RoG ... measures Hits@1 in an uncommon way".
- **SubgraphRAG (ICLR 2025)**, https://arxiv.org/html/2410.20724:
  - The retriever is an MLP over [question ‖ head ‖ relation ‖ tail ‖ DDE], using precomputed gte-large embeddings and directional distance encoding. All triples are scored in parallel.
  - It introduces WebQSP-sub / CWQ-sub (questions whose answers are absent from the KG are removed) and a hallucination-penalising Score_h.
  - It notes that G-Retriever needed "over 200 hours of computation on 2 NVIDIA RTX 6000 Ada GPUs".
  - The paper does not state a parameter count or CPU timing for the MLP.
- **GNN-RAG (Findings ACL 2025)**, https://arxiv.org/html/2405.20139:
  - The ReaRev GNN retriever makes 0 LLM calls.
  - Median prompt length is 144 tokens on WebQSP (RoG: 202).
  - Its GNN-only rows (ReaRev 76.4 H@1, ReaRev+LM_SR 77.5) are the strongest no-LLM retrieval baselines in that table.
- **KGT5 (ACL 2022)**, https://arxiv.org/pdf/2203.10321:
  - A 60M T5-small trained on link prediction plus QA.
  - Best on the LEGO 50% split (50.5), but weak on the full KG (56.1).
  - Shows the full-KG vs incomplete-KG trade-off that ComplEx also shows for us.
- **CBR-iKB (arXiv 2022)**, https://arxiv.org/pdf/2204.08554: case-based reasoning (retrieve similar training questions and reuse their relation chains) plus ComplEx. Ran on "a shared 2x Intel Xeon Silver CPU node with 1x V100 GPU".
- **Constrained decoding with tries:**
  - GCR's KG-Trie is built by BFS over 2-hop paths from question entities, and token masking ensures only valid KG path prefixes are generated (https://arxiv.org/html/2410.13080).
  - Its paths are faithful by construction, but by construction it cannot traverse a missing edge.
- **SeedER (arXiv 2026)**, https://arxiv.org/html/2605.23753: a 1.115M-parameter retriever, claimed to "run on a CPU at inference time". Evaluated only on STaRK, not WebQSP.
- **XoG's non-LLM components** (https://arxiv.org/html/2609.39786): replacing the LLM relation pruner with DistilBERT costs only 5.5 / 3.0 / 1.6 points (CKG / IKG-40 / IKG-80). Type-level relation statistics and ComplEx link prediction carry much of the robustness, and both are laptop-feasible.

---

## 4. Evaluation issues

1. **Hit vs Hits@1.**
   - SubgraphRAG footnote: "The baselines claim to report Hit@1, but they actually compute Hit" (https://arxiv.org/html/2410.20724).
   - GNN-RAG reports both. RoG's 85.7 is Hit; its true H@1 is 80.0. GNN-RAG itself is Hit 85.7 / H@1 80.6 (https://arxiv.org/html/2405.20139).
   - DP: "certain results reported as H@1 are actually H" (https://arxiv.org/html/2505.15210).
   - RouterKGQA: "Prior KBQA methods adopt inconsistent definitions of Hits@1" (https://arxiv.org/html/2603.20017).
   - GCR openly reports Hit, which "checks whether any correct answer exists in the generated predictions" (https://arxiv.org/html/2410.13080).
   - Some agent papers score with an LLM judge, e.g. KG-R1 uses gpt-4o-mini / gpt-5-mini (https://arxiv.org/html/2509.26383).
   - **Implication:** our strict top-1 Hits@1 (after tie-breaking) is a harsher metric than most LLM numbers in §1.
2. **Inconsistent test subsets.**
   - GoG uses 1,000 sampled questions (https://arxiv.org/html/2404.14741).
   - Paths-over-Graph uses 1,000 sampled CWQ questions but the full 1,639 WebQSP (https://arxiv.org/html/2410.14211).
   - SubgraphRAG's "-sub" variants drop questions whose answers are not in the KG.
   - ToG ablations use 1,000-question subsets.
3. **Inconsistent numbers for the same baseline across papers.**
   - EmbedKGQA CWQ is reported as 45.9 (RoG table), 44.7 (ChatKBQA) and 32.0 (SR).
   - EmbedKGQA half-WebQSP is 53.2, 42.5, 46.7 or 47.3 depending on the split.
   - ToG Table 1 vs Table 2 disagree on CWQ. GoG Table 1 vs Table 2 disagree on ToG IKG-40 (63.4 vs 61.4).
4. **Label noise.** KGQAGen (NeurIPS 2025 D&B, https://arxiv.org/html/2505.23495v4) audited samples by hand:
   - "only 52% of sampled WebQSP examples and 49.3% of CWQ examples to be factually correct".
   - Exact match "penalize[s] semantically correct answers expressed in alternative forms", hence their LLM-assisted semantic match (LASM).
   - On KGQAGen-10k, strong systems drop to 21.3–54.0 Hit@1 (EM). RoG gets 21.32.
5. **Train/test leakage.**
   - SubgraphRAG: joint WebQSP+CWQ training (RoG-style) "leads to significant label leakage".
   - "over 60% of CWQ test answers appear in the CWQ training set".
6. **Incomplete-KG protocol issues** (§2.2):
   - Random 50% triple drops affect only about 15% of questions in CBR-iKB's analysis.
   - The splits are stochastic and unpublished (KGT5).
   - "Non-inferable deletions" (Zhou et al.).
   - The type of missingness matters far more than the rate (MissDiag).
7. **Link prediction ↔ QA interaction.**
   - Joint KGC+QA (BiNet): KGC first gives about +1.2 H@1 on average; WebQSP 50%: 47.3 → 47.7 → 49.4.
   - EmbedKGQA: 2-hop filtering helps on the full KG (+5.9) and hurts on KG-50 (−1.4).
   - KGT5: link-prediction pretraining drives incomplete-KG QA but adds little on the full KG.
   - XoG: removing link prediction costs 7.5 (CKG) and 15.6 (IKG-40) points.
   - Together these show the expected pattern: link prediction is a trade-off, helping when edges are missing and adding noise when they are present.
   - **No paper I found conditions this trade-off on whether the gold path actually survives in the KG.**

---

## 5. Ranked research directions for a laptop-only project

**1. A controlled, typed incomplete-KG benchmark and analysis for path-based KGQA ("When does link prediction help?").**
- Build reproducible WebQSP incompleteness splits and publish them, which KGT5 explicitly asks for. Use:
  - (a) the EmbedKGQA random KG-50 split
  - (b) per-question gold-path removal, as in CBR-iKB and GoG, at 20–80%
  - (c) answer-adjacent vs source-side vs mid-path removal, as in MissDiag
  - (d) "inferable" removals, where an alternative path or rule survives, as in BRINK
- For each question, record whether the gold SPARQL still executes. That gives the GT-query ceiling (KGT5 Tab.14), and it shows how many questions are actually affected; CBR-iKB says only 15%.
- Then break down our observed-edge, ComplEx, and late-fusion components by condition.
- The evidence for a gap:
  - EmbedKGQA's 2-hop filtering result, BiNet's +1.2, and XoG's ablation all show link prediction is a trade-off.
  - Zhou et al. show path disruption hurts much more than random deletion.
  - Nobody has measured *which* questions link prediction rescues or breaks.
- Cost: CPU-only; we already have the components. This could be a solid short or resource paper (e.g., SIGIR/CIKM short or resource track, or an EMNLP Findings-style analysis).

**2. Gated link prediction: decide per question/hop whether to trust observed edges or ComplEx.**
- Our 74.6 (observed edges only) vs ~73 (with link prediction) on the full KG, against the gains on half-KG, is exactly the trade-off above.
- A small calibrated gate could decide per hop. Possible features: does an observed edge exist for the predicted relation, the relation's out-degree, the ComplEx score margin, path-generator beam scores, and a type-compatibility check.
- Tune it on the dev split of each incompleteness condition. The target is to match observed-only accuracy on the full KG while keeping link-prediction gains on the half KG.
- Grounding:
  - EmbedKGQA Table 5 (filtering flips sign between Full and KG-50).
  - XoG's finding that type-level statistics recover relation candidates when neighbours vanish (35.0% → 77.9% hit rate at IKG-40).
  - CBR-iKB and BiNet (ComplEx-based completion).
- It needs no LLM and directly attacks the weakest point of our system.

**3. Relation-chain generation with a GSR-style vocabulary plus KG-aware constrained decoding that degrades gracefully.**
- GSR shows a 220M T5 with relations as single tokens beats a 7B RoG on retrieval recall (85.5 vs 80.9) and runs 7.4× faster. Our BART-base path predictor is close to this but uses wordpiece relation names.
- GCR shows trie-constrained decoding gives faithful paths, but its trie only contains existing 2-hop paths, so it fails under incompleteness. This is consistent with ChatKBQA (logical forms) collapsing from 78.1 to 49.5 at IKG-40.
- Proposal: decode with a *soft* trie. Valid observed continuations get a bonus, while type-compatible but unobserved continuations stay allowed and are routed to ComplEx.
- Train on filtered rather than all-shortest-path supervision, as GSR recommends.
- Everything fits on a laptop: BART-base or T5-base, relation-token vocabulary of a few thousand.

**4. A small, cheap reranker / fusion model over candidate (path, answer) pairs, evaluated with strict H@1, Hit and F1.**
- Replace heuristic late fusion of the BART and SPARQL sources with a SubgraphRAG-style MLP or a MiniLM cross-encoder. Possible features: path score, SPARQL agreement, ComplEx score, DDE-style distance, answer type, number of supporting paths.
- Also predict an answer *set* (threshold), so we report F1 and not only top-1. Report H@1, Hit and F1 side by side to expose the Hit/H@1 gap (§4).
- SR's answer coverage (top-10 paths: 90.5) vs QA H@1 (68.9) shows how much is lost after retrieval. GNN-RAG and SubgraphRAG show cheap scorers carry most of the work.

**5. (Stretch) An evaluation-hygiene contribution on WebQSP.**
- Re-evaluate our system and released baseline outputs (RoG, GNN-RAG, and BeamQA paths if available) under one script: strict H@1 with explicit tie-breaking, Hit, F1, alias-aware matching, and a manually cleaned subset.
- KGQAGen found only 52% of sampled WebQSP items factually correct, and four papers independently complain about Hit/H@1 confusion.
- A short reproducibility note with a cleaned WebQSP subset is feasible without GPUs and is likely to be cited, but it is less novel than directions 1–3.

---

## 6. References (URLs actually read)

- EmbedKGQA (ACL 2020): https://aclanthology.org/2020.acl-main.412.pdf
- KGT5 (ACL 2022): https://arxiv.org/pdf/2203.10321
- GFC (EMNLP 2022): https://aclanthology.org/2022.emnlp-main.578.pdf
- CBR-iKB (arXiv 2022): https://arxiv.org/pdf/2204.08554
- Joint KGC + QA / BiNet (KDD 2022): https://par.nsf.gov/servlets/purl/10380839
- SR (ACL 2022): https://arxiv.org/pdf/2202.13296
- BeamQA (SIGIR 2023): ACM https://dl.acm.org/doi/10.1145/3539618.3591698 (not accessible); code https://github.com/colab-nyuad/BeamQA ; metadata via Semantic Scholar API
- ChatKBQA (Findings ACL 2024): https://arxiv.org/html/2310.08975
- PGDA-KGQA (2025): https://arxiv.org/html/2506.09414
- RoG (ICLR 2024): https://arxiv.org/html/2310.01061 ; https://github.com/RManLuo/reasoning-on-graphs
- ToG (ICLR 2024): https://arxiv.org/html/2307.07697 ; https://github.com/IDEA-FinAI/ToG
- ToG-2: https://arxiv.org/abs/2407.10805 (abstract only; no WebQSP numbers read)
- GoG (EMNLP 2024): https://arxiv.org/html/2404.14741
- GNN-RAG (Findings ACL 2025): https://arxiv.org/html/2405.20139 ; https://aclanthology.org/2025.findings-acl.856
- SubgraphRAG (ICLR 2025): https://arxiv.org/html/2410.20724 ; https://github.com/Graph-COM/SubgraphRAG
- GCR (ICML 2025): https://arxiv.org/html/2410.13080 ; https://github.com/RManLuo/graph-constrained-reasoning
- GSR (Findings EMNLP 2024): https://arxiv.org/pdf/2410.06121 ; https://github.com/hwy9855/GSR
- Plan-on-Graph: https://arxiv.org/html/2410.23875
- Paths-over-Graph (WWW 2025): https://arxiv.org/html/2410.14211
- KG-Agent: https://arxiv.org/html/2402.11163
- EtD: https://arxiv.org/html/2406.01145v1
- FiDeLiS: https://arxiv.org/html/2405.13873
- KG-CoT (IJCAI 2024): https://ijcai.org/proceedings/2024/0734.pdf
- Deliberation on Priors: https://arxiv.org/html/2505.15210
- KG-R1: https://arxiv.org/html/2509.26383
- NeuroSymActive: https://arxiv.org/html/2602.15353
- RouterKGQA: https://arxiv.org/html/2603.20017
- DoM / IKGWQ: https://arxiv.org/html/2511.12208
- XoG (Explore-over-Graph, 2026): https://arxiv.org/abs/2609.39786 ; https://arxiv.org/html/2609.39786
- KG-RAG under incompleteness (Zhou et al. 2025): https://arxiv.org/html/2504.05163
- BRINK / "What Breaks KG-RAG?": https://arxiv.org/html/2508.08344
- MissDiag (2026): https://arxiv.org/html/2608.18489
- KGQAGen / dataset pitfalls (NeurIPS 2025 D&B): https://arxiv.org/html/2505.23495v4
- SeedER (2026): https://arxiv.org/html/2605.23753
- El Khatib, "Reasoning over Incomplete Knowledge Graphs" (CIKM 2025): doi 10.1145/3746252.3761657 (abstract via OpenAlex)
- Leaderboard snapshot, WebQSP 50% KG: https://sota2.com/research/sota/knowledge-graph-question-answering-on-webquestionssp-50-percent-kg-setting-test

**Caveats.**
- Most HTML pages were read through a summarising fetcher. I cross-checked numbers when they appeared in more than one source (e.g. GoG ↔ XoG, RoG ↔ GNN-RAG ↔ GSR).
- The PDFs (EmbedKGQA, KGT5, GFC, CBR-iKB, BiNet, SR, GSR, KG-CoT) were converted to text and the tables read directly.
- XoG's rows for very recent backbones are as extracted; its GPT-3.5/GPT-4 baseline rows match GoG exactly.
