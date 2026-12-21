# Does a graphon map help retrieval in large memories?

MSc Advanced Machine Learning class project (P. Dubois). A reimplementation, from public material only, of
graphon-steered memory retrieval in the style of Graphon Labs, evaluated on LoCoMo, LongMemEval-S (held out)
and MuSiQue. The report is in [`report/main.pdf`](report/main.pdf) (LaTeX source `report/main.tex`).

## Main findings (see the report for details and confidence intervals)
- Structure helps (session routing +6 to +7.5 points of evidence coverage on LoCoMo) and the headroom of a
  perfect block map grows with memory size, but an unsupervised NMF graphon captures little of it.
- At up to 137k turns, a content-clustered index cuts search cost 25-30x; graphon blocks of the entity/temporal
  link graph are no better than random, while a graphon of a content graph matches k-means.
- A GraphSAGE router trained on 5k-turn memories transfers more robustly than an MLP but never beats a
  training-free heuristic.
- On MuSiQue, following entity links helps; graphon steering still hurts.

## Setup
```
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```
Data (not included, public): `data/locomo10.json` from https://github.com/snap-research/locomo;
LongMemEval-S cleaned from Hugging Face `xiaowu0162/longmemeval-cleaned`; MuSiQue answerable dev from
`dgslibisey/MuSiQue` (`musique_ans_v1.0_dev.jsonl` into `data/musique/`). Embeddings and entities are cached in `cache/`.
LLM steps (QA, deep mode) use DeepSeek: set `DEEPSEEK_API_KEY`.

## Layout
- `src/` all code (run scripts from `src/`); `src/musique/` the MuSiQue experiments
- `results/` per-question outputs, summaries and logs of every experiment in the report
- `report/` LaTeX report, bibliography and figures

## Key scripts
- LoCoMo baselines and ranker: `baselines.py`, `features.py`, `ranker.py`, `audit.py`, `transfer_ranker.py`
- Graphon steering (tuned on LongMemEval dev, tested on LoCoMo): `tune_lme.py`, `final_steer.py`
- Session router and held-out LongMemEval: `run_router.py`, `heur_graphon.py`, `eval_lme_test.py`, `scale.py`
- QA and deep mode: `qa_eval.py`, `deep_mode.py`, `qa_deep.py`
- Huge memories: `index_exp.py`, `index_variant.py`, `gnn_router.py` (`NORM=1` for standardised features), `analyze_huge.py`
- MuSiQue: `musique/retrieval.py`, `musique/distance_test.py`

---

# Lab notebook (chronological results log)


Follows `../graphon-research-and-project-plan.md` (section 7, scoped to 24 Dec, with the section 8 course changes).

## Setup
pip install rank_bm25 sentence-transformers pyarrow scikit-learn lightgbm matplotlib networkx scipy pandas spacy
python -m spacy download en_core_web_sm && python -m spacy download en_core_web_md

Data: `data/locomo10.json` from https://github.com/snap-research/locomo (public).

## Run (from src/)
- `python data.py`       load turns, sessions, QA (cat 5 adversarial dropped -> 1,535 questions)
- `python baselines.py`  BM25 / LSA / spaCy-vector / RRF retrieval, recall@k  -> results/baselines_*.csv
- `python graph.py`      per-conversation graph (hier, next, kNN, entity edges) -> results/graph_stats.csv
- `python graphon.py`    NMF and GMM(BIC) graphon fits, block-density heatmaps -> results/graphon_*.png
- `python sanity_ppr.py` BM25 seeds + personalised PageRank vs BM25
- `python features.py`   candidates + per-(question, turn) features (lexical, dense, graph, graphon, meta)
- `python ranker.py`     logreg / random forest / LightGBM, grouped CV, ablations -> results/ranker_*.csv

## Pooled held-out LongMemEval (320 unseen questions: results/lme_test + lme_test2, results/qa)
Retrieval, cov@50 / cov@100 deltas (paired bootstrap 95% CI):
- router + graphon vs router: +0.006 [-0.004, +0.016] / +0.006 [+0.001, +0.014] (8 better/1 worse; 4/0)
- turn-level NMF graphon steering vs flat: +0.012 [-0.005, +0.031] / +0.023 [+0.007, +0.041]
- session blocks vs flat: +0.019 / +0.031 (both significant); random blocks +0.008 / +0.012; oracle +0.054 / +0.063
QA (DeepSeek deepseek-chat -> deepseek-flash reads 50 turns, official LongMemEval judge prompts):
- flat 74.1%, router 72.2%, router + graphon 75.0% (vs router: +14/-5, McNemar p=0.064; vs flat n.s.)
- by type, router+graphon vs flat: multi-session 58.5 vs 54.9, temporal 75.9 vs 72.4, knowledge-update 83.6 vs 89.1
LoCoMo QA (200 q, Mem0 judge, all 10 conversations merged): flat 60.5%, session routing 66.5% (p=0.036), full own-conversation context 74.0% at 12x tokens.
The first 150-question test (+0.017) did not replicate on the next 170 (-0.003): pooled, the graphon effect is small and borderline.

## Held-out LongMemEval test, first 150 questions (results/lme_test)
LongMemEval-S questions 150-299 (never used for tuning/training), merged 10 per memory (~4.9k turns).
All settings frozen from the dev split (questions 0-149). coverage@50, paired bootstrap 95% CI:
- learned session router WITH graphon features vs without: +0.017 [+0.004, +0.035]  (significant)
  (route-only arm: 0.908 vs 0.881 cov@50)
- turn-level NMF graphon steering vs flat: +0.016 [-0.003, +0.039]; random blocks -0.001; session blocks +0.013; oracle +0.037
- unsupervised group-level graphon on the session heuristic: +0.007 [-0.004, +0.024]
Reading: the graphon adds information when links between sessions are informative (LongMemEval: independent
chats); on LoCoMo (two people, every session linked to every other) it does not, and can hurt.

## Graphon-steered search (21 Dec evening) - results/steer, results/router
Metric: share of evidence turns found in the first N turns read (coverage@N), LoCoMo conversations merged
into memories of 1/2/5/10 conversations. All settings tuned on merged LongMemEval memories (~4.9k turns), LoCoMo run once.
- Turn-level NMF graphon steering (`final_steer.py`): +0.022 cov@50 at 1 conversation, fading to +0.006 (n.s.) at 10.
  Session blocks: +0.057 to +0.069. Oracle blocks: +0.07 growing to +0.18 at 10 conversations.
- Two-level map + learned session router (`run_router.py`, logistic regression trained on LongMemEval):
  session max-relevance routing interleaved with flat search: +0.064 (1 conv) growing to +0.075 (10 conv).
  Adding graphon features (one graphon step over the session graph + group block map) to the router:
  -0.055 at 1 conversation, shrinking to -0.007 (n.s.) at 10. On LongMemEval dev they help slightly (+0.004 cov@50, +0.010 cov@100).

## MAIN RESULT: zero-shot on LoCoMo (train on LongMemEval only)
LoCoMo is used purely as a test benchmark. The ranker is trained on 150 LongMemEval-S questions
(turn-level `has_answer` labels, ~74k turns, abstention questions dropped), hyperparameters chosen by
5-fold CV on LongMemEval, then scored once on all 10 LoCoMo conversations (1,535 questions).
Features are dataset-agnostic (`src/transfer_features.py`): per-question z-scores, rare-entity overlap only,
and no length / photo / position / speaker features. Run: `python transfer_features.py && python transfer_ranker.py`.

| method (LoCoMo, zero-shot) | R@5 | R@10 | R@20 |
|---|---|---|---|
| BM25 | 0.421 | 0.494 | 0.571 |
| BGE-small | 0.321 | 0.425 | 0.536 |
| BM25+BGE fusion | 0.422 | 0.525 | 0.607 |
| PPR on graph from fused seeds | 0.423 | 0.520 | 0.629 |
| logistic regression (trained on LongMemEval) | 0.408 | 0.497 | 0.595 |
| **random forest (trained on LongMemEval)** | **0.435** | **0.540** | **0.660** |
| LightGBM (trained on LongMemEval) | 0.406 | 0.525 | 0.639 |
| LightGBM without graphon features | 0.407 | 0.524 | 0.642 |
| LightGBM without graph + graphon | 0.401 | 0.507 | 0.633 |

- Best zero-shot recall@10 = 0.540 (random forest), +0.016 over fusion (95% CI -0.000 to +0.032). Graphon reports 0.751.
- Graph features help in transfer (+0.017 R@10 for LightGBM, mostly R@20); graphon block features do not (+0.001, CI includes 0; -0.009 for logreg).
- LongMemEval CV R@10 is 0.87: it is much easier (evidence is a user's single statement), so what the model learns there transfers only partly to LoCoMo's human-human dialogue.

## In-domain ranker results (trained on LoCoMo; kept for reference, NOT the headline). 5-fold CV grouped by conversation, all 1,535 questions
| method | R@5 | R@10 | R@20 |
|---|---|---|---|
| BM25 + BGE fusion (no learning) | 0.422 | 0.525 | 0.607 |
| logistic regression, all features | 0.564 | 0.670 | 0.746 |
| random forest, all features | 0.593 | 0.694 | 0.757 |
| **LightGBM, all features** | **0.601** | **0.701** | **0.757** |
| LightGBM without graphon features | 0.602 | 0.691 | 0.755 |
| LightGBM without graph + graphon | 0.589 | 0.682 | 0.748 |

- Graphon block features add +0.010 R@10 for LightGBM (paired bootstrap 95% CI [+0.002, +0.017]); no gain for logistic regression.
- Candidate generation (top 30 from BM25, BGE, PPR) covers only 71.9% of evidence turns, and R@20 is already 0.757, so recall is now capped by candidate generation, not the ranker.
- Top LightGBM features (gain): BM25 rank, PPR score, turn length, entity overlap, BGE rank.
- Graphon's published recall@10 is 0.751 (their setup may differ).

## Audit of the ranker (src/audit.py -> results/audit*.csv)
- No label leakage: features use only the question text, the conversation and unsupervised per-conversation fits (graph, NMF graphon, pretrained BGE). Label/category never enter the features. Shuffled-label control: R@10 = 0.184 (random order of candidates: 0.115).
- No tuning leakage: hyperparameters were fixed up front, never tuned on test folds.
- Untouched hold-out (train on 7 conversations, test once on 3): LightGBM R@10 = 0.675 vs 0.500 with no learning.
- Leave-one-conversation-out: mean 0.698, sd 0.048 (range 0.628-0.785). In-sample 0.780, so mild overfitting only.
- Annotation quirks help: dropping turn length / photo / position features costs 0.044 on the hold-out (0.675 -> 0.631). These are LoCoMo-specific habits (evidence turns are longer, often share photos), not general retrieval skill.
- Learning curve on the hold-out: 1 training conversation 0.618, 2: 0.638, 4: 0.660, 7: 0.675.

Why this is not comparable to Graphon's 0.751: our ranker is trained on LoCoMo's own evidence labels (supervised, in-domain) while Graphon runs zero-shot; adversarial questions are dropped; recall is per turn within one conversation, and Graphon's exact unit and protocol aren't published. The fair zero-shot number here is 0.525 (BM25+BGE fusion) to 0.540 (BM25 seeds + PPR).

## Day 1 results (all 10 conversations, recall@10 vs evidence turns)
| method | R@10 |
|---|---|
| BM25 | 0.494 |
| spaCy word vectors (dense) | 0.311 |
| LSA (TF-IDF + SVD) | 0.145 |
| BM25 seeds + PPR on graph (kNN on BGE) | 0.540 |

Graphon's own blog reports recall@10 = 0.751 (with a much stronger encoder and LLM extraction).

## Notes / caveats
- GMM by BIC on 20-dim PCA of BGE vectors picks K between 4 and 8. NMF of the adjacency at K=12 gives clean assortative blocks (within/between density ratio 13-24x).
- Next: widen candidate generation (the current ceiling), Optuna tuning, t-SNE + heatmap figures, MLP/GraphSAGE comparison, then the LLM QA step (plan section 9).

## Huge memories (up to 137k turns) — graphon as index, GNN router
- `src/index_exp.py`, `src/index_variant.py`: IVF-style search. Fraction of memory scored to reach 95% of exhaustive cov@50
  at 4.9k/19k/73k/137k turns: graphon (link graph) 0.14/0.23/0.24/0.27, random sessions 0.12/0.27/-/-,
  session k-means 0.07/0.03/0.04/0.03. Graphon fitted on a content graph: 0.08/0.04/0.06 (≈ k-means).
- `src/gnn_router.py` (NORM=1 for per-memory standardised features): routers trained on 4.9k-turn memories.
  hit@5 at 137k: heuristic 0.584, GraphSAGE 0.438 (0.462 normalised), MLP 0.434 (0.225 normalised), LR+graphon 0.391 (0.441).
- `src/analyze_huge.py` → `results/huge_analysis.txt`, report figures index_tradeoff, index_ablation, gnn_hit5.
