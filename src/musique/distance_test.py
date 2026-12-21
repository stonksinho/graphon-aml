"""Theory test: do link-based methods help more when the evidence is far apart in meaning?

For each question we measure, with the same BGE embeddings used for retrieval:
  gold_sim   mean pairwise cosine similarity between its gold passages (low = hops written very differently)
  q_far      cosine between the question and its least similar gold passage (low = a hop text search can't see)
Questions are split into quartiles of each measure; per quartile we compare entity-graph PageRank (links)
and graphon steering with flat fused search, with paired bootstrap CIs. Also a logistic-free check:
Spearman correlation between the measure and the per-question gain.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "musique"
X = np.load(ROOT / "cache" / "bge_musique_passages.npy")
Q = np.load(ROOT / "cache" / "bge_musique_questions.npy")
qs = json.load(open(ROOT / "data" / "musique" / "questions.json"))
rng = np.random.default_rng(0)

m = []
for i, q in enumerate(qs):
    G = X[q["gold"]]
    S = G @ G.T
    iu = np.triu_indices(len(G), 1)
    m.append({"id": q["id"], "gold_sim": S[iu].mean(), "q_far": (G @ Q[i]).min()})
m = pd.DataFrame(m)
r = pd.read_csv(RES / "retrieval.csv")
out = []
for metric in ["recall@20", "all@20", "recall@10"]:
    p = r.pivot(index="id", columns="arm", values=metric).join(m.set_index("id"))
    for measure in ["gold_sim", "q_far"]:
        p["bin"] = pd.qcut(p[measure], 4, labels=["Q1 (most dissimilar)", "Q2", "Q3", "Q4 (most similar)"])
        for arm in ["ppr_ent", "graphon_ent"]:
            gain = p[arm] - p["fused"]
            rho, pv = spearmanr(p[measure], gain)
            for b, g in gain.groupby(p["bin"], observed=True):
                bs = rng.choice(g.to_numpy(), (2000, len(g))).mean(1)
                out.append({"metric": metric, "measure": measure, "arm": arm, "bin": b, "n": len(g),
                            "fused": p.loc[g.index, "fused"].mean(), "gain": g.mean(),
                            "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5), "spearman": rho, "p": pv})
o = pd.DataFrame(out); o.to_csv(RES / "distance_test.csv", index=False)
pd.set_option("display.width", 200)
print(o.round(3).to_string())

FIG = ROOT / "report" / "figures"
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
for ax, measure, ttl in [(axs[0], "gold_sim", "similarity between gold passages"),
                         (axs[1], "q_far", "similarity of question to farthest gold passage")]:
    for arm, c, lab in [("ppr_ent", "#1e8449", "entity-graph PageRank"), ("graphon_ent", "#c0392b", "graphon steering")]:
        s = o[(o.metric == "recall@20") & (o.measure == measure) & (o.arm == arm)]
        x = np.arange(4) + (0.08 if arm == "graphon_ent" else -0.08)
        ax.errorbar(x, s.gain, yerr=[s.gain - s.lo, s.hi - s.gain], fmt="o-", color=c, capsize=3, label=lab)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(4)); ax.set_xticklabels(["Q1\ndissimilar", "Q2", "Q3", "Q4\nsimilar"])
    ax.set_title(ttl, fontsize=9)
axs[0].set_ylabel("gain in gold-passage recall@20\nover text search"); axs[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "musique_distance.png", dpi=200)
