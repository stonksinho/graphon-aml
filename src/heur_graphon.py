"""Unsupervised graphon steering added to the best router (session max-relevance heuristic).

session score = max_rel_z + g1 * prop_max_z + g2 * group      (no learning; g1, g2 tuned on LongMemEval dev)
Both graph variants (all links vs informative links only) are tried on LongMemEval; the winner is
frozen and LoCoMo-concat is scored once.
"""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from haystack import Haystack, locomo_tables
from lme_haystack import lme_tables
from session_router import SessionMap
from steer import Searcher
from tune_lme import interleave

RES = Path(__file__).resolve().parents[1] / "results" / "heur_graphon"
RES.mkdir(parents=True, exist_ok=True)
BUDGETS = (10, 25, 50, 100, 200)
GRID = [(g1, g2) for g1 in (0, 0.1, 0.25, 0.5) for g2 in (0, 0.5, 1.0)]


def run(h, qa_sub, Q, informative, grid):
    S = Searcher(h, h.adjacency(("hier", "next", "ent", "knn")))
    m = SessionMap(h, informative=informative)
    idx = {t: i for i, t in enumerate(h.tid)}
    rows = []
    for qi, q in qa_sub.iterrows():
        ev = np.array([idx[e] for e in q.evidence])
        rel = S.relevance(q.question, Q[qi])
        f = m.features(rel)
        flat = S.flat(rel, 200)
        orders = {"flat": flat}
        for g1, g2 in grid:
            sc = np.exp(f.max_rel + g1 * f.prop_max + g2 * f.group).to_numpy()
            orders[f"g1={g1},g2={g2}"] = interleave(flat, np.argsort(-(sc[m.codes] * rel)), 200)
        for arm, o in orders.items():
            pos = {j: k for k, j in enumerate(o)}
            r = np.array([pos.get(e, 10**9) for e in ev])
            rows.append({"qid": q.qid, "cat": q.cat_name, "arm": arm, "informative": informative, "n_turns": h.n_turns,
                         **{f"cov@{N}": float(np.mean(r < N)) for N in BUDGETS}})
    return rows


def main():
    turns, qa, T, Q, ents = lme_tables()
    rows = []
    for inf in (False, True):
        for g in sorted(turns.conv.unique()):
            rows += run(Haystack(turns, T, ents, [g]), qa[qa.conv == g], Q, inf, GRID)
    dev = pd.DataFrame(rows)
    dev.to_csv(RES / "lme_dev.csv", index=False)
    tab = dev.groupby(["informative", "arm"])[["cov@50", "cov@100"]].mean().round(3)
    print(tab.to_string(), flush=True)
    cand = tab[tab.index.get_level_values("arm") != "flat"]
    inf, arm = cand["cov@50"].idxmax()
    g1, g2 = (float(x.split("=")[1]) for x in arm.split(","))
    print(f"\nFrozen: informative={inf}, g1={g1}, g2={g2}", flush=True)
    grid = [(0, 0), (g1, g2)]
    turns, sessions, qa, T, Q, ents = locomo_tables()
    convs = sorted(turns.conv.unique())
    test = []
    for size in (1, 2, 5, 10):
        for i in range(0, len(convs), size):
            g = convs[i:i + size]
            for r in run(Haystack(turns, T, ents, g), qa[qa.conv.isin(g)], Q, inf, grid):
                r["size"] = size; test.append(r)
    test = pd.DataFrame(test)
    test.to_csv(RES / "locomo_test.csv", index=False)
    rng = np.random.default_rng(0)
    for size in (1, 2, 5, 10):
        s = test[test["size"] == size].pivot_table(index="qid", columns="arm", values="cov@50")
        x = (s[f"g1={g1},g2={g2}"] - s["g1=0,g2=0"]).to_numpy()
        bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
        print(f"size {size}: heuristic-flat {(s['g1=0,g2=0'] - s['flat']).mean():+.3f}  graphon added {x.mean():+.3f} "
              f"[{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")


if __name__ == "__main__":
    main()
