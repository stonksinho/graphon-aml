"""Tune graphon steering on merged LongMemEval haystacks (dev). Objective: mean coverage@50."""
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd

from graphon_map import block_matrix, fit_blocks, random_like
from haystack import Haystack
from lme_haystack import lme_tables
from run_steer import turn_adj
from steer import DEFAULTS, Searcher

RES = Path(__file__).resolve().parents[1] / "results" / "steer"
BUDGETS = (10, 25, 50, 100, 200)


def interleave(a, b, N):
    out, seen = [], set()
    for x, y in itertools.zip_longest(a, b):
        for v in (x, y):
            if v is not None and v not in seen:
                seen.add(v); out.append(v)
        if len(out) >= N:
            break
    return np.array(out[:N])


def label_sets(h, seed=0):
    n = h.n_turns
    sets = {}
    for krule, K in (("n/250", max(6, round(n / 250))), ("n/100", max(6, round(n / 100)))):
        sets[f"nmf_nonknn|{krule}"] = fit_blocks(h, "nmf", K, A=h.adjacency(("hier", "next", "ent")), seed=seed)
        sets[f"nmf_all|{krule}"] = fit_blocks(h, "nmf", K, A=h.adjacency(("hier", "next", "ent", "knn")), seed=seed)
        sets[f"kmeans|{krule}"] = fit_blocks(h, "kmeans", K, seed=seed)
    sets["session|-"] = fit_blocks(h, "session", 0)
    sets["random|n/250"] = random_like(sets["nmf_nonknn|n/250"], seed)
    return sets


def main():
    turns, qa, T, Q, ents = lme_tables()
    grid = [dict(alpha=a, tau=t) for a in (0.6, 0.8, 0.9) for t in (0.1, 0.5)]
    rows = []
    for g in sorted(turns.conv.unique()):
        t0 = time.time()
        h = Haystack(turns, T, ents, [g])
        S = Searcher(h, h.adjacency(("hier", "next", "ent", "knn")))
        A_tt = turn_adj(h, ("hier", "next", "ent", "knn"))
        sets = label_sets(h)
        Bs = {k: block_matrix(A_tt, v) for k, v in sets.items()}
        links = {k: np.tanh(np.log(np.maximum(B, 1e-3))) for k, B in Bs.items()}
        idx = {t: i for i, t in enumerate(h.tid)}
        for qi, q in qa[qa.conv == g].iterrows():
            ev = np.array([idx[e] for e in q.evidence])
            rel = S.relevance(q.question, Q[qi])
            flat = S.flat(rel, 200)
            orders = {("flat", "-", "-"): flat, ("graph", "-", "-"): S.best_first(rel, 200, DEFAULTS)}
            for name, lab in sets.items():
                gold = set(lab[ev])
                for hp in grid:
                    p = {**DEFAULTS, **hp}
                    bs = S.block_score(rel, lab, Bs[name], p)
                    tag = f"a={hp['alpha']},t={hp['tau']}"
                    st = S.best_first(rel, 200, p, lab, bs, links[name])
                    orders[("steer", name, tag)] = st
                    orders[("mix", name, tag)] = interleave(flat, st, 200)
                    if hp["alpha"] == 0.6:
                        for r in (3, 8):
                            orders[("route", name, f"r={r},t={hp['tau']}")] = S.route(rel, lab, bs, 200, r)
                        rows.append({"qid": q.qid, "arm": "routehit", "labels": name, "hp": f"t={hp['tau']}",
                                     **{f"cov@{N}": float(bool(gold & set(np.argsort(-bs)[:N]))) for N in (1, 3, 8)}})
            for (arm, name, tag), o in orders.items():
                pos = {j: k for k, j in enumerate(o)}
                rk = np.array([pos.get(e, 10**9) for e in ev])
                rows.append({"qid": q.qid, "arm": arm, "labels": name, "hp": tag, "n_turns": h.n_turns,
                             **{f"cov@{N}": float(np.mean(rk < N)) for N in BUDGETS}})
        print(g, h.n_turns, "turns", f"{time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(RES / "lme_tuning_per_question.csv", index=False)
    df = pd.DataFrame(rows)
    tab = df[df.arm != "routehit"].groupby(["arm", "labels", "hp"])[[f"cov@{N}" for N in BUDGETS]].mean().round(3)
    tab = tab.sort_values("cov@50", ascending=False)
    tab.to_csv(RES / "lme_tuning_summary.csv")
    print(tab.head(25).to_string())
    print(tab.loc[["flat", "graph"]].to_string())
    print(df[df.arm == "routehit"].groupby(["labels", "hp"])[["cov@1", "cov@3", "cov@8"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
