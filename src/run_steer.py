"""Coverage vs budget and vs haystack size on LoCoMo-concat, for all arms.

Haystack sizes: 1 conversation (10 haystacks), 2 (5), 5 (2), 10 (1). Questions keep their own
evidence; a question is asked against the whole haystack its conversation sits in.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from graphon_map import block_matrix, default_K, fit_blocks, random_like
from haystack import Haystack, locomo_tables
from steer import DEFAULTS, Searcher

RES = Path(__file__).resolve().parents[1] / "results" / "steer"
RES.mkdir(parents=True, exist_ok=True)
BUDGETS = (10, 25, 50, 100, 200, 400)


def turn_adj(h, types):
    """Turn x turn adjacency for the block map; hierarchy enters as same-session co-membership."""
    A = h.adjacency([t for t in types if t != "hier"])[: h.n_turns, : h.n_turns]
    if "hier" in types:
        H = sp.csr_matrix((np.ones(h.n_turns), (np.arange(h.n_turns), h.sess_codes)))
        A = A + H @ H.T
    A = A.tolil(); A.setdiag(0)
    return A.tocsr().sign()


def run_haystack(convs, turns, qa, T, Q, ents, p=DEFAULTS, seed=0):
    h = Haystack(turns, T, ents, convs)
    A_trav = h.adjacency(("hier", "next", "ent", "knn"))
    S = Searcher(h, A_trav)
    K = default_K(h.n_turns)
    maps = {}
    for fit_on in ("nonknn", "all"):
        types = ("hier", "next", "ent") if fit_on == "nonknn" else ("hier", "next", "ent", "knn")
        A_fit = h.adjacency(types)
        maps[f"nmf_{fit_on}"] = fit_blocks(h, "nmf", K, A=A_fit, seed=seed)
    maps["kmeans"] = fit_blocks(h, "kmeans", K, seed=seed)
    maps["session"] = fit_blocks(h, "session", K)
    maps["random"] = random_like(maps["nmf_nonknn"], seed)
    A_tt = turn_adj(h, ("hier", "next", "ent", "knn"))
    Bs = {name: block_matrix(A_tt, lab) for name, lab in maps.items()}
    links = {name: np.tanh(np.log(np.maximum(B, 1e-3))) for name, B in Bs.items()}
    tid_idx = {t: i for i, t in enumerate(h.tid)}
    rows = []
    Nmax = max(BUDGETS)
    for qi, q in qa[qa.conv.isin(convs)].iterrows():
        ev = np.array([tid_idx[e] for e in q.evidence])
        rel = S.relevance(q.question, Q[qi])
        orders = {"flat": S.flat(rel, Nmax), "graph": S.best_first(rel, Nmax, p)}
        for name, lab in maps.items():
            bs = S.block_score(rel, lab, Bs[name], p)
            orders[f"steer:{name}"] = S.best_first(rel, Nmax, p, lab, bs, links[name])
            orders[f"route:{name}"] = S.route(rel, lab, bs, Nmax, p["r"])
            if name == "nmf_nonknn":
                gold = set(lab[ev])
                hit = np.isin(np.argsort(-bs)[: p["r"]], list(gold)).any()
                bs_o = S.block_score(rel, lab, Bs[name], p, gold_blocks=gold)
                orders["steer:oracle"] = S.best_first(rel, Nmax, p, lab, bs_o, links[name])
                orders["route:oracle"] = S.route(rel, lab, bs_o, Nmax, p["r"])
        for arm, o in orders.items():
            pos = {j: k for k, j in enumerate(o)}
            ranks = np.array([pos.get(e, 10**9) for e in ev])
            rows.append({"qid": q.qid, "cat": q.cat_name, "arm": arm, "n_turns": h.n_turns, "K": K,
                         "route_hit": hit, **{f"cov@{N}": float(np.mean(ranks < N)) for N in BUDGETS}})
    return rows


def main(sizes=(1, 2, 5, 10)):
    turns, sessions, qa, T, Q, ents = locomo_tables()
    convs = sorted(turns.conv.unique())
    allrows = []
    for size in sizes:
        groups = [convs[i:i + size] for i in range(0, len(convs), size)]
        for g in groups:
            t0 = time.time()
            rows = run_haystack(g, turns, qa, T, Q, ents)
            for r in rows:
                r["size"] = size
            allrows += rows
            print(f"size {size} {g[0]}.. {rows[0]['n_turns']} turns K={rows[0]['K']} {time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(allrows).to_csv(RES / "coverage_per_question.csv", index=False)
    df = pd.DataFrame(allrows)
    cols = [f"cov@{N}" for N in BUDGETS]
    tab = df.groupby(["size", "arm"])[cols].mean().round(3)
    print(tab.to_string())
    tab.to_csv(RES / "coverage_by_size_arm.csv")


if __name__ == "__main__":
    main(tuple(int(x) for x in sys.argv[1:]) or (1, 2, 5, 10))
