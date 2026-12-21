"""Sanity check: does graph expansion from BM25 seeds add recall over BM25 alone?"""
import numpy as np
from rank_bm25 import BM25Okapi
from graph import build_all, ppr
from embed import tokenize
from baselines import recall_at_k

turns, sessions, qa, graphs = build_all()
out = {"bm25": [], "ppr": [], "bm25+ppr": []}
for c, qg in qa.groupby("conv"):
    g = graphs[c]
    tids = np.array(g.node_id[: g.n_turns])
    bm = BM25Okapi([tokenize(t) for t in turns.text.to_numpy()[g.turn_rows]])
    for _, q in qg.iterrows():
        s = bm.get_scores(tokenize(q.question))
        seeds = np.zeros(g.n); top = np.argsort(-s)[:5]; seeds[top] = s[top] + 1e-9
        p = ppr(g.A_all, seeds)[: g.n_turns]
        z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
        for m, sc in {"bm25": s, "ppr": p, "bm25+ppr": z(s) + 0.5 * z(p)}.items():
            out[m].append(recall_at_k(tids[np.argsort(-sc)], q.evidence, 10))
for m, v in out.items():
    print(f"{m:10s} R@10 = {np.mean(v):.3f}")
