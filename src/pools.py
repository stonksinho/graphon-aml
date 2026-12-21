"""Candidate session pools for the LLM session judge, at equal pool size C.

  match    : top-C sessions by best-turn relevance
  graphon  : top-(C-E) by relevance + E sessions with the strongest graphon link to the top ones
             (one step of the session-level graphon W from the top-(C-E) relevance mass, plus the group map)
  random   : top-(C-E) by relevance + E random other sessions (control)
  nextsess : top-(C-E) + E temporally adjacent sessions (control: the "same conversation" link only)
"""
import numpy as np
import pandas as pd

from session_router import SessionMap


def pools(m: SessionMap, rel, C=30, E=10, seed=0):
    ns = len(m.size)
    mx = np.full(ns, -np.inf); np.maximum.at(mx, m.codes, rel)
    order = np.argsort(-mx)
    base = order[: C - E]
    out = {"match": order[:C]}
    w = np.zeros(ns); w[base] = np.exp((mx[base] - mx[base].max()) / 0.05)
    spread = m.Wn.T @ w                       # graphon step from the top sessions
    K = m.B.shape[0]
    pi = np.bincount(m.groups[base], weights=w[base], minlength=K); pi = pi / pi.sum()
    grp = (m.Bn.T @ pi)[m.groups]
    score = spread / (spread.max() + 1e-12) + grp / (grp.max() + 1e-12) + 1e-3 * mx  # tie-break by relevance
    score[base] = -np.inf
    out["graphon"] = np.r_[base, np.argsort(-score)[:E]]
    rng = np.random.default_rng(seed)
    rest = np.setdiff1d(np.arange(ns), base)
    out["random"] = np.r_[base, rng.choice(rest, E, replace=False)]
    # temporal neighbours: sessions adjacent (in W's temporal part) to base, by relevance
    Wt = m.W.tocsr()
    nb = np.unique(np.concatenate([Wt.indices[Wt.indptr[s]:Wt.indptr[s + 1]] for s in base]))
    nb = np.setdiff1d(nb, base)
    out["linked_by_relevance"] = np.r_[base, nb[np.argsort(-mx[nb])][:E]] if len(nb) else out["match"]
    return out
