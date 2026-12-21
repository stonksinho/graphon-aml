"""Budgeted candidate generation over a haystack graph, with and without graphon steering.

Every arm returns an ordered list of turns visited; "coverage@N" is the share of a question's
evidence turns among the first N. All parameters below are fixed a priori (not tuned on LoCoMo);
tuning happens on LongMemEval.

Arms
  flat        top-N by relevance (BM25 + BGE), no graph                      (A0)
  graph       best-first traversal from seeds, priority = relevance only     (A1)
  steer:<b>   best-first, priority = a*rel + (1-a)*block score + beta*link(z_i, z_j), blocks from <b>  (A2-A6)
  route:<b>   pick top-r blocks by block score, then flat order inside them   (EverMemOS-style routing)
Block score: soft "where the matches are" distribution over blocks from the top seeds, pushed one
step through the row-normalised block map (a discrete graphon operator step).
"""
import heapq

import numpy as np
from rank_bm25 import BM25Okapi

from embed import tokenize

DEFAULTS = dict(n_seeds=10, n_match=50, alpha=0.6, beta=0.1, lam=1.0, tau=0.1, r=3)


def zs(v):
    return (v - v.mean()) / (v.std() + 1e-9)


class Searcher:
    def __init__(self, h, A_trav):
        self.h = h
        self.bm = BM25Okapi([tokenize(t) for t in h.text])
        A = A_trav.tocsr()
        self.nbrs = [A.indices[A.indptr[i]:A.indptr[i + 1]] for i in range(h.n)]

    def relevance(self, question, qvec):
        rel = 0.5 * zs(self.bm.get_scores(tokenize(question))) + 0.5 * zs(self.h.X @ qvec)
        return 1 / (1 + np.exp(-rel))          # squash to (0, 1) to mix with block scores

    def block_score(self, rel, labels, B, p, gold_blocks=None):
        K = B.shape[0]
        if gold_blocks is not None:                       # oracle routing
            bs = np.zeros(K); bs[list(gold_blocks)] = 1.0
            return bs
        top = np.argsort(-rel)[: p["n_match"]]
        m = np.full(K, -np.inf)
        np.maximum.at(m, labels[top], rel[top])
        pi = np.exp((m - m.max()) / p["tau"]); pi[~np.isfinite(m)] = 0; pi /= pi.sum()
        Bn = B / np.maximum(B.sum(1, keepdims=True), 1e-12)
        pi2 = pi + p["lam"] * (Bn.T @ pi)
        return pi2 / pi2.max()

    def flat(self, rel, N):
        return np.argsort(-rel)[:N]

    def route(self, rel, labels, bs, N, r):
        chosen = np.isin(labels, np.argsort(-bs)[:r])
        order = np.argsort(-rel)
        return np.r_[order[chosen[order]], order[~chosen[order]]][:N]

    def best_first(self, rel, N, p, labels=None, bs=None, link=None):
        h, nt = self.h, self.h.n_turns
        sess_rel = np.zeros(h.n_sess); np.maximum.at(sess_rel, h.sess_codes, rel)

        def prio(j, i):
            if j >= nt:
                return sess_rel[j - nt]
            if labels is None:
                return rel[j]
            s = p["alpha"] * rel[j] + (1 - p["alpha"]) * bs[labels[j]]
            if link is not None and i is not None and i < nt:
                s += p["beta"] * link[labels[i], labels[j]]
            return s

        seeds = np.argsort(-rel)[: p["n_seeds"]]
        heap = [(-prio(s, None), int(s)) for s in seeds]
        heapq.heapify(heap)
        seen = set(int(s) for s in seeds)
        out = []
        while heap and len(out) < N:
            _, i = heapq.heappop(heap)
            if i < nt:
                out.append(i)
            for j in self.nbrs[i]:
                j = int(j)
                if j not in seen:
                    seen.add(j)
                    heapq.heappush(heap, (-prio(j, i), j))
        if len(out) < N:                                   # graph exhausted: fill flat
            rest = [j for j in np.argsort(-rel) if j not in set(out)]
            out += rest[: N - len(out)]
        return np.array(out)
