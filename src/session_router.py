"""Two-level graphon map + a learned session router.

Level 1 (fine):   sessions as nodes. W[s, t] = number of turn links (entity, kNN) between sessions,
                  plus 1 for consecutive sessions of the same conversation. Row-normalised W is the
                  finest step-function graphon; one step of it spreads query evidence to linked sessions.
Level 2 (coarse): NMF on W groups sessions into K_s neighbourhoods; B = DCSBM block map between groups.

Router: logistic regression on (question, session) features, label = session holds evidence.
  base features     max / top-3 mean relevance in the session, number of top-50 matches, size
  graphon features  prop  = one graphon step of session evidence through W   (fine level)
                    group = query's group posterior pushed through B           (coarse level)
Trained on merged LongMemEval haystacks only; applied unchanged to LoCoMo.
"""
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import NMF

from graphon_map import block_matrix

BASE = ["max_rel", "top3_rel", "n_top50", "log_size"]
GRAPHON = ["prop", "prop_max", "group"]


def zs(v):
    return (v - v.mean()) / (v.std() + 1e-9)


class SessionMap:
    def __init__(self, h, conv_of_session=None, seed=0, informative=False):
        nt, ns = h.n_turns, h.n_sess
        H = sp.csr_matrix((np.ones(nt), (np.arange(nt), h.sess_codes)), shape=(nt, ns))
        if informative:
            # Only links that carry information: shared entities weighted by session-level IDF,
            # plus mutual kNN turn pairs (both are in each other's top-k).
            from collections import defaultdict
            ent_sess = defaultdict(set)
            for i, es in enumerate(h.ents):
                for e in es:
                    if e in h.rare_ents:
                        ent_sess[e].add(h.sess_codes[i])
            r, c, w = [], [], []
            for e, ss in ent_sess.items():
                if len(ss) < 2:
                    continue
                idf = np.log(ns / len(ss))
                ss = list(ss)
                for a in ss:
                    for b in ss:
                        if a != b:
                            r.append(a); c.append(b); w.append(idf)
            Went = sp.csr_matrix((w, (r, c)), shape=(ns, ns))
            K = h.A["knn"][:nt, :nt]
            mutual = K.multiply(K.T)  # symmetric adjacency already; keep pairs where both chose each other
            nn = h.knn_idx
            D = sp.csr_matrix((np.ones(nn.size), (np.repeat(np.arange(nt), nn.shape[1]), nn.ravel())), shape=(nt, nt))
            A = D.multiply(D.T).sign().tocsr()          # mutual kNN pairs
            W = (Went + H.T @ A @ H).tolil()
        else:
            A = h.adjacency(("ent", "knn"))[:nt, :nt]
            W = (H.T @ A @ H).tolil()
        W.setdiag(0)
        W = W.tocsr()
        # temporal: consecutive sessions in the same conversation (order of first appearance)
        first = pd.Series(np.arange(nt)).groupby(h.sess_codes).min().sort_values()
        order = first.index.to_numpy()
        conv = np.array([s.rsplit("/", 1)[0] for s in pd.Series(h.sid).groupby(h.sess_codes).first().reindex(order)])
        rows, cols = [], []
        for a, b, ca, cb in zip(order[:-1], order[1:], conv[:-1], conv[1:]):
            if ca == cb:
                rows += [a, b]; cols += [b, a]
        W = W + sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(ns, ns))
        self.W = W
        deg = np.asarray(W.sum(1)).ravel()
        self.Wn = sp.diags(1 / np.maximum(deg, 1e-9)) @ W
        Ks = int(np.clip(round(ns / 10), 4, 60))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            Wl = W.copy(); Wl.data = np.log1p(Wl.data)
            self.groups = NMF(Ks, init="nndsvda", max_iter=400, random_state=seed).fit_transform(Wl).argmax(1)
        self.B = block_matrix(W, self.groups)
        self.Bn = self.B / np.maximum(self.B.sum(1, keepdims=True), 1e-12)
        self.size = np.bincount(h.sess_codes, minlength=ns)
        self.codes = h.sess_codes
        self.rank_feats = False

    def features(self, rel, tau=0.1, n_match=50):
        ns, codes = len(self.size), self.codes
        mx = np.full(ns, -np.inf); np.maximum.at(mx, codes, rel)
        o = np.lexsort((-rel, codes))                       # by session, then relevance desc
        rank_in = np.empty(len(rel), int); first = np.r_[0, np.flatnonzero(np.diff(codes[o])) + 1]
        rank_in[o] = np.arange(len(o)) - np.repeat(first, np.diff(np.r_[first, len(o)]))
        keep = rank_in < 3
        top3 = np.bincount(codes[keep], weights=rel[keep], minlength=ns) / np.maximum(np.bincount(codes[keep], minlength=ns), 1)
        top = np.argsort(-rel)[:n_match]
        ntop = np.bincount(codes[top], minlength=ns)
        prop = self.Wn @ mx
        # max over linked sessions
        Wc = self.W.tocsr()
        rows = np.repeat(np.arange(ns), np.diff(Wc.indptr))
        prop_max = np.full(ns, mx.min()); np.maximum.at(prop_max, rows, mx[Wc.indices])
        K = self.B.shape[0]
        gm = np.full(K, -np.inf); np.maximum.at(gm, self.groups[codes[top]], rel[top])
        pi = np.exp((gm - gm.max()) / tau); pi[~np.isfinite(gm)] = 0; pi /= pi.sum()
        pi2 = pi + self.Bn.T @ pi
        df = pd.DataFrame({"max_rel": zs(mx), "top3_rel": zs(top3), "n_top50": ntop, "log_size": np.log(self.size),
                           "prop": zs(prop), "prop_max": zs(prop_max), "group": pi2[self.groups] / pi2.max()})
        if self.rank_feats:   # percentile ranks within the haystack: same scale on any dataset
            df = df.rank(pct=True)
        return df
