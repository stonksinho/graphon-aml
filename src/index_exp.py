"""The graphon as an index for huge memories (IVF-style two-stage search).

Stage 1 scores only K block summaries (centroid embedding + BM25 over the block's concatenated text) and
probes the top-r blocks. Stage 2 runs full relevance (BM25 + BGE) only inside the probed blocks.
Cost = share of the memory scored in stage 2. Metric = evidence found in the first 50 turns read.

Blockings (K = sqrt(#turns) for all):
  graphon        NMF on the session link graph (informative links), blocks = groups of whole sessions
  sess_kmeans    k-means on session centroid embeddings (groups of whole sessions, by content)
  turn_kmeans    k-means on turn embeddings (standard IVF index)
  random_sess    random groups of whole sessions (control)
Routing: "plain" = block score; "+B" = add one step of the block map B (the graphon operator) to the
block posterior, so blocks strongly linked to the best-matching ones are probed too.
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from rank_bm25 import BM25Okapi
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import NMF

from embed import tokenize
from graphon_map import block_matrix
from haystack import Haystack
from lme_haystack import lme_pool
from session_router import SessionMap

RES = Path(__file__).resolve().parents[1] / "results" / "index"
RES.mkdir(parents=True, exist_ok=True)
PROBES = (1, 2, 4, 8, 16, 32, 64)


def zs(v):
    return (v - v.mean()) / (v.std() + 1e-9)


def session_level(h, m, K, seed=0):
    ns = h.n_sess
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Wl = m.W.copy(); Wl.data = np.log1p(Wl.data)
        g_graphon = NMF(K, init="nndsvda", max_iter=200, random_state=seed).fit_transform(Wl).argmax(1)
    Hs = sp.csr_matrix((np.ones(h.n_turns), (h.sess_codes, np.arange(h.n_turns))), shape=(ns, h.n_turns))
    C = np.asarray(Hs @ h.X) / np.maximum(np.asarray(Hs.sum(1)), 1)
    C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-9
    g_skm = MiniBatchKMeans(K, random_state=seed, n_init=3, batch_size=4096).fit_predict(C)
    g_rand = np.random.default_rng(seed).integers(0, K, ns)
    return {"graphon": g_graphon[h.sess_codes], "sess_kmeans": g_skm[h.sess_codes],
            "random_sess": g_rand[h.sess_codes],
            "turn_kmeans": MiniBatchKMeans(K, random_state=seed, n_init=3, batch_size=4096).fit_predict(h.X)}


class BlockIndex:
    def __init__(self, h, labels, A_tt):
        K = labels.max() + 1
        self.labels, self.K = labels, K
        M = sp.csr_matrix((np.ones(len(labels)), (labels, np.arange(len(labels)))), shape=(K, len(labels)))
        cen = np.asarray(M @ h.X); cen /= np.linalg.norm(cen, axis=1, keepdims=True) + 1e-9
        self.cen = cen
        docs = [[] for _ in range(K)]
        for i, t in enumerate(h.text):
            docs[labels[i]].extend(tokenize(t))
        self.bm = BM25Okapi([d if d else ["_"] for d in docs])
        B = block_matrix(A_tt, labels)
        self.Bn = B / np.maximum(B.sum(1, keepdims=True), 1e-12)
        self.size = np.bincount(labels, minlength=K)

    def route(self, question, qvec, expand, tau=0.1, lam=1.0):
        s = 0.5 * zs(self.bm.get_scores(tokenize(question))) + 0.5 * zs(self.cen @ qvec)
        if not expand:
            return np.argsort(-s)
        p = np.exp((s - s.max()) / (tau * (s.std() + 1e-9))); p /= p.sum()
        return np.argsort(-(p + lam * (self.Bn.T @ p)))


def main(sizes):
    rows = []
    for G in sizes:
        turns, qa, T, Q, ents = lme_pool(G)
        for g in sorted(turns.conv.unique()):
            t0 = time.time()
            h = Haystack(turns, T, ents, [g])
            m = SessionMap(h, informative=True)
            K = int(round(np.sqrt(h.n_turns)))
            A_tt = h.adjacency(("next", "ent", "knn"))[: h.n_turns, : h.n_turns]
            idxs = {name: BlockIndex(h, lab, A_tt) for name, lab in session_level(h, m, K).items()}
            bm = BM25Okapi([tokenize(t) for t in h.text])
            tid = {t: i for i, t in enumerate(h.tid)}
            build = time.time() - t0
            for qi, q in qa[qa.conv == g].iterrows():
                ev = np.array([tid[e] for e in q.evidence])
                rel = 0.5 * zs(bm.get_scores(tokenize(q.question))) + 0.5 * zs(h.X @ Q[qi])
                flat = np.argsort(-rel)[:50]
                rows.append({"G": G, "n_turns": h.n_turns, "K": K, "qid": q.qid, "cat": q.cat_name, "index": "exhaustive",
                             "routing": "-", "probes": 0, "frac_scored": 1.0, "cov@50": np.isin(ev, flat).mean()})
                for name, ix in idxs.items():
                    for expand in (False, True):
                        order = ix.route(q.question, Q[qi], expand)
                        for r in PROBES:
                            if r > ix.K:
                                continue
                            mask = np.isin(ix.labels, order[:r])
                            cand = np.flatnonzero(mask)
                            top = cand[np.argsort(-rel[cand])[:50]]
                            rows.append({"G": G, "n_turns": h.n_turns, "K": K, "qid": q.qid, "cat": q.cat_name,
                                         "index": name, "routing": "+B" if expand else "plain", "probes": r,
                                         "frac_scored": mask.mean(), "cov@50": np.isin(ev, top).mean()})
            print(f"G={G} {g}: {h.n_turns} turns, {h.n_sess} sessions, K={K}, build {build:.0f}s, total {time.time()-t0:.0f}s", flush=True)
            pd.DataFrame(rows).to_csv(RES / "per_question.csv", index=False)
    df = pd.DataFrame(rows)
    tab = df.groupby(["G", "index", "routing", "probes"])[["frac_scored", "cov@50"]].mean().round(3)
    tab.to_csv(RES / "summary.csv")
    print(tab.to_string())


if __name__ == "__main__":
    main(tuple(int(x) for x in sys.argv[1:]) or (10, 40, 160, 320))
