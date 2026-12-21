"""Ablation of the graphon index: which graph should the graphon be estimated on?

graphon_link     NMF on the session link graph (entities, mutual kNN turns, temporal) -- as in index_exp.py
graphon_content  NMF on a session-level content graph: each session linked to its 10 nearest sessions
                 (cosine of centroid embeddings, weight = similarity), i.e. the graphon of a similarity graph
graphon_mix      NMF on the sum of both (each scaled to unit mean weight)
sess_kmeans      reference
Same IVF protocol and metric as index_exp.py; plain routing only.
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
from haystack import Haystack
from index_exp import PROBES, BlockIndex, zs
from lme_haystack import lme_pool
from session_router import SessionMap

RES = Path(__file__).resolve().parents[1] / "results" / "index"


def nmf_labels(W, K, seed=0):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Wl = W.copy(); Wl.data = np.log1p(Wl.data)
        return NMF(K, init="nndsvda", max_iter=200, random_state=seed).fit_transform(Wl).argmax(1)


def blockings(h, m, K, seed=0):
    ns = h.n_sess
    Hs = sp.csr_matrix((np.ones(h.n_turns), (h.sess_codes, np.arange(h.n_turns))), shape=(ns, h.n_turns))
    C = np.asarray(Hs @ h.X) / np.maximum(np.asarray(Hs.sum(1)), 1)
    C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-9
    k = 10
    r, c, w = [], [], []
    for s in range(0, ns, 2048):
        S = C[s:s + 2048] @ C.T
        for i in range(S.shape[0]):
            S[i, s + i] = -1
        nb = np.argpartition(-S, k, axis=1)[:, :k]
        r.append(np.repeat(np.arange(s, s + S.shape[0]), k)); c.append(nb.ravel())
        w.append(np.clip(np.take_along_axis(S, nb, 1).ravel(), 0, None))
    Wc = sp.csr_matrix((np.concatenate(w), (np.concatenate(r), np.concatenate(c))), shape=(ns, ns))
    Wc = Wc.maximum(Wc.T)
    Wl = m.W.copy().astype(float)
    Wmix = Wc / Wc.data.mean() + Wl / Wl.data.mean()
    lab = {"graphon_link": nmf_labels(Wl, K, seed), "graphon_content": nmf_labels(Wc, K, seed),
           "graphon_mix": nmf_labels(Wmix.tocsr(), K, seed),
           "sess_kmeans": MiniBatchKMeans(K, random_state=seed, n_init=3, batch_size=4096).fit_predict(C)}
    return {n: v[h.sess_codes] for n, v in lab.items()}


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
            idxs = {n: BlockIndex(h, lab, A_tt) for n, lab in blockings(h, m, K).items()}
            bm = BM25Okapi([tokenize(t) for t in h.text])
            tid = {t: i for i, t in enumerate(h.tid)}
            for qi, q in qa[qa.conv == g].iterrows():
                ev = np.array([tid[e] for e in q.evidence])
                rel = 0.5 * zs(bm.get_scores(tokenize(q.question))) + 0.5 * zs(h.X @ Q[qi])
                for name, ix in idxs.items():
                    order = ix.route(q.question, Q[qi], False)
                    for r in PROBES:
                        mask = np.isin(ix.labels, order[:r])
                        cand = np.flatnonzero(mask)
                        top = cand[np.argsort(-rel[cand])[:50]]
                        rows.append({"G": G, "n_turns": h.n_turns, "qid": q.qid, "index": name, "probes": r,
                                     "frac_scored": mask.mean(), "cov@50": np.isin(ev, top).mean(),
                                     "max_block_share": ix.size.max() / h.n_turns})
            print(f"G={G} {g}: {h.n_turns} turns {time.time()-t0:.0f}s", flush=True)
            pd.DataFrame(rows).to_csv(RES / "variant_per_question.csv", index=False)
    df = pd.DataFrame(rows)
    print(df.groupby(["G", "index", "probes"])[["frac_scored", "cov@50"]].mean().round(3).to_string())


if __name__ == "__main__":
    main(tuple(int(x) for x in sys.argv[1:]) or (10, 40))
