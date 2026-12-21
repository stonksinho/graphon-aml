"""MuSiQue (answerable dev, 2,417 questions) over ONE shared pool of 21,100 passages.

Ground truth: gold supporting passages (2-4 per question) and gold answers with aliases.
Retrieval arms:
  bm25, dense (BGE-small), fused (z-scored sum)            flat baselines
  ppr_ent      personalised PageRank on the passage entity graph from the top-5 fused seeds, mixed with fused
               (HippoRAG-style; tests whether *link* structure finds the second hop)
  graphon_ent  fused + one step of the graphon block map of the entity graph (blocks by NMF)
Index study (cost vs recall), as in the LongMemEval huge-memory experiment:
  partitions graphon_link (NMF entity graph), graphon_content (NMF kNN graph), kmeans, random; K = sqrt(n).
Metrics: recall@k of gold passages, all-gold@k (every hop found).
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from rank_bm25 import BM25Okapi
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import NMF

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from embed import st_vectors, tokenize  # noqa: E402
from graph import entities  # noqa: E402
from graphon_map import block_matrix  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "data" / "musique"
RES = ROOT / "results" / "musique"
RES.mkdir(parents=True, exist_ok=True)
KS = (2, 5, 10, 20)


def zs(v):
    return (v - v.mean()) / (v.std() + 1e-9)


def load():
    corpus = pd.DataFrame(json.load(open(D / "corpus.json")))
    qs = json.load(open(D / "questions.json"))
    corpus["full"] = corpus.title + ". " + corpus.text
    return corpus, qs


def entity_graph(corpus, max_df=0.002):
    ents = entities(corpus.rename(columns={"full": "text_"}).assign(text=corpus.full), name="musique_ents")
    ents = [e | {t.lower()} for e, t in zip(ents, corpus.title)]
    from collections import defaultdict
    inv = defaultdict(list)
    for i, es in enumerate(ents):
        for e in es:
            inv[e].append(i)
    n = len(corpus); cap = max(3, int(max_df * n))
    r, c = [], []
    for e, ps in inv.items():
        if 2 <= len(ps) <= cap:
            w = np.log(n / len(ps))
            for a in ps:
                for b in ps:
                    if a != b:
                        r.append(a); c.append(b)
    A = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
    A.data = np.log1p(A.data)
    return A, ents


def knn_graph(X, k=10):
    n = len(X); r, c, w = [], [], []
    for s in range(0, n, 2048):
        S = X[s:s + 2048] @ X.T
        S[np.arange(S.shape[0]), np.arange(s, s + S.shape[0])] = -1
        nb = np.argpartition(-S, k, axis=1)[:, :k]
        r.append(np.repeat(np.arange(s, s + S.shape[0]), k)); c.append(nb.ravel())
        w.append(np.clip(np.take_along_axis(S, nb, 1).ravel(), 0, None))
    W = sp.csr_matrix((np.concatenate(w), (np.concatenate(r), np.concatenate(c))), shape=(n, n))
    return W.maximum(W.T)


def nmf_labels(W, K):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return NMF(K, init="nndsvda", max_iter=200, random_state=0).fit_transform(W).argmax(1)


def ppr(P, seeds, alpha=0.5, iters=20):
    v = np.zeros(P.shape[0]); v[seeds] = 1 / len(seeds); x = v.copy()
    for _ in range(iters):
        x = alpha * v + (1 - alpha) * (P.T @ x)
    return x


def main():
    corpus, qs = load()
    n = len(corpus)
    X = st_vectors(corpus.full.tolist(), "musique_passages", max_len=256)
    Q = st_vectors([q["question"] for q in qs], "musique_questions", query=True)
    bm = BM25Okapi([tokenize(t) for t in corpus.full])
    A, ents = entity_graph(corpus)
    deg = np.asarray(A.sum(1)).ravel()
    P = sp.diags(1 / np.maximum(deg, 1e-9)) @ A
    print("entity graph edges", A.nnz, "isolated", int((deg == 0).sum()), flush=True)
    K = int(round(np.sqrt(n)))
    Wc = knn_graph(X)
    parts = {"graphon_link": nmf_labels(A, K), "graphon_content": nmf_labels(Wc, K),
             "kmeans": MiniBatchKMeans(K, random_state=0, n_init=3, batch_size=4096).fit_predict(X),
             "random": np.random.default_rng(0).integers(0, K, n)}
    B = block_matrix(A, parts["graphon_link"]); Bn = B / np.maximum(B.sum(1, keepdims=True), 1e-12)
    lab = parts["graphon_link"]
    # block summaries for the index study
    summ = {}
    for name, l in parts.items():
        M = sp.csr_matrix((np.ones(n), (l, np.arange(n))), shape=(K, n))
        cen = np.asarray(M @ X); cen /= np.linalg.norm(cen, axis=1, keepdims=True) + 1e-9
        docs = [[] for _ in range(K)]
        for i, t in enumerate(corpus.full):
            docs[l[i]].extend(tokenize(t))
        summ[name] = (l, cen, BM25Okapi([d if d else ["_"] for d in docs]))
    rows, idx_rows, runs = [], [], {}
    for qi, q in enumerate(qs):
        gold = np.array(q["gold"])
        b = zs(bm.get_scores(tokenize(q["question"]))); d = zs(X @ Q[qi]); f = 0.5 * b + 0.5 * d
        top = np.argsort(-f)[:200]
        p = ppr(P, top[:5]); ppr_s = f + 1.0 * zs(np.log(p + 1e-12)) * (p > 0)
        pi = np.zeros(K)
        for j in top[:20]:
            pi[lab[j]] = max(pi[lab[j]], np.exp(f[j]))
        pi /= pi.sum(); pi2 = pi + Bn.T @ pi
        g_s = f + 0.5 * zs(pi2[lab])
        scores = {"bm25": b, "dense": d, "fused": f, "ppr_ent": ppr_s, "graphon_ent": g_s}
        for arm, s in scores.items():
            rk = np.argsort(-s)[:20]
            runs.setdefault(arm, {})[q["id"]] = rk.tolist()
            r = {"id": q["id"], "hops": q["hops"], "arm": arm}
            for k in KS:
                r[f"recall@{k}"] = np.isin(gold, rk[:k]).mean(); r[f"all@{k}"] = float(np.isin(gold, rk[:k]).all())
            rows.append(r)
        for name, (l, cen, bmb) in summ.items():
            order = np.argsort(-(0.5 * zs(bmb.get_scores(tokenize(q["question"]))) + 0.5 * zs(cen @ Q[qi])))
            for r_ in (1, 2, 4, 8, 16, 32):
                mask = np.isin(l, order[:r_]); cand = np.flatnonzero(mask)
                rk = cand[np.argsort(-f[cand])[:10]]
                idx_rows.append({"id": q["id"], "index": name, "probes": r_, "frac": mask.mean(),
                                 "recall@10": np.isin(gold, rk).mean()})
        if qi % 500 == 0:
            print(qi, flush=True)
    df = pd.DataFrame(rows); df.to_csv(RES / "retrieval.csv", index=False)
    json.dump(runs, open(RES / "runs_top20.json", "w"))
    ix = pd.DataFrame(idx_rows); ix.to_csv(RES / "index.csv", index=False)
    print(df.groupby("arm")[[f"recall@{k}" for k in KS] + ["all@10"]].mean().round(3).to_string())
    print(df.groupby(["hops", "arm"])["recall@10"].mean().unstack().round(3).to_string())
    print(ix.groupby(["index", "probes"])[["frac", "recall@10"]].mean().round(3).unstack("index").to_string())


if __name__ == "__main__":
    main()
