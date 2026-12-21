"""Dataset-agnostic features for the zero-shot setup: train on LongMemEval, test on LoCoMo.

Changes from features.py:
- Scores whose scale depends on the corpus (BM25, PPR, degree, block similarity) are z-scored within
  each question's candidate pool, so a model trained on one corpus can read them on another.
- Entity overlap counts only entities that are rare in that conversation (drops speaker names, which
  LoCoMo questions mention and LongMemEval questions never do).
- Dropped as LoCoMo annotation quirks or not transferable: turn length, photo flag, position in
  session / conversation, speaker-named-in-question, MiniLM and spaCy cosines (redundant).
- Every text is encoded with BGE-small truncated to 128 tokens (LoCoMo turns are shorter than that).
"""
from collections import Counter

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from scipy.sparse.csgraph import shortest_path

from corpus import load
from embed import CACHE, st_vectors, tokenize
from features import q_entities, rank_of
from graph import ConvGraph, entities, ppr
from graphon import block_density, nmf_blocks

GROUPS = {
    "lexical": ["bm25_z", "bm25_rank", "ent_overlap"],
    "dense": ["bge", "bge_z", "bge_rank", "sess_max_bge_z"],
    "graph": ["ppr_z", "ppr_rank", "hop", "degree_z", "seed_nbrs"],
    "graphon": ["route", "q_block_sim_z", "same_block_top", "block_frac"],
}
FEATURES = [f for g in GROUPS.values() for f in g]


def z(v):
    return (v - v.mean()) / (v.std() + 1e-9)


def build(name, top_n=30, n_seeds=5, K=12, k_nn=5):
    f = CACHE / f"tfeat_{name}_top{top_n}_K{K}.parquet"
    if f.exists():
        return pd.read_parquet(f)
    turns, sessions, qa = load(name)
    T = st_vectors(turns.text.tolist(), f"{name}_turns128", "bge", max_len=128)
    Q = st_vectors(qa.question.tolist(), f"{name}_questions128", "bge", query=True, max_len=128)
    t_ents = entities(turns, f"{name}_entities", max_chars=400)
    qents = q_entities(qa.question.tolist()) if name == "locomo" else _q_ents(qa, name)
    rows = []
    for conv, qg in qa.groupby("conv"):
        g = ConvGraph(conv, turns, sessions, T, t_ents, k=k_nn)
        nt, idx = g.n_turns, g.turn_rows
        tids = np.array(g.node_id[:nt])
        tt = turns.loc[idx]
        A = g.A_all.toarray()
        D = shortest_path(g.A_all, unweighted=True)[:nt, :nt]
        degree = A[:nt].sum(1)
        labels, _ = nmf_blocks(A, K)
        P, sizes = block_density(A, labels, K)
        tl = labels[:nt]
        cents = np.stack([T[idx][tl == b].mean(0) if (tl == b).any() else np.zeros(T.shape[1]) for b in range(K)])
        cents /= np.linalg.norm(cents, axis=1, keepdims=True) + 1e-9
        sess_codes = pd.factorize(tt.sid)[0]
        n_sess = sess_codes.max() + 1
        bm = BM25Okapi([tokenize(t) for t in tt.text])
        df_ent = Counter(e for r in idx for e in t_ents[r])
        rare = {e for e, c in df_ent.items() if c <= 0.05 * nt}
        for qi, q in qg.iterrows():
            s_bm = bm.get_scores(tokenize(q.question))
            s_bge = T[idx] @ Q[qi]
            r_bm, r_bge = rank_of(s_bm), rank_of(s_bge)
            fused = 1 / (60 + r_bm) + 1 / (60 + r_bge)
            seeds = np.argsort(-fused)[:n_seeds]
            sv = np.zeros(g.n); sv[seeds] = fused[seeds]
            s_ppr = np.log(ppr(g.A_all, sv)[:nt] + 1e-12)
            r_ppr = rank_of(s_ppr)
            qsim = cents @ Q[qi]
            w = np.exp(qsim / 0.05); w /= w.sum()
            seed_mass = np.bincount(tl[seeds], minlength=K) / n_seeds
            route = (0.5 * w + 0.5 * seed_mass) @ P
            route = route / (route.max() + 1e-12)
            sess_max = np.full(n_sess, -1.0); np.maximum.at(sess_max, sess_codes, s_bge)
            cand = np.unique(np.r_[np.argsort(-s_bm)[:top_n], np.argsort(-s_bge)[:top_n], np.argsort(-s_ppr)[:top_n]])
            ev, qe = set(q.evidence), qents[qi] & rare
            c = cand
            rows.append(pd.DataFrame({
                "qid": q.qid, "conv": conv, "cat": q.cat_name, "tid": tids[c],
                "label": [int(t in ev) for t in tids[c]],
                "bm25_z": z(s_bm[c]), "bm25_rank": np.log1p(r_bm[c]),
                "ent_overlap": [len(qe & t_ents[idx[i]]) for i in c],
                "bge": s_bge[c], "bge_z": z(s_bge[c]), "bge_rank": np.log1p(r_bge[c]),
                "sess_max_bge_z": z(sess_max[sess_codes[c]]),
                "ppr_z": z(s_ppr[c]), "ppr_rank": np.log1p(r_ppr[c]),
                "hop": np.minimum(D[np.ix_(c, seeds)].min(1), 6), "degree_z": z(degree[c]),
                "seed_nbrs": A[np.ix_(c, seeds)].sum(1),
                "route": route[tl[c]], "q_block_sim_z": z(qsim[tl[c]]),
                "same_block_top": (tl[c] == tl[seeds[0]]).astype(float), "block_frac": sizes[tl[c]] / g.n,
                "fused": fused[c], "bm25_raw": s_bm[c], "bge_raw": s_bge[c],
            }))
    out = pd.concat(rows, ignore_index=True)
    out.to_parquet(f)
    return out


def _q_ents(qa, name):
    import pickle
    f = CACHE / f"{name}_q_entities.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    import spacy
    nlp = spacy.load("en_core_web_sm")
    out = []
    for doc in nlp.pipe(qa.question.tolist()):
        s = {e.text.lower() for e in doc.ents if e.label_ not in ("CARDINAL", "ORDINAL", "PERCENT", "QUANTITY")}
        s |= {t.lemma_.lower() for t in doc if t.pos_ == "PROPN"}
        out.append(s)
    f.write_bytes(pickle.dumps(out))
    return out


if __name__ == "__main__":
    import sys
    for name in sys.argv[1:] or ["locomo", "lme"]:
        d = build(name)
        print(name, d.shape, "positives", d.label.sum(), "questions", d.qid.nunique(), flush=True)
