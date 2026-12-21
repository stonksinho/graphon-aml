"""Candidate generation + per-(question, turn) features for the evidence ranker.

Candidates: union of the top-N turns by BM25, BGE cosine and graph PPR (seeded by BM25+BGE fusion).
Label: 1 if the turn is an evidence turn for the question.
Feature groups (so ablations can drop a group):
  lexical   BM25 score / rank, question-turn entity overlap, speaker named in question
  dense     BGE, MiniLM, spaCy cosine, BGE rank, best BGE cosine in the turn's session
  graph     PPR score, hop distance to nearest seed, degree, number of seed neighbours
  graphon   block-routing score from the fitted block matrix, query-block similarity,
            same block as top seed, block size
  meta      turn length, has photo, relative position in session / conversation
"""
import pickle
import re

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from scipy.sparse.csgraph import shortest_path

from embed import CACHE, spacy_vectors, st_vectors, tokenize
from graph import build_all, entities, ppr
from graphon import block_density, nmf_blocks

GROUPS = {
    "lexical": ["bm25", "bm25_rank", "ent_overlap", "speaker_in_q"],
    "dense": ["bge", "minilm", "spacy", "bge_rank", "sess_max_bge"],
    "graph": ["ppr", "ppr_rank", "hop", "degree", "seed_nbrs"],
    "graphon": ["route", "q_block_sim", "same_block_top", "block_size"],
    "meta": ["length", "photo", "pos_in_sess", "sess_frac"],
}
FEATURES = [f for g in GROUPS.values() for f in g]


def q_entities(questions):
    f = CACHE / "q_entities.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    import spacy
    nlp = spacy.load("en_core_web_sm")
    out = []
    for doc in nlp.pipe(questions, batch_size=256):
        s = {e.text.lower() for e in doc.ents if e.label_ not in ("CARDINAL", "ORDINAL", "PERCENT", "QUANTITY")}
        s |= {t.lemma_.lower() for t in doc if t.pos_ == "PROPN"}
        out.append(s)
    f.write_bytes(pickle.dumps(out))
    return out


def rank_of(s):
    return np.argsort(np.argsort(-s))


def build(top_n=30, n_seeds=5, K=12):
    f = CACHE / f"features_top{top_n}_K{K}.parquet"
    if f.exists():
        return pd.read_parquet(f)
    turns, sessions, qa, graphs = build_all()
    T = {m: st_vectors(turns.text.tolist(), "turns", m) for m in ("bge", "minilm")}
    Q = {m: st_vectors(qa.question.tolist(), "questions", m, query=True) for m in ("bge", "minilm")}
    T_sp, Q_sp = spacy_vectors(turns.text.tolist(), "turns"), spacy_vectors(qa.question.tolist(), "questions")
    t_ents, qents = entities(turns), q_entities(qa.question.tolist())
    rows = []
    for conv, qg in qa.groupby("conv"):
        g = graphs[conv]
        nt, idx = g.n_turns, g.turn_rows
        tids = np.array(g.node_id[:nt])
        tt = turns.loc[idx]
        A = g.A_all.toarray()
        D = shortest_path(g.A_all, unweighted=True)[:nt, :nt]
        degree = A[:nt].sum(1)
        labels, _ = nmf_blocks(A, K)
        P, sizes = block_density(A, labels, K)
        tl = labels[:nt]
        centroids = np.stack([T["bge"][idx][tl == b].mean(0) if (tl == b).any() else np.zeros(T["bge"].shape[1])
                              for b in range(K)])
        centroids /= np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-9
        sess_codes = pd.factorize(tt.sid)[0]
        n_sess = sess_codes.max() + 1
        bm = BM25Okapi([tokenize(t) for t in tt.text])
        speakers = {s.lower() for s in tt.speaker.unique()}
        length = np.array([len(tokenize(t)) for t in tt.text], float)
        photo = tt.text.str.contains(r"\[shares a photo").to_numpy().astype(float)
        sess_len = tt.groupby("sid").pos.transform("max").to_numpy() + 1
        pos_in_sess = tt.pos.to_numpy() / sess_len
        sess_frac = sess_codes / max(n_sess - 1, 1)
        for qi, q in qg.iterrows():
            s_bm = bm.get_scores(tokenize(q.question))
            s_bge = T["bge"][idx] @ Q["bge"][qi]
            s_ml = T["minilm"][idx] @ Q["minilm"][qi]
            s_sp = T_sp[idx] @ Q_sp[qi]
            r_bm, r_bge = rank_of(s_bm), rank_of(s_bge)
            fused = 1 / (60 + r_bm) + 1 / (60 + r_bge)
            seeds = np.argsort(-fused)[:n_seeds]
            sv = np.zeros(g.n); sv[seeds] = fused[seeds]
            s_ppr = ppr(g.A_all, sv)[:nt]
            r_ppr = rank_of(s_ppr)
            # Graphon routing: query's soft distribution over blocks (via block centroids), pushed
            # through the block-density matrix P, then read off at each candidate's block.
            qsim = centroids @ Q["bge"][qi]
            w = np.exp(qsim / 0.05); w /= w.sum()
            seed_block_mass = np.bincount(tl[seeds], minlength=K) / n_seeds
            route = (0.5 * w + 0.5 * seed_block_mass) @ P          # K-vector
            route = route / (route.max() + 1e-12)
            sess_max = np.zeros(n_sess); np.maximum.at(sess_max, sess_codes, s_bge)
            cand = np.unique(np.r_[np.argsort(-s_bm)[:top_n], np.argsort(-s_bge)[:top_n], np.argsort(-s_ppr)[:top_n]])
            ev = set(q.evidence)
            qe = qents[qi]
            q_low = q.question.lower()
            sp_in_q = float(any(sp in q_low for sp in speakers))
            for c in cand:
                rows.append({
                    "qid": q.qid, "conv": conv, "cat": q.cat_name, "tid": tids[c], "label": int(tids[c] in ev),
                    "bm25": s_bm[c], "bm25_rank": np.log1p(r_bm[c]), "ent_overlap": len(qe & t_ents[idx[c]]),
                    "speaker_in_q": sp_in_q,
                    "bge": s_bge[c], "minilm": s_ml[c], "spacy": s_sp[c], "bge_rank": np.log1p(r_bge[c]),
                    "sess_max_bge": sess_max[sess_codes[c]],
                    "ppr": np.log(s_ppr[c] + 1e-12), "ppr_rank": np.log1p(r_ppr[c]),
                    "hop": min(D[c, seeds].min(), 6), "degree": degree[c],
                    "seed_nbrs": A[c, seeds].sum(),
                    "route": route[tl[c]], "q_block_sim": qsim[tl[c]],
                    "same_block_top": float(tl[c] == tl[seeds[0]]), "block_size": sizes[tl[c]],
                    "length": np.log1p(length[c]), "photo": photo[c],
                    "pos_in_sess": pos_in_sess[c], "sess_frac": sess_frac[c],
                    "fused": fused[c],
                })
    df = pd.DataFrame(rows)
    df.to_parquet(f)
    return df


if __name__ == "__main__":
    df = build()
    print(df.shape, "positives:", df.label.sum())
    ev_total = sum(len(e) for e in __import__("data").load()[2].evidence)
    print(f"candidate recall (evidence turns covered by candidates): {df.label.sum() / ev_total:.3f}")
    print(df.groupby("label")[FEATURES].mean().T.round(3).to_string())
