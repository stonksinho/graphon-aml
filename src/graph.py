"""Build the per-conversation memory graph (no LLM).

Nodes: turns + sessions. Edges (undirected, typed):
  hier  session <-> turn
  next  turn i <-> turn i+1 within a session
  knn   turn <-> its k nearest turns by embedding (cosine), across sessions
  ent   turns sharing a named entity / proper noun (rare ones only, to skip the two speakers' names)
"""
import pickle
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from data import load
from embed import CACHE, st_vectors

EDGE_TYPES = ("hier", "next", "knn", "ent")


def entities(turns, name="entities", max_chars=None):
    f = CACHE / f"{name}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    import spacy
    nlp = spacy.load("en_core_web_sm")
    ents = []
    texts = [t[:max_chars] for t in turns.text] if max_chars else turns.text.tolist()
    for doc in nlp.pipe(texts, batch_size=256, n_process=1):
        s = {e.text.lower() for e in doc.ents if e.label_ not in ("CARDINAL", "ORDINAL", "PERCENT", "QUANTITY")}
        s |= {t.lemma_.lower() for t in doc if t.pos_ == "PROPN"}
        ents.append(s)
    f.write_bytes(pickle.dumps(ents))
    return ents


class ConvGraph:
    def __init__(self, conv, turns, sessions, emb, ents, k=5, max_ent_df=0.05):
        self.conv = conv
        t = turns[turns.conv == conv]
        s = sessions[sessions.conv == conv]
        self.turn_rows = t.index.to_numpy()          # rows into the global turns table
        self.n_turns, self.n_sess = len(t), len(s)
        self.n = self.n_turns + self.n_sess
        self.node_id = list(t.tid) + list(s.sid)
        self.is_turn = np.r_[np.ones(self.n_turns, bool), np.zeros(self.n_sess, bool)]
        sess_node = {sid: self.n_turns + i for i, sid in enumerate(s.sid)}
        E = {e: set() for e in EDGE_TYPES}
        sid, pos = t.sid.to_numpy(), t.pos.to_numpy()
        for i in range(self.n_turns):
            E["hier"].add((i, sess_node[sid[i]]))
            if i + 1 < self.n_turns and sid[i + 1] == sid[i] and pos[i + 1] == pos[i] + 1:
                E["next"].add((i, i + 1))
        X = emb[self.turn_rows]
        S = X @ X.T
        np.fill_diagonal(S, -1)
        for i, nb in enumerate(np.argsort(-S, axis=1)[:, :k]):
            for j in nb:
                E["knn"].add((min(i, j), max(i, j)))
        inv = defaultdict(list)
        for i, r in enumerate(self.turn_rows):
            for e in ents[r]:
                inv[e].append(i)
        for e, nodes in inv.items():
            if 2 <= len(nodes) <= max_ent_df * self.n_turns:
                for i, j in combinations(nodes, 2):
                    E["ent"].add((i, j))
        self.edges = E
        self.A = {e: self._adj(E[e]) for e in EDGE_TYPES}
        self.A_all = sum(self.A.values()).sign().tocsr()

    def _adj(self, pairs):
        if not pairs:
            return sp.csr_matrix((self.n, self.n))
        i, j = np.array(list(pairs)).T
        A = sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(self.n, self.n))
        return (A + A.T).sign().tocsr()

    def summary(self):
        return {"conv": self.conv, "turns": self.n_turns, "sessions": self.n_sess,
                **{f"E_{e}": len(v) for e, v in self.edges.items()}, "E_total": int(self.A_all.nnz // 2)}


def ppr(A, seeds, alpha=0.15, iters=30):
    """Personalised PageRank from a seed distribution (restart prob alpha)."""
    d = np.asarray(A.sum(1)).ravel()
    P = sp.diags(1 / np.maximum(d, 1)) @ A
    s = seeds / seeds.sum()
    x = s.copy()
    for _ in range(iters):
        x = alpha * s + (1 - alpha) * (P.T @ x)
    return x


def build_all(k=5):
    turns, sessions, qa = load()
    emb = st_vectors(turns.text.tolist(), "turns", "bge")
    ents = entities(turns)
    graphs = {c: ConvGraph(c, turns, sessions, emb, ents, k=k) for c in turns.conv.unique()}
    return turns, sessions, qa, graphs


if __name__ == "__main__":
    import pandas as pd
    _, _, _, graphs = build_all()
    df = pd.DataFrame([g.summary() for g in graphs.values()])
    print(df.to_string(index=False))
    df.to_csv(Path(__file__).resolve().parents[1] / "results" / "graph_stats.csv", index=False)
