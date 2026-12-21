"""One memory graph over a whole haystack (several LoCoMo conversations merged, or one LongMemEval history).

Turn text is prefixed with its speaker ("Caroline: ..."), since in a merged memory the speaker is what
tells conversations apart. The name "John" appears in three LoCoMo conversations, so it is renamed in
two of them (turns and questions) to keep people unique.

Graph: turn nodes and session nodes. Typed edges:
  hier  session - turn      next  consecutive turns      ent  turns sharing a rare entity
  knn   turn - k nearest turns by BGE cosine (whole haystack)
"""
import re
from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from data import load as load_locomo
from embed import st_vectors
from graph import entities

RENAME = {"conv-43": ("John", "Johan"), "conv-47": ("John", "Jonas")}
EDGE_TYPES = ("hier", "next", "ent", "knn")


def locomo_tables():
    turns, sessions, qa = load_locomo()
    turns, qa = turns.copy(), qa.copy()
    for conv, (old, new) in RENAME.items():
        m = turns.conv == conv
        turns.loc[m, "speaker"] = turns.loc[m, "speaker"].replace(old, new)
        turns.loc[m, "text"] = turns.loc[m, "text"].str.replace(rf"\b{old}\b", new, regex=True)
        m = qa.conv == conv
        qa.loc[m, "question"] = qa.loc[m, "question"].str.replace(rf"\b{old}\b", new, regex=True)
    turns["stext"] = turns.speaker + ": " + turns.text
    T = st_vectors(turns.stext.tolist(), "locomo_stext128", "bge", max_len=128)
    Q = st_vectors(qa.question.tolist(), "locomo_q_renamed128", "bge", query=True, max_len=128)
    ents = entities(turns, "locomo_entities", max_chars=400)
    return turns, sessions, qa, T, Q, ents


class Haystack:
    def __init__(self, turns, T, ents, convs, k=5, max_ent_df=0.01):
        t = turns[turns.conv.isin(convs)]
        self.rows = t.index.to_numpy()
        self.n_turns = len(t)
        self.tid = t.tid.to_numpy()
        self.text = t.stext.to_numpy()
        self.sid = t.sid.to_numpy()
        self.sess_codes, sess_names = pd.factorize(t.sid)
        self.n_sess = len(sess_names)
        self.n = self.n_turns + self.n_sess
        self.X = T[self.rows]
        pos = t.pos.to_numpy()
        E = {e: [] for e in EDGE_TYPES}
        for i in range(self.n_turns):
            E["hier"].append((i, self.n_turns + self.sess_codes[i]))
            if i + 1 < self.n_turns and self.sid[i + 1] == self.sid[i] and pos[i + 1] == pos[i] + 1:
                E["next"].append((i, i + 1))
        nn = np.zeros((self.n_turns, k), dtype=np.int64)
        for a in range(0, self.n_turns, 2048):          # chunked so 25k+ turns fit in memory
            S = self.X[a:a + 2048] @ self.X.T
            S[np.arange(S.shape[0]), np.arange(a, a + S.shape[0])] = -1
            nn[a:a + 2048] = np.argpartition(-S, k, axis=1)[:, :k]
        self.knn_idx = nn
        E["knn"] = [(i, j) for i in range(self.n_turns) for j in nn[i]]
        inv = defaultdict(list)
        for i, r in enumerate(self.rows):
            for e in ents[r]:
                inv[e].append(i)
        cap = min(max(3, int(max_ent_df * self.n_turns)), 250)   # absolute cap keeps huge memories tractable
        self.rare_ents = {e for e, v in inv.items() if len(v) <= cap}
        for e, v in inv.items():
            if 2 <= len(v) <= cap:
                E["ent"].extend(combinations(v, 2))
        self.A = {e: self._adj(p) for e, p in E.items()}
        self.ents = [ents[r] for r in self.rows]

    def _adj(self, pairs):
        if not pairs:
            return sp.csr_matrix((self.n, self.n))
        i, j = np.array(pairs).T
        A = sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(self.n, self.n))
        return (A + A.T).sign().tocsr()

    def adjacency(self, types):
        return sum(self.A[e] for e in types).sign().tocsr()
