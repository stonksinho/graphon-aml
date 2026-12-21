"""Retrieval baselines, scored by recall@k against LoCoMo evidence turns.

Retrieval is within one conversation (the memory of that conversation), as in the LoCoMo setup.
"""
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from data import load
from embed import lsa, spacy_vectors, st_vectors, tokenize


def recall_at_k(ranked_tids, evidence, k):
    top = set(ranked_tids[:k])
    return np.mean([e in top for e in evidence])


def run(ks=(5, 10, 20)):
    turns, _, qa = load()
    T_lsa, Q_lsa = lsa(turns.text.tolist(), qa.question.tolist())
    T_sp = spacy_vectors(turns.text.tolist(), "turns")
    Q_sp = spacy_vectors(qa.question.tolist(), "questions")
    T_st = {m: st_vectors(turns.text.tolist(), "turns", m) for m in ("minilm", "bge")}
    Q_st = {m: st_vectors(qa.question.tolist(), "questions", m, query=True) for m in ("minilm", "bge")}
    turns_idx = {c: g.index.to_numpy() for c, g in turns.groupby("conv")}
    rows = []
    for conv, qg in qa.groupby("conv"):
        idx = turns_idx[conv]
        tids = turns.tid.to_numpy()[idx]
        bm25 = BM25Okapi([tokenize(t) for t in turns.text.to_numpy()[idx]])
        for qi, q in qg.iterrows():
            scores = {
                "bm25": bm25.get_scores(tokenize(q.question)),
                "lsa": T_lsa[idx] @ Q_lsa[qi],
                "spacy": T_sp[idx] @ Q_sp[qi],
                "minilm": T_st["minilm"][idx] @ Q_st["minilm"][qi],
                "bge": T_st["bge"][idx] @ Q_st["bge"][qi],
            }
            # Simple hybrid: mean of rank-normalised scores (reciprocal rank fusion).
            ranks = {m: np.argsort(np.argsort(-s)) for m, s in scores.items()}
            scores["rrf(bm25+bge)"] = 1.0 / (60 + ranks["bm25"]) + 1.0 / (60 + ranks["bge"])
            for m, s in scores.items():
                order = tids[np.argsort(-s)]
                rows.append({"qid": q.qid, "conv": conv, "cat": q.cat_name, "method": m,
                             **{f"R@{k}": recall_at_k(order, q.evidence, k) for k in ks}})
    res = pd.DataFrame(rows)
    return res


if __name__ == "__main__":
    res = run()
    res.to_csv("../results/baselines_per_question.csv", index=False)
    summary = res.groupby("method")[["R@5", "R@10", "R@20"]].mean().round(3).sort_values("R@10")
    print(summary.to_string())
    print()
    print(res.pivot_table(index="method", columns="cat", values="R@10").round(3).to_string())
    summary.to_csv("../results/baselines_summary.csv")
