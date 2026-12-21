"""GNN session router (GraphSAGE-style message passing on the session link graph), outside the course.

Same inputs as the logistic-regression router's base features (per session: max / top-3 relevance,
number of top-50 matches, size), but the model also aggregates its neighbours' features over the
session graph W (entity / mutual-kNN / temporal links), twice. Graphon theory (Ruiz, Chamon & Ribeiro)
says such filters transfer from small to large graphs drawn from the same graphon, so we train on
~5k-turn memories (LongMemEval dev) and test on held-out memories up to ~137k turns.
Controls: MLP (same network without neighbours), logistic regression with/without graphon features.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn

from haystack import Haystack
from lme_haystack import lme_pool, lme_tables
from run_router import lr
from session_router import BASE, GRAPHON, SessionMap
from steer import Searcher
from tune_lme import interleave

torch.manual_seed(0)
torch.set_num_threads(1)  # tiny graphs: more threads only add overhead
import os
# NORM=1: standardise every feature within each memory (over its sessions), so that inputs do not drift
# with memory size; graphon transferability assumes size-invariant signals on a normalised operator.
NORM = os.environ.get("NORM") == "1"
RES = Path(__file__).resolve().parents[1] / "results" / ("gnn_norm" if NORM else "gnn")
RES.mkdir(parents=True, exist_ok=True)


def to_torch(Wn):
    """Edge list (row, col, weight); aggregation by index_add is much faster on CPU than torch.sparse.mm with autograd."""
    Wn = Wn.tocoo()
    return (torch.from_numpy(Wn.row.astype(np.int64)), torch.from_numpy(Wn.col.astype(np.int64)),
            torch.from_numpy(Wn.data.astype(np.float32)))


class SAGE(nn.Module):
    def __init__(self, d, hdim=32, layers=2, use_graph=True):
        super().__init__()
        self.use_graph = use_graph
        self.self_l = nn.ModuleList([nn.Linear(d if i == 0 else hdim, hdim) for i in range(layers)])
        self.nb_l = nn.ModuleList([nn.Linear(d if i == 0 else hdim, hdim, bias=False) for i in range(layers)])
        self.out = nn.Linear(hdim, 1)

    def forward(self, x, A):
        for s, n in zip(self.self_l, self.nb_l):
            h = s(x)
            if self.use_graph:
                row, col, w = A
                agg = torch.zeros(x.shape[0], x.shape[1]).index_add_(0, row, x[col] * w[:, None])
                h = h + n(agg)
            x = torch.relu(h)
        return self.out(x).squeeze(-1)


def memory_samples(h, qa_sub, Q):
    S = Searcher(h, h.adjacency(("hier", "next", "ent", "knn")))
    m = SessionMap(h, informative=True)
    A = to_torch(m.Wn)
    idx = {t: i for i, t in enumerate(h.tid)}
    out = []
    for qi, q in qa_sub.iterrows():
        ev = np.array([idx[e] for e in q.evidence])
        rel = S.relevance(q.question, Q[qi])
        f = m.features(rel)
        if NORM:
            cols = BASE + GRAPHON
            f[cols] = (f[cols] - f[cols].mean()) / (f[cols].std() + 1e-9)
        y = np.isin(np.arange(len(f)), h.sess_codes[ev]).astype(np.float32)
        out.append({"qid": q.qid, "cat": q.cat_name, "f": f, "x": torch.tensor(f[BASE].to_numpy(np.float32)),
                    "y": torch.tensor(y), "rel": rel, "ev": ev, "A": A, "codes": h.sess_codes, "n_turns": h.n_turns})
    return out


def train(samples, use_graph, epochs=60, lr_=0.01):
    model = SAGE(len(BASE), use_graph=use_graph)
    opt = torch.optim.Adam(model.parameters(), lr=lr_, weight_decay=1e-4)
    for ep in range(epochs):
        perm = np.random.default_rng(ep).permutation(len(samples))
        for i in perm:
            s = samples[i]
            logit = model(s["x"], s["A"])
            pw = (len(s["y"]) - s["y"].sum()) / max(s["y"].sum(), 1)
            loss = nn.functional.binary_cross_entropy_with_logits(logit, s["y"], pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step()
    return model


def evaluate(samples, scorers):
    rows = []
    for s in samples:
        rel, ev, codes = s["rel"], s["ev"], s["codes"]
        flat = np.argsort(-rel)[:200]
        gold = set(codes[ev])
        orders = {"flat": flat}
        for name, fn in scorers.items():
            ps = fn(s)
            rk = np.argsort(-ps)
            rows.append({"qid": s["qid"], "cat": s["cat"], "n_turns": s["n_turns"], "arm": f"hit@5:{name}",
                         "cov@50": float(bool(gold & set(rk[:5])))})
            orders[name] = interleave(flat, np.argsort(-(ps[codes] * rel)), 200)
        for arm, o in orders.items():
            pos = {j: k for k, j in enumerate(o)}
            r = np.array([pos.get(e, 10**9) for e in ev])
            rows.append({"qid": s["qid"], "cat": s["cat"], "n_turns": s["n_turns"], "arm": arm,
                         "cov@50": float(np.mean(r < 50)), "cov@100": float(np.mean(r < 100))})
    return rows


def main(sizes):
    dt, dq, dT, dQ, de = lme_tables(split="dev")
    train_s = []
    for g in sorted(dt.conv.unique()):
        train_s += memory_samples(Haystack(dt, dT, de, [g]), dq[dq.conv == g], dQ)
    print("train samples", len(train_s), flush=True)
    models = {"gnn": train(train_s, True), "mlp": train(train_s, False)}
    F = pd.concat([s["f"].assign(label=s["y"].numpy()) for s in train_s], ignore_index=True)
    lrs = {"lr_base": (lr().fit(F[BASE], F.label), BASE), "lr_graphon": (lr().fit(F[BASE + GRAPHON], F.label), BASE + GRAPHON)}

    def torch_scorer(mdl):
        def f(s):
            with torch.no_grad():
                return torch.sigmoid(mdl(s["x"], s["A"])).numpy()
        return f

    def lr_scorer(mdl, cols):
        return lambda s: mdl.predict_proba(s["f"][cols])[:, 1]

    scorers = {"gnn": torch_scorer(models["gnn"]), "mlp": torch_scorer(models["mlp"]),
               **{k: lr_scorer(*v) for k, v in lrs.items()},
               "heuristic": lambda s: np.exp(s["f"].max_rel.to_numpy())}
    rows = []
    for G in sizes:
        turns, qa, T, Q, ents = lme_pool(G)
        for g in sorted(turns.conv.unique()):
            t0 = time.time()
            smp = memory_samples(Haystack(turns, T, ents, [g]), qa[qa.conv == g], Q)
            for r in evaluate(smp, scorers):
                r["G"] = G; rows.append(r)
            print(f"G={G} {g} {smp[0]['n_turns']} turns {time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(RES / "per_question.csv", index=False)
    df = pd.DataFrame(rows)
    tab = df.groupby(["G", "arm"])[["cov@50", "cov@100"]].mean().round(3)
    tab.to_csv(RES / "summary.csv"); print(tab.to_string())


if __name__ == "__main__":
    main(tuple(int(x) for x in sys.argv[1:]) or (10, 40, 160, 320))
