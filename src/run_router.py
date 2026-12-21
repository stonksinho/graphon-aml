"""Train the session router on LongMemEval (merged dev haystacks), test once on LoCoMo-concat."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from haystack import Haystack, locomo_tables
from lme_haystack import lme_tables
from session_router import BASE, GRAPHON, SessionMap
from steer import Searcher
from tune_lme import interleave

import os
VARIANT = {"informative": os.environ.get("INFORMATIVE", "0") == "1", "rank": os.environ.get("RANKFEATS", "0") == "1"}
RES = Path(__file__).resolve().parents[1] / "results" / ("router" + "".join(f"_{k}" for k, v in VARIANT.items() if v))
RES.mkdir(parents=True, exist_ok=True)
BUDGETS = (10, 25, 50, 100, 200)
FEATS = {"router_base": BASE, "router_graphon": BASE + GRAPHON}


def collect(h, qa_sub, Q, variant=None):
    """Per (question, session) features + labels, and per-question data for searching."""
    S = Searcher(h, h.adjacency(("hier", "next", "ent", "knn")))
    variant = variant or VARIANT
    m = SessionMap(h, informative=variant["informative"])
    m.rank_feats = variant["rank"]
    idx = {t: i for i, t in enumerate(h.tid)}
    feats, per_q = [], []
    for qi, q in qa_sub.iterrows():
        ev = np.array([idx[e] for e in q.evidence])
        rel = S.relevance(q.question, Q[qi])
        f = m.features(rel)
        f["label"] = np.isin(np.arange(len(f)), h.sess_codes[ev]).astype(int)
        f["qid"] = q.qid; f["hay"] = q.conv
        feats.append(f)
        per_q.append((q.qid, q.cat_name, rel, ev))
    return S, m, pd.concat(feats, ignore_index=True), per_q


def search_rows(S, m, F, per_q, models, n_turns):
    rows = []
    codes = m.codes
    for qid, cat, rel, ev in per_q:
        f = F[F.qid == qid]
        flat = S.flat(rel, 200)
        orders = {"flat": flat}
        scores = {name: mdl.predict_proba(f[FEATS[name]])[:, 1] for name, mdl in models.items()}
        scores["session_heuristic"] = np.exp(f.max_rel.to_numpy() * (5 if VARIANT["rank"] else 1))
        oracle = f.label.to_numpy().astype(float); oracle = oracle + 1e-3 * scores["session_heuristic"]
        scores["oracle"] = oracle
        for name, ps in scores.items():
            routed = np.argsort(-(ps[codes] * rel))
            orders[f"route:{name}"] = routed[:200]
            orders[f"mix:{name}"] = interleave(flat, routed, 200)
            gold = set(codes[ev])
            rk = np.argsort(-ps)
            rows.append({"qid": qid, "cat": cat, "arm": f"hit:{name}", "n_turns": n_turns,
                         **{f"cov@{k}": float(bool(gold & set(rk[:k]))) for k in (1, 3, 10)}})
        for arm, o in orders.items():
            pos = {j: k for k, j in enumerate(o)}
            r = np.array([pos.get(e, 10**9) for e in ev])
            rows.append({"qid": qid, "cat": cat, "arm": arm, "n_turns": n_turns,
                         **{f"cov@{N}": float(np.mean(r < N)) for N in BUDGETS}})
    return rows


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced"))


def main():
    # ---- train on LongMemEval
    turns, qa, T, Q, ents = lme_tables()
    dev = []
    for g in sorted(turns.conv.unique()):
        dev.append(collect(Haystack(turns, T, ents, [g]), qa[qa.conv == g], Q))
        print("lme", g, flush=True)
    F = pd.concat([d[2] for d in dev], ignore_index=True)
    # dev estimate with grouped CV (by merged haystack)
    dev_rows = []
    for tr, te in GroupKFold(5).split(F, groups=F.hay):
        hays_te = set(F.iloc[te].hay)
        models = {n: lr().fit(F.iloc[tr][c], F.iloc[tr].label) for n, c in FEATS.items()}
        for S, m, Fh, per_q in dev:
            if Fh.hay.iloc[0] in hays_te:
                dev_rows += search_rows(S, m, Fh, per_q, models, S.h.n_turns)
    dev_df = pd.DataFrame(dev_rows)
    cols = [f"cov@{N}" for N in BUDGETS]
    print("\nLongMemEval dev (5-fold grouped CV)\n", dev_df.groupby("arm")[cols].mean().round(3).to_string(), flush=True)
    dev_df.to_csv(RES / "router_lme_dev.csv", index=False)
    models = {n: lr().fit(F[c], F.label) for n, c in FEATS.items()}
    coef = pd.Series(models["router_graphon"][-1].coef_[0], FEATS["router_graphon"]).round(3)
    print("\nrouter coefficients (standardised)\n", coef.to_string())
    coef.to_csv(RES / "router_coefficients.csv")
    # ---- test once on LoCoMo-concat
    turns, sessions, qa, T, Q, ents = locomo_tables()
    convs = sorted(turns.conv.unique())
    test = []
    for size in (1, 2, 5, 10):
        for i in range(0, len(convs), size):
            g = convs[i:i + size]
            h = Haystack(turns, T, ents, g)
            S, m, Fh, per_q = collect(h, qa[qa.conv.isin(g)], Q)
            rows = search_rows(S, m, Fh, per_q, models, h.n_turns)
            for r in rows:
                r["size"] = size
            test += rows
        print("locomo size", size, flush=True)
    test = pd.DataFrame(test)
    test.to_csv(RES / "router_locomo_per_question.csv", index=False)
    tab = test.groupby(["size", "arm"])[cols].mean().round(3)
    tab.to_csv(RES / "router_locomo_by_size_arm.csv")
    print("\nLoCoMo-concat TEST\n", tab.to_string())


if __name__ == "__main__":
    main()
