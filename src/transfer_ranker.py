"""Zero-shot evaluation: train the evidence ranker on LongMemEval only, test once on all of LoCoMo.

Model selection (small hyperparameter grid, feature set fixed) uses 5-fold CV on LongMemEval grouped
by question haystack. LoCoMo labels are used only to score the final predictions.
"""
import warnings
from itertools import product
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from corpus import load
from transfer_features import FEATURES, GROUPS, build

RES = Path(__file__).resolve().parents[1] / "results"
warnings.filterwarnings("ignore")

GRID = {
    "logreg": [dict(C=c) for c in (0.01, 0.1, 1.0)],
    "random_forest": [dict(min_samples_leaf=l) for l in (5, 20, 50)],
    "lightgbm": [dict(num_leaves=nl, n_estimators=ne) for nl, ne in product((7, 15), (150, 400))],
}


def make(model, **hp):
    if model == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced", **hp))
    if model == "random_forest":
        return RandomForestClassifier(400, max_features="sqrt", class_weight="balanced_subsample",
                                      n_jobs=-1, random_state=0, **hp)
    return lgb.LGBMClassifier(learning_rate=0.03, min_child_samples=20, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, verbose=-1, random_state=0, **hp)


def recall(df, col, n_ev, ks=(5, 10, 20)):
    d = df.sort_values(["qid", col], ascending=[True, False])
    d["r"] = d.groupby("qid").cumcount()
    return pd.DataFrame({f"R@{k}": d[d.r < k].groupby("qid").label.sum().reindex(n_ev.index, fill_value=0) / n_ev
                         for k in ks})


def main():
    tr, te = build("lme"), build("locomo")
    n_ev_tr = load("lme")[2].set_index("qid").evidence.str.len()
    n_ev_te = load("locomo")[2].set_index("qid").evidence.str.len()
    cat = load("locomo")[2].set_index("qid").cat_name
    print(f"train LongMemEval: {tr.qid.nunique()} questions, {len(tr)} candidates, {tr.label.sum()} positives")
    print(f"test LoCoMo: {te.qid.nunique()} questions, {len(te)} candidates, {te.label.sum()} positives\n")

    # 1. Model selection on LongMemEval only.
    sel = []
    for model, grid in GRID.items():
        for hp in grid:
            oof = np.zeros(len(tr))
            for a, b in GroupKFold(5).split(tr, groups=tr.conv):
                oof[b] = make(model, **hp).fit(tr.iloc[a][FEATURES], tr.iloc[a].label).predict_proba(tr.iloc[b][FEATURES])[:, 1]
            tr["_s"] = oof
            sel.append({"model": model, "hp": hp, "lme_cv_R@10": recall(tr, "_s", n_ev_tr)["R@10"].mean()})
    sel = pd.DataFrame(sel)
    print(sel.round(3).to_string(index=False))
    best = sel.loc[sel.groupby("model")["lme_cv_R@10"].idxmax()].set_index("model")
    sel.to_csv(RES / "transfer_model_selection_lme.csv", index=False)

    # 2. Fit on all LongMemEval, score LoCoMo once.
    runs = {"BM25 (no learning)": "bm25_raw", "BGE (no learning)": "bge_raw",
            "BM25+BGE fusion (no learning)": "fused", "PPR on graph (no learning)": "ppr_z"}
    per_q, summ, bycat = {}, [], []
    for name, col in runs.items():
        r = recall(te, col, n_ev_te); per_q[name] = r["R@10"]
        summ.append({"method": name, **r.mean().to_dict()}); bycat.append(r["R@10"].groupby(cat).mean().rename(name))
    configs = [(m, FEATURES, "all features") for m in GRID] + [
        ("logreg", [f for f in FEATURES if f not in GROUPS["graphon"]], "without graphon"),
        ("lightgbm", [f for f in FEATURES if f not in GROUPS["graphon"]], "without graphon"),
        ("lightgbm", [f for f in FEATURES if f not in GROUPS["graphon"] + GROUPS["graph"]], "without graph+graphon")]
    for model, feats, tag in configs:
        hp = best.loc[model, "hp"]
        name = f"{model}, {tag} (trained on LongMemEval)"
        te[name] = make(model, **hp).fit(tr[feats], tr.label).predict_proba(te[feats])[:, 1]
        r = recall(te, name, n_ev_te); per_q[name] = r["R@10"]
        summ.append({"method": name, **r.mean().to_dict()}); bycat.append(r["R@10"].groupby(cat).mean().rename(name))
    S = pd.DataFrame(summ).set_index("method").round(3)
    C = pd.DataFrame(bycat).round(3)
    print("\nZero-shot on LoCoMo (all 10 conversations, 1,535 questions)")
    print(S.to_string()); print(); print(C.to_string())
    S.to_csv(RES / "transfer_locomo_summary.csv"); C.to_csv(RES / "transfer_locomo_by_category.csv")
    pd.DataFrame(per_q).to_csv(RES / "transfer_locomo_per_question_R10.csv")
    rng = np.random.default_rng(0)
    for model in ("logreg", "lightgbm"):
        d = per_q[f"{model}, all features (trained on LongMemEval)"] - per_q[f"{model}, without graphon (trained on LongMemEval)"]
        bs = [d.sample(frac=1, replace=True, random_state=int(rng.integers(1e9))).mean() for _ in range(2000)]
        print(f"{model}: graphon features effect {d.mean():+.4f}, 95% CI [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]")
    best_ml = max((n for n in per_q if "all features" in n), key=lambda n: per_q[n].mean())
    d = per_q[best_ml] - per_q["BM25+BGE fusion (no learning)"]
    bs = [d.sample(frac=1, replace=True, random_state=int(rng.integers(1e9))).mean() for _ in range(2000)]
    print(f"{best_ml} vs fusion: {d.mean():+.4f}, 95% CI [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]")
    m = make("logreg", **best.loc["logreg", "hp"]).fit(tr[FEATURES], tr.label)
    coef = pd.Series(m[-1].coef_[0], FEATURES).sort_values(key=abs, ascending=False).round(3)
    coef.to_csv(RES / "transfer_logreg_coefficients.csv"); print("\nlogreg standardised coefficients\n" + coef.to_string())


if __name__ == "__main__":
    main()
