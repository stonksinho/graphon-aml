"""Evidence ranker: classical ML on hand-made features, cross-validated grouped by conversation.

Each question's candidates are re-ranked by the model's P(evidence); recall@k counts all of the
question's evidence turns (including those the candidate generator missed), so it is comparable
to the baselines.
"""
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import load
from features import FEATURES, GROUPS, build

RES = Path(__file__).resolve().parents[1] / "results"
warnings.filterwarnings("ignore")

MODELS = {
    "logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")),
    "random_forest": lambda: RandomForestClassifier(400, min_samples_leaf=20, max_features="sqrt",
                                                    class_weight="balanced_subsample", n_jobs=-1, random_state=0),
    "lightgbm": lambda: lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15,
                                           min_child_samples=50, subsample=0.8, subsample_freq=1,
                                           colsample_bytree=0.8, verbose=-1, random_state=0),
}


def oof_scores(df, feats, model, n_splits=5):
    """Out-of-fold P(evidence), folds grouped by conversation (no conversation in train and test)."""
    out = np.zeros(len(df))
    for tr, te in GroupKFold(n_splits).split(df, groups=df.conv):
        m = MODELS[model]()
        m.fit(df.iloc[tr][feats], df.iloc[tr].label)
        out[te] = m.predict_proba(df.iloc[te][feats])[:, 1]
    return out


def recall_table(df, score_col, n_ev, ks=(5, 10, 20)):
    d = df.sort_values(["qid", score_col], ascending=[True, False])
    d["r"] = d.groupby("qid").cumcount()
    rows = {}
    for k in ks:
        hits = d[d.r < k].groupby("qid").label.sum()
        rows[f"R@{k}"] = (hits.reindex(n_ev.index, fill_value=0) / n_ev)
    return pd.DataFrame(rows)


def main():
    df = build()
    _, _, qa = load()
    n_ev = qa.set_index("qid").evidence.str.len()
    cat = qa.set_index("qid").cat_name
    runs = {"fused (BM25+BGE RRF, no learning)": ("fused", None)}
    for m in MODELS:
        runs[f"{m} (all features)"] = (m, FEATURES)
    for m in ("logreg", "lightgbm"):
        runs[f"{m} without graphon"] = (m, [f for f in FEATURES if f not in GROUPS["graphon"]])
        runs[f"{m} without graph+graphon"] = (m, [f for f in FEATURES if f not in GROUPS["graphon"] + GROUPS["graph"]])
    summary, per_cat, per_q = [], [], {}
    for name, (model, feats) in runs.items():
        col = "fused" if feats is None else name
        if feats is not None:
            df[col] = oof_scores(df, feats, model)
        r = recall_table(df, col, n_ev)
        per_q[name] = r["R@10"]
        summary.append({"method": name, **r.mean().round(3).to_dict()})
        per_cat.append(r["R@10"].groupby(cat).mean().rename(name))
        print(summary[-1], flush=True)
    S = pd.DataFrame(summary).set_index("method")
    C = pd.DataFrame(per_cat).round(3)
    S.to_csv(RES / "ranker_summary.csv"); C.to_csv(RES / "ranker_by_category.csv")
    pd.DataFrame(per_q).to_csv(RES / "ranker_per_question_R10.csv")
    print(); print(S.to_string()); print(); print(C.to_string())
    # Paired bootstrap: does the graphon group help LightGBM?
    a, b = per_q["lightgbm (all features)"], per_q["lightgbm without graphon"]
    rng = np.random.default_rng(0)
    diffs = [(a - b).sample(frac=1, replace=True, random_state=rng.integers(1e9)).mean() for _ in range(2000)]
    print(f"\nLightGBM all - without graphon: {np.mean(a - b):+.4f}, 95% CI [{np.percentile(diffs, 2.5):+.4f}, {np.percentile(diffs, 97.5):+.4f}]")
    # Feature importance (gain) of the full LightGBM fit on all data, for the report.
    m = MODELS["lightgbm"]().fit(df[FEATURES], df.label)
    imp = pd.Series(m.booster_.feature_importance("gain"), FEATURES).sort_values(ascending=False)
    (imp / imp.sum()).round(3).to_csv(RES / "lightgbm_feature_importance.csv")
    print((imp / imp.sum()).round(3).head(12).to_string())


if __name__ == "__main__":
    main()
