"""Audit the ranker for leakage / overfitting."""
import warnings
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from data import load
from features import FEATURES, GROUPS, build
from ranker import MODELS, recall_table
warnings.filterwarnings("ignore")

df = build(); _, _, qa = load()
n_ev = qa.set_index("qid").evidence.str.len()
convs = sorted(df.conv.unique())
assert not set(FEATURES) & {"label", "cat", "qid", "tid", "conv", "fused"}

def fit_pred(tr, te, feats, model="lightgbm", shuffle=False, seed=0):
    m = MODELS[model]()
    y = tr.label.to_numpy()
    if shuffle:  # shuffle labels within question, keeps positives-per-question
        y = tr.groupby("qid").label.transform(lambda s: s.sample(frac=1, random_state=seed).to_numpy()).to_numpy()
    m.fit(tr[feats], y)
    return m.predict_proba(te[feats])[:, 1]

def r10(sub, col):
    return recall_table(sub, col, n_ev[n_ev.index.isin(sub.qid)])["R@10"].mean()

out = {}
# 1. Shuffled-label control, grouped 5-fold
s = np.zeros(len(df))
for tr, te in GroupKFold(5).split(df, groups=df.conv):
    s[te] = fit_pred(df.iloc[tr], df.iloc[te], FEATURES, shuffle=True)
df["shuf"] = s; out["shuffled labels (LightGBM)"] = r10(df, "shuf")
rng = np.random.default_rng(0); df["rand"] = rng.random(len(df)); out["random order of candidates"] = r10(df, "rand")
out["candidate ceiling"] = df.groupby("qid").label.sum().reindex(n_ev.index, fill_value=0).div(n_ev).mean()

# 2. Leave-one-conversation-out: per-conversation spread
loco = []
for c in convs:
    tr, te = df[df.conv != c], df[df.conv == c].copy()
    te["p"] = fit_pred(tr, te, FEATURES)
    loco.append({"test_conv": c, "lightgbm": r10(te, "p"), "fused_no_learning": r10(te, "fused")})
loco = pd.DataFrame(loco)
print(loco.round(3).to_string(index=False))

# 3. Untouched hold-out: train on first 7 conversations, test once on last 3
tr, te = df[df.conv.isin(convs[:7])], df[df.conv.isin(convs[7:])].copy()
for name, feats in {"all": FEATURES,
                    "no length/photo/position": [f for f in FEATURES if f not in GROUPS["meta"]],
                    "no graphon": [f for f in FEATURES if f not in GROUPS["graphon"]]}.items():
    te["p"] = fit_pred(tr, te, feats); out[f"hold-out 3 convs, LightGBM {name}"] = r10(te, "p")
out["hold-out 3 convs, fused (no learning)"] = r10(te, "fused")

# 4. Learning curve: train on 1, 2, 4 conversations, test on the same last 3
for n in (1, 2, 4):
    vals = []
    for k in range(3):
        pick = list(np.random.default_rng(k).choice(convs[:7], n, replace=False))
        te["p"] = fit_pred(df[df.conv.isin(pick)], te, FEATURES); vals.append(r10(te, "p"))
    out[f"hold-out 3 convs, trained on {n} conv(s)"] = np.mean(vals)

# 5. Train-set fit, to gauge overfitting
full = df.copy(); full["p"] = fit_pred(df, df, FEATURES); out["train-set recall (in-sample)"] = r10(full, "p")
res = pd.Series(out).round(3)
print(res.to_string())
res.to_csv("../results/audit.csv"); loco.round(3).to_csv("../results/audit_leave_one_conv_out.csv", index=False)
print("LOCO mean", loco.lightgbm.mean().round(3), "sd", loco.lightgbm.std().round(3))
