"""Figures and tables for the huge-memory experiments (graphon as index; GNN router)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1] / "results"
FIG = Path(__file__).resolve().parents[1] / "report" / "figures"
rng = np.random.default_rng(0)


def boot_diff(a, b, n=2000):
    d = np.asarray(a) - np.asarray(b)
    bs = rng.choice(d, (n, len(d))).mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


# ---------- index ----------
d = pd.read_csv(R / "index" / "per_question.csv")
t = d.groupby(["G", "index", "routing", "probes"])[["frac_scored", "cov@50"]].mean().reset_index()
sizes = sorted(t.G.unique())
ntu = d.groupby("G").n_turns.mean()
names = {"graphon": "graphon blocks (NMF, link graph)", "sess_kmeans": "k-means on session embeddings",
         "turn_kmeans": "k-means on turn embeddings", "random_sess": "random session blocks"}
cols = {"graphon": "#c0392b", "sess_kmeans": "#2471a3", "turn_kmeans": "#7d3c98", "random_sess": "#7f8c8d"}
fig, axs = plt.subplots(1, len(sizes), figsize=(3.2 * len(sizes), 3.0), sharey=False)
for ax, G in zip(np.atleast_1d(axs), sizes):
    ex = t[(t.G == G) & (t["index"] == "exhaustive")]["cov@50"].iloc[0]
    for ix in names:
        for rt, ls in [("plain", "-"), ("+B", ":")]:
            s = t[(t.G == G) & (t["index"] == ix) & (t.routing == rt)].sort_values("probes")
            ax.plot(s.frac_scored, s["cov@50"], ls, marker="o", ms=2.5, color=cols[ix],
                    label=names[ix] if rt == "plain" else None)
    ax.axhline(ex, color="k", lw=0.8, ls="--")
    ax.set_xscale("log"); ax.set_title(f"{ntu[G]/1000:.0f}k turns"); ax.set_xlabel("fraction of memory scored")
np.atleast_1d(axs)[0].set_ylabel("coverage@50")
np.atleast_1d(axs)[0].legend(fontsize=6.5, loc="lower right")
fig.tight_layout(); fig.savefig(FIG / "index_tradeoff.png", dpi=200)

# fraction scored to reach 95% of exhaustive coverage (interpolated on log scale), plain routing
rows = []
for G in sizes:
    ex = t[(t.G == G) & (t["index"] == "exhaustive")]["cov@50"].iloc[0]
    for ix in names:
        s = t[(t.G == G) & (t["index"] == ix) & (t.routing == "plain")].sort_values("probes")
        f, c = s.frac_scored.to_numpy(), s["cov@50"].to_numpy()
        hit = np.where(c >= 0.95 * ex)[0]
        if len(hit) == 0:
            v = np.nan
        else:
            k = hit[0]
            v = f[k] if k == 0 else float(np.exp(np.interp(0.95 * ex, [c[k - 1], c[k]], np.log([f[k - 1], f[k]]))))
        rows.append({"G": G, "turns": int(ntu[G]), "index": ix, "exhaustive": ex, "frac_for_95": v})
e = pd.DataFrame(rows).pivot(index=["G", "turns"], columns="index", values="frac_for_95")
print(e.round(3).to_string()); e.to_csv(R / "index" / "frac_for_95.csv")

# paired test at matched budget: graphon(plain) vs sess_kmeans(plain) at probes giving closest frac ~ 5%,10%
q = d[d.routing.isin(["plain", "-"])]
for G in sizes:
    for target in [0.05, 0.10]:
        out = []
        for ix in ["graphon", "sess_kmeans"]:
            s = t[(t.G == G) & (t["index"] == ix) & (t.routing == "plain")]
            p = int(s.iloc[(s.frac_scored - target).abs().argmin()].probes)
            v = q[(q.G == G) & (q["index"] == ix) & (q.probes == p)].sort_values("qid")
            out.append((p, v["frac_scored"].mean(), v["cov@50"].to_numpy()))
        m, lo, hi = boot_diff(out[0][2], out[1][2])
        print(f"G={G} budget~{target}: graphon p={out[0][0]} f={out[0][1]:.3f} vs kmeans p={out[1][0]} f={out[1][1]:.3f}: diff {m:+.3f} [{lo:+.3f},{hi:+.3f}]")

# ---------- GNN ----------
g = pd.read_csv(R / "gnn" / "per_question.csv")
ntg = g.groupby("G").n_turns.mean()
arms = ["flat", "heuristic", "lr_base", "lr_graphon", "mlp", "gnn"]
tab = g[g.arm.isin(arms)].groupby(["G", "arm"])[["cov@50", "cov@100"]].mean().unstack("arm")
hit5 = g[g.arm.str.startswith("hit@5")].groupby(["G", "arm"])["cov@50"].mean().unstack()
print(tab.round(3).to_string()); print(hit5.round(3).to_string())
tab.to_csv(R / "gnn" / "table_cov.csv"); hit5.to_csv(R / "gnn" / "table_hit5.csv")
for G in sorted(g.G.unique()):
    piv = g[g.G == G].pivot_table(index="qid", columns="arm", values="cov@50")
    for a, b in [("gnn", "mlp"), ("lr_graphon", "lr_base"), ("hit@5:gnn", "hit@5:mlp"),
                 ("hit@5:lr_graphon", "hit@5:lr_base"), ("hit@5:heuristic", "hit@5:gnn")]:
        m, lo, hi = boot_diff(piv[a], piv[b])
        print(f"G={G} ({ntg[G]/1000:.0f}k) {a} - {b}: {m:+.3f} [{lo:+.3f},{hi:+.3f}]")

fig, ax = plt.subplots(figsize=(4.2, 3.0))
lab = {"heuristic": "heuristic (max relevance)", "lr_base": "LogReg", "lr_graphon": "LogReg + graphon",
       "mlp": "MLP (no graph)", "gnn": "GraphSAGE"}
for a, c in zip(lab, ["#7f8c8d", "#2471a3", "#c0392b", "#d68910", "#1e8449"]):
    y = hit5[f"hit@5:{a}"]
    ax.plot([ntg[G] / 1000 for G in y.index], y.values, marker="o", color=c, label=lab[a])
ax.set_xscale("log"); ax.set_xlabel("memory size (thousand turns)"); ax.set_ylabel("gold session in top-5 sessions")
ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(FIG / "gnn_hit5.png", dpi=200)

# ---------- ablation: which graph to estimate the graphon on ----------
v = pd.read_csv(R / "index" / "variant_per_question.csv")
tv = v.groupby(["G", "index", "probes"])[["frac_scored", "cov@50"]].mean().reset_index()
ntv = v.groupby("G").n_turns.mean()
vs = sorted(tv.G.unique())
vn = {"graphon_link": "graphon, link graph", "graphon_content": "graphon, content graph",
      "graphon_mix": "graphon, link + content", "sess_kmeans": "k-means, session embeddings"}
vc = {"graphon_link": "#c0392b", "graphon_content": "#1e8449", "graphon_mix": "#d68910", "sess_kmeans": "#2471a3"}
fig, axs = plt.subplots(1, len(vs), figsize=(3.2 * len(vs), 3.0))
for ax, G in zip(np.atleast_1d(axs), vs):
    for ix in vn:
        s = tv[(tv.G == G) & (tv["index"] == ix)].sort_values("probes")
        ax.plot(s.frac_scored, s["cov@50"], marker="o", ms=2.5, color=vc[ix], label=vn[ix])
    ex = t[(t.G == G) & (t["index"] == "exhaustive")]["cov@50"].iloc[0]
    ax.axhline(ex, color="k", lw=0.8, ls="--")
    ax.set_xscale("log"); ax.set_title(f"{ntv[G]/1000:.0f}k turns"); ax.set_xlabel("fraction of memory scored")
np.atleast_1d(axs)[0].set_ylabel("coverage@50"); np.atleast_1d(axs)[0].legend(fontsize=6.5, loc="lower right")
fig.tight_layout(); fig.savefig(FIG / "index_ablation.png", dpi=200)
rows = []
for G in vs:
    ex = t[(t.G == G) & (t["index"] == "exhaustive")]["cov@50"].iloc[0]
    for ix in vn:
        s = tv[(tv.G == G) & (tv["index"] == ix)].sort_values("probes")
        f, c = s.frac_scored.to_numpy(), s["cov@50"].to_numpy()
        hit = np.where(c >= 0.95 * ex)[0]
        val = np.nan if len(hit) == 0 else (f[hit[0]] if hit[0] == 0 else float(np.exp(np.interp(
            0.95 * ex, [c[hit[0] - 1], c[hit[0]]], np.log([f[hit[0] - 1], f[hit[0]]])))))
        rows.append({"G": G, "turns": int(ntv[G]), "index": ix, "frac_for_95": val})
print(pd.DataFrame(rows).pivot(index=["G", "turns"], columns="index", values="frac_for_95").round(3).to_string())
# matched-budget paired comparisons at probes where content graphon and kmeans have ~ same frac
for G in vs:
    piv = v[v.G == G].pivot_table(index=["qid", "probes"], columns="index", values="cov@50")
    for p in (2, 4):
        s = piv.xs(p, level="probes")
        for a, b in [("graphon_content", "sess_kmeans"), ("graphon_content", "graphon_link")]:
            m_, lo, hi = boot_diff(s[a], s[b])
            print(f"G={G} probes={p} {a}-{b}: {m_:+.3f} [{lo:+.3f},{hi:+.3f}]")

# ---------- GNN with size-invariant features ----------
gn = pd.read_csv(R / "gnn_norm" / "per_question.csv")
hn = gn[gn.arm.str.startswith("hit@5")].groupby(["G", "arm"])["cov@50"].mean().unstack()
print("normalised features, hit@5"); print(hn.round(3).to_string())
tn = gn[gn.arm.isin(arms)].groupby(["G", "arm"])["cov@100"].mean().unstack()
print("normalised features, cov@100"); print(tn.round(3).to_string())
hn.to_csv(R / "gnn_norm" / "table_hit5.csv")
for G in sorted(gn.G.unique()):
    piv = gn[gn.G == G].pivot_table(index="qid", columns="arm", values="cov@50")
    for a, b in [("hit@5:gnn", "hit@5:mlp"), ("hit@5:lr_graphon", "hit@5:lr_base"), ("hit@5:heuristic", "hit@5:gnn")]:
        m_, lo, hi = boot_diff(piv[a], piv[b])
        print(f"norm G={G} {a} - {b}: {m_:+.3f} [{lo:+.3f},{hi:+.3f}]")

# two-panel router figure: raw vs per-memory standardised features
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
for ax, H, ttl in [(axs[0], hit5, "raw features"), (axs[1], hn, "features standardised per memory")]:
    for a, c in zip(lab, ["#7f8c8d", "#2471a3", "#c0392b", "#d68910", "#1e8449"]):
        y = H[f"hit@5:{a}"]
        ax.plot([ntg[G] / 1000 for G in y.index], y.values, marker="o", ms=3.5, color=c, label=lab[a])
    ax.set_xscale("log"); ax.set_xlabel("memory size (thousand turns)"); ax.set_title(ttl, fontsize=9)
axs[0].set_ylabel("gold session among top-5 sessions"); axs[0].legend(fontsize=6.5)
fig.tight_layout(); fig.savefig(FIG / "gnn_hit5.png", dpi=200)
