"""Fit a graphon (block model) to each conversation graph, with methods from the course.

1. NMF of the adjacency: A ~ W H, node block = argmax of W's row. Low-rank graphon estimate.
2. Gaussian mixture (EM) on PCA-reduced node embeddings, K chosen by BIC.
Either labelling gives the K x K block-density matrix P[a, b] = edges(a, b) / pairs(a, b):
the step-function graphon, i.e. the compressed map of the memory.
"""
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import NMF, PCA
from sklearn.mixture import GaussianMixture

RES = Path(__file__).resolve().parents[1] / "results"


def nmf_blocks(A, K, seed=0):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        W = NMF(K, init="nndsvda", max_iter=500, random_state=seed).fit_transform(A)
    return W.argmax(1), W


def gmm_blocks(X, Ks=range(4, 25, 2), dim=20, seed=0):
    Z = PCA(dim, random_state=seed).fit_transform(X)
    fits = [GaussianMixture(k, covariance_type="diag", random_state=seed, n_init=2).fit(Z) for k in Ks]
    bics = [f.bic(Z) for f in fits]
    best = fits[int(np.argmin(bics))]
    return best.predict(Z), dict(zip(Ks, bics)), best.n_components


def block_density(A, labels, K=None):
    K = K or labels.max() + 1
    M = np.eye(K)[labels]                      # n x K one-hot
    E = M.T @ (A @ M)                          # edge counts between blocks (x2 on diagonal)
    sizes = M.sum(0)
    pairs = np.outer(sizes, sizes) - np.diag(sizes)
    with np.errstate(divide="ignore", invalid="ignore"):
        P = np.where(pairs > 0, E / pairs, 0.0)
    return P, sizes


def plot_graphon(P, sizes, title, path):
    order = np.argsort(-np.diag(P))
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    im = ax.imshow(P[np.ix_(order, order)], cmap="viridis")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("block"); ax.set_ylabel("block")
    fig.colorbar(im, ax=ax, label="edge density")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


if __name__ == "__main__":
    import pandas as pd
    from graph import build_all
    from embed import st_vectors
    turns, sessions, qa, graphs = build_all()
    emb = st_vectors(turns.text.tolist(), "turns", "bge")
    rows = []
    for c, g in graphs.items():
        A = g.A_all.toarray()
        lab_nmf, _ = nmf_blocks(A, K=12)
        P_nmf, sz = block_density(A, lab_nmf, 12)
        X = emb[g.turn_rows]
        lab_gmm, bics, k_best = gmm_blocks(X)
        At = A[: g.n_turns, : g.n_turns]
        P_gmm, _ = block_density(At, lab_gmm, k_best)
        # How "blocky" is it? ratio of mean within-block to mean between-block density.
        def assort(P):
            off = P[~np.eye(len(P), dtype=bool)]
            return np.diag(P).mean() / max(off.mean(), 1e-9)
        rows.append({"conv": c, "nmf_K": 12, "nmf_assort": assort(P_nmf), "nmf_min_block": int(sz.min()),
                     "gmm_K_bic": k_best, "gmm_assort": assort(P_gmm)})
        if c == "conv-26":
            plot_graphon(P_nmf, sz, f"{c}: NMF graphon (K=12)", RES / "graphon_nmf_conv-26.png")
            plot_graphon(P_gmm, None, f"{c}: GMM graphon (K={k_best} by BIC)", RES / "graphon_gmm_conv-26.png")
            fig, ax = plt.subplots(figsize=(4, 3))
            ax.plot(list(bics), list(bics.values()), "o-"); ax.set_xlabel("K"); ax.set_ylabel("BIC")
            ax.set_title(f"{c}: GMM model selection", fontsize=9); fig.tight_layout()
            fig.savefig(RES / "gmm_bic_conv-26.png", dpi=150); plt.close(fig)
    df = pd.DataFrame(rows).round(2)
    print(df.to_string(index=False))
    df.to_csv(RES / "graphon_fit_stats.csv", index=False)
