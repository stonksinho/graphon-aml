"""The graphon map of a haystack: blocks + a degree-corrected block-connection matrix.

Estimators (unsupervised; fitted on each haystack, no labels):
  nmf      NMF of the adjacency (A ~ W H): soft memberships W, block = argmax   [course: NMF]
  gmm      Gaussian mixture by EM on PCA of turn embeddings                    [course: GMM, PCA]
  kmeans   k-means on turn embeddings                                          [course: k-means]
  session  one block per session (contiguous control)
  random   random labels with the same block-size histogram as nmf (control)
B[a, b] = E_ab / (d_a d_b) * 2m  (DCSBM normalisation: >1 means more links than degrees alone explain).
"""
import warnings

import numpy as np
import scipy.sparse as sp
from sklearn.cluster import KMeans
from sklearn.decomposition import NMF, PCA
from sklearn.mixture import GaussianMixture


def default_K(n_turns):
    return int(np.clip(round(n_turns / 250), 6, 40))


def fit_blocks(h, method, K, A=None, seed=0):
    nt = h.n_turns
    if method == "nmf":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            W = NMF(K, init="nndsvda", max_iter=300, random_state=seed).fit_transform(A)
        return W.argmax(1)[:nt]
    if method == "gmm":
        Z = PCA(32, random_state=seed).fit_transform(h.X)
        return GaussianMixture(K, covariance_type="diag", random_state=seed).fit(Z).predict(Z)
    if method == "kmeans":
        return KMeans(K, n_init=3, random_state=seed).fit_predict(h.X)
    if method == "session":
        return h.sess_codes.copy()
    raise ValueError(method)


def random_like(labels, seed=0):
    return np.random.default_rng(seed).permutation(labels)


def block_matrix(A_turns, labels):
    """A_turns: turn x turn adjacency (sparse). Returns DCSBM-normalised B (K x K)."""
    K = labels.max() + 1
    M = sp.csr_matrix((np.ones(len(labels)), (np.arange(len(labels)), labels)), shape=(len(labels), K))
    E = (M.T @ A_turns @ M).toarray()
    d = E.sum(1)
    two_m = d.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        B = np.where(np.outer(d, d) > 0, E * two_m / np.outer(d, d), 0.0)
    return B
