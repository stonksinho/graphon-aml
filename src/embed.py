"""Text representations: BM25 tokens, LSA (TF-IDF + truncated SVD) and spaCy word-vector averages.

Sentence-transformers would be the usual dense encoder, but its weights are not reachable from this
environment, so the dense baselines use LSA and spaCy en_core_web_md vectors instead.
"""
import re
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import normalize

CACHE = Path(__file__).resolve().parents[1] / "cache"
CACHE.mkdir(exist_ok=True)


def tokenize(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in ENGLISH_STOP_WORDS]


def lsa(turn_texts, query_texts, dim=256, seed=0):
    tf = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, sublinear_tf=True, min_df=2)
    X = tf.fit_transform(turn_texts)
    svd = TruncatedSVD(dim, random_state=seed).fit(X)
    return normalize(svd.transform(X)), normalize(svd.transform(tf.transform(query_texts)))


def spacy_vectors(texts, name):
    f = CACHE / f"spacy_{name}.npy"
    if f.exists():
        return np.load(f)
    import spacy
    nlp = spacy.load("en_core_web_md", disable=["parser", "ner", "lemmatizer", "tagger", "attribute_ruler"])
    V = np.zeros((len(texts), 300), dtype=np.float32)
    for i, doc in enumerate(nlp.pipe(texts, batch_size=256)):
        toks = [t.vector for t in doc if t.has_vector and not t.is_stop and not t.is_punct]
        if toks:
            V[i] = np.mean(toks, axis=0)
    V = normalize(V)
    np.save(f, V)
    return V


ST_MODELS = {"minilm": ("sentence-transformers/all-MiniLM-L6-v2", ""),
             "bge": ("BAAI/bge-small-en-v1.5", "Represent this sentence for searching relevant passages: ")}


def st_vectors(texts, name, model="bge", query=False, max_len=None):
    """Sentence-transformer embeddings (normalised), cached. BGE wants an instruction prefix on queries."""
    f = CACHE / f"{model}_{name}.npy"
    if f.exists():
        return np.load(f)
    from sentence_transformers import SentenceTransformer
    path, prefix = ST_MODELS[model]
    m = SentenceTransformer(path, device="cpu")
    if max_len:
        m.max_seq_length = max_len
    V = m.encode([(prefix if query else "") + t for t in texts], batch_size=64,
                 normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    np.save(f, V)
    return V
