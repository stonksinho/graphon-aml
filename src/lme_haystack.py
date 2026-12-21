"""Merged LongMemEval-S haystacks for tuning (dev set). LoCoMo is never used here.

Several questions' chat histories are merged into one memory, de-duplicating sessions shared between
haystacks, so the dev memories reach LoCoMo-concat scale (~5k turns for 10 questions).
"""
import numpy as np
import pandas as pd

from corpus import load_lme
from embed import st_vectors
from graph import entities


def lme_tables(group_size=10, split="dev"):
    """split 'dev' = questions 0-149 (tuning/training); 'test' = questions 150-299 (held out)."""
    start, n, sfx = {"dev": (0, 150, ""), "test": (150, 150, "_test"), "test2": (300, 170, "_test2")}[split]
    turns, sessions, qa = load_lme(start=start, n_questions=n)
    T = st_vectors(turns.text.tolist(), f"lme{sfx}_turns128", "bge", max_len=128)
    Q = st_vectors(qa.question.tolist(), f"lme{sfx}_questions128", "bge", query=True, max_len=128)
    ents = entities(turns, f"lme{sfx}_entities", max_chars=400)
    return merge(turns, qa, T, Q, ents, group_size)


def merge(turns, qa, T, Q, ents, group_size):
    turns = turns.copy()
    turns["sid_raw"] = turns.sid.str.split("/", n=1).str[1]
    turns["ctid"] = turns.sid_raw + "/" + turns.pos.astype(str)
    qconv = {c: f"g{i // group_size:02d}" for i, c in enumerate(qa.conv)}
    turns["group"] = turns.conv.map(qconv)
    tid2c = dict(zip(turns.tid, turns.ctid))
    m = turns.drop_duplicates(["group", "ctid"]).copy()
    m["conv"] = m.group
    m["tid"] = m.group + "/" + m.ctid
    m["sid"] = m.group + "/" + m.sid_raw
    m["stext"] = m.text
    qa = qa.copy()
    qa["conv"] = qa.conv.map(qconv)
    qa["evidence"] = [[f"{g}/{tid2c[e]}" for e in ev] for g, ev in zip(qa.conv, qa.evidence)]
    return m, qa, T, Q, ents



def lme_pool(group_size):
    """All 320 held-out questions (splits test + test2) as one pool, merged `group_size` histories per memory.
    The two splits are consecutive slices of the same shuffled question list, so their cached arrays concatenate."""
    turns, sessions, qa = load_lme(start=150, n_questions=320)
    T = np.concatenate([st_vectors([], f"lme{s}_turns128", "bge") for s in ("_test", "_test2")])
    Q = np.concatenate([st_vectors([], f"lme{s}_questions128", "bge", query=True) for s in ("_test", "_test2")])
    ents = list(entities(None, "lme_test_entities")) + list(entities(None, "lme_test2_entities"))
    assert len(T) == len(turns) == len(ents) and len(Q) == len(qa)
    return merge(turns, qa, T, Q, ents, group_size)
