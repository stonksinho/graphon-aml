"""Freeze the LME-tuned settings, then score LoCoMo-concat once (sizes 1, 2, 5, 10).

Selection rule (fixed before looking at LoCoMo): for each block type, the (arm, hp) with the best
mean coverage@50 on the merged LongMemEval dev haystacks. Controls use the NMF winner's hp.
Extra control added now: mix:graph = interleave flat with uniform graph traversal (no blocks), to
separate "blocks help" from "mixing in graph neighbours helps".
"""
from pathlib import Path

import numpy as np
import pandas as pd

from graphon_map import block_matrix, fit_blocks, random_like
from haystack import Haystack, locomo_tables
from lme_haystack import lme_tables
from run_steer import turn_adj
from steer import DEFAULTS, Searcher
from tune_lme import interleave

RES = Path(__file__).resolve().parents[1] / "results" / "steer"
BUDGETS = (10, 25, 50, 100, 200)


def frozen_config():
    t = pd.read_csv(RES / "lme_tuning_summary.csv")
    t = t[t.arm.isin(["steer", "mix", "route"])]
    t["btype"] = t.labels.str.split("|").str[0]
    best = t.sort_values("cov@50", ascending=False).groupby("btype").head(1).set_index("btype")
    return best


def parse(hp):
    d = dict(kv.split("=") for kv in hp.split(","))
    return {k2: float(v) for k, v in d.items() for k2 in [{"a": "alpha", "t": "tau", "r": "r"}[k]]}


def blocks_for(h, labels_name, seed=0):
    method, krule = labels_name.split("|")
    n = h.n_turns
    K = max(6, round(n / 250)) if krule == "n/250" else max(6, round(n / 100))
    if method == "nmf_nonknn":
        return fit_blocks(h, "nmf", K, A=h.adjacency(("hier", "next", "ent")), seed=seed)
    if method == "nmf_all":
        return fit_blocks(h, "nmf", K, A=h.adjacency(("hier", "next", "ent", "knn")), seed=seed)
    if method == "kmeans":
        return fit_blocks(h, "kmeans", K, seed=seed)
    if method == "session":
        return fit_blocks(h, "session", 0)
    raise ValueError(method)


def evaluate(h, qa_sub, Q, cfg, seed=0):
    S = Searcher(h, h.adjacency(("hier", "next", "ent", "knn")))
    A_tt = turn_adj(h, ("hier", "next", "ent", "knn"))
    nmf_row = cfg.loc[[b for b in cfg.index if b.startswith("nmf")]].sort_values("cov@50").iloc[-1]
    labs, specs = {}, {}
    for btype, row in cfg.iterrows():
        if btype == "random":
            continue
        labs[btype] = blocks_for(h, row.labels, seed)
        specs[btype] = (row.arm, parse(row.hp))
    gname = nmf_row.labels.split("|")[0]
    labs["random"] = random_like(labs[gname], seed)
    specs["random"] = (nmf_row.arm, parse(nmf_row.hp))
    Bs = {k: block_matrix(A_tt, v) for k, v in labs.items()}
    links = {k: np.tanh(np.log(np.maximum(B, 1e-3))) for k, B in Bs.items()}
    idx = {t: i for i, t in enumerate(h.tid)}
    rows = []
    for qi, q in qa_sub.iterrows():
        ev = np.array([idx[e] for e in q.evidence])
        rel = S.relevance(q.question, Q[qi])
        flat = S.flat(rel, 200)
        graph = S.best_first(rel, 200, DEFAULTS)
        orders = {"flat": flat, "graph": graph, "mix:graph": interleave(flat, graph, 200)}
        for b, lab in labs.items():
            arm, hp = specs[b]
            p = {**DEFAULTS, **hp}
            if "r" in hp:
                p["r"] = int(hp["r"])
            for name, bs in ((b, S.block_score(rel, lab, Bs[b], p)),) + (
                    (("oracle", S.block_score(rel, lab, Bs[b], p, gold_blocks=set(lab[ev]))),) if b == gname else ()):
                if arm == "route":
                    o = S.route(rel, lab, bs, 200, p["r"])
                else:
                    st = S.best_first(rel, 200, p, lab, bs, links[b])
                    o = st if arm == "steer" else interleave(flat, st, 200)
                orders[f"{arm}:{name}"] = o
        for arm, o in orders.items():
            pos = {j: k for k, j in enumerate(o)}
            rk = np.array([pos.get(e, 10**9) for e in ev])
            rows.append({"qid": q.qid, "cat": q.cat_name, "arm": arm, "n_turns": h.n_turns,
                         **{f"cov@{N}": float(np.mean(rk < N)) for N in BUDGETS}})
    return rows


def main():
    cfg = frozen_config()
    print("Frozen config (chosen on LongMemEval dev):\n", cfg[["arm", "labels", "hp", "cov@50"]].to_string(), flush=True)
    cfg.to_csv(RES / "frozen_config.csv")
    # Dev numbers incl. the new mix:graph control
    turns, qa, T, Q, ents = lme_tables()
    dev = []
    for g in sorted(turns.conv.unique()):
        dev += evaluate(Haystack(turns, T, ents, [g]), qa[qa.conv == g], Q, cfg)
    dev = pd.DataFrame(dev)
    cols = [f"cov@{N}" for N in BUDGETS]
    print("\nLongMemEval dev (merged ~4.9k-turn memories)\n", dev.groupby("arm")[cols].mean().round(3).to_string(), flush=True)
    dev.to_csv(RES / "final_lme_dev_per_question.csv", index=False)
    # Test once on LoCoMo-concat
    turns, sessions, qa, T, Q, ents = locomo_tables()
    convs = sorted(turns.conv.unique())
    test = []
    for size in (1, 2, 5, 10):
        for i in range(0, len(convs), size):
            g = convs[i:i + size]
            rows = evaluate(Haystack(turns, T, ents, g), qa[qa.conv.isin(g)], Q, cfg)
            for r in rows:
                r["size"] = size
            test += rows
        print("size", size, "done", flush=True)
    test = pd.DataFrame(test)
    test.to_csv(RES / "final_locomo_per_question.csv", index=False)
    tab = test.groupby(["size", "arm"])[cols].mean().round(3)
    tab.to_csv(RES / "final_locomo_by_size_arm.csv")
    print("\nLoCoMo-concat TEST\n", tab.to_string())


if __name__ == "__main__":
    main()
