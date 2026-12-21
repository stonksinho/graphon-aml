"""Deep mode: an LLM (DeepSeek) reads short previews of C candidate sessions and picks the useful ones.
The pool is built either from matches only or with graphon-linked sessions (pools.py), equal size.
Reading order = turns of the picked sessions (LLM order, then relevance) interleaved with plain search.
"""
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from haystack import Haystack
from llm import chat
from lme_haystack import lme_tables
from pools import pools
from session_router import SessionMap
from steer import Searcher
from tune_lme import interleave

RES = Path(__file__).resolve().parents[1] / "results" / "deep"
RES.mkdir(parents=True, exist_ok=True)
CACHE = RES / "llm_cache.jsonl"
G, C, E = 25, 30, 10
POOLS = ("match", "graphon")


def preview(h, turns, s, rel, k=3, n=300):
    idx = np.flatnonzero(h.sess_codes == s)
    top = idx[np.argsort(-rel[idx])[:k]]
    rows = turns.loc[h.rows[top]]
    date = rows.date.iloc[0]
    return date, " | ".join(f"{sp}: {tx[:n]}" for sp, tx in zip(rows.speaker, rows.text))


def prompt(question, qdate, items):
    lines = "\n".join(f"[S{i}] ({d}) {p}" for i, (d, p) in enumerate(items))
    return ("You help a memory system decide which past chat sessions to read. Below is a question asked on "
            f"{qdate} and previews of candidate sessions (a few lines each). Pick the sessions that are likely to contain "
            "information needed to answer, including sessions needed for counting, comparing or ordering events, or for "
            "the most recent value. Return JSON {\"sessions\": [\"S..\", ...]} with at most 8 ids, most useful first.\n\n"
            f"Question: {question}\n\nCandidates:\n{lines}")


def load_cache():
    c = {}
    if CACHE.exists():
        for l in CACHE.read_text().splitlines():
            r = json.loads(l); c[r["key"]] = r
    return c


def main():
    rows, jobs = [], []
    for split in ("test", "test2"):
        turns, qa, T, Q, ents = lme_tables(group_size=G, split=split)
        for g in sorted(turns.conv.unique()):
            h = Haystack(turns, T, ents, [g]); S = Searcher(h, h.adjacency(("hier", "next", "ent", "knn")))
            m = SessionMap(h, informative=True)
            idx = {t: i for i, t in enumerate(h.tid)}
            for qi, q in qa[qa.conv == g].iterrows():
                ev = np.array([idx[e] for e in q.evidence])
                rel = S.relevance(q.question, Q[qi])
                ps = pools(m, rel, C, E)
                for name in POOLS:
                    pool = ps[name]
                    perm = np.random.default_rng(abs(hash(q.qid)) % 2**32).permutation(len(pool))  # hide pool origin/order
                    pool = pool[perm]
                    items = [preview(h, turns, s, rel) for s in pool]
                    jobs.append({"key": f"{split}|{q.qid}|{name}", "prompt": prompt(q.question, q.question_date, items)})
                    rows.append({"key": f"{split}|{q.qid}|{name}", "qid": f"{split}|{q.qid}", "cat": q.cat_name,
                                 "pool_name": name, "pool": pool, "rel": rel, "codes": h.sess_codes, "ev": ev})
            print(split, g, flush=True)
    cache = load_cache()
    todo = [j for j in jobs if j["key"] not in cache]
    print(len(jobs), "jobs,", len(todo), "to call", flush=True)

    def work(j):
        out, use, _ = chat([{"role": "user", "content": j["prompt"]}], max_tokens=120, json_mode=True)
        return {"key": j["key"], "out": out, "prompt_tokens": use["prompt_tokens"]}

    with ThreadPoolExecutor(8) as ex, CACHE.open("a") as f:
        for r in ex.map(work, todo):
            f.write(json.dumps(r) + "\n"); f.flush()
    cache = load_cache()
    res = []
    for r in rows:
        c = cache[r["key"]]
        try:
            ids = json.loads(c["out"]).get("sessions", [])
        except Exception:  # noqa: BLE001
            ids = re.findall(r"S(\d+)", c["out"])
        picked = []
        for s in ids:
            k = int(str(s).lstrip("S")) if str(s).lstrip("S").isdigit() else -1
            if 0 <= k < len(r["pool"]) and r["pool"][k] not in picked:
                picked.append(r["pool"][k])
        rel, codes, ev = r["rel"], r["codes"], r["ev"]
        flat = np.argsort(-rel)[:200]
        srank = {s: i for i, s in enumerate(picked)}
        cand = np.flatnonzero(np.isin(codes, picked))
        routed = cand[np.lexsort((-rel[cand], [srank[s] for s in codes[cand]]))]
        gold = set(codes[ev])
        for arm, o in (("flat", flat), ("llm_pick", interleave(flat, routed, 200)), ("llm_pick_only", np.r_[routed, [x for x in flat if x not in set(routed)]][:200])):
            if arm == "flat" and r["pool_name"] != "match":
                continue
            pos = {j: k for k, j in enumerate(o)}
            rk = np.array([pos.get(e, 10**9) for e in ev])
            res.append({"qid": r["qid"], "cat": r["cat"], "pool": r["pool_name"] if arm != "flat" else "-", "arm": arm,
                        "picked_all_gold": float(gold <= set(picked)), "pool_all_gold": float(gold <= set(r["pool"])),
                        "prompt_tokens": c["prompt_tokens"],
                        **{f"cov@{N}": float(np.mean(rk < N)) for N in (10, 25, 50, 100)}})
    df = pd.DataFrame(res); df.to_csv(RES / "per_question.csv", index=False)
    print(df.groupby(["arm", "pool"])[["cov@10", "cov@25", "cov@50", "cov@100", "picked_all_gold", "pool_all_gold", "prompt_tokens"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
