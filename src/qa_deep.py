"""QA accuracy for deep mode (LLM session picking) vs plain search, held-out LongMemEval, ~12k-turn memories.
Both read 50 turns; same reader and official LongMemEval judge prompts as qa_eval.py."""
import json
import re

import numpy as np
import pandas as pd

from deep_mode import C, CACHE as DEEP_CACHE, E, G
from haystack import Haystack
from lme_haystack import lme_tables
from pools import pools
from qa_eval import RES, answer_prompt, context, run_items
from session_router import SessionMap
from steer import Searcher
from tune_lme import interleave

N_CTX = 50


def main():
    picks = {}
    for l in DEEP_CACHE.read_text().splitlines():
        r = json.loads(l); picks[r["key"]] = r["out"]
    items = []
    for split in ("test", "test2"):
        turns, qa, T, Q, ents = lme_tables(group_size=G, split=split)
        for g in sorted(turns.conv.unique()):
            h = Haystack(turns, T, ents, [g]); S = Searcher(h, h.adjacency(("hier", "next", "ent", "knn")))
            m = SessionMap(h, informative=True)
            for qi, q in qa[qa.conv == g].iterrows():
                rel = S.relevance(q.question, Q[qi])
                pool = pools(m, rel, C, E)["match"]
                pool = pool[np.random.default_rng(abs(hash(q.qid)) % 2**32).permutation(len(pool))]
                out = picks[f"{split}|{q.qid}|match"]
                try:
                    ids = json.loads(out).get("sessions", [])
                except Exception:  # noqa: BLE001
                    ids = re.findall(r"S(\d+)", out)
                picked = []
                for s in ids:
                    k = str(s).lstrip("S")
                    if k.isdigit() and int(k) < len(pool) and pool[int(k)] not in picked:
                        picked.append(pool[int(k)])
                flat = np.argsort(-rel)[:200]
                srank = {s: i for i, s in enumerate(picked)}
                cand = np.flatnonzero(np.isin(h.sess_codes, picked))
                routed = cand[np.lexsort((-rel[cand], [srank[s] for s in h.sess_codes[cand]]))]
                for arm, o in (("flat", flat[:N_CTX]), ("deep mode", interleave(flat, routed, N_CTX))):
                    items.append({"dataset": f"lmeG{G}", "arm": arm, "qid": f"{split}|{q.qid}", "cat": q.cat_name,
                                  "question": q.question, "gold": str(q.answer), "key": f"lmeG{G}|{arm}|{split}|{q.qid}",
                                  "answer_prompt": answer_prompt("lme", context(h.rows[o], turns), q.question, q.question_date)})
    # run_items judges with LongMemEval prompts whenever dataset != "locomo"
    df = run_items(items)
    df.to_csv(RES / "qa_deep_mode.csv", index=False)
    print(df.groupby("arm").agg(acc=("correct", "mean"), n=("correct", "size"), tok=("prompt_tokens", "mean")).round(3))
    p = df.pivot_table(index="qid", columns="arm", values="correct")
    from scipy.stats import binomtest
    w = int(((p["deep mode"] == 1) & (p["flat"] == 0)).sum()); l = int(((p["deep mode"] == 0) & (p["flat"] == 1)).sum())
    print(f"deep vs flat: +{w}/-{l}, McNemar p={binomtest(w, w + l).pvalue:.4f}")
    print(df.pivot_table(index="cat", columns="arm", values="correct").round(3))


if __name__ == "__main__":
    main()
