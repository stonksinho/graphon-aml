import numpy as np, pandas as pd, sys
from haystack import Haystack
from lme_haystack import lme_tables
from session_router import SessionMap
from steer import Searcher
from pools import pools
G = int(sys.argv[1]) if len(sys.argv) > 1 else 25
rows = []
for split in ("test", "test2"):
    turns, qa, T, Q, ents = lme_tables(group_size=G, split=split)
    for g in sorted(turns.conv.unique()):
        h = Haystack(turns, T, ents, [g]); S = Searcher(h, h.adjacency(("hier","next","ent","knn")))
        m = SessionMap(h, informative=True)
        idx = {t: i for i, t in enumerate(h.tid)}
        for qi, q in qa[qa.conv == g].iterrows():
            ev = np.array([idx[e] for e in q.evidence]); gold = set(h.sess_codes[ev])
            rel = S.relevance(q.question, Q[qi])
            for C, E in ((20, 5), (30, 10), (50, 15)):
                for name, p in pools(m, rel, C, E).items():
                    rows.append({"qid": f"{split}|{q.qid}", "cat": q.cat_name, "C": C, "pool": name,
                                 "all_gold": float(gold <= set(p)), "frac_gold": len(gold & set(p)) / len(gold)})
df = pd.DataFrame(rows); df.to_csv(f"../results/pool_coverage_G{G}.csv", index=False)
print(df.groupby(["C", "pool"])[["frac_gold", "all_gold"]].mean().round(3).to_string())
print(df[df.C == 30].pivot_table(index="cat", columns="pool", values="all_gold").round(3).to_string())
