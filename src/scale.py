"""Scaling test: merge held-out LongMemEval histories into memories of ~5k, ~12k and ~25k turns and
compare plain search, session routing, and session routing + graphon. Nothing is tuned here: the
graphon strength (g2=1, informative links) and the routers come from the dev split.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from haystack import Haystack
from heur_graphon import run as heur_run
from lme_haystack import lme_tables
from run_router import FEATS, collect, lr, search_rows

RES = Path(__file__).resolve().parents[1] / "results" / "scale"
RES.mkdir(parents=True, exist_ok=True)


def main():
    dt, dq, dT, dQ, de = lme_tables(split="dev")
    F = pd.concat([collect(Haystack(dt, dT, de, [g]), dq[dq.conv == g], dQ)[2] for g in sorted(dt.conv.unique())],
                  ignore_index=True)
    models = {n: lr().fit(F[c], F.label) for n, c in FEATS.items()}
    rows = []
    for G in (10, 25, 50):
        for split in ("test", "test2"):
            turns, qa, T, Q, ents = lme_tables(group_size=G, split=split)
            for g in sorted(turns.conv.unique()):
                t0 = time.time()
                h = Haystack(turns, T, ents, [g])
                sub = qa[qa.conv == g]
                for r in heur_run(h, sub, Q, True, [(0, 0), (0.0, 1.0)]):
                    r.update(G=G, split=split, family="heuristic"); rows.append(r)
                S, m, Fh, per_q = collect(h, sub, Q)
                for r in search_rows(S, m, Fh, per_q, models, h.n_turns):
                    if not r["arm"].startswith("hit:"):
                        r.update(G=G, split=split, family="router"); rows.append(r)
                print(f"G={G} {split} {g}: {h.n_turns} turns, {len(sub)} q, {time.time() - t0:.0f}s", flush=True)
            pd.DataFrame(rows).to_csv(RES / "per_question.csv", index=False)
    df = pd.DataFrame(rows)
    df["qkey"] = df.split + "|" + df.qid
    rng = np.random.default_rng(0)
    out = []
    for G in (10, 25, 50):
        d = df[df.G == G]
        for fam, a, b in [("heuristic", "g1=0,g2=0", "flat"), ("heuristic", "g1=0.0,g2=1.0", "g1=0,g2=0"),
                          ("router", "mix:router_base", "flat"), ("router", "mix:router_graphon", "mix:router_base"),
                          ("router", "mix:oracle", "flat")]:
            for col in ("cov@50", "cov@100", "cov@200"):
                s = d[d.family == fam].pivot_table(index="qkey", columns="arm", values=col)
                x = (s[a] - s[b]).to_numpy()
                bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
                out.append({"G": G, "turns": int(d.n_turns.mean()), "compare": f"{a} - {b}", "metric": col,
                            "delta": round(x.mean(), 3), "lo": round(np.percentile(bs, 2.5), 3),
                            "hi": round(np.percentile(bs, 97.5), 3)})
    o = pd.DataFrame(out)
    o.to_csv(RES / "deltas.csv", index=False)
    print(o.to_string(index=False))
    print(df.groupby(["G", "family", "arm"])[["cov@50", "cov@100", "cov@200"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
