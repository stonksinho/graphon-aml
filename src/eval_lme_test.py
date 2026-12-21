"""Held-out test on LongMemEval-S questions 150-299 (never used for tuning or training),
merged 10 per memory (~5k turns). All settings frozen from the dev split (questions 0-149).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from final_steer import evaluate as steer_eval, frozen_config
from haystack import Haystack
from heur_graphon import run as heur_run
from lme_haystack import lme_tables
from run_router import FEATS, collect, lr, search_rows

import sys
SPLIT = sys.argv[1] if len(sys.argv) > 1 else "test"
RES = Path(__file__).resolve().parents[1] / "results" / ("lme_test" if SPLIT == "test" else f"lme_{SPLIT}")
RES.mkdir(parents=True, exist_ok=True)


def main():
    # router trained on dev
    dt, dq, dT, dQ, de = lme_tables(split="dev")
    F = pd.concat([collect(Haystack(dt, dT, de, [g]), dq[dq.conv == g], dQ)[2] for g in sorted(dt.conv.unique())],
                  ignore_index=True)
    models = {n: lr().fit(F[c], F.label) for n, c in FEATS.items()}
    cfg = frozen_config()
    turns, qa, T, Q, ents = lme_tables(split=SPLIT)
    rows = []
    for g in sorted(turns.conv.unique()):
        h = Haystack(turns, T, ents, [g])
        sub = qa[qa.conv == g]
        for r in steer_eval(h, sub, Q, cfg):
            r["family"] = "turn-level steering"; rows.append(r)
        S, m, Fh, per_q = collect(h, sub, Q)
        for r in search_rows(S, m, Fh, per_q, models, h.n_turns):
            r["family"] = "learned session router"; rows.append(r)
        for r in heur_run(h, sub, Q, True, [(0, 0), (0.0, 1.0)]):
            r["family"] = "session heuristic (+graphon g2=1)"; rows.append(r)
        print(g, flush=True)
    df = pd.DataFrame(rows)
    df = df[~df.arm.str.startswith("hit:")]
    df.to_csv(RES / "per_question.csv", index=False)
    tab = df.groupby(["family", "arm"])[["cov@10", "cov@25", "cov@50", "cov@100", "cov@200"]].mean().round(3)
    tab.to_csv(RES / "summary.csv")
    print(tab.to_string())
    rng = np.random.default_rng(0)
    out = []
    for fam, a, b in [("turn-level steering", "mix:nmf_nonknn", "flat"), ("turn-level steering", "mix:random", "flat"),
                      ("turn-level steering", "mix:session", "flat"), ("turn-level steering", "mix:oracle", "flat"),
                      ("learned session router", "mix:router_base", "flat"),
                      ("learned session router", "mix:router_graphon", "mix:router_base"),
                      ("session heuristic (+graphon g2=1)", "g1=0,g2=0", "flat"),
                      ("session heuristic (+graphon g2=1)", "g1=0.0,g2=1.0", "g1=0,g2=0")]:
        s = df[df.family == fam].pivot_table(index="qid", columns="arm", values="cov@50")
        for col in ("cov@50",):
            x = (s[a] - s[b]).to_numpy()
            bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
            out.append({"compare": f"{a} - {b}", "delta_cov@50": round(x.mean(), 3),
                        "lo": round(np.percentile(bs, 2.5), 3), "hi": round(np.percentile(bs, 97.5), 3)})
    o = pd.DataFrame(out); o.to_csv(RES / "deltas.csv", index=False); print(o.to_string(index=False))


if __name__ == "__main__":
    main()
