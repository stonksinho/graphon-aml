"""Load LoCoMo into flat tables of turns, sessions and QA (with evidence turn ids)."""
import json
import re
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data" / "locomo10.json"
CATEGORY = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop", 5: "adversarial"}


def _parse_evidence(ev):
    """Evidence ids are mostly 'D3:12' but a few are glued or malformed ('D8:6; D9:17', 'D:11:26')."""
    out = []
    for e in ev:
        for m in re.finditer(r"D:?(\d+):(\d+)", e):
            out.append(f"D{m.group(1)}:{m.group(2)}")
    return out


def load(path=DATA):
    raw = json.loads(Path(path).read_text())
    turns, sessions, qa = [], [], []
    for conv in raw:
        cid = conv["sample_id"]
        c = conv["conversation"]
        snums = sorted(int(k.split("_")[1]) for k in c if re.fullmatch(r"session_\d+", k))
        for s in snums:
            sid = f"{cid}/S{s}"
            sessions.append({"conv": cid, "session": s, "sid": sid, "date": c[f"session_{s}_date_time"]})
            for i, t in enumerate(c[f"session_{s}"]):
                text = t["text"]
                if t.get("blip_caption"):
                    text += f" [shares a photo: {t['blip_caption']}]"
                turns.append({"conv": cid, "session": s, "sid": sid, "pos": i, "dia_id": t["dia_id"],
                              "tid": f"{cid}/{t['dia_id']}", "speaker": t["speaker"], "text": text,
                              "date": c[f"session_{s}_date_time"]})
        for j, q in enumerate(conv["qa"]):
            qa.append({"conv": cid, "qid": f"{cid}/q{j}", "question": q["question"],
                       "answer": q.get("answer", q.get("adversarial_answer")),
                       "category": q["category"], "cat_name": CATEGORY[q["category"]],
                       "evidence": [f"{cid}/{e}" for e in _parse_evidence(q["evidence"])]})
    turns, sessions, qa = pd.DataFrame(turns), pd.DataFrame(sessions), pd.DataFrame(qa)
    valid = set(turns.tid)
    qa["evidence"] = qa.evidence.apply(lambda ev: [e for e in ev if e in valid])
    # Adversarial (cat 5) questions have no true answer; questions with no valid evidence can't be scored.
    qa = qa[(qa.category != 5) & (qa.evidence.str.len() > 0)].reset_index(drop=True)
    return turns, sessions, qa


if __name__ == "__main__":
    t, s, q = load()
    print(f"{len(t)} turns, {len(s)} sessions, {len(q)} questions over {t.conv.nunique()} conversations")
    print(q.cat_name.value_counts().to_string())
    print(t.groupby("conv").size().to_string())
