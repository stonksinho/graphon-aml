"""Datasets in one common format: turns, sessions, qa (evidence = list of turn ids).

  locomo  LoCoMo (10 long human-human conversations). TEST ONLY.
  lme     LongMemEval-S (user-assistant chat histories, turns flagged has_answer). TRAINING.
          Each question has its own haystack of ~50 sessions, so one "conv" = one question's haystack.
"""
import json
import random
from pathlib import Path

import pandas as pd

from data import load as load_locomo

LME = Path(__file__).resolve().parents[1] / "data" / "lme" / "longmemeval_s_cleaned.json"


def load_lme(n_questions=150, seed=0, start=0):
    raw = [q for q in json.loads(LME.read_text()) if not q["question_id"].endswith("_abs")]  # drop abstention
    random.Random(seed).shuffle(raw)
    turns, sessions, qa = [], [], []
    for q in raw[start:start + n_questions]:
        cid = f"lme-{q['question_id']}"
        ev = []
        for sid_raw, date, sess in zip(q["haystack_session_ids"], q["haystack_dates"], q["haystack_sessions"]):
            sid = f"{cid}/{sid_raw}"
            sessions.append({"conv": cid, "sid": sid, "date": date})
            for i, t in enumerate(sess):
                tid = f"{sid}/{i}"
                turns.append({"conv": cid, "sid": sid, "pos": i, "tid": tid, "speaker": t["role"],
                              "text": t["content"], "date": date})
                if t.get("has_answer"):
                    ev.append(tid)
        qa.append({"conv": cid, "qid": f"{cid}/q", "question": q["question"], "answer": q["answer"],
                   "cat_name": q["question_type"], "evidence": ev,
                   "question_date": q.get("question_date", "")})
    turns, sessions, qa = pd.DataFrame(turns), pd.DataFrame(sessions), pd.DataFrame(qa)
    qa = qa[qa.evidence.str.len() > 0].reset_index(drop=True)
    return turns, sessions, qa


def load(name):
    if name == "locomo":
        return load_locomo()
    if name == "lme":
        return load_lme()
    raise ValueError(name)


if __name__ == "__main__":
    for n in ("locomo", "lme"):
        t, s, q = load(n)
        print(n, len(t), "turns", len(s), "sessions", len(q), "questions",
              f"{q.evidence.str.len().mean():.2f} evidence turns/q")
        print(q.cat_name.value_counts().to_string())
