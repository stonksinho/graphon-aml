"""LLM answer + LLM judge on top of retrieval (DeepSeek reads and grades; same model for every arm).

LoCoMo: 200 questions (50 per category), memory = all 10 conversations merged (~5.9k turns).
  arms: flat (top-50 turns), session routing (session heuristic interleaved with flat, 50 turns),
        full context (the question's own conversation, every turn)
  judge: Mem0 J prompt (lenient, comparable to vendors' LoCoMo numbers)
LongMemEval held-out (150 questions, ~4.9k-turn merged memories):
  arms: flat, learned router without graphon, learned router with graphon (50 turns each)
  judge: official LongMemEval type-specific yes/no prompts (strict)
Context turns are shown in time order with session dates; each turn is cut to 600 characters.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from haystack import Haystack, locomo_tables
from lme_haystack import lme_tables
from llm import chat
from run_router import FEATS, collect, lr
from session_router import SessionMap
from steer import Searcher
from tune_lme import interleave

RES = Path(__file__).resolve().parents[1] / "results" / "qa"
RES.mkdir(parents=True, exist_ok=True)
CACHE = RES / "llm_cache.jsonl"
N_CTX = 50

J_PROMPT = """Your task is to label an answer to a question as 'CORRECT' or 'WRONG'. You will be given the following data:
    (1) a question (posed by one user to another user), 
    (2) a 'gold' (ground truth) answer, 
    (3) a generated answer
which you will score as CORRECT/WRONG.

The point of the question is to ask about something one user should know about the other user based on their prior conversations.
The gold answer will usually be a concise and short answer that includes the referenced topic, for example:
Question: Do you remember what I got the last time I went to Hawaii?
Gold answer: A shell necklace
The generated answer might be much longer, but you should be generous with your grading - as long as it touches on the same topic as the gold answer, it should be counted as CORRECT. 

For time related questions, the gold answer will be a specific date, month, year, etc. The generated answer might be much longer or use relative time references (like "last Tuesday" or "next month"), but you should be generous with your grading - as long as it refers to the same date or time period as the gold answer, it should be counted as CORRECT. Even if the format differs (e.g., "May 7th" vs "7 May"), consider it CORRECT if it's the same date.

Now it's time for the real question:
Question: {question}
Gold answer: {gold_answer}
Generated answer: {generated_answer}

First, provide a short (one sentence) explanation of your reasoning, then finish with CORRECT or WRONG. 
Do NOT include both CORRECT and WRONG in your response, or it will break the evaluation script.

Just return the label CORRECT or WRONG in a json format with the key as "label"."""

LME_BASE = ("I will give you a question, a correct answer, and a response from a model. Please answer yes if the response "
            "contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or "
            "contains all the intermediate steps to get the correct answer, you should also answer yes. If the response "
            "only contains a subset of the information required by the answer, answer no. ")
LME_TEMPORAL = ("In addition, do not penalize off-by-one errors for the number of days. If the question asks for the number "
                "of days/weeks/months, etc., and the model makes off-by-one errors (e.g., predicting 19 days when the answer "
                "is 18), the model's response is still correct. ")
LME_KU = ("I will give you a question, a correct answer, and a response from a model. Please answer yes if the response "
          "contains the correct answer. Otherwise, answer no. If the response contains some previous information along with "
          "an updated answer, the response should be considered as correct as long as the updated answer is the required answer.")
LME_PREF = ("I will give you a question, a rubric for desired personalized response, and a response from a model. Please answer "
            "yes if the response satisfies the desired response. Otherwise, answer no. The model does not need to reflect all "
            "the points in the rubric. The response is correct as long as it recalls and utilizes the user's personal "
            "information correctly.")


def lme_judge_prompt(cat, q, a, resp):
    if cat == "single-session-preference":
        return f"{LME_PREF}\n\nQuestion: {q}\n\nRubric: {a}\n\nModel Response: {resp}\n\nIs the model response correct? Answer yes or no only."
    head = LME_KU if cat == "knowledge-update" else LME_BASE + (LME_TEMPORAL if cat == "temporal-reasoning" else "")
    return f"{head}\n\nQuestion: {q}\n\nCorrect Answer: {a}\n\nModel Response: {resp}\n\nIs the model response correct? Answer yes or no only."


def answer_prompt(dataset, ctx, question, qdate):
    if dataset == "locomo":
        return ("You are an intelligent memory assistant tasked with retrieving accurate information from conversation memories.\n"
                "Use only the memories below. Each line starts with the date of its session. If memories contradict, prefer the "
                "most recent. Convert relative time references (e.g. 'last year', 'yesterday') into specific dates using the "
                "session date. The answer should be less than 5-6 words.\n\n"
                f"Memories:\n{ctx}\n\nQuestion: {question}\nAnswer:")
    return ("I will give you several history chats between you and a user. Please answer the question based on the relevant "
            f"chat history.\n\nHistory Chats:\n\n{ctx}\n\nCurrent Date: {qdate}\nQuestion: {question}\nAnswer:")


def context(turn_rows, turns, order_cols=("date_key", "sid", "pos")):
    t = turns.loc[turn_rows].copy()
    t["date_key"] = pd.to_datetime(t.date.str.replace(r"\s*\(\w+\)", "", regex=True), errors="coerce", format="mixed")
    t = t.sort_values(list(order_cols))
    return "\n".join(f"[{d}] {s}: {x[:600]}" for d, s, x in zip(t.date, t.speaker, t.text))


def load_cache():
    c = {}
    if CACHE.exists():
        for line in CACHE.read_text().splitlines():
            r = json.loads(line); c[r["key"]] = r
    return c


def run_items(items):
    cache = load_cache()
    todo = [it for it in items if it["key"] not in cache]
    print(f"{len(items)} items, {len(todo)} to call", flush=True)

    def work(it):
        ans, use, model = chat([{"role": "user", "content": it["answer_prompt"]}], max_tokens=300)
        if it["dataset"] == "locomo":
            jp = J_PROMPT.format(question=it["question"], gold_answer=it["gold"], generated_answer=ans)
            jr, _, _ = chat([{"role": "user", "content": jp}], max_tokens=200, json_mode=True)
            try:
                correct = json.loads(jr).get("label", "").upper() == "CORRECT"
            except Exception:  # noqa: BLE001
                correct = "CORRECT" in jr.upper() and "WRONG" not in jr.upper()
        else:
            jr, _, _ = chat([{"role": "user", "content": lme_judge_prompt(it["cat"], it["question"], it["gold"], ans)}], max_tokens=10)
            correct = "yes" in jr.lower()
        return {"key": it["key"], "answer": ans, "judge": jr, "correct": bool(correct),
                "prompt_tokens": use["prompt_tokens"], "model": model}

    with ThreadPoolExecutor(8) as ex, CACHE.open("a") as f:
        for r in ex.map(work, todo):
            f.write(json.dumps(r) + "\n"); f.flush()
    cache = load_cache()
    return pd.DataFrame([{**{k: it[k] for k in ("dataset", "arm", "qid", "cat")}, **cache[it["key"]]} for it in items])


def locomo_items(n_per_cat=50):
    turns, sessions, qa, T, Q, ents = locomo_tables()
    pick = qa.groupby("cat_name").sample(n=n_per_cat, random_state=0)
    h = Haystack(turns, T, ents, sorted(turns.conv.unique()))
    S = Searcher(h, h.adjacency(("hier", "next", "ent", "knn")))
    m = SessionMap(h)
    items = []
    for qi, q in pick.iterrows():
        rel = S.relevance(q.question, Q[qi])
        flat = S.flat(rel, N_CTX)
        f = m.features(rel)
        sc = np.exp(f.max_rel.to_numpy())
        routed = interleave(S.flat(rel, 200), np.argsort(-(sc[m.codes] * rel)), N_CTX)
        own = turns.index[turns.conv == q.conv]
        for arm, rows in (("flat", h.rows[flat]), ("session routing", h.rows[routed]), ("full context", own)):
            items.append({"dataset": "locomo", "arm": arm, "qid": q.qid, "cat": q.cat_name, "question": q.question,
                          "gold": str(q.answer), "key": f"locomo|{arm}|{q.qid}",
                          "answer_prompt": answer_prompt("locomo", context(rows, turns), q.question, None)})
    return items


def lme_items(split="test"):
    from haystack import Haystack as H
    dt, dq, dT, dQ, de = lme_tables(split="dev")
    F = pd.concat([collect(H(dt, dT, de, [g]), dq[dq.conv == g], dQ)[2] for g in sorted(dt.conv.unique())], ignore_index=True)
    models = {n: lr().fit(F[c], F.label) for n, c in FEATS.items()}
    turns, qa, T, Q, ents = lme_tables(split=split)
    turns = turns.copy(); turns["speaker"] = turns.speaker
    items = []
    for g in sorted(turns.conv.unique()):
        h = H(turns, T, ents, [g])
        S, m, Fh, per_q = collect(h, qa[qa.conv == g], Q)
        for qid, cat, rel, ev in per_q:
            q = qa[qa.qid == qid].iloc[0]
            f = Fh[Fh.qid == qid]
            flat200 = S.flat(rel, 200)
            arms = {"flat": flat200[:N_CTX]}
            for name in FEATS:
                ps = models[name].predict_proba(f[FEATS[name]])[:, 1]
                arms[name] = interleave(flat200, np.argsort(-(ps[m.codes] * rel)), N_CTX)
            for arm, o in arms.items():
                items.append({"dataset": "lme", "arm": arm, "qid": qid, "cat": cat, "question": q.question,
                              "gold": str(q.answer), "key": f"lme|{arm}|{qid}",
                              "answer_prompt": answer_prompt("lme", context(h.rows[o], turns), q.question, q.question_date)})
    return items


def main():
    import sys
    if len(sys.argv) > 1:   # extra LongMemEval split only, e.g. "test2"
        items = lme_items(sys.argv[1])
        df = run_items(items)
        df.to_csv(RES / f"qa_results_{sys.argv[1]}.csv", index=False)
        print(df.groupby("arm").correct.mean().round(3).to_string())
        return
    items = locomo_items() + lme_items()
    df = run_items(items)
    df.to_csv(RES / "qa_results.csv", index=False)
    tab = df.groupby(["dataset", "arm"]).agg(accuracy=("correct", "mean"), n=("correct", "size"),
                                             prompt_tokens=("prompt_tokens", "mean")).round(3)
    print(tab.to_string())
    print(df.pivot_table(index=["dataset", "cat"], columns="arm", values="correct").round(3).to_string())
    print("models used:", df.model.unique())


if __name__ == "__main__":
    main()
