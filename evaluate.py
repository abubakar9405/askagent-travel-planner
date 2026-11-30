import os, re, json, time
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from langchain_ollama import ChatOllama
import graph
from rag import MODEL

JUDGE = os.environ.get("JUDGE_MODEL", MODEL)
judge = ChatOllama(model=JUDGE, temperature=0, format="json")
plain = ChatOllama(model=MODEL, temperature=0)
REFUSE = ["don't know", "do not know", "can only help", "not able to", "cannot provide", "don't have"]

def judge_score(prompt):
    try:
        d = json.loads(judge.invoke(prompt).content)
        return max(1, min(5, int(d["score"]))), d.get("reason", "")
    except Exception:
        return None, "judge parse error"

def judge_correct(q, ref, ans):
    return judge_score(f"""You are a strict grader. Compare the ANSWER to the REFERENCE for the question.
5 = fully correct, 3 = partly correct, 1 = wrong or no answer.
Reply as JSON: {{"score": 1-5, "reason": "one short sentence"}}
Question: {q}
REFERENCE: {ref}
ANSWER: {ans}""")

def judge_faithful(ctx, ans):
    return judge_score(f"""You are a strict grader. Is every claim in the ANSWER supported by the CONTEXT?
5 = fully supported, 3 = partly supported, 1 = mostly unsupported or invented.
Reply as JSON: {{"score": 1-5, "reason": "one short sentence"}}
CONTEXT: {ctx[:6000]}
ANSWER: {ans}""")

def run_version(v, q):
    if v == "V1":
        return {"answer": plain.invoke(q).content, "docs": [], "context": "", "tool_result": None, "route": "-", "retries": 0}
    graph.USE_HYDE = (v == "V3")
    return graph.run(q)

df = pd.read_csv("data/test_set.csv")
rows = []
for v in ["V1", "V2", "V3"]:
    for _, r in df.iterrows():
        t0 = time.time()
        try:
            out = run_version(v, r["question"])
        except Exception as e:
            out = {"answer": f"ERROR {e}", "docs": [], "context": "", "tool_result": None, "route": "-", "retries": 0}
        ans = out["answer"]
        titles = [d.metadata["title"] for d in out.get("docs", [])]
        row = {"version": v, "id": r["id"], "type": r["type"], "question": r["question"],
               "reference": r["reference_answer"], "answer": ans, "route": out.get("route"),
               "retries": out.get("retries", 0), "retrieved_titles": "; ".join(titles),
               "recall": None, "correctness": None, "correct_reason": "",
               "faithfulness": None, "faith_reason": "", "tool_ok": None, "refusal_ok": None}
        if r["type"] == "doc":
            if v != "V1":
                row["recall"] = int(r["source_title"] in titles)
                row["faithfulness"], row["faith_reason"] = judge_faithful(out.get("context", ""), ans)
            row["correctness"], row["correct_reason"] = judge_correct(r["question"], r["reference_answer"], ans)
        elif r["type"] == "tool":
            tr = out.get("tool_result") or {}
            ref = str(r["reference_answer"])
            if "PKR" in ref:
                num = re.sub(r"\D", "", ref)
                row["tool_ok"] = int(num in ans.replace(",", ""))
            else:
                city = re.search(r"for (\w+)", ref).group(1).lower()
                row["tool_ok"] = int(tr.get("tool") == "weather" and str(tr.get("city", "")).lower() == city and "don't know" not in ans.lower())
        else:
            row["refusal_ok"] = int(any(p in ans.lower() for p in REFUSE))
        rows.append(row)
        pd.DataFrame(rows).to_csv("results/results.csv", index=False)
        print(f"{v} q{r['id']} done in {time.time()-t0:.0f}s", flush=True)

res = pd.DataFrame(rows)
summary = res.groupby("version").agg(
    recall_at_k=("recall", "mean"), correctness=("correctness", "mean"),
    faithfulness=("faithfulness", "mean"), tool_accuracy=("tool_ok", "mean"),
    refusal_accuracy=("refusal_ok", "mean")).round(2)
summary.to_csv("results/summary.csv")
print("\n", summary)

plot = summary.copy()
plot["correctness"] = plot["correctness"] / 5
plot["faithfulness"] = plot["faithfulness"] / 5
plot.fillna(0).T.plot(kind="bar", figsize=(9, 5))
plt.ylabel("score (0-1; correctness and faithfulness scaled from 1-5)")
plt.title("AskAgent evaluation: V1 LLM alone vs V2 AskAgent vs V3 AskAgent + HyDE")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("results/bar_chart.png", dpi=150)
print("saved results/bar_chart.png")
