import json, sys, os, re
USE_HYDE = os.environ.get("USE_HYDE", "0") == "1"
from typing import TypedDict, List
from langgraph.graph import StateGraph, START, END
from langchain_ollama import ChatOllama
from rag import retrieve, MODEL
from tools import budget_calculator, get_weather

llm = ChatOllama(model=MODEL, temperature=0)
jllm = ChatOllama(model=MODEL, temperature=0, format="json")

class State(TypedDict, total=False):
    question: str
    route: str
    search_query: str
    docs: list
    tool_result: dict
    context: str
    answer: str
    feedback: str
    retries: int
    retry: bool

def ask_json(prompt):
    try:
        return json.loads(jllm.invoke(prompt).content)
    except Exception:
        return {}

# ---------- Router ----------
def router_node(s):
    prompt = f"""Classify this question for a Pakistan travel assistant.
Reply as JSON: {{"route": "docs" | "tool" | "both" | "out_of_scope"}}
- docs: facts about Pakistani tourist places and their geography (mountains, lakes, forts, highways, history, ancient civilizations, archaeology, culture, peoples, location, height, prices or fees of places and hotels), even if the question does not name Pakistan
- tool: a trip budget calculation ONLY when the question itself gives the numbers (days, people, hotel, food and transport costs), OR anything about weather (forecast, temperature, rain, umbrella, cold, hot, what to pack for the weather), which is ALWAYS tool. Asking for a price is NOT a budget calculation
- both: needs facts from documents AND a tool
- out_of_scope: clearly unrelated to Pakistan travel, places, history or geography (sports results, politics, general chat). If unsure, choose docs
Question: {s['question']}"""
    route = ask_json(prompt).get("route", "docs")
    if route not in ("docs", "tool", "both", "out_of_scope"):
        route = "docs"
    return {"route": route, "retries": 0, "retry": False}

# ---------- Retrieval agent ----------
def retrieval_node(s):
    retries = s.get("retries", 0)
    hint = f"\nA previous answer was not supported because: {s['feedback']}" if s.get("feedback") else ""
    q = llm.invoke(f"""Rewrite the question as a short search query for a Wikipedia travel database.
Reply with the query only.{hint}
Question: {s['question']}""").content.strip().strip('"')
    if USE_HYDE:
        hyde = llm.invoke(f"""Write a short factual encyclopedia-style passage (2-3 sentences) that answers the question below, as if from a Wikipedia article about Pakistani tourist places. It is only used for searching, so do not worry if some details are uncertain.{hint}
Question: {s['question']}""").content.strip()
        docs = retrieve(hyde, k=4 + 2 * retries)
        return {"search_query": hyde, "docs": docs}
    docs = retrieve(q, k=4 + 2 * retries)
    return {"search_query": q, "docs": docs}

# ---------- Tool agent ----------
def tool_node(s):
    plan = ask_json(f"""Pick a tool for the question and extract its arguments from the question.
Reply as JSON.
Budget: {{"tool": "budget", "args": {{"days": int, "people": int, "hotel_per_night": number, "food_per_person_day": number, "transport_per_person_day": number}}}}
Weather: {{"tool": "weather", "args": {{"city": "name"}}}}
If the question says solo, people is 1.
Question: {s['question']}""")
    try:
        if plan["tool"] == "budget":
            a = plan["args"]
            nums = set(re.findall(r"\d+", s["question"].replace(",", "")))
            needed = [a["days"], a["hotel_per_night"], a["food_per_person_day"], a["transport_per_person_day"]]
            if "solo" not in s["question"].lower():
                needed.append(a["people"])
            if not all(str(int(float(x))) in nums for x in needed):
                raise ValueError("the budget numbers were not given in the question")
            res = budget_calculator(int(a["days"]), int(a["people"]), float(a["hotel_per_night"]),
                                    float(a["food_per_person_day"]), float(a["transport_per_person_day"]))
            res["tool"] = "budget_calculator"
        else:
            res = get_weather(plan["args"]["city"])
            res["tool"] = "weather"
    except Exception as e:
        res = {"tool": "error", "error": str(e)}
    return {"tool_result": res}

# ---------- Answer agent ----------
def answer_node(s):
    tr = s.get("tool_result") or {}
    if tr.get("tool") == "budget_calculator" and not s.get("docs"):
        ans = (f"Estimated budget for {tr['days']} day(s) and {tr['people']} person(s): "
               f"{tr['total_pkr']:,.0f} PKR [T]. Breakdown: hotel {tr['hotel_total']:,.0f} PKR "
               f"(one room shared by the group), food {tr['food_total']:,.0f} PKR, "
               f"transport {tr['transport_total']:,.0f} PKR [T].")
        return {"answer": ans, "context": json.dumps(tr)}
    if tr.get("tool") == "error" and not s.get("docs"):
        return {"answer": "I don't know based on the available documents. (The tool could not run: " + str(tr.get("error")) + ")", "context": ""}
    parts = []
    for i, d in enumerate(s.get("docs", [])):
        parts.append(f"[{i+1}] ({d.metadata['title']}) {d.page_content}")
    if s.get("tool_result"):
        parts.append("[T] TOOL RESULT: " + json.dumps(s["tool_result"]))
    context = "\n\n".join(parts)
    reply = llm.invoke(f"""You are a travel assistant for tourist destinations in Pakistan.
Answer using ONLY the context below. Cite document sources like [1], [2] after each claim.
If a TOOL RESULT is present, use it for numbers or weather and cite it as [T], never as [1]. A weather TOOL RESULT is a 7-day forecast starting today: use the first day for 'now' or 'today' and the whole week for 'this week'.
If the context does not contain the answer, reply exactly:
"I don't know based on the available documents."

Context:
{context}

Question: {s['question']}
Answer:""").content
    return {"answer": reply, "context": context}

# ---------- Verifier agent ----------
def verifier_node(s):
    ans = s["answer"]
    tr = s.get("tool_result") or {}
    if tr.get("tool") == "budget_calculator" and not s.get("docs"):
        return {"retry": False}  # written by code, correct by construction
    if ans.strip().lower().startswith("i don't know"):
        return {"retry": False}
    v = ask_json(f"""Check whether every claim in the ANSWER is supported by the CONTEXT.
The source tagged [T] is a tool result and counts as a valid source.
Reply as JSON: {{"supported": true or false, "reason": "short reason"}}

CONTEXT:
{s['context']}

ANSWER:
{ans}""")
    if v.get("supported", True):
        return {"retry": False}
    retries = s.get("retries", 0)
    if retries < 2 and s["route"] != "tool":
        return {"retry": True, "retries": retries + 1, "feedback": v.get("reason", "")}
    return {"retry": False, "answer": ans + "\n(Note: this answer could not be fully verified against the sources.)"}

# ---------- Decline ----------
def decline_node(s):
    return {"answer": "Sorry, I can only help with travel questions about tourist destinations in Pakistan.",
            "docs": [], "retry": False}

# ---------- Wiring ----------
g = StateGraph(State)
g.add_node("router", router_node)
g.add_node("retrieval", retrieval_node)
g.add_node("tool", tool_node)
g.add_node("answer", answer_node)
g.add_node("verifier", verifier_node)
g.add_node("decline", decline_node)

g.add_edge(START, "router")
g.add_conditional_edges("router", lambda s: s["route"],
    {"docs": "retrieval", "both": "retrieval", "tool": "tool", "out_of_scope": "decline"})
g.add_conditional_edges("retrieval", lambda s: "tool" if s["route"] == "both" and not s.get("tool_result") else "answer",
    {"tool": "tool", "answer": "answer"})
g.add_edge("tool", "answer")
g.add_edge("answer", "verifier")
g.add_conditional_edges("verifier", lambda s: "retrieval" if s.get("retry") else "end",
    {"retrieval": "retrieval", "end": END})
g.add_edge("decline", END)

app = g.compile()

def run(question):
    return app.invoke({"question": question})

if __name__ == "__main__":
    out = run(" ".join(sys.argv[1:]))
    print("\nROUTE:", out["route"], "| RETRIES:", out.get("retries", 0))
    if out.get("search_query"):
        print("SEARCH QUERY:", out["search_query"])
    if out.get("tool_result"):
        print("TOOL:", out["tool_result"].get("tool"))
    print("\nANSWER:", out["answer"])
    for i, d in enumerate(out.get("docs", [])[:4]):
        print(f"[{i+1}] {d.metadata['title']} - {d.metadata['source']}")
