import graph

print("AskAgent demo - travel questions about Pakistan")
print("Commands: 'hyde on' / 'hyde off' / 'quit'\n")
print("Warming up the model...")
graph.run("How high is K2?")
print("Ready.\n")

while True:
    q = input("You: ").strip()
    if not q:
        continue
    if q.lower() == "quit":
        break
    if q.lower() in ("hyde on", "hyde off"):
        graph.USE_HYDE = q.lower().endswith("on")
        print(f"[HyDE is now {'ON (V3)' if graph.USE_HYDE else 'OFF (V2)'}]\n")
        continue
    out = graph.run(q)
    print(f"\n  route: {out['route']}   retries: {out.get('retries', 0)}   HyDE: {'on' if graph.USE_HYDE else 'off'}")
    if out.get("search_query"):
        print("  search text:", out["search_query"][:200])
    if out.get("tool_result"):
        print("  tool used:", out["tool_result"].get("tool"))
    print("\nAskAgent:", out["answer"])
    docs = out.get("docs", [])
    if docs:
        print("\n  sources:")
        for i, d in enumerate(docs):
            print(f"  [{i+1}] {d.metadata['title']} - {d.metadata['source']}")
    print()
