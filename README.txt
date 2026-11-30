AskAgent - AI4009 Generative AI, Fall 2026, Group G-12 (Option 1, Track 2: Travel Planner)
Abubakar Siddique 23L-2522, M. Hassan Farooq 23L-2612, Ali Faisal 23L-2523, Ahmad Waqar 23L-2634

Report: report.pdf (LaTeX source: report.tex, figures: graph.png, results_chart.png)

To run (Linux, free tools only, no API keys):
1. Install Ollama, then: ollama pull qwen2.5:7b-instruct && ollama pull nomic-embed-text
2. python3 -m venv venv && source venv/bin/activate
3. pip install langgraph langchain langchain-community langchain-ollama langchain-chroma chromadb wikipedia-api requests pandas matplotlib
4. python build_corpus.py   (downloads the 31 Wikipedia documents into data/docs; already included)
5. python ingest.py         (chunks, embeds and stores them in chroma_db)
6. python demo.py           (interactive demo; type 'hyde on' / 'hyde off')
7. python evaluate.py       (runs V1, V2, V3 on data/test_set.csv; writes results/)

Files: rag.py (RAG pipeline), tools.py (budget calculator, weather), graph.py (LangGraph agents, HyDE switch),
evaluate.py and hand_check.py (evaluation), results_run1/2/3 (earlier runs), results (final run).
