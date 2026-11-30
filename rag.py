from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma

MODEL = "qwen2.5:7b-instruct"

db = Chroma(collection_name="travel",
            embedding_function=OllamaEmbeddings(model="nomic-embed-text"),
            persist_directory="chroma_db")
llm = ChatOllama(model=MODEL, temperature=0)

PROMPT = """You are a travel assistant for tourist destinations in Pakistan.
Answer the question using ONLY the numbered context below.
Cite the sources you use like [1], [2] right after each claim.
If the context does not contain the answer, reply exactly:
"I don't know based on the available documents."
Do not use outside knowledge.

Context:
{context}

Question: {question}
Answer:"""

def retrieve(query, k=4):
    return db.similarity_search(query, k=k)

def answer(question, k=4):
    docs = retrieve(question, k)
    context = "\n\n".join(f"[{i+1}] ({d.metadata['title']}) {d.page_content}"
                          for i, d in enumerate(docs))
    reply = llm.invoke(PROMPT.format(context=context, question=question)).content
    return reply, docs

if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:])
    reply, docs = answer(q)
    print("\nANSWER:", reply)
    print("\nSOURCES:")
    for i, d in enumerate(docs):
        print(f"[{i+1}] {d.metadata['title']} - {d.metadata['source']}")
