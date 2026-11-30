import csv, os, shutil
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

# start fresh so re-running never creates duplicates
if os.path.exists("chroma_db"):
    shutil.rmtree("chroma_db")

splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=200)

chunks = []
with open("data/metadata.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        with open(f"data/docs/{row['file']}", encoding="utf-8") as d:
            text = d.read()
        for i, piece in enumerate(splitter.split_text(text)):
            chunks.append(Document(
                page_content=piece,
                metadata={"title": row["title"], "source": row["source_url"],
                          "date": row["date_retrieved"], "chunk_id": i}))

print("total chunks:", len(chunks))

embeddings = OllamaEmbeddings(model="nomic-embed-text")
db = Chroma(collection_name="travel", embedding_function=embeddings,
            persist_directory="chroma_db")

for start in range(0, len(chunks), 100):
    db.add_documents(chunks[start:start+100])
    print("stored", min(start+100, len(chunks)), "/", len(chunks))

print("done")
