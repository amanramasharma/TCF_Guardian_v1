import os
import pandas as pd
from langchain.vectorstores import FAISS
from langchain.embeddings import OpenAIEmbeddings
from langchain.docstore.document import Document
from dotenv import load_dotenv

load_dotenv()

df = pd.read_csv("data/fca_cases.csv")
texts = df["text"].dropna().tolist()
docs = [Document(page_content=t.strip()) for t in texts if len(t.strip()) > 20]

embeddings = OpenAIEmbeddings()
db = FAISS.from_documents(docs, embeddings)

os.makedirs("retriever/faiss_store", exist_ok=True)
db.save_local("retriever/faiss_store")
print(f"✅ Embedded {len(docs)} documents.")
