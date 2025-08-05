import os
from dotenv import load_dotenv
from langchain.vectorstores import FAISS
from langchain.embeddings import OpenAIEmbeddings
from langchain.llms import Ollama
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA

load_dotenv()

def build_chain():
    embeddings = OpenAIEmbeddings()
    db = FAISS.load_local("retriever/faiss_store", embeddings, allow_dangerous_deserialization=True)
    retriever = db.as_retriever(search_kwargs={"k": 4})

    prompt = PromptTemplate.from_file("prompts/risk_prompt.txt", input_variables=["input", "context"])

    llm = Ollama(model="llama3")
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        chain_type_kwargs={"prompt": prompt}
    )
    return chain

if __name__ == "__main__":
    chain = build_chain()
    query = "Customer was confused and says no one explained the terms of the contract."
    result = chain.run(query)
    print(result)
