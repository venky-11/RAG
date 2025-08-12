import os
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
from fastapi.middleware.cors import CORSMiddleware

from langchain_community.document_loaders import TextLoader, CSVLoader, PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# =========================
# Load environment variables
# =========================
load_dotenv()

AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_DEPLOYMENT_EMBEDDING = os.getenv("AZURE_EMBEDDING_DEPLOYMENT_NAME")
AZURE_DEPLOYMENT_CHAT = os.getenv("AZURE_CHAT_DEPLOYMENT_NAME")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION")

if not all([AZURE_OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT, AZURE_DEPLOYMENT_EMBEDDING, AZURE_DEPLOYMENT_CHAT, AZURE_OPENAI_API_VERSION]):
    raise RuntimeError("❌ Missing Azure OpenAI configuration in .env file")

# =========================
# FastAPI app setup
# =========================
app = FastAPI(title="RAG QA System")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================
# Utility Functions
# =========================
def get_embedding_model():
    """Returns Azure OpenAI Embeddings model instance."""
    return AzureOpenAIEmbeddings(
        azure_deployment=AZURE_DEPLOYMENT_EMBEDDING,
        api_key=AZURE_OPENAI_API_KEY,
        azure_endpoint=AZURE_OPENAI_ENDPOINT,
        api_version=AZURE_OPENAI_API_VERSION
    )

def load_documents():
    """Loads TXT, CSV, and PDF documents from ./docs folder with encoding/error handling."""
    docs = []
    data_dir = "./docs"

    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Documents folder not found: {data_dir}")

    for file in os.listdir(data_dir):
        file_path = os.path.join(data_dir, file)

        try:
            if file.lower().endswith(".txt"):
                loader = TextLoader(file_path, encoding="utf-8")
            elif file.lower().endswith(".csv"):
                try:
                    loader = CSVLoader(file_path, encoding="utf-8-sig")
                except Exception:
                    loader = CSVLoader(file_path, encoding="latin1")
            elif file.lower().endswith(".pdf"):
                loader = PyPDFLoader(file_path)
            else:
                continue

            docs.extend(loader.load())

        except Exception as e:
            print(f"❌ Failed to load {file_path}: {e}")

    if not docs:
        raise ValueError("No supported documents found in ./docs directory")

    return docs

def create_vectorstore():
    """Loads documents, splits them into chunks, and stores them in ChromaDB."""
    docs = load_documents()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = splitter.split_documents(docs)

    embedding_model = get_embedding_model()

    vectordb = Chroma.from_documents(
        chunks,
        embedding=embedding_model,
        persist_directory="chroma_db"
    )
    vectordb.persist()
    return vectordb

def get_qa_chain():
    """Creates a RetrievalQA chain using Azure Chat and ChromaDB retriever."""
    vectordb = create_vectorstore()
    retriever = vectordb.as_retriever(search_type="similarity", search_kwargs={"k": 3})

    llm = AzureChatOpenAI(
        azure_deployment=AZURE_DEPLOYMENT_CHAT,
        api_key=AZURE_OPENAI_API_KEY,
        azure_endpoint=AZURE_OPENAI_ENDPOINT,
        api_version=AZURE_OPENAI_API_VERSION
    )

    prompt = PromptTemplate(
        template="""You are an AI assistant. Use the provided context to answer.
        Context: {context}
        Question: {question}
        Answer:""",
        input_variables=["context", "question"]
    )

    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": prompt}
    )

# Initialize QA chain on startup
qa_chain = get_qa_chain()

# =========================
# API Models
# =========================
class QueryRequest(BaseModel):
    query: str

class QueryResponse(BaseModel):
    answer: str

# =========================
# API Endpoints
# =========================
@app.post("/query", response_model=QueryResponse)
async def query_docs(request: QueryRequest):
    """Endpoint to query the vector database."""
    try:
        result = qa_chain.run(request.query)
        return QueryResponse(answer=result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# =========================
# Run server
# =========================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
