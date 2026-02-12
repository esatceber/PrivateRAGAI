from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from motor.motor_asyncio import AsyncIOMotorClient
import chromadb
from chromadb.config import Settings
import requests
import os
import uuid
from datetime import datetime
import PyPDF2
import docx
import io

# ------------------------------------------------
# CONFIG
# ------------------------------------------------

MONGO_URL = os.getenv("MONGO_URL", "mongodb://mongo:27017")
DB_NAME = os.getenv("DB_NAME", "ragdb")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://ollama:11434")

EMBED_MODEL = "mxbai-embed-large"
LLM_MODEL = "llama3.2"

# ------------------------------------------------
# APP
# ------------------------------------------------

app = FastAPI(title="Private RAG - Document Analysis")

# ------------------------------------------------
# MONGO CONNECTION
# ------------------------------------------------

mongo_client = AsyncIOMotorClient(MONGO_URL)
db = mongo_client[DB_NAME]

# ------------------------------------------------
# VECTOR STORE (Chroma)
# ------------------------------------------------

chroma_client = chromadb.Client(
    Settings(
        persist_directory="./chroma_db",
        anonymized_telemetry=False
    )
)

collection = chroma_client.get_or_create_collection(name="documents")

# ------------------------------------------------
# REQUEST MODEL
# ------------------------------------------------

class ChatRequest(BaseModel):
    question: str

# ------------------------------------------------
# HELPER FUNCTIONS
# ------------------------------------------------

def get_embedding(text: str):
    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text},
        timeout=300
    )
    response.raise_for_status()
    return response.json()["embedding"]


def query_llm(prompt: str):
    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/generate",
        json={
            "model": LLM_MODEL,
            "prompt": prompt,
            "stream": False
        },
        timeout=600
    )
    response.raise_for_status()
    return response.json()["response"]


def extract_text(file: UploadFile, content: bytes) -> str:

    if file.filename.endswith(".pdf"):
        reader = PyPDF2.PdfReader(io.BytesIO(content))
        return "\n".join([p.extract_text() or "" for p in reader.pages])

    elif file.filename.endswith(".docx"):
        document = docx.Document(io.BytesIO(content))
        return "\n".join([p.text for p in document.paragraphs])

    elif file.filename.endswith(".txt"):
        return content.decode("utf-8")

    else:
        raise HTTPException(status_code=400, detail="Unsupported file type")


def chunk_text(text: str, chunk_size: int = 800):
    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i + chunk_size])
        if len(chunk.strip()) > 50:
            chunks.append(chunk)

    return chunks

# ------------------------------------------------
# ROUTES
# ------------------------------------------------

@app.get("/")
async def root():
    return {"message": "Private RAG API is running 🚀"}


@app.get("/health")
async def health():
    try:
        await db.command("ping")
        mongo_status = "healthy"
    except:
        mongo_status = "unhealthy"

    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=10)
        ollama_status = "healthy" if r.status_code == 200 else "unhealthy"
    except:
        ollama_status = "unreachable"

    return {
        "mongo": mongo_status,
        "ollama": ollama_status
    }


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):

    content = await file.read()

    text = extract_text(file, content)

    if not text.strip():
        raise HTTPException(status_code=400, detail="Empty document")

    chunks = chunk_text(text)

    doc_id = str(uuid.uuid4())

    for i, chunk in enumerate(chunks):
        embedding = get_embedding(chunk)

        collection.add(
            documents=[chunk],
            embeddings=[embedding],
            ids=[f"{doc_id}_{i}"]
        )

    await db.documents.insert_one({
        "doc_id": doc_id,
        "filename": file.filename,
        "chunks": len(chunks),
        "uploaded_at": datetime.utcnow()
    })

    return {
        "message": "Document indexed successfully",
        "doc_id": doc_id,
        "chunks": len(chunks)
    }


@app.post("/chat")
async def chat(request: ChatRequest):

    query_embedding = get_embedding(request.question)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3
    )

    context = ""
    if results["documents"] and results["documents"][0]:
        context = "\n\n".join(results["documents"][0])

    prompt = f"""
Aşağıdaki bağlama göre cevap ver.
Eğer cevap bağlamda yoksa "Bilgi bulunamadı" de.

Bağlam:
{context}

Soru:
{request.question}

Cevap:
"""

    answer = query_llm(prompt)

    await db.chat_logs.insert_one({
        "question": request.question,
        "answer": answer,
        "created_at": datetime.utcnow()
    })

    return {
        "question": request.question,
        "answer": answer,
        "context_used": bool(context)
    }


@app.on_event("shutdown")
async def shutdown():
    mongo_client.close()

