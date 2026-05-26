# FAST API SERVER - AI VIBE CODING
import os
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import tempfile
import shutil
from dotenv import load_dotenv

from ingest import extract_text_from_pdf, chunk_text
from embedder import Embedder
from vector_store import VectorStore
from rag_chain import RAGChain

load_dotenv()
app = FastAPI(title="LegalEagle API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:8501"],
    allow_methods=["*"],
    allow_headers=["*"],
)

embedder = Embedder()
vector_store = VectorStore()
rag = RAGChain()

sessions: dict = {}


# ─── Models ───────────────────────────────────────────────
class QueryRequest(BaseModel):
    question: str
    session_id: str = "default"
    filter_source: Optional[str] = None
    top_k: int = 5

class Source(BaseModel):
    source: str
    page: int
    score: float
    text: str

class QueryResponse(BaseModel):
    answer: str
    sources: List[Source]
    session_id: str


# ─── Endpoints ────────────────────────────────────────────
@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(400, "Chỉ hỗ trợ file PDF")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        pages = extract_text_from_pdf(tmp_path)
        if not pages:
            raise HTTPException(400, "Không đọc được nội dung PDF")

        for p in pages:
            p["source"] = file.filename

        chunks = chunk_text(pages)
        texts = [c["text"] for c in chunks]
        embeddings = embedder.embed(texts)
        vector_store.upsert_chunks(chunks, embeddings)

        return {
            "message": f"✅ Đã index '{file.filename}'",
            "pages": len(pages),
            "chunks": len(chunks)
        }
    finally:
        os.unlink(tmp_path)


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    query_vector = embedder.embed_query(req.question)

    chunks = vector_store.search(
        query_vector=query_vector,
        top_k=req.top_k,
        filter_source=req.filter_source
    )

    if not chunks:
        return QueryResponse(
            answer="Không tìm thấy thông tin liên quan trong tài liệu.",
            sources=[],
            session_id=req.session_id
        )

    history = sessions.get(req.session_id, [])
    result = rag.answer(req.question, chunks, history)

    history.append({"role": "user", "content": req.question})
    history.append({"role": "assistant", "content": result["answer"]})
    sessions[req.session_id] = history[-20:]

    return QueryResponse(
        answer=result["answer"],
        sources=result["sources"],
        session_id=req.session_id
    )


@app.get("/documents")
async def list_documents():
    return {"documents": vector_store.list_sources()}


@app.delete("/session/{session_id}")
async def clear_session(session_id: str):
    sessions.pop(session_id, None)
    return {"message": "Đã xóa lịch sử"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)