from __future__ import annotations
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from multi_doc_chat.src.document_ingestion.data_ingestion import ChatIngestor
from multi_doc_chat.src.document_chat.retrieval import ConversationalRAG
from multi_doc_chat.utils.config_loader import load_config
from multi_doc_chat.utils.vercel_persistence import (
    VercelPersistence,
    VercelPersistenceError,
)
from langchain_core.messages import HumanMessage, AIMessage
from multi_doc_chat.exception.custom_exception import DocumentPortalException


# ----------------------------
# FastAPI initialization
# ----------------------------
app = FastAPI(title="MultiDocChat", version="0.1.0")

# CORS (optional for local dev)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static and templates
BASE_DIR = Path(__file__).resolve().parent
static_dir = BASE_DIR / "static"
templates_dir = BASE_DIR / "templates"
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
templates = Jinja2Templates(directory=str(templates_dir))


# ----------------------------
# Simple in-memory chat history, caching & LLMOps telemetry
# ----------------------------
SESSIONS: Dict[str, List[dict]] = {}
SESSION_META: Dict[str, Dict[str, Any]] = {}
RAG_CACHE: Dict[str, ConversationalRAG] = {}
TELEMETRY_LOG: List[Dict[str, Any]] = []
APP_START_TIME = time.time()
SESSION_INDEX_BLOBS: Dict[str, str] = {}
_VERCEL_PERSISTENCE: Optional[VercelPersistence] = None
VERCEL_UPLOAD_LIMIT_BYTES = 4_000_000


# ----------------------------
# Adapters
# ----------------------------
class FastAPIFileAdapter:
    """Adapt FastAPI UploadFile to a simple object with .name and .getbuffer()."""
    def __init__(self, uf: UploadFile):
        self._uf = uf
        self.name = uf.filename or "file"

    def getbuffer(self) -> bytes:
        self._uf.file.seek(0)
        return self._uf.file.read()


def _is_vercel_runtime() -> bool:
    return os.getenv("VERCEL") == "1"


def _get_vercel_persistence() -> VercelPersistence:
    global _VERCEL_PERSISTENCE
    if _VERCEL_PERSISTENCE is None:
        _VERCEL_PERSISTENCE = VercelPersistence.from_environment()
    return _VERCEL_PERSISTENCE


def _vercel_index_dir(session_id: str) -> Path:
    return Path("/tmp/multi-doc-chat/faiss_index") / session_id


def _total_upload_size(files: List[UploadFile]) -> int:
    total_size = 0
    for file in files:
        if file.size is None:
            position = file.file.tell()
            file.file.seek(0, os.SEEK_END)
            file_size = file.file.tell()
            file.file.seek(position)
        else:
            file_size = file.size
        total_size += file_size
    return total_size


def _persist_session(session_id: str) -> None:
    if not _is_vercel_runtime():
        return
    _get_vercel_persistence().save_session(
        session_id,
        {
            "history": SESSIONS.get(session_id, []),
            "meta": SESSION_META.get(session_id, {}),
            "index_blob_url": SESSION_INDEX_BLOBS.get(session_id),
        },
    )


def _restore_session(session_id: str) -> bool:
    if session_id in SESSIONS:
        return True
    if not _is_vercel_runtime():
        return False
    if not session_id or not session_id.replace("_", "").isalnum() or len(session_id) > 80:
        return False

    saved = _get_vercel_persistence().load_session(session_id)
    if saved is None:
        return False
    history = saved.get("history")
    metadata = saved.get("meta")
    if not isinstance(history, list) or not isinstance(metadata, dict):
        raise VercelPersistenceError("Stored session data has an invalid format")

    SESSIONS[session_id] = history
    SESSION_META[session_id] = metadata
    blob_url = saved.get("index_blob_url")
    if blob_url is not None:
        if not isinstance(blob_url, str):
            raise VercelPersistenceError("Stored FAISS index URL has an invalid format")
        SESSION_INDEX_BLOBS[session_id] = blob_url
    return True


def _ensure_vercel_index(session_id: str) -> Path:
    index_dir = _vercel_index_dir(session_id)
    if not (index_dir / "index.faiss").is_file() or not (index_dir / "index.pkl").is_file():
        blob_url = SESSION_INDEX_BLOBS.get(session_id)
        if not blob_url:
            raise VercelPersistenceError("No persisted FAISS index exists for this session")
        _get_vercel_persistence().restore_index(blob_url, index_dir)
    return index_dir


# ----------------------------
# Models
# ----------------------------
class UploadResponse(BaseModel):
    session_id: str
    indexed: bool
    message: str | None = None


class ChatRequest(BaseModel):
    session_id: str
    message: str
    llm_provider: Optional[str] = None
    search_type: Optional[str] = None
    k: Optional[int] = None
    lambda_mult: Optional[float] = None


class ChatResponse(BaseModel):
    answer: str
    telemetry: Optional[Dict[str, Any]] = None


def _get_or_build_rag(
    session_id: str,
    llm_provider: Optional[str] = None,
    search_type: str = "mmr",
    k: int = 5,
    fetch_k: int = 20,
    lambda_mult: float = 0.5,
) -> ConversationalRAG:
    provider_key = "groq"
    cache_key = f"{session_id}|{provider_key}|{search_type}|{k}|{fetch_k}|{lambda_mult}"
    if cache_key in RAG_CACHE:
        return RAG_CACHE[cache_key]

    rag = ConversationalRAG(session_id=session_id, llm_provider=provider_key)
    index_path = (
        str(_ensure_vercel_index(session_id))
        if _is_vercel_runtime()
        else f"faiss_index/{session_id}"
    )
    rag.load_retriever_from_faiss(
        index_path=index_path,
        k=k,
        search_type=search_type,
        fetch_k=fetch_k,
        lambda_mult=lambda_mult,
    )
    RAG_CACHE[cache_key] = rag
    return rag


def _record_telemetry(session_id: str, provider: str, search_type: str, telemetry: Dict[str, Any]) -> None:
    entry = {
        "timestamp": time.strftime("%H:%M:%S"),
        "session_id": session_id,
        "provider": provider,
        "search_type": search_type,
        **telemetry,
    }
    TELEMETRY_LOG.append(entry)
    if len(TELEMETRY_LOG) > 50:
        del TELEMETRY_LOG[:-50]


# ----------------------------
# Routes
# ----------------------------
@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/api/config")
def get_config() -> Dict[str, Any]:
    cfg = load_config()
    llm_cfg = cfg.get("llm", {})
    ret_cfg = cfg.get("retriever", {})
    emb_cfg = cfg.get("embedding_model", {})
    return {
        "dev_mode": os.getenv("DEV_MODE", "0") == "1",
        "active_provider": "groq",
        "providers": {
            key: {
                "provider": val.get("provider"),
                "model_name": val.get("model_name"),
                "temperature": val.get("temperature", 0),
            }
            for key, val in llm_cfg.items()
        },
        "embedding_model": emb_cfg.get("model_name", "local-hash-384"),
        "upload_limit_bytes": VERCEL_UPLOAD_LIMIT_BYTES if _is_vercel_runtime() else None,
        "retriever": {
            "search_type": ret_cfg.get("search_type", "mmr"),
            "top_k": ret_cfg.get("top_k", 5),
            "fetch_k": ret_cfg.get("fetch_k", 20),
            "lambda_mult": ret_cfg.get("lambda_mult", 0.5),
        },
    }


@app.get("/api/telemetry")
def get_telemetry() -> Dict[str, Any]:
    total_queries = len(TELEMETRY_LOG)
    latencies = [t.get("total_ms", 0) for t in TELEMETRY_LOG]
    avg_latency = round(sum(latencies) / total_queries, 1) if total_queries else 0.0
    p95_latency = round(sorted(latencies)[int(0.95 * (total_queries - 1))], 1) if total_queries else 0.0
    avg_retrieval = round(
        sum(t.get("retrieval_ms", 0) for t in TELEMETRY_LOG) / total_queries, 1
    ) if total_queries else 0.0
    avg_synthesis = round(
        sum(t.get("synthesis_ms", 0) for t in TELEMETRY_LOG) / total_queries, 1
    ) if total_queries else 0.0
    total_tokens = sum(
        t.get("approx_context_tokens", 0) + t.get("approx_answer_tokens", 0)
        for t in TELEMETRY_LOG
    )
    return {
        "uptime_sec": round(time.time() - APP_START_TIME, 1),
        "active_sessions": len(SESSIONS),
        "cached_retrievers": len(RAG_CACHE),
        "total_queries": total_queries,
        "avg_latency_ms": avg_latency,
        "p95_latency_ms": p95_latency,
        "avg_retrieval_ms": avg_retrieval,
        "avg_synthesis_ms": avg_synthesis,
        "total_approx_tokens": total_tokens,
        "sessions": SESSION_META,
        "recent_traces": list(reversed(TELEMETRY_LOG[-15:])),
    }


@app.get("/", response_class=HTMLResponse)
def home(request: Request) -> HTMLResponse:
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/upload", response_model=UploadResponse)
async def upload(files: List[UploadFile] = File(...)) -> UploadResponse:
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded")

    try:
        if _is_vercel_runtime():
            total_size = _total_upload_size(files)
            if total_size > VERCEL_UPLOAD_LIMIT_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail="Vercel uploads are limited to 4 MB total. Select smaller files.",
                )
            persistence = _get_vercel_persistence()
            runtime_root = Path("/tmp/multi-doc-chat")
            ingestor = ChatIngestor(
                use_session_dirs=True,
                temp_base=str(runtime_root / "data"),
                faiss_base=str(runtime_root / "faiss_index"),
            )
        else:
            persistence = None
            ingestor = ChatIngestor(use_session_dirs=True)

        # Wrap FastAPI files to preserve filename/ext and provide a read buffer
        wrapped_files = [FastAPIFileAdapter(f) for f in files]


        # Create ingestor (may trigger heavy initialization)
        t0 = time.perf_counter()
        session_id = ingestor.session_id
        filenames = [f.filename or "file" for f in files]

        # Development shortcut: skip expensive indexing when DEV_MODE=1
        if os.getenv("DEV_MODE", "0") == "1":
            # Initialize empty session and return quickly so frontend can work
            SESSIONS[session_id] = []
            SESSION_META[session_id] = {
                "files": filenames,
                "index_ms": round((time.perf_counter() - t0) * 1000, 1),
                "indexed": False,
                "dev_mode": True,
            }
            _persist_session(session_id)
            return UploadResponse(session_id=session_id, indexed=False, message="DEV_MODE: index skipped")

        # Save, load, split, embed, and write FAISS index with MMR
        ingestor.built_retriver(
            uploaded_files=wrapped_files,
            search_type="mmr",
            fetch_k=20,
            lambda_mult=0.5
        )
        index_ms = round((time.perf_counter() - t0) * 1000, 1)
        if persistence is not None:
            SESSION_INDEX_BLOBS[session_id] = persistence.save_index(
                session_id,
                Path(ingestor.faiss_dir),
            )

        # Initialize empty history for this session
        SESSIONS[session_id] = []
        SESSION_META[session_id] = {
            "files": filenames,
            "index_ms": index_ms,
            "indexed": True,
            "dev_mode": False,
        }
        _persist_session(session_id)

        return UploadResponse(session_id=session_id, indexed=True, message=f"Indexing complete with MMR in {index_ms} ms")
    except HTTPException:
        raise
    except DocumentPortalException as e:
        raise HTTPException(status_code=500, detail=str(e))
    except VercelPersistenceError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Upload failed: {e}")


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    session_id = req.session_id
    message = req.message.strip()
    try:
        session_exists = _restore_session(session_id)
    except VercelPersistenceError as e:
        raise HTTPException(status_code=503, detail=str(e))
    if not session_id or not session_exists:
        raise HTTPException(status_code=400, detail="Invalid or expired session_id. Re-upload documents.")
    if not message:
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    search_type = (req.search_type or "mmr").lower()
    k = req.k or 5
    lambda_mult = req.lambda_mult if req.lambda_mult is not None else 0.5
    provider = "groq"

    try:
        # Dev-mode quick response — avoid loading retriever/LLM
        if os.getenv("DEV_MODE", "0") == "1":
            answer = f"DEV_MODE: simulated reply to '{message}' using `{provider}` ({search_type}, k={k}, λ={lambda_mult})."
            files = SESSION_META.get(session_id, {}).get("files", ["sample_doc.pdf"])
            telemetry = {
                "original_query": message,
                "rewritten_query": f"Standalone: {message}",
                "rewrite_ms": 42.0,
                "retrieval_ms": 18.5,
                "synthesis_ms": 115.0,
                "total_ms": 175.5,
                "chunks_retrieved": min(k, len(files) * 2),
                "chunks": [
                    {
                        "index": i + 1,
                        "source": files[i % len(files)],
                        "page": i + 1,
                        "snippet": f"[DEV_MODE] Simulated {search_type.upper()} chunk #{i+1} matching '{message[:40]}'...",
                    }
                    for i in range(min(k, 3))
                ],
                "approx_context_tokens": 420,
                "approx_answer_tokens": max(1, len(answer) // 4),
            }
            _record_telemetry(session_id, provider, search_type, telemetry)
            simple = SESSIONS.get(session_id, [])
            simple.append({"role": "user", "content": message})
            simple.append({"role": "assistant", "content": answer})
            SESSIONS[session_id] = simple
            _persist_session(session_id)
            return ChatResponse(answer=answer, telemetry=telemetry)

        rag = _get_or_build_rag(
            session_id=session_id,
            llm_provider=provider,
            search_type=search_type,
            k=k,
            fetch_k=max(20, k * 3),
            lambda_mult=lambda_mult,
        )

        # Use simple in-memory history and convert to BaseMessage list
        simple = SESSIONS.get(session_id, [])
        lc_history = []
        for m in simple:
            role = m.get("role")
            content = m.get("content", "")
            if role == "user":
                lc_history.append(HumanMessage(content=content))
            elif role == "assistant":
                lc_history.append(AIMessage(content=content))

        result = rag.invoke_with_trace(message, chat_history=lc_history)
        answer = result["answer"]
        telemetry = result["telemetry"]
        _record_telemetry(session_id, provider, search_type, telemetry)

        # Update history
        simple.append({"role": "user", "content": message})
        simple.append({"role": "assistant", "content": answer})
        SESSIONS[session_id] = simple
        _persist_session(session_id)

        return ChatResponse(answer=answer, telemetry=telemetry)
    except DocumentPortalException as e:
        raise HTTPException(status_code=500, detail=str(e))
    except VercelPersistenceError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chat failed: {e}")


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    session_id = req.session_id
    message = req.message.strip()
    try:
        session_exists = _restore_session(session_id)
    except VercelPersistenceError as e:
        raise HTTPException(status_code=503, detail=str(e))
    if not session_id or not session_exists:
        raise HTTPException(status_code=400, detail="Invalid or expired session_id. Re-upload documents.")
    if not message:
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    search_type = (req.search_type or "mmr").lower()
    k = req.k or 5
    lambda_mult = req.lambda_mult if req.lambda_mult is not None else 0.5
    provider = "groq"

    def sse_format(event: str, data: Dict[str, Any]) -> str:
        return f"event: {event}\ndata: {json.dumps(data)}\n\n"

    def event_generator():
        if os.getenv("DEV_MODE", "0") == "1":
            files = SESSION_META.get(session_id, {}).get("files", ["document.pdf"])
            yield sse_format("stage", {"stage": "rewrite", "status": "running"})
            time.sleep(0.25)
            rewritten = f"Standalone: {message}"
            yield sse_format("stage", {"stage": "rewrite", "status": "done", "rewritten_query": rewritten, "duration_ms": 42.0})

            yield sse_format("stage", {"stage": "retrieve", "status": "running"})
            time.sleep(0.25)
            chunks = [
                {
                    "index": i + 1,
                    "source": files[i % len(files)],
                    "page": i + 1,
                    "snippet": f"[DEV_MODE] Simulated {search_type.upper()} chunk #{i+1} retrieved for '{message[:45]}'...",
                }
                for i in range(min(k, 3))
            ]
            yield sse_format("stage", {"stage": "retrieve", "status": "done", "chunks_retrieved": len(chunks), "chunks": chunks, "duration_ms": 18.5})

            yield sse_format("stage", {"stage": "generate", "status": "running"})
            answer = (
                f"**[DEV_MODE]** Simulated streaming response using **{provider}** "
                f"(`{search_type.upper()}`, `k={k}`, `λ={lambda_mult}`).\n\n"
                f"Your indexed documents ({', '.join(files)}) were searched and synthesized."
            )
            for word in answer.split(" "):
                yield sse_format("token", {"token": word + " "})
                time.sleep(0.025)

            telemetry = {
                "original_query": message,
                "rewritten_query": rewritten,
                "rewrite_ms": 42.0,
                "retrieval_ms": 18.5,
                "synthesis_ms": 120.0,
                "total_ms": 180.5,
                "chunks_retrieved": len(chunks),
                "chunks": chunks,
                "approx_context_tokens": 420,
                "approx_answer_tokens": max(1, len(answer) // 4),
            }
            _record_telemetry(session_id, provider, search_type, telemetry)
            simple = SESSIONS.get(session_id, [])
            simple.append({"role": "user", "content": message})
            simple.append({"role": "assistant", "content": answer})
            SESSIONS[session_id] = simple
            _persist_session(session_id)
            yield sse_format("done", {"answer": answer, "telemetry": telemetry})
            return

        try:
            rag = _get_or_build_rag(
                session_id=session_id,
                llm_provider=provider,
                search_type=search_type,
                k=k,
                fetch_k=max(20, k * 3),
                lambda_mult=lambda_mult,
            )
            simple = SESSIONS.get(session_id, [])
            lc_history = []
            for m in simple:
                role = m.get("role")
                content = m.get("content", "")
                if role == "user":
                    lc_history.append(HumanMessage(content=content))
                elif role == "assistant":
                    lc_history.append(AIMessage(content=content))

            for item in rag.stream_with_trace(message, chat_history=lc_history):
                ev = item["event"]
                data = item["data"]
                if ev == "done":
                    _record_telemetry(session_id, provider, search_type, data["telemetry"])
                    simple.append({"role": "user", "content": message})
                    simple.append({"role": "assistant", "content": data["answer"]})
                    SESSIONS[session_id] = simple
                    _persist_session(session_id)
                yield sse_format(ev, data)
        except VercelPersistenceError as e:
            yield sse_format("error", {"detail": str(e)})
        except Exception as e:
            yield sse_format("error", {"detail": str(e)})

    return StreamingResponse(event_generator(), media_type="text/event-stream")


# Uvicorn entrypoint for `python main.py` (optional)
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")), reload=True)