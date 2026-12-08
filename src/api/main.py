
import time

from uuid import uuid4
from pathlib import Path
from threading import RLock
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.assistant.engine import SophosAssistant
from src.retrieval.search import HybridRetriever
from src.retrieval.cache import CachedRetriever
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from src.api.storage import (
    initialize_database,
    save_conversation,
    load_conversation,
    list_conversations,
    remove_conversation
)

ROOT = Path(__file__).resolve().parents[2]

MAX_SESSIONS = 100
SESSION_TTL = 3600

sessions = {}
session_lock = RLock()


class ChatRequest(BaseModel):

    message: str = Field(
        min_length=1,
        max_length=2000
    )

    session_id: str | None = None


class ChatResponse(BaseModel):

    session_id: str
    answer: str
    intent: str
    sources: list[dict]
    latency_ms: float


@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Loading Sophos knowledge base...")
    initialize_database()
    app.state.retriever = HybridRetriever(
        ROOT / "artifacts/retrieval"
    )

    app.state.cache = CachedRetriever(
        app.state.retriever,
        maxsize=256
    )

    print("Sophos is ready.")

    yield

    with session_lock:
        sessions.clear()


app = FastAPI(
    title="Sophos API",
    description="Independent Greek literature assistant",
    version="0.1.0",
    lifespan=lifespan
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"]
)


def cleanup_sessions():

    now = time.monotonic()

    expired = [
        session_id
        for session_id, session in sessions.items()
        if now - session["last_access"] > SESSION_TTL
    ]

    for session_id in expired:
        del sessions[session_id]


def create_session():

    cleanup_sessions()

    if len(sessions) >= MAX_SESSIONS:

        oldest = min(
            sessions,
            key=lambda key: sessions[key]["last_access"]
        )

        del sessions[oldest]

    session_id = str(uuid4())

    sessions[session_id] = {
        "assistant": SophosAssistant(
            retriever=app.state.retriever,
            cached_retriever=app.state.cache
        ),
        "last_access": time.monotonic()
    }

    return session_id


@app.get("/")
def root():

    return {
        "name": "Sophos",
        "version": "0.1.0",
        "status": "online"
    }


@app.get("/api/health")
def health():

    return {
        "status": "healthy",
        "knowledge_base": "loaded",
        "passages": len(
            app.state.retriever.chunks
        ),
        "response_mode": "extractive"
    }


@app.post("/api/sessions")
def new_session():

    with session_lock:

        return {
            "session_id": create_session()
        }


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest):

    message = request.message.strip()

    if not message:
        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty"
        )

    started = time.perf_counter()

    with session_lock:

        cleanup_sessions()

        session_id = request.session_id

        if session_id is None:

            session_id = create_session()

        
        elif session_id not in sessions:

            stored = load_conversation(session_id)

            if stored is None:

                raise HTTPException(
                    status_code=404,
                    detail="Session not found"
                )

            if len(sessions) >= MAX_SESSIONS:

                oldest = min(
                    sessions,
                    key=lambda key:
                        sessions[key]["last_access"]
                )

                del sessions[oldest]

            assistant = SophosAssistant(
                retriever=app.state.retriever,
                cached_retriever=app.state.cache
            )

            assistant.history = stored["history"]
            assistant.last_sources = stored["last_sources"]

            sessions[session_id] = {
                "assistant": assistant,
                "last_access": time.monotonic()
            }


        session = sessions[session_id]

        result = session["assistant"].respond(
            message
        )

        session["last_access"] = time.monotonic()
        assistant = session["assistant"]

        save_conversation(
            session_id=session_id,
            title=message[:60],
            history=assistant.history,
            last_sources=assistant.last_sources
        )

    return ChatResponse(
        session_id=session_id,
        answer=result["answer"],
        intent=result["intent"],
        sources=result["sources"],
        latency_ms=round(
            (time.perf_counter() - started) * 1000,
            3
        )
    )



@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str):

    with session_lock:

        active = sessions.pop(
            session_id,
            None
        )

        deleted = remove_conversation(
            session_id
        )

        if active is None and not deleted:

            raise HTTPException(
                status_code=404,
                detail="Session not found"
            )

    return {"status": "deleted"}



@app.get("/api/stats")
def stats():

    with session_lock:

        cleanup_sessions()

        return {
            "active_sessions": len(sessions),
            "indexed_passages": len(
                app.state.retriever.chunks
            ),
            "cache": app.state.cache.stats()
        }


@app.get("/api/conversations")
def conversations():

    return list_conversations()


@app.get("/api/conversations/{session_id}")
def conversation(session_id: str):

    with session_lock:

        stored = load_conversation(session_id)

        if stored is None:

            raise HTTPException(
                status_code=404,
                detail="Conversation not found"
            )

        return stored


FRONTEND_DIST = ROOT / "frontend" / "dist"

if (FRONTEND_DIST / "index.html").is_file():

    app.mount(
        "/assets",
        StaticFiles(
            directory=FRONTEND_DIST / "assets"
        ),
        name="assets"
    )

    @app.get("/app", include_in_schema=False)
    def frontend():

        return FileResponse(
            FRONTEND_DIST / "index.html"
        )
