from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.agent import ZXAssistantService
from app.config import settings
from app.logging_utils import get_logger, log_event
from app.retrieval import RetrievalStore
from app.schemas import ChatRequest, ChatResponse

app = FastAPI(title=settings.app_name, version="1.0.0")
logger = get_logger("zx_api")

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

retrieval_store = RetrievalStore(settings.index_path)
assistant_service = ZXAssistantService(retrieval_store)


@app.on_event("startup")
def startup() -> None:
    retrieval_store.ensure_loaded(settings.docs_dir)
    log_event(logger, "startup_complete", docs_dir=str(settings.docs_dir), index_path=str(settings.index_path))


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> dict:
    result = assistant_service.chat(user_id=req.user_id, message=req.message)
    log_event(
        logger,
        "chat_request_processed",
        user_id=req.user_id,
        retrieval_triggered=result["retrieval_triggered"],
        intent=result["intent"],
        confidence=result["confidence"],
    )
    return result

