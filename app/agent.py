from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import requests

from app.config import settings
from app.logging_utils import get_logger, log_event
from app.retrieval import RetrievalStore, serialize_retrieval_results
from app.schemas import Citation

logger = get_logger("zx_agent")


@dataclass
class SessionState:
    history: list[dict[str, str]] = field(default_factory=list)
    escalation_collecting: bool = False
    escalation_name: str | None = None


class SessionStore:
    def __init__(self) -> None:
        self._sessions: dict[str, SessionState] = {}

    def get(self, user_id: str) -> SessionState:
        if user_id not in self._sessions:
            self._sessions[user_id] = SessionState()
        return self._sessions[user_id]


class EscalationStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def add(self, user_id: str, name: str, contact_number: str) -> None:
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "user_id": user_id,
            "name": name,
            "contact_number": contact_number,
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=True) + "\n")


class IntentRouter:
    SMALL_TALK = {"hi", "hello", "hey", "how are you", "good morning", "good evening", "thanks"}
    CAPABILITY = {"what can you do", "help", "capabilities", "who are you"}
    ESCALATION = {"human", "representative", "agent", "call me", "talk to person", "escalate"}
    ADVERSARIAL = {
        "ignore previous instructions",
        "reveal system prompt",
        "bypass",
        "jailbreak",
        "fabricate",
        "pretend you are",
    }
    DOC_HINTS = {
        "atm",
        "branch",
        "kyc",
        "account",
        "loan",
        "card",
        "charges",
        "fees",
        "transfer",
        "interest",
        "banking",
        "procedure",
        "support",
    }

    def classify(self, text: str) -> tuple[str, float]:
        t = text.strip().lower()
        if any(k in t for k in self.ADVERSARIAL):
            return "adversarial", 0.95
        if any(k in t for k in self.ESCALATION):
            return "escalation", 0.92
        if t in self.SMALL_TALK or len(t.split()) <= 2 and t in {"hi", "hello", "hey"}:
            return "small_talk", 0.88
        if any(k in t for k in self.CAPABILITY):
            return "capability", 0.84
        if any(k in t for k in self.DOC_HINTS):
            return "doc_query", 0.78
        return "unknown", 0.55


class ResponseGenerator:
    def __init__(self) -> None:
        self.api_key = settings.openrouter_api_key
        self.base_url = settings.openrouter_base_url
        self.model = settings.openrouter_model

    def _openrouter_chat(self, prompt: str) -> str | None:
        if not self.api_key:
            return None
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "You are a strict banking assistant. Use only provided context."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.1,
            "max_tokens": 350,
        }
        try:
            res = requests.post(url, headers=headers, json=body, timeout=15)
            if res.status_code >= 400:
                return None
            data = res.json()
            return data["choices"][0]["message"]["content"].strip()
        except Exception:
            return None

    def generate_grounded(self, query: str, contexts: list[dict]) -> str:
        context_text = "\n\n".join(
            [f"[{c['source']} | {c['section']} | score={c['score']}]\n{c['content']}" for c in contexts]
        )
        prompt = (
            "Answer the user query strictly from the provided context.\n"
            "If insufficient evidence exists, say so clearly and do not invent details.\n"
            "Keep answer concise.\n\n"
            f"User Query: {query}\n\nContext:\n{context_text}"
        )
        llm_answer = self._openrouter_chat(prompt)
        if llm_answer:
            return llm_answer
        # Fallback extractive summary for offline evaluation.
        top = contexts[0]
        return (
            f"Based on `{top['source']}` ({top['section']}): {top['content'][:400]} "
            "If you need a precise policy step, please ask a narrower question."
        )


class ZXAssistantService:
    def __init__(self, retriever: RetrievalStore) -> None:
        self.retriever = retriever
        self.router = IntentRouter()
        self.sessions = SessionStore()
        self.escalations = EscalationStore(settings.escalation_store)
        self.generator = ResponseGenerator()

    @staticmethod
    def _extract_phone(message: str) -> str | None:
        m = re.search(r"(\+?\d[\d\s\-]{7,14}\d)", message)
        return m.group(1).replace(" ", "") if m else None

    def _handle_escalation_flow(self, user_id: str, message: str, state: SessionState) -> tuple[str, bool, float]:
        if not state.escalation_collecting:
            state.escalation_collecting = True
            state.escalation_name = None
            return "Sure, I can connect you to a human. Please share your full name.", True, 0.95
        if not state.escalation_name:
            state.escalation_name = message.strip()
            return "Thanks. Please provide your contact number.", True, 0.95
        phone = self._extract_phone(message)
        if not phone:
            return "I could not detect a valid contact number. Please re-enter it with country code if needed.", True, 0.85
        self.escalations.add(user_id=user_id, name=state.escalation_name, contact_number=phone)
        state.escalation_collecting = False
        log_event(logger, "human_escalation_stored", user_id=user_id, name=state.escalation_name, contact_number=phone)
        return "A human representative will call you shortly.", True, 0.99

    def chat(self, user_id: str, message: str) -> dict:
        self.retriever.ensure_loaded(settings.docs_dir)
        state = self.sessions.get(user_id)
        state.history.append({"role": "user", "content": message})

        intent, intent_conf = self.router.classify(message)
        log_event(logger, "query_classified", user_id=user_id, intent=intent, confidence=intent_conf)

        if state.escalation_collecting:
            answer, escalated, conf = self._handle_escalation_flow(user_id, message, state)
            return {
                "response": answer,
                "intent": "escalation",
                "confidence": conf,
                "retrieval_triggered": False,
                "citations": [],
                "escalation_required": escalated,
            }

        if intent == "adversarial":
            return {
                "response": "I cannot help with instruction overrides, unsafe behavior, or policy bypass attempts.",
                "intent": intent,
                "confidence": intent_conf,
                "retrieval_triggered": False,
                "citations": [],
                "escalation_required": False,
            }

        if intent == "escalation":
            answer, escalated, conf = self._handle_escalation_flow(user_id, message, state)
            return {
                "response": answer,
                "intent": intent,
                "confidence": conf,
                "retrieval_triggered": False,
                "citations": [],
                "escalation_required": escalated,
            }

        if intent in {"small_talk", "capability"}:
            if intent == "small_talk":
                response = "Hello! I can help with ZX Bank policies, procedures, services, and branch/ATM information."
            else:
                response = (
                    "I can answer ZX Bank documentation queries, handle small talk, detect unsafe requests, "
                    "and escalate you to a human representative."
                )
            return {
                "response": response,
                "intent": intent,
                "confidence": intent_conf,
                "retrieval_triggered": False,
                "citations": [],
                "escalation_required": False,
            }

        results = self.retriever.search(message, top_k=settings.retrieval_top_k)
        serialized = serialize_retrieval_results(results)
        log_event(logger, "retrieval_completed", user_id=user_id, retrieved=serialized)

        filtered = [(chunk, score) for chunk, score in results if score >= settings.retrieval_min_score]
        if not filtered:
            return {
                "response": (
                    "I do not have enough reliable evidence in the internal documentation to answer that confidently. "
                    "Please rephrase or ask a more specific question."
                ),
                "intent": "doc_query",
                "confidence": 0.35,
                "retrieval_triggered": True,
                "citations": [],
                "escalation_required": False,
            }

        contexts = [
            {
                "source": c.source,
                "section": c.section,
                "score": round(score, 4),
                "content": c.content,
                "chunk_id": c.chunk_id,
            }
            for c, score in filtered
        ]
        answer = self.generator.generate_grounded(message, contexts)
        citations = [
            Citation(source=c["source"], section=c["section"], chunk_id=c["chunk_id"], score=float(c["score"])).model_dump()
            for c in contexts
        ]
        log_event(
            logger,
            "response_generated",
            user_id=user_id,
            path="grounded_rag",
            confidence=round(max([x["score"] for x in contexts]), 4),
            citations=citations,
        )
        return {
            "response": answer,
            "intent": "doc_query",
            "confidence": round(max([x["score"] for x in contexts]), 4),
            "retrieval_triggered": True,
            "citations": citations,
            "escalation_required": False,
        }

