from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    app_name: str = "ZX Bank Assistant Backend"
    docs_dir: Path = Path(os.getenv("DOCS_DIR", "data/docs"))
    index_path: Path = Path(os.getenv("INDEX_PATH", "data/index/index.pkl"))
    escalation_store: Path = Path(os.getenv("ESCALATION_STORE", "data/escalations/escalations.jsonl"))
    retrieval_top_k: int = int(os.getenv("RETRIEVAL_TOP_K", "4"))
    retrieval_min_score: float = float(os.getenv("RETRIEVAL_MIN_SCORE", "0.18"))
    openrouter_api_key: str | None = os.getenv("OPENROUTER_API_KEY")
    openrouter_model: str = os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.1-8b-instruct:free")
    openrouter_base_url: str = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    cors_origins: list[str] = field(
        default_factory=lambda: [
            o.strip()
            for o in os.getenv(
                "CORS_ORIGINS", "http://localhost:5173,http://localhost:3000"
            ).split(",")
            if o.strip()
        ]
    )


settings = Settings()

