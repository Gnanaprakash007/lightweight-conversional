# ZX Bank Assistant Backend (Take-Home)

Lightweight conversational AI backend for ZX Bank with:
- Multi-turn session context
- Smart routing (small talk, capability, doc-grounded Q&A, escalation, adversarial handling)
- Hybrid retrieval (TF-IDF + BM25)
- Grounded response generation with citations
- Structured JSON logs for end-to-end observability

## 1) Setup

### Prerequisites
- Python 3.10+

### Install
```bash
pip install -r requirements.txt
```

### Environment
Create a `.env` file in project root (or use defaults). Example:
```env
DOCS_DIR=data/docs
INDEX_PATH=data/index/index.pkl
ESCALATION_STORE=data/escalations/escalations.jsonl
RETRIEVAL_TOP_K=4
RETRIEVAL_MIN_SCORE=0.18
OPENROUTER_API_KEY=your_key_optional
OPENROUTER_MODEL=meta-llama/llama-3.1-8b-instruct:free
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
```

If `OPENROUTER_API_KEY` is not set, the system uses a deterministic extractive fallback response from retrieved chunks.

## 2) Architecture Overview

- `app/main.py`: FastAPI app and `/chat` API.
- `app/agent.py`:
  - Intent routing
  - Session memory for multi-turn context
  - Safety/adversarial refusal
  - Human escalation flow + local storage
  - Grounded generation path
- `app/retrieval.py`:
  - Markdown parser preserving heading structure
  - Chunk metadata extraction (`doc_type`, `service_type`)
  - Hybrid retrieval engine (TF-IDF + BM25)
- `app/logging_utils.py`: JSON logging for observability.
- `scripts/build_index.py`: Document indexing utility.

## 3) Retrieval Strategy

1. Parse markdown into section-aware chunks (heading-based boundaries).
2. Build:
   - TF-IDF vectors with uni+bi grams
   - BM25 term-scoring index
3. Hybrid score:
   - Normalize both score arrays
   - `hybrid = 0.55 * tfidf + 0.45 * bm25`
4. Retrieve `top_k`, filter by confidence threshold.
5. If low confidence, return calibrated uncertainty (no hallucinated answer).

## 4) Human Escalation Workflow

When user asks for human support:
1. Ask for full name
2. Ask for contact number
3. Save locally in JSONL at `data/escalations/escalations.jsonl`
4. Reply: `A human representative will call you shortly.`

## 5) Running the Backend

### Build index (optional; auto-build runs on startup if index missing)
```bash
python -m scripts.build_index
```

### Start API
```bash
uvicorn app.main:app --reload --port 8000
```

### Health check
```bash
curl http://localhost:8000/health
```

### Chat request example
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d "{\"user_id\":\"u1\",\"message\":\"How do I update KYC?\"}"
```

## 6) Observability (Terminal Logs)

Logs are JSON and include:
- Query classification + confidence
- Retrieval trigger decision
- Retrieved chunks and scores
- Response generation path (`grounded_rag`)
- Final response confidence
- Human escalation events and stored user info

## 7) Cost Optimization Decisions

- Avoid retrieval for small talk/capability/escalation/adversarial inputs.
- Avoid LLM call if OpenRouter key is absent (extractive fallback).
- Low temperature and compact prompts.
- Top-k capped retrieval and confidence filtering to minimize token usage.

## 8) How to Use Your Provided Data

Replace files in `data/docs/` with the provided ZX Bank markdown documents (about 20 docs), then rebuild the index:
```bash
python -m scripts.build_index
```

## 9) Suggested Demo Flow (for video walkthrough)

1. Show architecture files and retrieval logic.
2. Run server and demonstrate:
   - small talk
   - documentation query with citations
   - low-evidence query (uncertainty response)
   - adversarial prompt refusal
   - human escalation and local JSONL storage
3. Show terminal logs for each step.

## 10) Running the Frontend (Chat UI)

1. Start the backend (port `8000`):
   - `uvicorn app.main:app --reload --port 8000`
2. Start the frontend:
   - `cd frontend`
   - `npm install`
   - `npm run dev`
3. Open the UI:
   - `http://localhost:5173`

The UI calls your backend `POST /chat` endpoint and automatically shows any returned `citations` under "Sources".

