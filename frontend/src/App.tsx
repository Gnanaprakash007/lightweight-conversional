import { useEffect, useMemo, useRef, useState } from 'react'
import './zx-chat.css'

type Intent =
  | 'doc_query'
  | 'small_talk'
  | 'capability'
  | 'escalation'
  | 'adversarial'
  | 'unknown'

type Citation = {
  source: string
  section: string
  chunk_id: string
  score: number
}

type ChatRequest = {
  user_id: string
  message: string
}

type ChatResponse = {
  response: string
  intent: Intent
  confidence: number
  retrieval_triggered: boolean
  citations: Citation[]
  escalation_required: boolean
}

type ChatMessage = {
  id: string
  role: 'user' | 'assistant'
  content: string
  meta?: {
    intent: Intent
    confidence: number
    retrieval_triggered: boolean
    citations: Citation[]
    escalation_required: boolean
  }
}

const USER_ID_KEY = 'zx_user_id'

function getOrCreateUserId(): string {
  const existing = localStorage.getItem(USER_ID_KEY)
  if (existing) return existing
  // randomUUID is supported in modern browsers; fallback is fine for local dev.
  const id =
    typeof crypto !== 'undefined' && 'randomUUID' in crypto
      ? crypto.randomUUID()
      : `u_${Math.random().toString(16).slice(2)}_${Date.now()}`
  localStorage.setItem(USER_ID_KEY, id)
  return id
}

function App() {
  const [userId, setUserId] = useState<string>('')
  const [backendStatus, setBackendStatus] = useState<
    'unknown' | 'ok' | 'error'
  >('unknown')
  const [input, setInput] = useState('')
  const [pending, setPending] = useState(false)
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [errorBanner, setErrorBanner] = useState<string | null>(null)
  const endRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    // localStorage access must happen in the browser.
    const id = getOrCreateUserId()
    setUserId(id)
  }, [])

  useEffect(() => {
    // Lightweight health check for UI feedback.
    let cancelled = false
    fetch('/health')
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`)
        return r.json()
      })
      .then(() => {
        if (!cancelled) setBackendStatus('ok')
      })
      .catch(() => {
        if (!cancelled) setBackendStatus('error')
      })
    return () => {
      cancelled = true
    }
  }, [])

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, pending])

  const canSend = useMemo(() => {
    return !pending && input.trim().length > 0 && userId.length > 0
  }, [input, pending, userId])

  async function sendMessage() {
    const text = input.trim()
    if (!text || !userId) return

    setErrorBanner(null)
    setPending(true)

    const userMsg: ChatMessage = {
      id: `m_${Date.now()}_u`,
      role: 'user',
      content: text,
    }
    setMessages((prev) => [...prev, userMsg])
    setInput('')

    try {
      const req: ChatRequest = { user_id: userId, message: text }
      const res = await fetch('/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(req),
      })

      if (!res.ok) {
        throw new Error(`HTTP ${res.status}: ${await res.text()}`)
      }

      const data = (await res.json()) as ChatResponse
      const assistantMsg: ChatMessage = {
        id: `m_${Date.now()}_a`,
        role: 'assistant',
        content: data.response,
        meta: {
          intent: data.intent,
          confidence: data.confidence,
          retrieval_triggered: data.retrieval_triggered,
          citations: data.citations ?? [],
          escalation_required: data.escalation_required,
        },
      }

      setMessages((prev) => [...prev, assistantMsg])
    } catch (e) {
      const msg =
        e instanceof Error
          ? e.message
          : 'Request failed. Is the backend running on port 8000?'
      setErrorBanner(msg)
      setMessages((prev) => [
        ...prev,
        {
          id: `m_${Date.now()}_err`,
          role: 'assistant',
          content: 'Sorry, I could not reach the backend. Try again shortly.',
        },
      ])
    } finally {
      setPending(false)
    }
  }

  function clearChat() {
    setMessages([])
    setErrorBanner(null)
  }

  return (
    <div className="zx-shell">
      <header className="zx-header">
        <div className="zx-title">
          <div className="zx-title-main">ZX Bank Assistant</div>
          <div className="zx-title-sub">
            Backend: {backendStatus === 'ok' ? 'reachable' : 'not reachable'}
          </div>
        </div>
        <div className="zx-header-actions">
          <button className="zx-btn zx-btn-ghost" onClick={clearChat}>
            Clear
          </button>
        </div>
      </header>

      <main className="zx-chat">
        <div className="zx-messages" role="log" aria-live="polite">
          {messages.length === 0 ? (
            <div className="zx-empty">
              Ask about KYC, account procedures, ATMs/branches, loans, cards,
              fees, or request human support.
            </div>
          ) : null}

          {messages.map((m) => (
            <div
              key={m.id}
              className={`zx-row ${m.role === 'user' ? 'zx-row-user' : 'zx-row-assistant'}`}
            >
              <div className={`zx-bubble zx-bubble-${m.role}`}>
                <div className="zx-bubble-content">{m.content}</div>
                {m.role === 'assistant' && m.meta ? (
                  <div className="zx-bubble-meta">
                    <div className="zx-meta-line">
                      Intent: <code>{m.meta.intent}</code> · Confidence:{' '}
                      <code>{m.meta.confidence.toFixed(2)}</code>
                      {m.meta.escalation_required ? (
                        <>
                          {' '}
                          · <code>escalation_required</code>
                        </>
                      ) : null}
                    </div>
                    {m.meta.citations?.length ? (
                      <details className="zx-sources">
                        <summary>
                          Sources ({m.meta.citations.length})
                        </summary>
                        <div className="zx-sources-list">
                          {m.meta.citations.map((c) => (
                            <div key={c.chunk_id} className="zx-source-item">
                              <div className="zx-source-title">
                                {c.source} · {c.section}
                              </div>
                              <div className="zx-source-score">
                                score: <code>{c.score.toFixed(4)}</code>
                              </div>
                            </div>
                          ))}
                        </div>
                      </details>
                    ) : null}
                  </div>
                ) : null}
              </div>
            </div>
          ))}
          {pending ? (
            <div className="zx-row zx-row-assistant">
              <div className="zx-bubble zx-bubble-assistant">
                <div className="zx-bubble-content">Thinking…</div>
              </div>
            </div>
          ) : null}
          <div ref={endRef} />
        </div>

        {errorBanner ? <div className="zx-error">{errorBanner}</div> : null}

        <form
          className="zx-composer"
          onSubmit={(ev) => {
            ev.preventDefault()
            if (canSend) void sendMessage()
          }}
        >
          <input
            className="zx-input"
            value={input}
            placeholder={
              backendStatus === 'error'
                ? 'Backend not reachable (check port 8000)'
                : 'Type a message...'
            }
            onChange={(e) => setInput(e.target.value)}
            disabled={pending || userId.length === 0}
          />
          <button className="zx-btn" disabled={!canSend} type="submit">
            Send
          </button>
        </form>
      </main>
    </div>
  )
}

export default App
