import { useEffect, useRef, useState } from 'react'
import { ChevronDown, ChevronRight, Cpu, Layers, Snowflake, UploadCloud } from 'lucide-react'
import { resolveApiUrl } from '../api/vqaClient'

function PipelineTrace({ meta }) {
  const [expanded, setExpanded] = useState(false)
  if (!meta) return null

  return (
    <div>
      <button
        type="button"
        className="trace-toggle"
        onClick={() => setExpanded((v) => !v)}
      >
        {expanded ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
        <Cpu size={12} style={{ color: 'var(--accent)' }} />
        <span>
          {meta.confidence_source} · {meta.latency_ms} ms
        </span>
      </button>

      {expanded && (
        <div className="trace-panel" style={{ marginTop: 6 }}>
          <div className="trace-grid">
            <div className="trace-kv">
              <div className="trace-k">Neural BLIP-VQA</div>
              <div className="trace-v">{meta.neural_answer || '—'}</div>
            </div>
            <div className="trace-kv">
              <div className="trace-k">Knowledge Graph</div>
              <div className="trace-v">{meta.graph_answer || '—'}</div>
            </div>
          </div>
          <div style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>
            Mode: <strong>{meta.mode_used}</strong> · Source selected:{' '}
            <strong>{meta.confidence_source}</strong>
          </div>
        </div>
      )}
    </div>
  )
}

export default function ChatStream({
  session,
  samples,
  analyzing,
  asking,
  onUploadClick,
  onFileDrop,
  onPickSample,
  onAskSuggestion,
}) {
  const bottomRef = useRef(null)
  const [dragging, setDragging] = useState(false)

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [session?.messages?.length, asking, analyzing])

  const handleDrop = (e) => {
    e.preventDefault()
    setDragging(false)
    const file = e.dataTransfer?.files?.[0]
    if (file && file.type.startsWith('image/')) {
      onFileDrop(file)
    }
  }

  if (!session) {
    return (
      <div
        className="chat-stream"
        onDragOver={(e) => {
          e.preventDefault()
          setDragging(true)
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={handleDrop}
      >
        <div className="welcome-card">
          <div className="welcome-emblem">
            <Snowflake size={24} />
          </div>
          <h1 className="welcome-title">Visual Question Answering</h1>
          <p className="welcome-sub">
            Upload any image to extract its scene, objects, colors, text, and knowledge graph —
            then ask natural language questions powered by BLIP-VQA + structured comprehension.
          </p>

          <div
            className={`dropzone-hero ${dragging ? 'dragging' : ''}`}
            onClick={onUploadClick}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') onUploadClick()
            }}
          >
            <UploadCloud
              size={28}
              style={{ color: 'var(--accent)', marginBottom: 8 }}
            />
            <div style={{ fontSize: 14, fontWeight: 600, marginBottom: 4 }}>
              {analyzing ? 'Analyzing image & building knowledge graph...' : 'Drop an image here or click to upload'}
            </div>
            <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>
              Supports PNG, JPG, JPEG, WEBP · Paste from clipboard with Ctrl+V
            </div>
          </div>

          {samples.length > 0 && (
            <>
              <div
                style={{
                  fontSize: 12,
                  fontWeight: 600,
                  color: 'var(--text-muted)',
                  textTransform: 'uppercase',
                  letterSpacing: '0.06em',
                  marginBottom: 10,
                }}
              >
                Or try a sample scene
              </div>
              <div className="sample-grid">
                {samples.map((s) => (
                  <button
                    key={s.id}
                    type="button"
                    className="sample-card"
                    disabled={analyzing}
                    onClick={() => onPickSample(s.id)}
                  >
                    <img src={resolveApiUrl(s.image_url)} alt={s.title} />
                    <div className="sample-card-title">{s.title}</div>
                  </button>
                ))}
              </div>
            </>
          )}
        </div>
      </div>
    )
  }

  const objectCount = session.analysis.knowledge_graph.objects_flat.length

  return (
    <div
      className="chat-stream"
      onDragOver={(e) => {
        e.preventDefault()
        setDragging(true)
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={handleDrop}
    >
      <div className="chat-stream-inner">
        {/* Initial Image Analysis Summary Card */}
        <div className="msg-row assistant">
          <div className="assistant-block">
            <div className="assistant-card" style={{ display: 'flex', gap: 14, alignItems: 'center', flexWrap: 'wrap' }}>
              <img
                src={resolveApiUrl(session.analysis.image_url)}
                alt={session.analysis.filename}
                style={{
                  width: 112,
                  height: 84,
                  objectFit: 'cover',
                  borderRadius: 10,
                  border: '1px solid var(--border-hairline)',
                  flexShrink: 0,
                }}
              />
              <div style={{ flex: 1, minWidth: 220 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 4 }}>
                  <Layers size={14} style={{ color: 'var(--accent)' }} />
                  <span style={{ fontSize: 13, fontWeight: 600 }}>
                    Scene: {session.analysis.scene}
                  </span>
                  <span style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>
                    · {objectCount} objects · {session.analysis.analysis_ms} ms
                  </span>
                </div>
                <div style={{ fontSize: 13, color: 'var(--text-secondary)', lineHeight: 1.5 }}>
                  {session.analysis.caption || session.analysis.paragraph}
                </div>
              </div>
            </div>

            {session.messages.length === 0 && session.analysis.suggested_questions.length > 0 && (
              <div className="chip-row">
                {session.analysis.suggested_questions.map((q) => (
                  <button
                    key={q}
                    type="button"
                    className="suggest-chip"
                    onClick={() => onAskSuggestion(q)}
                  >
                    {q}
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>

        {/* Conversation Turns */}
        {session.messages.map((msg) => (
          <div key={msg.id} className={`msg-row ${msg.role}`}>
            {msg.role === 'user' ? (
              <div className="user-bubble">{msg.text}</div>
            ) : (
              <div className="assistant-block">
                <PipelineTrace meta={msg.meta} />
                <div className="assistant-card">
                  <div className="answer-text">{msg.text}</div>
                </div>
              </div>
            )}
          </div>
        ))}

        {asking && (
          <div className="msg-row assistant">
            <div className="assistant-block">
              <div className="assistant-card" style={{ color: 'var(--text-muted)', fontSize: 13 }}>
                Reasoning over image and knowledge graph...
              </div>
            </div>
          </div>
        )}

        <div ref={bottomRef} />
      </div>
    </div>
  )
}
