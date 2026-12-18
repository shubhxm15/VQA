const API_BASE = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/+$/, '')

async function handleResponse(res) {
  if (!res.ok) {
    let message = `Request failed (${res.status})`
    try {
      const data = await res.json()
      if (data?.detail) {
        message = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail)
      }
    } catch {
      // keep default message
    }
    throw new Error(message)
  }
  return res.json()
}

export function resolveApiUrl(path) {
  if (!path) return ''
  if (path.startsWith('http://') || path.startsWith('https://')) return path
  return `${API_BASE}${path}`
}

export async function fetchHealth() {
  const res = await fetch(`${API_BASE}/api/health`)
  return handleResponse(res)
}

export async function fetchSamples() {
  const res = await fetch(`${API_BASE}/api/samples`)
  return handleResponse(res)
}

export async function analyzeImageFile(file) {
  const form = new FormData()
  form.append('file', file)
  const res = await fetch(`${API_BASE}/api/analyze`, {
    method: 'POST',
    body: form,
  })
  return handleResponse(res)
}

export async function analyzeSample(sampleId) {
  const form = new FormData()
  form.append('sample_id', sampleId)
  const res = await fetch(`${API_BASE}/api/analyze`, {
    method: 'POST',
    body: form,
  })
  return handleResponse(res)
}

export async function askQuestion({ sessionId, question, mode = 'auto' }) {
  const res = await fetch(`${API_BASE}/api/ask`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      session_id: sessionId,
      question,
      mode,
    }),
  })
  return handleResponse(res)
}
