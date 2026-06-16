import type { RagResponse, SearchResponse, SearchResultItem } from '../types/search'

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? ''

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, init)
  if (!res.ok) {
    const text = await res.text()
    throw new Error(text || `请求失败: ${res.status}`)
  }
  return res.json() as Promise<T>
}

export function fetchSuggestions(): Promise<{ suggestions: string[] }> {
  return request('/api/suggestions')
}

export function searchDocuments(
  query: string,
  topK = 10,
  useVector = true,
): Promise<SearchResponse> {
  return request('/api/search', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ query, top_k: topK, use_vector: useVector }),
  })
}

export function fetchDocument(docId: string): Promise<{ doc_id: string; path: string; content: string }> {
  return request(`/api/documents/${encodeURIComponent(docId)}`)
}

export function fetchWikiTerms(): Promise<{ terms: string[] }> {
  return request('/api/wiki/terms')
}

export function ragAnswer(
  query: string,
  topK = 10,
  useVector = true,
): Promise<RagResponse> {
  return request('/api/rag', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ query, top_k: topK, use_vector: useVector }),
  })
}

export interface StreamHandlers {
  onSearch: (data: { query: string; total: number; results: SearchResultItem[]; prompt: string }) => void
  onDelta: (text: string) => void
  onDone: () => void
  onError: (err: string) => void
}

export function streamRagAnswer(
  query: string,
  handlers: StreamHandlers,
  topK = 10,
  useVector = true,
): AbortController {
  const ctrl = new AbortController()
  const { signal } = ctrl

  fetch(`${API_BASE}/api/rag/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ query, top_k: topK, use_vector: useVector }),
    signal,
  })
    .then(async (res) => {
      if (!res.ok) {
        const text = await res.text()
        throw new Error(text || `请求失败: ${res.status}`)
      }
      const reader = res.body!.getReader()
      const decoder = new TextDecoder()
      let buffer = ''

      while (!signal.aborted) {
        const { done, value } = await reader.read()
        if (done) break
        buffer += decoder.decode(value, { stream: true })

        const lines = buffer.split('\n\n')
        buffer = lines.pop() || ''

        for (const block of lines) {
          const line = block.trim()
          if (!line.startsWith('data: ')) continue
          const jsonStr = line.slice(6)
          if (jsonStr === '[DONE]') continue
          try {
            const data = JSON.parse(jsonStr)
            if (data.type === 'search') {
              handlers.onSearch(data)
            } else if (data.type === 'delta') {
              handlers.onDelta(data.text)
            } else if (data.type === 'error') {
              handlers.onError(data.text)
            } else if (data.type === 'done') {
              handlers.onDone()
            }
          } catch {
            // ignore parse error
          }
        }
      }
      handlers.onDone()
    })
    .catch((e) => {
      if (signal.aborted) return
      handlers.onError(e instanceof Error ? e.message : String(e))
    })

  return ctrl
}
