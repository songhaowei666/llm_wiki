export interface SearchResultItem {
  doc_id: string
  chunk_id: string
  chunk_index: number
  path: string
  title: string
  customer: string
  system: string
  doc_type: string
  date: string
  score: number
  similarity_percent: number
  snippet: string
  content_preview: string
  match_reasons: string[]
}

export interface SearchResponse {
  query: string
  total: number
  results: SearchResultItem[]
}

export interface RagResponse {
  query: string
  total: number
  results: SearchResultItem[]
  prompt: string
  answer: string
}
