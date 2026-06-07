import { useState } from 'react'
import { fetchDocument } from '../../api/client'
import type { SearchResultItem } from '../../types/search'
import { WikiHighlight } from '../common/WikiHighlight'

interface ResultCardProps {
  item: SearchResultItem
  knownTerms: Set<string>
}

export function ResultCard({ item, knownTerms }: ResultCardProps) {
  const [expanded, setExpanded] = useState(false)
  const [fullContent, setFullContent] = useState<string | null>(null)
  const [loadingFull, setLoadingFull] = useState(false)

  const toggleExpand = async () => {
    if (expanded) {
      setExpanded(false)
      return
    }
    if (fullContent === null) {
      setLoadingFull(true)
      try {
        const doc = await fetchDocument(item.doc_id)
        setFullContent(doc.content)
      } catch {
        setFullContent('加载全文失败')
      } finally {
        setLoadingFull(false)
      }
    }
    setExpanded(true)
  }

  const previewText = item.content_preview || item.snippet

  return (
    <article className="result-card">
      <div className="result-tags">
        <span className="tag tag-customer">{item.customer}</span>
        <span className="tag tag-doctype">{item.doc_type}</span>
        <span className="tag tag-date">{item.date}</span>
        <span className="tag tag-score">相似度 {item.similarity_percent}%</span>
      </div>
      <button type="button" className="result-title" onClick={toggleExpand}>
        {item.doc_id}
      </button>
      <div className="result-preview">
        <WikiHighlight text={previewText} knownTerms={knownTerms} />
      </div>
      {expanded && (
        <div className="result-full">
          {loadingFull ? (
            <p className="muted">加载中...</p>
          ) : (
            <WikiHighlight text={fullContent ?? ''} knownTerms={knownTerms} />
          )}
        </div>
      )}
    </article>
  )
}
