import { useMemo } from 'react'

const WIKI_PATTERN = /\[\[([^\]|#]+)(?:\|[^\]]+)?(?:#[^\]]+)?\]\]/g

type Part =
  | { type: 'text'; value: string }
  | { type: 'wiki'; value: string; known: boolean }

function parseWikiParts(text: string, knownTerms: Set<string>): Part[] {
  const parts: Part[] = []
  let last = 0
  for (const match of text.matchAll(WIKI_PATTERN)) {
    const index = match.index ?? 0
    if (index > last) {
      parts.push({ type: 'text', value: text.slice(last, index) })
    }
    const name = match[1].trim()
    parts.push({
      type: 'wiki',
      value: name,
      known: knownTerms.has(name),
    })
    last = index + match[0].length
  }
  if (last < text.length) {
    parts.push({ type: 'text', value: text.slice(last) })
  }
  return parts
}

interface WikiHighlightProps {
  text: string
  knownTerms: Set<string>
}

export function WikiHighlight({ text, knownTerms }: WikiHighlightProps) {
  const parts = useMemo(() => parseWikiParts(text, knownTerms), [text, knownTerms])

  return (
    <span className="wiki-highlight">
      {parts.map((part, i) => {
        if (part.type === 'text') {
          return <span key={i}>{part.value}</span>
        }
        const cls = part.known ? 'wiki-link wiki-link-known' : 'wiki-link'
        return (
          <span key={i} className={cls} title={part.value}>
            [[{part.value}]]
          </span>
        )
      })}
    </span>
  )
}
