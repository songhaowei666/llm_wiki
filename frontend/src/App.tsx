import { useCallback, useEffect, useRef, useState } from 'react'
import { fetchSuggestions, fetchWikiTerms, searchDocuments, streamRagAnswer } from './api/client'
import { Header } from './components/Layout/Header'
import { ResultList } from './components/Results/ResultList'
import { SearchBar } from './components/Search/SearchBar'
import { SuggestionChips } from './components/Search/SuggestionChips'
import type { RagResponse, SearchResultItem } from './types/search'

function App() {
  const [query, setQuery] = useState('国家电网AI质检项目的验收结果如何？')
  const [suggestions, setSuggestions] = useState<string[]>([])
  const [knownTerms, setKnownTerms] = useState<Set<string>>(new Set())
  const [results, setResults] = useState<SearchResultItem[]>([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [searched, setSearched] = useState(false)
  const [rag, setRag] = useState<RagResponse | null>(null)
  const [showPrompt, setShowPrompt] = useState(false)
  const [answerText, setAnswerText] = useState('')
  const [answerLoading, setAnswerLoading] = useState(false)
  const [streamPrompt, setStreamPrompt] = useState('')
  const streamCtrlRef = useRef<AbortController | null>(null)

  useEffect(() => {
    fetchSuggestions()
      .then((r) => setSuggestions(r.suggestions))
      .catch(() => {
        setSuggestions([
          '国家电网AI质检验收结果',
          '中化集团AI质检需求',
          '中国中车ERP技术架构',
        ])
      })
    fetchWikiTerms()
      .then((r) => setKnownTerms(new Set(r.terms)))
      .catch(() => setKnownTerms(new Set()))
  }, [])

  const doSearch = useCallback(async (q: string) => {
    const text = q.trim()
    if (!text) {
      return
    }
    // 取消上一个流
    if (streamCtrlRef.current) {
      streamCtrlRef.current.abort()
      streamCtrlRef.current = null
    }
    setLoading(true)
    setError(null)
    setSearched(true)
    setRag(null)
    setAnswerText('')
    setAnswerLoading(false)
    setStreamPrompt('')
    setResults([])

    try {
      // 先快速展示检索结果
      const searchRes = await searchDocuments(text, 5, true)
      setResults(searchRes.results)
      setLoading(false)

      // 再启动 SSE 流式获取 LLM 回答
      setAnswerLoading(true)
      const ctrl = streamRagAnswer(
        text,
        {
          onSearch: (data) => {
            setStreamPrompt(data.prompt)
            // 如果流式检索结果和之前不同，同步更新
            if (data.results.length > 0) {
              setResults(data.results)
            }
          },
          onDelta: (delta) => {
            setAnswerText((prev) => prev + delta)
          },
          onDone: () => {
            setAnswerLoading(false)
            streamCtrlRef.current = null
          },
          onError: (err) => {
            setAnswerLoading(false)
            setAnswerText((prev) => prev + '\n[生成失败] ' + err)
            streamCtrlRef.current = null
          },
        },
        5,
        true,
      )
      streamCtrlRef.current = ctrl
    } catch (e) {
      setError(e instanceof Error ? e.message : '检索失败')
      setLoading(false)
      setAnswerLoading(false)
    }
  }, [])

  const handleSearch = () => doSearch(query)

  const handleSuggestion = (text: string) => {
    setQuery(text)
    doSearch(text)
  }

  return (
    <div className="app">
      <Header />
      <SearchBar
        value={query}
        onChange={setQuery}
        onSearch={handleSearch}
        loading={loading}
      />
      <SuggestionChips suggestions={suggestions} onSelect={handleSuggestion} />
      {error && <div className="error-banner">{error}</div>}
      {searched && !loading && results.length === 0 && !error && (
        <p className="empty-hint">未找到相关文档，请换关键词试试。</p>
      )}
      {(answerText || answerLoading) && (
        <section className="rag-section">
          <div className="rag-answer">
            <h3 className="rag-heading">
              🤖 模型回答
              {answerLoading && <span className="rag-typing">▍</span>}
            </h3>
            <div className="rag-answer-content">{answerText}</div>
          </div>
          {streamPrompt && (
            <>
              <button
                type="button"
                className="rag-toggle-prompt"
                onClick={() => setShowPrompt((v) => !v)}
              >
                {showPrompt ? '收起提示词' : '查看拼接的提示词'}
              </button>
              {showPrompt && (
                <div className="rag-prompt">
                  <h4 className="rag-prompt-heading">拼接的提示词（Prompt）</h4>
                  <pre className="rag-prompt-content">{streamPrompt}</pre>
                </div>
              )}
            </>
          )}
        </section>
      )}
      <ResultList results={results} knownTerms={knownTerms} />
    </div>
  )
}

export default App
