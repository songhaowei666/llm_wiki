export function Header() {
  return (
    <header className="app-header">
      <div className="header-left">
        <h1 className="app-title">星辰数智 · 知识库问答</h1>
        <span className="rag-badge">RAG</span>
      </div>
      <button type="button" className="header-icon-btn" aria-label="设置" title="设置">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
          <path d="M12 20h9M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z" />
        </svg>
      </button>
    </header>
  )
}
