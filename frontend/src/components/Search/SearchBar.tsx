interface SearchBarProps {
  value: string
  onChange: (value: string) => void
  onSearch: () => void
  loading: boolean
}

export function SearchBar({ value, onChange, onSearch, loading }: SearchBarProps) {
  const handleKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'Enter' && !loading) {
      onSearch()
    }
  }

  return (
    <div className="search-bar">
      <input
        type="text"
        className="search-input"
        placeholder="输入问题，例如：国家电网AI质检项目的验收结果如何？"
        value={value}
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={handleKeyDown}
        disabled={loading}
      />
      <button
        type="button"
        className="search-btn"
        onClick={onSearch}
        disabled={loading || !value.trim()}
      >
        {loading ? '检索中...' : '检索 & 回答'}
      </button>
    </div>
  )
}
