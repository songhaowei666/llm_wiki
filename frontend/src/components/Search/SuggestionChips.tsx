interface SuggestionChipsProps {
  suggestions: string[]
  onSelect: (text: string) => void
}

export function SuggestionChips({ suggestions, onSelect }: SuggestionChipsProps) {
  if (suggestions.length === 0) {
    return null
  }

  return (
    <div className="suggestions">
      <span className="suggestions-label">试试：</span>
      {suggestions.map((s) => (
        <button
          key={s}
          type="button"
          className="suggestion-chip"
          onClick={() => onSelect(s)}
        >
          {s}
        </button>
      ))}
    </div>
  )
}
