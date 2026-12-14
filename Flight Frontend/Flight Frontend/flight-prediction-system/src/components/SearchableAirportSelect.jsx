import { useEffect, useId, useMemo, useRef, useState } from 'react';
import { ChevronDown, MapPin } from 'lucide-react';
import './SearchableAirportSelect.css';

function SearchableAirportSelect({
  id,
  name,
  label,
  value,
  options = [],
  onChange,
  placeholder = 'Select IATA code',
  disabled = false,
  required = true,
  accentColor = 'blue',
}) {
  const generatedId = useId();
  const inputId = id || generatedId;
  const listboxId = `${inputId}-listbox`;

  const [draftQuery, setDraftQuery] = useState(null);
  const [isOpen, setIsOpen] = useState(false);
  const [activeIndex, setActiveIndex] = useState(0);
  const containerRef = useRef(null);
  const inputRef = useRef(null);

  const query = isOpen && draftQuery !== null ? draftQuery : value || '';

  useEffect(() => {
    const handleOutsideClick = (event) => {
      if (containerRef.current && !containerRef.current.contains(event.target)) {
        setIsOpen(false);
        const normalized = (draftQuery !== null ? draftQuery : value || '')
          .trim()
          .toUpperCase();
        if (options.includes(normalized)) {
          if (normalized !== value) onChange(normalized);
        }
        setDraftQuery(null);
      }
    };
    document.addEventListener('mousedown', handleOutsideClick);
    return () => document.removeEventListener('mousedown', handleOutsideClick);
  }, [options, draftQuery, value, onChange]);

  const filteredOptions = useMemo(() => {
    const q = query.trim().toUpperCase();
    if (!q || q === value) return options;
    const prefix = options.filter((code) => code.startsWith(q));
    const contains = options.filter(
      (code) => !code.startsWith(q) && code.includes(q)
    );
    return [...prefix, ...contains];
  }, [options, query, value]);

  const commitSelection = (code) => {
    setDraftQuery(null);
    setIsOpen(false);
    onChange(code);
    if (inputRef.current) {
      inputRef.current.setCustomValidity('');
    }
  };

  const handleInputChange = (e) => {
    const next = e.target.value.toUpperCase().replace(/[^A-Z]/g, '').slice(0, 3);
    setDraftQuery(next);
    setIsOpen(true);
    setActiveIndex(0);
    e.target.setCustomValidity('');
    if (next === '') {
      onChange('');
    } else if (options.includes(next)) {
      onChange(next);
    }
  };

  const handleBlur = () => {
    const normalized = query.trim().toUpperCase();
    if (!normalized) {
      if (inputRef.current) inputRef.current.setCustomValidity('');
      return;
    }
    if (!options.includes(normalized) && inputRef.current) {
      inputRef.current.setCustomValidity(
        `Please select a valid airport IATA code (${options.length} available).`
      );
    } else if (inputRef.current) {
      inputRef.current.setCustomValidity('');
    }
  };

  const handleKeyDown = (e) => {
    if (!isOpen && (e.key === 'ArrowDown' || e.key === 'ArrowUp')) {
      setIsOpen(true);
      return;
    }
    if (!isOpen) return;

    if (e.key === 'ArrowDown') {
      e.preventDefault();
      setActiveIndex((prev) =>
        filteredOptions.length ? (prev + 1) % filteredOptions.length : 0
      );
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      setActiveIndex((prev) =>
        filteredOptions.length
          ? (prev - 1 + filteredOptions.length) % filteredOptions.length
          : 0
      );
    } else if (e.key === 'Enter' && filteredOptions.length > 0) {
      e.preventDefault();
      commitSelection(filteredOptions[activeIndex] || filteredOptions[0]);
    } else if (e.key === 'Escape') {
      setIsOpen(false);
      setDraftQuery(null);
    }
  };

  return (
    <div
      className={`airport-select ${accentColor === 'red' ? 'airport-select-red' : ''}`}
      ref={containerRef}
    >
      <label htmlFor={inputId}>{label}</label>
      <div className="airport-select-control">
        <MapPin size={17} className="airport-select-pin" aria-hidden="true" />
        <input
          ref={inputRef}
          id={inputId}
          name={name}
          type="text"
          role="combobox"
          aria-autocomplete="list"
          aria-expanded={isOpen}
          aria-controls={listboxId}
          autoComplete="off"
          autoCorrect="off"
          autoCapitalize="characters"
          spellCheck={false}
          placeholder={placeholder}
          value={query}
          disabled={disabled}
          required={required}
          onFocus={() => {
            if (!disabled) setIsOpen(true);
          }}
          onChange={handleInputChange}
          onBlur={handleBlur}
          onKeyDown={handleKeyDown}
        />
        <button
          type="button"
          className="airport-select-toggle"
          aria-label={`Toggle ${label} options`}
          disabled={disabled}
          onClick={() => {
            if (disabled) return;
            setIsOpen((prev) => !prev);
            inputRef.current?.focus();
          }}
        >
          <ChevronDown size={16} aria-hidden="true" />
        </button>

        {isOpen && !disabled && (
          <ul
            id={listboxId}
            role="listbox"
            className="airport-select-menu"
            aria-label={label}
          >
            {filteredOptions.length === 0 ? (
              <li className="airport-select-empty">No matching IATA airports</li>
            ) : (
              filteredOptions.map((code, idx) => (
                <li
                  key={code}
                  role="option"
                  aria-selected={code === value}
                  className={`airport-select-option ${
                    code === value ? 'selected' : ''
                  } ${idx === activeIndex ? 'highlighted' : ''}`}
                  onMouseDown={(e) => {
                    e.preventDefault();
                    commitSelection(code);
                  }}
                >
                  <span>{code}</span>
                  {code === value && <small>Selected</small>}
                </li>
              ))
            )}
          </ul>
        )}
      </div>
    </div>
  );
}

export default SearchableAirportSelect;
