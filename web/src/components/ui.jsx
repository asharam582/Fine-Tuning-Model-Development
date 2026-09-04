/**
 * LoRA Studio — Premium UI primitives.
 * Animated, interactive, consistent design language.
 */
import { useState } from 'react';
import './ui.css';

/* ===================== CARD ===================== */
export function Card({ children, className = '', delay = 0, glow = false, ...props }) {
  return (
    <div
      className={`ui-card ${glow ? 'ui-card--glow' : ''} ${className}`}
      style={{ animationDelay: `${delay}ms` }}
      {...props}
    >
      {children}
    </div>
  );
}

/* ===================== SECTION HEADER ===================== */
export function SectionHeader({ icon, title, subtitle }) {
  return (
    <div className="section-header">
      <h1 className="section-title">
        {icon && <span className="section-icon">{icon}</span>}
        {title}
      </h1>
      {subtitle && <p className="section-subtitle">{subtitle}</p>}
    </div>
  );
}

/* ===================== CARD HEADER ===================== */
export function CardHeader({ icon, title, badge }) {
  return (
    <div className="card-header">
      <h3 className="card-title">
        {icon && <span>{icon}</span>}
        {title}
      </h3>
      {badge && <span className="card-badge">{badge}</span>}
    </div>
  );
}

/* ===================== METRIC ===================== */
export function Metric({ label, value, mono = true, size = 'md' }) {
  return (
    <div className={`ui-metric ui-metric--${size}`}>
      <span className="metric-label">{label}</span>
      <span className={`metric-value ${mono ? 'mono' : ''}`}>{value}</span>
    </div>
  );
}

/* ===================== STATUS CHIP ===================== */
export function StatusChip({ status = 'neutral', children, pulse = false }) {
  return (
    <span className={`ui-chip ui-chip--${status} ${pulse ? 'ui-chip--pulse' : ''}`}>
      <span className="chip-dot" />
      {children}
    </span>
  );
}

/* ===================== BUTTON ===================== */
export function Button({
  children,
  variant = 'primary',
  loading = false,
  disabled = false,
  fullWidth = false,
  size = 'md',
  ...props
}) {
  return (
    <button
      className={`ui-btn ui-btn--${variant} ui-btn--${size} ${fullWidth ? 'ui-btn--full' : ''}`}
      disabled={disabled || loading}
      {...props}
    >
      {loading && <Spinner size={14} />}
      {children}
    </button>
  );
}

/* ===================== SPINNER ===================== */
export function Spinner({ size = 16 }) {
  return (
    <svg className="ui-spinner" width={size} height={size} viewBox="0 0 24 24" fill="none">
      <circle cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="3"
              strokeLinecap="round" strokeDasharray="31.4 31.4" opacity="0.2"/>
      <circle cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="3"
              strokeLinecap="round" strokeDasharray="15.7 47.1"/>
    </svg>
  );
}

/* ===================== TOGGLE GROUP ===================== */
export function ToggleGroup({ options, value, onChange }) {
  return (
    <div className="ui-toggle-group">
      {options.map((opt) => (
        <button
          key={opt}
          className={`toggle-btn ${value === opt ? 'toggle-btn--active' : ''}`}
          onClick={() => onChange(opt)}
          type="button"
        >
          {opt}
        </button>
      ))}
    </div>
  );
}

/* ===================== INPUT ===================== */
export function Input({ label, ...props }) {
  const [focused, setFocused] = useState(false);
  return (
    <label className={`ui-field ${focused ? 'ui-field--focus' : ''}`}>
      {label && <span className="field-label">{label}</span>}
      <input
        className="field-input"
        onFocus={() => setFocused(true)}
        onBlur={() => setFocused(false)}
        {...props}
      />
    </label>
  );
}

/* ===================== SELECT ===================== */
export function Select({ label, options = [], ...props }) {
  return (
    <label className="ui-field">
      {label && <span className="field-label">{label}</span>}
      <select className="field-input field-select" {...props}>
        {options.map((opt) => {
          const val = typeof opt === 'string' ? opt : opt.value;
          const lbl = typeof opt === 'string' ? opt : opt.label;
          return <option key={val} value={val}>{lbl}</option>;
        })}
      </select>
    </label>
  );
}

/* ===================== SLIDER ===================== */
export function Slider({ label, value, min, max, step = 1, onChange, unit = '' }) {
  const pct = ((value - min) / (max - min)) * 100;
  return (
    <label className="ui-field">
      <span className="field-label">
        <span>{label}</span>
        <span className="field-value">{value}{unit}</span>
      </span>
      <div className="slider-track-wrap">
        <input
          type="range"
          className="field-slider"
          min={min} max={max} step={step} value={value}
          onChange={onChange}
          style={{ '--pct': `${pct}%` }}
        />
      </div>
    </label>
  );
}

/* ===================== TEXTAREA ===================== */
export function Textarea({ label, ...props }) {
  const [focused, setFocused] = useState(false);
  return (
    <label className={`ui-field ${focused ? 'ui-field--focus' : ''}`}>
      {label && <span className="field-label">{label}</span>}
      <textarea
        className="field-input field-textarea"
        onFocus={() => setFocused(true)}
        onBlur={() => setFocused(false)}
        {...props}
      />
    </label>
  );
}

/* ===================== ALERT ===================== */
export function Alert({ type = 'info', children }) {
  return (
    <div className={`ui-alert ui-alert--${type}`}>
      <span className="alert-icon">
        {{ success: '✓', warning: '⚠', error: '✕', info: 'ℹ' }[type] || 'ℹ'}
      </span>
      {children}
    </div>
  );
}

/* ===================== CODE BLOCK ===================== */
export function CodeBlock({ children }) {
  return (
    <pre className="ui-code">
      <code>{children}</code>
    </pre>
  );
}

/* ===================== GRID ===================== */
export function Grid({ cols = 2, gap = 'var(--space-md)', children }) {
  return (
    <div className="ui-grid" style={{ '--cols': cols, '--gap': gap }}>
      {children}
    </div>
  );
}

/* ===================== PROGRESS BAR ===================== */
export function ProgressBar({ value = 0, animated = true }) {
  return (
    <div className="ui-progress">
      <div
        className={`progress-fill ${animated ? 'progress-fill--animated' : ''}`}
        style={{ width: `${Math.min(value * 100, 100)}%` }}
      />
    </div>
  );
}

/* ===================== DIVIDER ===================== */
export function Divider() {
  return <hr className="ui-divider" />;
}
