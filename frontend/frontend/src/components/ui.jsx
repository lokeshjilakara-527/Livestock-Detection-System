import { useState } from "react";
import { AlertCircle, CheckCircle2, ChevronRight, Info, RefreshCw } from "lucide-react";
import "./ui.css";

export const cx = (...parts) => parts.filter(Boolean).join(" ");

export function Button({
  variant = "secondary",
  size,
  icon,
  loading = false,
  className,
  children,
  disabled,
  type = "button",
  ...rest
}) {
  return (
    <button
      type={type}
      className={cx("btn", `btn-${variant}`, size === "small" && "btn-small", className)}
      disabled={disabled || loading}
      {...rest}
    >
      {loading ? <RefreshCw size={16} className="spin" aria-hidden="true" /> : icon}
      {children}
    </button>
  );
}

export function LinkButton({ to, variant = "secondary", icon, className, children, ...rest }) {
  return (
    <a href={`#${to}`} className={cx("btn", `btn-${variant}`, className)} {...rest}>
      {icon}
      {children}
    </a>
  );
}

export function IconButton({ label, icon, tone, className, type = "button", ...rest }) {
  return (
    <button
      type={type}
      className={cx("btn-icon", tone && `btn-icon-${tone}`, className)}
      aria-label={label}
      title={label}
      {...rest}
    >
      {icon}
    </button>
  );
}

export function Badge({ tone = "neutral", dot = true, children }) {
  return (
    <span className={cx("badge", `badge-${tone}`)}>
      {dot && <i aria-hidden="true" />}
      {children}
    </span>
  );
}

// The animal ID, drawn like a livestock ear tag.
export function EarTag({ id }) {
  return <span className="eartag">{id}</span>;
}

export function Segmented({ label, value, onChange, options }) {
  return (
    <div className="segmented" role="group" aria-label={label}>
      {options.map((option) => (
        <button
          key={option.value}
          type="button"
          className={cx("seg", value === option.value && "is-on")}
          aria-pressed={value === option.value}
          onClick={() => onChange(option.value)}
        >
          {option.icon}
          {option.label}
          {option.count !== undefined && <small>{option.count}</small>}
        </button>
      ))}
    </div>
  );
}

export function Field({ label, hint, error, className, children }) {
  return (
    <label className={cx("field", className)}>
      <span className="field-label">{label}</span>
      {children}
      {error ? (
        <span className="field-error" role="alert">
          {error}
        </span>
      ) : hint ? (
        <span className="field-hint">{hint}</span>
      ) : null}
    </label>
  );
}

export function Skeleton({ lines = 3, height = 14 }) {
  return (
    <div className="skeleton" aria-hidden="true">
      {Array.from({ length: lines }, (_, index) => (
        <i key={index} style={{ height, width: index === lines - 1 ? "62%" : "100%" }} />
      ))}
    </div>
  );
}

export function EmptyState({ icon, title, action, children }) {
  return (
    <div className="empty">
      {icon && <div className="empty-icon">{icon}</div>}
      <h3>{title}</h3>
      {children && <p>{children}</p>}
      {action}
    </div>
  );
}

const NOTICE_ICONS = { info: Info, ok: CheckCircle2, warn: AlertCircle, bad: AlertCircle };

export function Notice({ tone = "info", action, children }) {
  const Icon = NOTICE_ICONS[tone] || Info;
  return (
    <div className={cx("notice", `notice-${tone}`)} role={tone === "bad" ? "alert" : "status"}>
      <Icon size={18} aria-hidden="true" />
      <div className="notice-body">{children}</div>
      {action}
    </div>
  );
}

export function PageHead({ title, description, actions, back }) {
  return (
    <header className="page-head">
      <div>
        {back && (
          <a className="back-link" href={`#${back.to}`}>
            <ChevronRight size={14} style={{ transform: "rotate(180deg)" }} aria-hidden="true" />
            {back.label}
          </a>
        )}
        <h1>{title}</h1>
        {description && <p>{description}</p>}
      </div>
      {actions && <div className="page-actions">{actions}</div>}
    </header>
  );
}

export function SectionHead({ title, to, linkLabel }) {
  return (
    <div className="section-head">
      <h2>{title}</h2>
      {to && (
        <a className="text-link" href={`#${to}`}>
          {linkLabel}
          <ChevronRight size={15} aria-hidden="true" />
        </a>
      )}
    </div>
  );
}

// Saved snapshot with a graceful fallback when the image can't be loaded.
export function Thumb({ src, alt = "", size = 56, fallback, onClick }) {
  const [failed, setFailed] = useState(false);
  const style = { width: size, height: size };
  const content =
    src && !failed ? (
      <img src={src} alt={alt} loading="lazy" onError={() => setFailed(true)} />
    ) : (
      fallback
    );

  if (onClick && src && !failed) {
    return (
      <button type="button" className="thumb" style={style} onClick={onClick} aria-label={`Enlarge: ${alt}`}>
        {content}
      </button>
    );
  }
  return (
    <span className="thumb" style={style}>
      {content}
    </span>
  );
}
