import { useEffect, useState } from "react";
import { PawPrint, X } from "lucide-react";
import { useNotifications } from "../lib/notifications";
import { percent, timeAgo } from "../lib/format";
import { Button, IconButton } from "./ui";
import "./notifications.css";

const AUTO_HIDE_MS = 30000;

function Popup({ item, onDismiss, onHide }) {
  const [imageFailed, setImageFailed] = useState(false);
  const [, tick] = useState(0);
  const [hovered, setHovered] = useState(false);

  // Move out of the way after a while; it stays in the bell until it has been read.
  useEffect(() => {
    if (hovered) return undefined;
    const timer = window.setTimeout(() => onHide(item.id), AUTO_HIDE_MS);
    return () => window.clearTimeout(timer);
  }, [hovered, item.id, onHide]);

  // Keep "just now" honest while the pop-up stays on screen.
  useEffect(() => {
    const timer = window.setInterval(() => tick((n) => n + 1), 20000);
    return () => window.clearInterval(timer);
  }, []);

  return (
    <div
      className="wild-pop"
      role="alert"
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
      onFocus={() => setHovered(true)}
      onBlur={() => setHovered(false)}
    >
      <div className="wild-pop-media">
        {item.image && !imageFailed ? (
          <img src={item.image} alt={`Snapshot of ${item.species}`} onError={() => setImageFailed(true)} />
        ) : (
          <span className="wild-pop-paw">
            <PawPrint size={30} aria-hidden="true" />
          </span>
        )}
      </div>

      <div className="wild-pop-body">
        <p className="wild-pop-kicker">
          <i aria-hidden="true" />
          {item.source === "test" ? "Test alert" : "Wildlife alert"}
        </p>
        <strong>{item.species} detected near the farm</strong>
        <span>
          {item.confidence != null ? `${percent(item.confidence)} sure · ` : ""}
          {timeAgo(item.at)}
        </span>
        <div className="wild-pop-actions">
          <a className="btn btn-primary btn-small" href="#/alerts" onClick={() => onDismiss(item.id)}>
            View alerts
          </a>
          <Button size="small" variant="ghost" onClick={() => onDismiss(item.id)}>
            Dismiss
          </Button>
        </div>
      </div>

      <IconButton label="Close alert" icon={<X size={16} />} onClick={() => onDismiss(item.id)} className="wild-pop-x" />
    </div>
  );
}

// Big, hard-to-miss pop-ups in the corner of the app. They stay for 30 seconds (longer while hovered), then wait in the bell.
export default function WildlifePopups() {
  const { popups, dismiss, hide, dismissAll } = useNotifications();
  if (popups.length === 0) return null;

  return (
    <div className="wild-pops" aria-live="assertive">
      {popups.length > 1 && (
        <button type="button" className="wild-pops-clear" onClick={dismissAll}>
          Dismiss all ({popups.length})
        </button>
      )}
      {popups.map((item) => (
        <Popup key={item.id} item={item} onDismiss={dismiss} onHide={hide} />
      ))}
    </div>
  );
}
