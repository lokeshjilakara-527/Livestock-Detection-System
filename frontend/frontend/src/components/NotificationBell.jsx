import { useEffect, useRef, useState } from "react";
import { Bell, BellRing, PawPrint } from "lucide-react";
import { useNotifications } from "../lib/notifications";
import { percent, timeAgo } from "../lib/format";
import { Button, cx } from "./ui";
import "./notifications.css";

function Switch({ checked, onChange, label, hint, disabled }) {
  return (
    <label className={cx("switch-row", disabled && "is-disabled")}>
      <span>
        <strong>{label}</strong>
        {hint && <small>{hint}</small>}
      </span>
      <input type="checkbox" role="switch" checked={checked} disabled={disabled} onChange={(event) => onChange(event.target.checked)} />
    </label>
  );
}

export default function NotificationBell() {
  const { items, unread, settings, permission, updateSettings, requestDesktop, markAllRead, clearAll, sendTest } =
    useNotifications();
  const [open, setOpen] = useState(false);
  const rootRef = useRef(null);

  useEffect(() => {
    if (!open) return undefined;
    markAllRead();
    const onKey = (event) => event.key === "Escape" && setOpen(false);
    const onDown = (event) => {
      if (rootRef.current && !rootRef.current.contains(event.target)) setOpen(false);
    };
    document.addEventListener("keydown", onKey);
    document.addEventListener("mousedown", onDown);
    return () => {
      document.removeEventListener("keydown", onKey);
      document.removeEventListener("mousedown", onDown);
    };
  }, [open, markAllRead]);

  const desktopHint =
    permission === "unsupported"
      ? "This browser doesn't support desktop notifications."
      : permission === "denied"
        ? "Blocked in the browser. Allow notifications in the address bar to turn this on."
        : "Get an alert even when this tab is in the background.";

  return (
    <div className="bell" ref={rootRef}>
      <button
        type="button"
        className={cx("btn-icon", "bell-btn", unread > 0 && "has-unread")}
        aria-label={unread > 0 ? `Notifications, ${unread} new` : "Notifications"}
        aria-expanded={open}
        aria-haspopup="dialog"
        onClick={() => setOpen((value) => !value)}
      >
        {unread > 0 ? <BellRing size={18} /> : <Bell size={18} />}
        {unread > 0 && <span className="bell-count">{unread > 9 ? "9+" : unread}</span>}
      </button>

      {open && (
        <div className="bell-panel" role="dialog" aria-label="Notifications">
          <div className="bell-head">
            <h2>Notifications</h2>
            {items.length > 0 && (
              <button type="button" className="text-btn" onClick={clearAll}>
                Clear
              </button>
            )}
          </div>

          {items.length === 0 ? (
            <div className="bell-empty">
              <PawPrint size={22} aria-hidden="true" />
              <p>No wildlife alerts this session. A pop-up appears here the moment something is detected.</p>
            </div>
          ) : (
            <ul className="bell-list">
              {items.map((item) => (
                <li key={item.id}>
                  <a href="#/alerts" onClick={() => setOpen(false)}>
                    <span className="bell-dot" aria-hidden="true" />
                    <span>
                      <strong>{item.species} detected</strong>
                      <small>
                        {item.confidence != null ? `${percent(item.confidence)} sure · ` : ""}
                        {timeAgo(item.at)}
                        {item.source === "test" ? " · test" : ""}
                      </small>
                    </span>
                  </a>
                </li>
              ))}
            </ul>
          )}

          <div className="bell-settings">
            <Switch
              label="Play a sound"
              hint="A short siren with each new alert."
              checked={settings.sound}
              onChange={(value) => updateSettings({ sound: value })}
            />
            <Switch
              label="Desktop notifications"
              hint={desktopHint}
              checked={settings.desktop && permission === "granted"}
              disabled={permission === "unsupported" || permission === "denied"}
              onChange={(value) => (value ? requestDesktop() : updateSettings({ desktop: false }))}
            />
            <Button size="small" onClick={sendTest}>
              Send a test alert
            </Button>
          </div>
        </div>
      )}
    </div>
  );
}
