import { Beef, Bell, LayoutDashboard, Plus, ScanLine, X } from "lucide-react";
import { LogoMark } from "./Logo";
import { cx } from "./ui";
import { API_BASE_URL } from "../services/api";

const GROUPS = [
  {
    label: "Farm",
    items: [
      { to: "/", label: "Overview", icon: LayoutDashboard, match: (p) => p === "/" },
      { to: "/animals", label: "Animals", icon: Beef, match: (p) => p.startsWith("/animals"), badge: "animals" },
      { to: "/register", label: "Register animal", icon: Plus, match: (p) => p === "/register" },
    ],
  },
  {
    label: "Watch",
    items: [
      { to: "/live", label: "Live view", icon: ScanLine, match: (p) => p === "/live", badge: "live" },
      { to: "/alerts", label: "Alerts", icon: Bell, match: (p) => p === "/alerts", badge: "alerts" },
    ],
  },
];

const SERVICE_LABEL = {
  online: "Service online",
  offline: "Service offline",
  checking: "Checking service",
};

export default function Sidebar({ path, open, onClose, animalCount, alertCount, cameraLive, health }) {
  function renderBadge(kind) {
    if (kind === "animals" && animalCount > 0) {
      return <span className="nav-count">{animalCount}</span>;
    }
    if (kind === "alerts" && alertCount > 0) {
      return (
        <span className="nav-count nav-count-alert" aria-label={`${alertCount} in the last 24 hours`}>
          {alertCount}
        </span>
      );
    }
    if (kind === "live" && cameraLive) {
      return <span className="nav-live">Live</span>;
    }
    return null;
  }

  return (
    <>
      <aside id="sidebar" className={cx("sidebar", open && "is-open")} aria-label="Main navigation">
        <div className="brand">
          <LogoMark size={34} />
          <div>
            <strong>LiveStock</strong>
            <span>Farm monitoring</span>
          </div>
          <button type="button" className="sidebar-close" onClick={onClose} aria-label="Close menu">
            <X size={18} />
          </button>
        </div>

        <nav>
          {GROUPS.map((group) => (
            <div className="nav-group" key={group.label}>
              <p className="nav-heading">{group.label}</p>
              <ul>
                {group.items.map((item) => {
                  const Icon = item.icon;
                  const active = item.match(path);
                  return (
                    <li key={item.to}>
                      <a
                        href={`#${item.to}`}
                        className={cx("nav-link", active && "is-active")}
                        aria-current={active ? "page" : undefined}
                        onClick={onClose}
                      >
                        <Icon size={18} aria-hidden="true" />
                        <span>{item.label}</span>
                        {renderBadge(item.badge)}
                      </a>
                    </li>
                  );
                })}
              </ul>
            </div>
          ))}
        </nav>

        <div className="service" data-state={health}>
          <span className="service-dot" aria-hidden="true" />
          <div>
            <strong>{SERVICE_LABEL[health]}</strong>
            <span>{API_BASE_URL.replace(/^https?:\/\//, "")}</span>
          </div>
        </div>
      </aside>

      {open && <div className="scrim" onClick={onClose} aria-hidden="true" />}
    </>
  );
}
