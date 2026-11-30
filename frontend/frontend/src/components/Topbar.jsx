import { Menu, Moon, Sun } from "lucide-react";
import { IconButton } from "./ui";
import NotificationBell from "./NotificationBell";

export default function Topbar({ crumbs, onMenu, health, cameraLive, theme, onToggleTheme }) {
  const lastIndex = crumbs.length - 1;

  return (
    <header className="topbar">
      <button
        type="button"
        className="menu-btn"
        onClick={onMenu}
        aria-label="Open menu"
        aria-controls="sidebar"
      >
        <Menu size={20} />
      </button>

      <nav className="crumbs" aria-label="Breadcrumb">
        <ol>
          {crumbs.map((crumb, index) => (
            <li key={crumb.label}>
              {crumb.to && index < lastIndex ? (
                <a href={`#${crumb.to}`}>{crumb.label}</a>
              ) : (
                <span aria-current={index === lastIndex ? "page" : undefined}>{crumb.label}</span>
              )}
            </li>
          ))}
        </ol>
      </nav>

      <div className="topbar-right">
        {cameraLive && (
          <a className="pill pill-live" href="#/live">
            <i aria-hidden="true" />
            Camera on
          </a>
        )}
        {health === "offline" && (
          <span className="pill pill-bad" role="status">
            <i aria-hidden="true" />
            Service offline
          </span>
        )}
        <NotificationBell />
        <IconButton
          label={theme === "dark" ? "Switch to light theme" : "Switch to dark theme"}
          icon={theme === "dark" ? <Sun size={18} /> : <Moon size={18} />}
          onClick={onToggleTheme}
        />
      </div>
    </header>
  );
}
