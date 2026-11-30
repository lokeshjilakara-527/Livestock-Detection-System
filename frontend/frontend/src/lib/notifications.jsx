import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";
import { useAppData } from "./AppData";
import { parseDate, percent, titleCase } from "./format";
import { evidenceUrl } from "../services/api";

const SETTINGS_KEY = "livestock-notify";
const DUPLICATE_WINDOW_MS = 60 * 1000; // same species within a minute counts as one event
const MAX_HISTORY = 30;
const MAX_POPUPS = 4;
const STALE_ALERT_MS = 15 * 60 * 1000; // never pop up for something older than this

const NotificationContext = createContext(null);

function readSettings() {
  try {
    const saved = JSON.parse(localStorage.getItem(SETTINGS_KEY) || "{}");
    return { sound: saved.sound !== false, desktop: saved.desktop === true };
  } catch {
    return { sound: true, desktop: false };
  }
}

function desktopSupport() {
  if (typeof Notification === "undefined") return "unsupported";
  return Notification.permission; // "default" | "granted" | "denied"
}

// A short two-tone siren made with the Web Audio API, so no sound file is needed.
let audioContext = null;
function playSiren() {
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;
    audioContext = audioContext || new AudioCtx();
    if (audioContext.state === "suspended") audioContext.resume();

    const start = audioContext.currentTime + 0.02;
    [880, 620, 880, 620].forEach((frequency, index) => {
      const oscillator = audioContext.createOscillator();
      const gain = audioContext.createGain();
      const at = start + index * 0.22;
      oscillator.type = "triangle";
      oscillator.frequency.value = frequency;
      gain.gain.setValueAtTime(0.0001, at);
      gain.gain.exponentialRampToValueAtTime(0.22, at + 0.03);
      gain.gain.exponentialRampToValueAtTime(0.0001, at + 0.2);
      oscillator.connect(gain).connect(audioContext.destination);
      oscillator.start(at);
      oscillator.stop(at + 0.21);
    });
  } catch {
    // Sound is a nicety; the pop-up is what matters.
  }
}

export function NotificationProvider({ children }) {
  const [items, setItems] = useState([]); // newest first
  const [settings, setSettings] = useState(readSettings);
  const [permission, setPermission] = useState(desktopSupport);

  const idRef = useRef(0);
  const recentRef = useRef(new Map()); // species -> time of last notification
  const settingsRef = useRef(settings);

  useEffect(() => {
    settingsRef.current = settings;
    try {
      localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
    } catch {
      // Private windows can refuse storage; the setting just won't be remembered.
    }
  }, [settings]);

  const updateSettings = useCallback((patch) => setSettings((current) => ({ ...current, ...patch })), []);

  // Show a wildlife pop-up. Returns false when it was a duplicate.
  const notifyWildlife = useCallback(({ species, confidence, timestamp, image, source = "alert", force = false }) => {
    const name = titleCase(species) || "Wildlife";
    const key = String(species || "wildlife").toLowerCase();
    const now = Date.now();

    if (!force && now - (recentRef.current.get(key) || 0) < DUPLICATE_WINDOW_MS) {
      // The live view shouts first; when the saved snapshot arrives, attach it.
      if (image) {
        setItems((current) => {
          const index = current.findIndex((item) => item.species === name && !item.image);
          if (index === -1) return current;
          const next = [...current];
          next[index] = { ...next[index], image };
          return next;
        });
      }
      return false;
    }
    recentRef.current.set(key, now);

    const entry = {
      id: ++idRef.current,
      species: name,
      confidence,
      at: parseDate(timestamp) || new Date(),
      image: image || null,
      source,
      popup: true,
      read: false,
    };

    setItems((current) => {
      const next = [entry, ...current].slice(0, MAX_HISTORY);
      // Only the newest few stay on screen as pop-ups.
      let shown = 0;
      return next.map((item) => {
        if (!item.popup) return item;
        shown += 1;
        return shown > MAX_POPUPS ? { ...item, popup: false } : item;
      });
    });

    if (settingsRef.current.sound) playSiren();

    if (settingsRef.current.desktop && desktopSupport() === "granted" && document.hidden) {
      try {
        const body = confidence != null ? `${percent(confidence)} sure. Open LiveStock to see the snapshot.` : "Open LiveStock to see the snapshot.";
        const popup = new Notification(`${name} detected near the farm`, { body, tag: `wildlife-${key}`, requireInteraction: true });
        popup.onclick = () => {
          window.focus();
          window.location.hash = "#/alerts";
          popup.close();
        };
      } catch {
        // Some browsers only allow notifications from a service worker.
      }
    }
    return true;
  }, []);

  const dismiss = useCallback((id) => {
    setItems((current) => current.map((item) => (item.id === id ? { ...item, popup: false, read: true } : item)));
  }, []);

  // Hide the pop-up but keep it unread in the bell.
  const hide = useCallback((id) => {
    setItems((current) => current.map((item) => (item.id === id ? { ...item, popup: false } : item)));
  }, []);

  const dismissAll = useCallback(() => {
    setItems((current) => current.map((item) => ({ ...item, popup: false })));
  }, []);

  const markAllRead = useCallback(() => {
    setItems((current) => (current.some((item) => !item.read) ? current.map((item) => ({ ...item, read: true })) : current));
  }, []);

  const clearAll = useCallback(() => setItems([]), []);

  const requestDesktop = useCallback(async () => {
    if (typeof Notification === "undefined") return "unsupported";
    try {
      const result = await Notification.requestPermission();
      setPermission(result);
      updateSettings({ desktop: result === "granted" });
      return result;
    } catch {
      return "denied";
    }
  }, [updateSettings]);

  const sendTest = useCallback(() => {
    notifyWildlife({ species: "wild boar", confidence: 0.91, source: "test", force: true });
  }, [notifyWildlife]);

  const unread = items.filter((item) => !item.read).length;

  // Flash the tab title while something unread is waiting and the tab is hidden.
  useEffect(() => {
    if (unread === 0) return undefined;
    const clean = (title) => title.replace(/^(⚠ |\(\d+\) )+/, "");
    let on = false;
    const timer = window.setInterval(() => {
      if (!document.hidden) {
        document.title = clean(document.title);
        return;
      }
      on = !on;
      const base = clean(document.title);
      document.title = on ? `⚠ ${unread} wildlife alert${unread === 1 ? "" : "s"}` : base;
    }, 1000);
    return () => {
      window.clearInterval(timer);
      document.title = clean(document.title);
    };
  }, [unread]);

  const value = useMemo(
    () => ({
      items,
      popups: items.filter((item) => item.popup),
      unread,
      settings,
      permission,
      updateSettings,
      requestDesktop,
      notifyWildlife,
      dismiss,
      hide,
      dismissAll,
      markAllRead,
      clearAll,
      sendTest,
    }),
    [items, unread, settings, permission, updateSettings, requestDesktop, notifyWildlife, dismiss, hide, dismissAll, markAllRead, clearAll, sendTest]
  );

  return <NotificationContext.Provider value={value}>{children}</NotificationContext.Provider>;
}

export function useNotifications() {
  const value = useContext(NotificationContext);
  if (!value) throw new Error("useNotifications must be used inside NotificationProvider");
  return value;
}

// Watches the alert history from the service and pops up anything new.
// The first load only records what already exists, so old alerts never pop up.
export function WildlifeWatcher() {
  const { alerts, alertsState } = useAppData();
  const { notifyWildlife } = useNotifications();
  const seenRef = useRef(null);

  useEffect(() => {
    if (!alertsState.data) return;

    const wildlife = alerts.filter((alert) => alert.category === "intrusion");

    if (seenRef.current === null) {
      seenRef.current = new Set(wildlife.map((alert) => alert.id));
      return;
    }

    const fresh = wildlife.filter((alert) => !seenRef.current.has(alert.id)).reverse(); // oldest first
    fresh.forEach((alert) => {
      seenRef.current.add(alert.id);
      const when = parseDate(alert.timestamp)?.getTime() ?? Date.now();
      if (Date.now() - when > STALE_ALERT_MS) return;
      notifyWildlife({
        species: alert.species,
        confidence: alert.confidence,
        timestamp: alert.timestamp,
        image: evidenceUrl(alert.snapshot_path),
        source: "alert",
      });
    });
  }, [alerts, alertsState.data, notifyWildlife]);

  return null;
}
