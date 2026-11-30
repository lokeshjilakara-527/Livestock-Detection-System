import { createContext, useCallback, useContext, useMemo, useState } from "react";
import { livestockApi } from "../services/api";
import { timestampOf } from "./domain";
import { useResource } from "./useResource";

const AppDataContext = createContext(null);

const fetchAlerts = () => livestockApi.getAlertHistory(200);

const HIDDEN_KEY = "livestock-hidden-alerts";

function readHidden() {
  try {
    return new Set(JSON.parse(localStorage.getItem(HIDDEN_KEY) || "[]"));
  } catch {
    return new Set();
  }
}

function saveHidden(set) {
  try {
    localStorage.setItem(HIDDEN_KEY, JSON.stringify([...set].slice(-2000)));
  } catch {
    // Storage can be blocked; the alerts just come back after a reload.
  }
}

const newestFirst = (a, b) => timestampOf(b) - timestampOf(a);

// One shared copy of the farm data, so every screen and the sidebar agree.
// Alerts are checked every 5 seconds so a wildlife pop-up appears quickly.
export function AppDataProvider({ children }) {
  const animalsState = useResource(livestockApi.getAnimals, { interval: 60000 });
  const alertsState = useResource(fetchAlerts, { interval: 5000 });
  const healthState = useResource(livestockApi.getHealth, { interval: 8000 });

  const [hidden, setHidden] = useState(readHidden);

  const animals = useMemo(
    () => animalsState.data?.animals ?? [],
    [animalsState.data]
  );
  const alerts = useMemo(
    () =>
      [...(alertsState.data?.alerts ?? [])]
        .filter((alert) => !hidden.has(String(alert.id)))
        .sort(newestFirst),
    [alertsState.data, hidden]
  );

  // Delete alerts from the service. If the service has no delete route yet
  // (404/405), hide them in this browser so they still disappear from the app.
  // Resolves to { count, onServer }.
  const deleteAlerts = useCallback(
    async (ids) => {
      const list = ids.map(String);
      const results = await Promise.allSettled(list.map((id) => livestockApi.deleteAlert(id)));
      const unsupported = results.some(
        (r) => r.status === "rejected" && (r.reason?.status === 404 || r.reason?.status === 405)
      );
      const hardFail = results.find(
        (r) => r.status === "rejected" && ![404, 405].includes(r.reason?.status)
      );
      if (hardFail) throw hardFail.reason;

      setHidden((current) => {
        const next = new Set(current);
        list.forEach((id) => next.add(id));
        saveHidden(next);
        return next;
      });
      if (!unsupported) alertsState.reload({ silent: true });
      return { count: list.length, onServer: !unsupported };
    },
    [alertsState]
  );

  const health = healthState.error
    ? "offline"
    : healthState.data
      ? "online"
      : "checking";

  const value = useMemo(
    () => ({ animals, animalsState, alerts, alertsState, health, deleteAlerts }),
    [animals, animalsState, alerts, alertsState, health, deleteAlerts]
  );

  return (
    <AppDataContext.Provider value={value}>{children}</AppDataContext.Provider>
  );
}

export function useAppData() {
  const value = useContext(AppDataContext);
  if (!value) throw new Error("useAppData must be used inside AppDataProvider");
  return value;
}
