import { useEffect, useRef, useState } from "react";
import { AppDataProvider, useAppData } from "./lib/AppData";
import { animalIdFromPath, useRoute } from "./lib/router";
import { useTheme } from "./lib/theme";
import { withinHours } from "./lib/domain";
import { ToastProvider } from "./components/Toasts";
import { NotificationProvider, WildlifeWatcher } from "./lib/notifications";
import WildlifePopups from "./components/WildlifePopups";
import { EmptyState, LinkButton } from "./components/ui";
import Sidebar from "./components/Sidebar";
import Topbar from "./components/Topbar";
import Overview from "./pages/Overview";
import Animals from "./pages/Animals";
import AnimalRecord from "./pages/AnimalRecord";
import Register from "./pages/Register";
import Live from "./pages/Live";
import Alerts from "./pages/Alerts";
import "./App.css";

const TITLES = {
  overview: "Overview",
  animals: "Animals",
  record: "Animal record",
  register: "Register animal",
  live: "Live view",
  alerts: "Alerts",
  missing: "Page not found",
};

function pageFor(path) {
  if (path === "/") return "overview";
  if (animalIdFromPath(path)) return "record";
  if (path === "/animals") return "animals";
  if (path === "/register") return "register";
  if (path === "/live") return "live";
  if (path === "/alerts") return "alerts";
  return "missing";
}

function Shell() {
  const { path } = useRoute();
  const { theme, toggle } = useTheme();
  const { animals, alerts, health } = useAppData();

  const [menuOpen, setMenuOpen] = useState(false);
  const [cameraLive, setCameraLive] = useState(false);
  // The live view stays mounted after the first visit so the camera keeps
  // running (and detections keep being saved) while you look at other screens.
  const [liveMounted, setLiveMounted] = useState(false);
  const mainRef = useRef(null);

  const page = pageFor(path);
  const animalId = animalIdFromPath(path);

  if (page === "live" && !liveMounted) setLiveMounted(true);

  useEffect(() => {
    document.title = `${TITLES[page]} | LiveStock`;
    window.scrollTo({ top: 0 });
    mainRef.current?.focus({ preventScroll: true });
  }, [page, animalId]);

  useEffect(() => {
    if (!menuOpen) return undefined;
    const onKey = (event) => {
      if (event.key === "Escape") setMenuOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [menuOpen]);

  const alertCount = alerts.filter((alert) => withinHours(alert.timestamp, 24)).length;

  const crumbs =
    page === "record"
      ? [{ label: "Animals", to: "/animals" }, { label: animalId }]
      : [{ label: TITLES[page] }];

  return (
    <div className="shell">
      <Sidebar
        path={path}
        open={menuOpen}
        onClose={() => setMenuOpen(false)}
        animalCount={animals.length}
        alertCount={alertCount}
        cameraLive={cameraLive}
        health={health}
      />

      <div className="workspace">
        <Topbar
          crumbs={crumbs}
          onMenu={() => setMenuOpen(true)}
          health={health}
          cameraLive={cameraLive && page !== "live"}
          theme={theme}
          onToggleTheme={toggle}
        />

        <main className="main" id="main" tabIndex={-1} ref={mainRef}>
          {page === "overview" && <Overview />}
          {page === "animals" && <Animals />}
          {page === "record" && <AnimalRecord key={animalId} animalId={animalId} />}
          {page === "register" && <Register />}
          {liveMounted && (
            <div hidden={page !== "live"}>
              <Live visible={page === "live"} onCameraChange={setCameraLive} />
            </div>
          )}
          {page === "alerts" && <Alerts />}
          {page === "missing" && (
            <EmptyState
              title="That page doesn't exist"
              action={
                <LinkButton to="/" variant="primary">
                  Go to overview
                </LinkButton>
              }
            >
              Check the address, or use the menu to find what you need.
            </EmptyState>
          )}
        </main>
      </div>
    </div>
  );
}

export default function App() {
  return (
    <ToastProvider>
      <AppDataProvider>
        <NotificationProvider>
          <WildlifeWatcher />
          <Shell />
          <WildlifePopups />
        </NotificationProvider>
      </AppDataProvider>
    </ToastProvider>
  );
}
