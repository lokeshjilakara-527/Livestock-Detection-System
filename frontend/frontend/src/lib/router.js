import { useEffect, useMemo, useState } from "react";

// A tiny hash router: no extra dependency, and refresh / back button just work.
function readHash() {
  return window.location.hash.replace(/^#/, "") || "/";
}

export function useRoute() {
  const [raw, setRaw] = useState(readHash);

  useEffect(() => {
    const onChange = () => setRaw(readHash());
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, []);

  return useMemo(() => {
    const [pathPart, queryPart = ""] = raw.split("?");
    const path = pathPart.startsWith("/") ? pathPart : `/${pathPart}`;
    return { path, query: new URLSearchParams(queryPart) };
  }, [raw]);
}

export function go(path) {
  window.location.hash = path;
}

export function animalIdFromPath(path) {
  const match = path.match(/^\/animals\/([^/]+)\/?$/);
  return match ? decodeURIComponent(match[1]) : null;
}
