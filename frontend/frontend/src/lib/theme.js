import { useCallback, useState } from "react";

const STORAGE_KEY = "livestock-theme";

// index.html sets data-theme before first paint, so we only read it here.
export function useTheme() {
  const [theme, setTheme] = useState(() =>
    document.documentElement.dataset.theme === "dark" ? "dark" : "light"
  );

  const toggle = useCallback(() => {
    const next = theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    setTheme(next);
    try {
      localStorage.setItem(STORAGE_KEY, next);
    } catch {
      // Storage can be unavailable; the theme still applies for this visit.
    }
  }, [theme]);

  return { theme, toggle };
}
