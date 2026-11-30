import { useCallback, useEffect, useRef, useState } from "react";

// Loads data, keeps the last good result while refreshing, and can poll.
export function useResource(fetcher, { interval = 0 } = {}) {
  const [state, setState] = useState({
    data: null,
    error: "",
    loading: true,
    updatedAt: null,
  });

  const fetcherRef = useRef(fetcher);
  const aliveRef = useRef(true);
  const requestRef = useRef(0);

  useEffect(() => {
    fetcherRef.current = fetcher;
  });

  const load = useCallback(async ({ silent = false } = {}) => {
    const requestId = ++requestRef.current;

    if (!silent) setState((current) => ({ ...current, loading: true }));

    try {
      const data = await fetcherRef.current();
      if (aliveRef.current && requestId === requestRef.current) {
        setState({ data, error: "", loading: false, updatedAt: new Date() });
      }
    } catch (err) {
      if (aliveRef.current && requestId === requestRef.current) {
        setState((current) => ({
          ...current,
          error: err.message || "Request failed.",
          loading: false,
        }));
      }
    }
  }, []);

  useEffect(() => {
    aliveRef.current = true;
    load();

    let timer = 0;
    if (interval) {
      timer = window.setInterval(() => {
        if (document.visibilityState === "visible") load({ silent: true });
      }, interval);
    }

    return () => {
      aliveRef.current = false;
      if (timer) window.clearInterval(timer);
    };
  }, [load, interval]);

  return { ...state, reload: load };
}
