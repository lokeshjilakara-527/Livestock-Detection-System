import { createContext, useCallback, useContext, useMemo, useRef, useState } from "react";
import { AlertCircle, Check, X } from "lucide-react";
import { IconButton, cx } from "./ui";

const ToastContext = createContext(() => {});

export function ToastProvider({ children }) {
  const [items, setItems] = useState([]);
  const idRef = useRef(0);

  const dismiss = useCallback((id) => {
    setItems((current) => current.filter((item) => item.id !== id));
  }, []);

  const push = useCallback(
    ({ tone = "ok", title, message }) => {
      const id = ++idRef.current;
      setItems((current) => [...current.slice(-3), { id, tone, title, message }]);
      window.setTimeout(() => dismiss(id), tone === "bad" ? 9000 : 5000);
    },
    [dismiss]
  );

  const value = useMemo(() => push, [push]);

  return (
    <ToastContext.Provider value={value}>
      {children}
      <div className="toasts" aria-live="polite">
        {items.map((item) => (
          <div key={item.id} className={cx("toast", `toast-${item.tone}`)}>
            <span className="toast-icon">
              {item.tone === "bad" ? (
                <AlertCircle size={16} aria-hidden="true" />
              ) : (
                <Check size={16} aria-hidden="true" />
              )}
            </span>
            <div className="toast-text">
              <strong>{item.title}</strong>
              {item.message && <span>{item.message}</span>}
            </div>
            <IconButton
              label="Dismiss"
              icon={<X size={16} />}
              onClick={() => dismiss(item.id)}
            />
          </div>
        ))}
      </div>
    </ToastContext.Provider>
  );
}

export function useToast() {
  return useContext(ToastContext);
}
