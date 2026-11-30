import { useEffect, useId, useRef } from "react";
import { X } from "lucide-react";
import { IconButton, cx } from "./ui";

// Built on the native <dialog>: focus trapping, Esc and the backdrop come free.
export default function Dialog({
  title,
  description,
  onClose,
  children,
  footer,
  variant = "modal",
}) {
  const ref = useRef(null);
  const titleId = useId();

  useEffect(() => {
    const dialog = ref.current;
    const opener = document.activeElement;
    if (dialog && !dialog.open) dialog.showModal();

    // Removing the element from the page takes it out of the top layer, so we
    // never call close() here. (Calling it fired a late "close" event that shut
    // the dialog straight away when React ran the effect twice in development.)
    return () => {
      if (opener instanceof HTMLElement && opener.isConnected) opener.focus({ preventScroll: true });
    };
  }, []);

  return (
    <dialog
      ref={ref}
      className={cx("dialog", variant !== "modal" && `dialog-${variant}`)}
      aria-labelledby={titleId}
      onClose={onClose}
      onClick={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <div className="dialog-body">
        <header className="dialog-head">
          <div>
            <h2 id={titleId}>{title}</h2>
            {description && <p>{description}</p>}
          </div>
          <IconButton label="Close" icon={<X size={18} />} onClick={onClose} />
        </header>
        <div className="dialog-content">{children}</div>
        {footer && <footer className="dialog-foot">{footer}</footer>}
      </div>
    </dialog>
  );
}
