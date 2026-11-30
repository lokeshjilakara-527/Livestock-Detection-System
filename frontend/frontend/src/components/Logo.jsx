// The mark is a livestock ear tag: punched hole, two engraved lines.
export function LogoMark({ size = 32 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden="true">
      <rect x="5" y="2.5" width="22" height="27" rx="9" fill="#f4c20d" />
      <circle cx="16" cy="10.5" r="3" fill="#0e2b31" />
      <rect x="10" y="17" width="12" height="2.6" rx="1.3" fill="#0e2b31" />
      <rect x="10" y="22" width="8" height="2.6" rx="1.3" fill="#0e2b31" />
    </svg>
  );
}
