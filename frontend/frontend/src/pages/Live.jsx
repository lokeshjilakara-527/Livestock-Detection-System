import { useCallback, useEffect, useRef, useState } from "react";
import { Camera, CameraOff, ScanLine, Square } from "lucide-react";
import { useAppData } from "../lib/AppData";
import { detectionTitle } from "../lib/domain";
import { formatClock, percent, plural, titleCase } from "../lib/format";
import { useNotifications } from "../lib/notifications";
import { livestockApi } from "../services/api";
import { Badge, Button, EarTag, Notice, PageHead } from "../components/ui";
import "./watch.css";
import "./live.css";

const CAPTURE_WIDTH = 640;
const INFERENCE_GAP_MS = 500;
const HEAT_WIDTH = 480;
const HEAT_FPS = 15;

// Brightness (0-255) to an inferno-style colour, built once.
const HEAT_LUT = (() => {
  const lut = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i += 1) {
    const v = Math.max(0, Math.min(1, (i / 255 - 0.08) / 0.82));
    let r;
    let g;
    let b;
    if (v < 0.25) {
      const t = v / 0.25;
      r = 18 + 65 * t;
      g = 4 + 8 * t;
      b = 35 + 95 * t;
    } else if (v < 0.5) {
      const t = (v - 0.25) / 0.25;
      r = 83 + 145 * t;
      g = 12 + 12 * t;
      b = 130 - 115 * t;
    } else if (v < 0.75) {
      const t = (v - 0.5) / 0.25;
      r = 228 + 27 * t;
      g = 24 + 105 * t;
      b = 15 - 10 * t;
    } else {
      const t = (v - 0.75) / 0.25;
      r = 255;
      g = 129 + 126 * t;
      b = 5 + 35 * t;
    }
    lut[i * 3] = r;
    lut[i * 3 + 1] = g;
    lut[i * 3 + 2] = b;
  }
  return lut;
})();

const TONES = {
  wild: { box: "#ff5b52", bg: "#c4302a", fg: "#ffffff" },
  ok: { box: "#4fd18f", bg: "#14724a", fg: "#ffffff" },
  review: { box: "#f4c20d", bg: "#f4c20d", fg: "#0e2b31" },
  other: { box: "#9fc2c8", bg: "#2b5560", fg: "#ffffff" },
};

function toneFor(item) {
  if (item.type === "wild") return TONES.wild;
  if (item.identity_status === "registered") return TONES.ok;
  if (item.identity_status === "review" || item.identity_status === "unknown") return TONES.review;
  return TONES.other;
}

function drawOverlay(canvas, rows, width, height) {
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, width, height);
  ctx.lineWidth = 3;
  ctx.font = '600 15px "Segoe UI", system-ui, sans-serif';
  ctx.textBaseline = "middle";

  rows.forEach((item) => {
    if (!Array.isArray(item.box) || item.box.length !== 4) return;
    const [x1, y1, x2, y2] = item.box.map(Number);
    const tone = toneFor(item);

    ctx.strokeStyle = tone.box;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

    const confidence = Number(item.confidence);
    const label = `${detectionTitle(item)}${Number.isFinite(confidence) ? ` · ${Math.round(confidence * 100)}%` : ""}`;
    const labelWidth = ctx.measureText(label).width + 14;
    const labelTop = y1 >= 26 ? y1 - 26 : y1;

    ctx.fillStyle = tone.bg;
    ctx.fillRect(x1 - 1.5, labelTop, labelWidth, 26);
    ctx.fillStyle = tone.fg;
    ctx.fillText(label, x1 + 6, labelTop + 13.5);
  });
}

function cameraMessage(error) {
  switch (error?.name) {
    case "NotAllowedError":
    case "SecurityError":
      return "Camera access is blocked. Allow the camera in your browser's address bar, then try again.";
    case "NotFoundError":
    case "DevicesNotFoundError":
      return "No camera was found on this device.";
    case "NotReadableError":
      return "Another app is using the camera. Close it and try again.";
    case "OverconstrainedError":
      return "That camera isn't available. Choose a different one.";
    default:
      return error?.message === "insecure"
        ? "Camera access needs a secure page. Open this app on localhost or over HTTPS."
        : error?.message || "The camera couldn't be started.";
  }
}

function identityBadge(item) {
  if (item.type === "wild") return <Badge tone="bad">Wildlife</Badge>;
  if (item.identity_status === "registered") return <Badge tone="ok">Registered</Badge>;
  if (item.identity_status === "review") return <Badge tone="warn">Needs review</Badge>;
  if (item.identity_status === "unknown") return <Badge>Not registered</Badge>;
  return "—";
}

export default function Live({ visible, onCameraChange }) {
  const { health } = useAppData();
  const { notifyWildlife, settings, permission } = useNotifications();

  const videoRef = useRef(null);
  const overlayRef = useRef(null);
  const heatRef = useRef(null);
  const captureRef = useRef(null);
  const streamRef = useRef(null);
  const loopRef = useRef({ active: false, timer: 0 });
  const previousWildRef = useRef(new Set());
  const feedIdRef = useRef(0);

  const [active, setActive] = useState(false);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState("");
  const [devices, setDevices] = useState([]);
  const [deviceId, setDeviceId] = useState("");
  const [frame, setFrame] = useState({ width: 4, height: 3 });
  const [detections, setDetections] = useState([]);
  const [result, setResult] = useState({ at: null, latency: null, error: "" });
  const [feed, setFeed] = useState([]);
  const [session, setSession] = useState({ startedAt: null, frames: 0, latencyTotal: 0, wildlife: 0 });

  // ---------- One round trip to the model ----------
  const infer = useCallback(async () => {
    const video = videoRef.current;
    if (!video || video.readyState < 2 || !video.videoWidth) return;

    const width = CAPTURE_WIDTH;
    const height = Math.round((width * video.videoHeight) / video.videoWidth);
    const capture = captureRef.current || document.createElement("canvas");
    captureRef.current = capture;
    capture.width = width;
    capture.height = height;
    capture.getContext("2d").drawImage(video, 0, 0, width, height);

    const started = performance.now();
    const response = await livestockApi.processLiveFrame(capture.toDataURL("image/jpeg", 0.7));
    if (!loopRef.current.active) return;

    const rows = Array.isArray(response.detections) ? response.detections : [];
    setDetections(rows);
    // Only the shape matters here; the badge keeps showing the camera's own size.
    setFrame((current) =>
      Math.abs(current.width / current.height - width / height) < 0.01 ? current : { width, height }
    );
    setResult({ at: new Date(), latency: Math.round(performance.now() - started), error: "" });

    if (overlayRef.current) drawOverlay(overlayRef.current, rows, width, height);

    // Note each wildlife species the moment it first appears.
    const nowWild = new Set(rows.filter((row) => row.type === "wild").map((row) => row.animal));
    const arrivals = [...nowWild].filter((species) => !previousWildRef.current.has(species));
    previousWildRef.current = nowWild;
    setSession((current) => ({
      ...current,
      frames: current.frames + 1,
      latencyTotal: current.latencyTotal + Math.round(performance.now() - started),
      wildlife: current.wildlife + arrivals.length,
    }));
    if (arrivals.length > 0) {
      // Shout straight away; the saved snapshot is attached when the service records it.
      arrivals.forEach((species) => {
        const row = rows.find((item) => item.type === "wild" && item.animal === species);
        notifyWildlife({ species, confidence: row?.confidence, source: "live" });
      });
      const at = new Date();
      setFeed((current) =>
        [
          ...arrivals.map((species) => ({ id: ++feedIdRef.current, at, text: `${titleCase(species)} came into view` })),
          ...current,
        ].slice(0, 8)
      );
    }
  }, [notifyWildlife]);

  const run = useCallback(async () => {
    const loop = loopRef.current;
    if (!loop.active) return;

    try {
      await infer();
    } catch (err) {
      if (loop.active) setResult((current) => ({ ...current, error: err.message || "Detection failed." }));
    }

    if (loop.active) loop.timer = window.setTimeout(run, INFERENCE_GAP_MS);
  }, [infer]);

  // ---------- Camera ----------
  const stopStream = useCallback(() => {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
  }, []);

  const stop = useCallback(() => {
    loopRef.current.active = false;
    window.clearTimeout(loopRef.current.timer);
    stopStream();

    const overlay = overlayRef.current;
    overlay?.getContext("2d").clearRect(0, 0, overlay.width, overlay.height);

    previousWildRef.current = new Set();
    setSession({ startedAt: null, frames: 0, latencyTotal: 0, wildlife: 0 });
    setActive(false);
    setDetections([]);
    setResult({ at: null, latency: null, error: "" });
  }, [stopStream]);

  async function start(nextDeviceId = "") {
    setError("");
    setStarting(true);

    try {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error("insecure");

      loopRef.current.active = false;
      window.clearTimeout(loopRef.current.timer);
      stopStream();

      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 1280 },
          height: { ideal: 720 },
          ...(nextDeviceId ? { deviceId: { exact: nextDeviceId } } : {}),
        },
        audio: false,
      });

      streamRef.current = stream;
      const video = videoRef.current;
      video.srcObject = stream;
      await video.play();

      setFrame({ width: video.videoWidth || 4, height: video.videoHeight || 3 });
      setDeviceId(stream.getVideoTracks()[0]?.getSettings().deviceId || "");

      try {
        const all = await navigator.mediaDevices.enumerateDevices();
        setDevices(all.filter((device) => device.kind === "videoinput"));
      } catch {
        setDevices([]);
      }

      setActive(true);
      setSession((current) => ({ ...current, startedAt: current.startedAt || new Date() }));
      loopRef.current.active = true;
      run();
    } catch (err) {
      stopStream();
      setError(cameraMessage(err));
    } finally {
      setStarting(false);
    }
  }

  useEffect(() => {
    onCameraChange?.(active);
  }, [active, onCameraChange]);

  useEffect(
    () => () => {
      loopRef.current.active = false;
      window.clearTimeout(loopRef.current.timer);
      streamRef.current?.getTracks().forEach((track) => track.stop());
    },
    []
  );

  // ---------- Visual intensity map ----------
  useEffect(() => {
    if (!active || !visible) return undefined;

    let raf = 0;
    let last = 0;

    const draw = (now) => {
      raf = window.requestAnimationFrame(draw);
      if (now - last < 1000 / HEAT_FPS) return;
      last = now;

      const video = videoRef.current;
      const canvas = heatRef.current;
      if (!video || !canvas || video.readyState < 2 || !video.videoWidth) return;

      const width = HEAT_WIDTH;
      const height = Math.round((width * video.videoHeight) / video.videoWidth);
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
      }

      const ctx = canvas.getContext("2d", { willReadFrequently: true });
      ctx.drawImage(video, 0, 0, width, height);
      const image = ctx.getImageData(0, 0, width, height);
      const px = image.data;

      for (let i = 0; i < px.length; i += 4) {
        const brightness = (px[i] * 54 + px[i + 1] * 183 + px[i + 2] * 19) >> 8;
        const o = brightness * 3;
        px[i] = HEAT_LUT[o];
        px[i + 1] = HEAT_LUT[o + 1];
        px[i + 2] = HEAT_LUT[o + 2];
      }
      ctx.putImageData(image, 0, 0);
    };

    raf = window.requestAnimationFrame(draw);
    return () => window.cancelAnimationFrame(raf);
  }, [active, visible]);

  const wildlife = detections.filter((item) => item.type === "wild");
  const livestock = detections.filter((item) => item.type === "domestic");
  const aspect = `${frame.width} / ${frame.height}`;

  return (
    <>
      <PageHead
        title="Live view"
        description="Your camera is checked against the registered animals a couple of times a second. Wildlife is flagged as soon as it appears."
        actions={
          <>
            {active && devices.length > 1 && (
              <select
                className="camera-select"
                aria-label="Choose camera"
                value={deviceId}
                onChange={(event) => start(event.target.value)}
              >
                {devices.map((device, index) => (
                  <option key={device.deviceId || index} value={device.deviceId}>
                    {device.label || `Camera ${index + 1}`}
                  </option>
                ))}
              </select>
            )}
            {active ? (
              <Button icon={<Square size={15} />} onClick={stop}>
                Stop camera
              </Button>
            ) : (
              <Button variant="primary" icon={<Camera size={16} />} loading={starting} onClick={() => start()}>
                Start camera
              </Button>
            )}
          </>
        }
      />

      {error && <Notice tone="bad">{error}</Notice>}
      {!error && health === "offline" && (
        <Notice tone="warn">
          The LiveStock service isn&apos;t responding, so animals can&apos;t be recognised right now. The camera will still show.
        </Notice>
      )}
      {result.error && active && <Notice tone="bad">{result.error}</Notice>}
      {wildlife.length > 0 && (
        <Notice tone="bad">
          <strong>Wildlife in view: </strong>
          {[...new Set(wildlife.map((item) => titleCase(item.animal)))].join(", ")}. Snapshots are saved to Alerts.
        </Notice>
      )}

      <div className="live-status">
        <Badge tone={active ? "ok" : "neutral"}>{active ? "Camera on" : "Camera off"}</Badge>
        <Badge tone={health === "online" ? "ok" : health === "offline" ? "bad" : "neutral"}>
          {health === "online" ? "Service online" : health === "offline" ? "Service offline" : "Checking service"}
        </Badge>
        {active && (
          <Badge tone={result.at && !result.error ? "ok" : "neutral"}>
            {result.at && !result.error ? "Recognition running" : "Waiting for first result"}
          </Badge>
        )}
      </div>

      <div className="live-grid">
        <section className="stage-panel" aria-label="Camera">
          <div className="stage-head">
            <h2>Camera</h2>
            {active && <Badge tone="info">{frame.width}×{frame.height}</Badge>}
          </div>
          <div className="stage" style={{ aspectRatio: aspect }}>
            <video ref={videoRef} autoPlay playsInline muted />
            <canvas ref={overlayRef} aria-hidden="true" />
            {!active && (
              <div className="stage-empty">
                <span className="stage-icon">
                  <CameraOff size={26} aria-hidden="true" />
                </span>
                <strong>Camera is off</strong>
                <p>Start the camera to see animals recognised as they walk past.</p>
                <Button variant="primary" icon={<Camera size={16} />} loading={starting} onClick={() => start()}>
                  Start camera
                </Button>
              </div>
            )}
          </div>
          <p className="stage-meta" aria-live="polite">
            {active
              ? result.at
                ? `Updated ${formatClock(result.at)} · ${result.latency} ms · ${detections.length} ${plural(detections.length, "detection")}`
                : "Waiting for the first result…"
              : "The camera only runs while this app is open."}
          </p>
        </section>

        <section className="stage-panel" aria-label="Visual intensity map">
          <div className="stage-head">
            <h2>Intensity map</h2>
            <Badge tone="info" dot={false}>
              Not temperature
            </Badge>
          </div>
          <div className="stage" style={{ aspectRatio: aspect }}>
            <canvas ref={heatRef} aria-hidden="true" />
            {!active && (
              <div className="stage-empty">
                <span className="stage-icon">
                  <ScanLine size={26} aria-hidden="true" />
                </span>
                <strong>Waiting for the camera</strong>
                <p>A colour map of how bright each part of the picture is.</p>
              </div>
            )}
            {active && <span className="stage-tag">Brightness, not heat</span>}
          </div>
          <p className="stage-meta">Warmer colours mean brighter areas of the picture. A webcam can&apos;t read body temperature.</p>
        </section>
      </div>

      <section className="live-section" aria-label="What the camera sees">
        <div className="stat-strip">
          <div className="stat">
            <span className="stat-label">In view now</span>
            <strong className="stat-value">{detections.length}</strong>
            <span className="stat-detail">Latest frame</span>
          </div>
          <div className="stat" data-tone="ok">
            <span className="stat-label">Livestock</span>
            <strong className="stat-value">{livestock.length}</strong>
            <span className="stat-detail">Recognised or not yet registered</span>
          </div>
          <div className="stat" data-tone={wildlife.length > 0 ? "bad" : undefined}>
            <span className="stat-label">Wildlife</span>
            <strong className="stat-value">{wildlife.length}</strong>
            <span className="stat-detail">{wildlife.length > 0 ? "Alert will be sent" : "None in view"}</span>
          </div>
        </div>

        <div className="live-split">
          <div>
            <h2 style={{ fontSize: "var(--fs-lg)", marginBottom: 12 }}>Latest detections</h2>
            {detections.length === 0 ? (
              <p style={{ color: "var(--ink-2)" }}>
                {active ? "The model didn't find any animals in the latest frame." : "Start the camera to begin."}
              </p>
            ) : (
              <div className="table-wrap">
                <table className="table table-stack">
                  <thead>
                    <tr>
                      <th>Animal</th>
                      <th>Status</th>
                      <th>Registered as</th>
                      <th className="num">Match</th>
                      <th className="num">Sure</th>
                    </tr>
                  </thead>
                  <tbody>
                    {detections.map((item, index) => (
                      <tr key={`${item.animal}-${item.track_id ?? index}`}>
                        <td data-label="Animal">
                          <strong>{titleCase(item.animal)}</strong>
                        </td>
                        <td data-label="Status">{identityBadge(item)}</td>
                        <td data-label="Registered as">
                          {item.animal_id && item.identity_status !== "unknown" ? <EarTag id={item.animal_id} /> : "—"}
                        </td>
                        <td data-label="Match" className="num">
                          {item.identity_similarity != null ? percent(item.identity_similarity) : "—"}
                        </td>
                        <td data-label="Sure" className="num">
                          {percent(item.confidence)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            <p className="fineprint">
              A registered ID comes from comparing the animal with saved profiles. &quot;Needs review&quot; and &quot;Not
              registered&quot; are not confirmed identities. The match score shows how similar two images are and is not a
              probability.
            </p>
          </div>

          <div>
            <h2 style={{ fontSize: "var(--fs-lg)", marginBottom: 12 }}>This session</h2>
            <dl className="session-stats">
              <div>
                <dt>Started</dt>
                <dd>{session.startedAt ? formatClock(session.startedAt) : "—"}</dd>
              </div>
              <div>
                <dt>Frames checked</dt>
                <dd>{session.frames}</dd>
              </div>
              <div>
                <dt>Average speed</dt>
                <dd>{session.frames ? `${Math.round(session.latencyTotal / session.frames)} ms` : "—"}</dd>
              </div>
              <div>
                <dt>Wildlife events</dt>
                <dd>{session.wildlife}</dd>
              </div>
            </dl>
            {feed.length === 0 ? (
              <p style={{ color: "var(--ink-2)", fontSize: 14 }}>
                Wildlife that comes into view while the camera is on is listed here.
              </p>
            ) : (
              <ul className="session-feed">
                {feed.map((entry) => (
                  <li key={entry.id}>
                    <span>{entry.text}</span>
                    <time>{formatClock(entry.at)}</time>
                  </li>
                ))}
              </ul>
            )}

            <h2 style={{ fontSize: "var(--fs-lg)", margin: "28px 0 12px" }}>Box colours</h2>
            <ul className="legend">
              <li><i style={{ background: "#4fd18f" }} />Registered animal</li>
              <li><i style={{ background: "#f4c20d" }} />Needs review or not registered</li>
              <li><i style={{ background: "#ff5b52" }} />Wildlife, alert is raised</li>
            </ul>

            <h2 style={{ fontSize: "var(--fs-lg)", margin: "28px 0 12px" }}>Alerts</h2>
            <p style={{ color: "var(--ink-2)", fontSize: 14 }}>
              A pop-up and sound appear in this app the moment wildlife is seen.
              {settings.desktop && permission === "granted"
                ? " Desktop notifications are on."
                : " Use the bell at the top to turn on desktop notifications."}
            </p>
          </div>
        </div>
      </section>
    </>
  );
}
