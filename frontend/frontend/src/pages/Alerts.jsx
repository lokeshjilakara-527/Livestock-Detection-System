import { useMemo, useState } from "react";
import { Bell, Download, ExternalLink, LayoutGrid, List, PawPrint, RefreshCw, Trash2 } from "lucide-react";
import { useAppData } from "../lib/AppData";
import { countBy, downloadCsv, isWildlifeAlert, lastDays, withinHours } from "../lib/domain";
import { formatClock, formatDateTime, parseDate, percent, plural, timeAgo, titleCase } from "../lib/format";
import { evidenceUrl } from "../services/api";
import { useToast } from "../components/Toasts";
import Dialog from "../components/Dialog";
import DayBars from "../components/DayBars";
import { Badge, Button, EmptyState, IconButton, Field, Notice, PageHead, Segmented, Skeleton, Thumb } from "../components/ui";
import "./watch.css";

const PAGE_SIZE = 24;

function dayLabel(value) {
  const date = parseDate(value);
  if (!date) return "Earlier";

  const startOf = (d) => new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime();
  const days = Math.round((startOf(new Date()) - startOf(date)) / 86400000);

  if (days === 0) return "Today";
  if (days === 1) return "Yesterday";
  return date.toLocaleDateString("en-IN", { weekday: "long", day: "numeric", month: "long" });
}

// The alert status text comes from the service, so map it loosely.
function deliveryBadge(status) {
  const text = String(status || "").toLowerCase();
  if (!text) return { label: "Recorded", tone: "neutral" };
  if (/fail|error|bounce/.test(text)) return { label: "Email failed", tone: "bad" };
  if (/confirm/.test(text)) return { label: "Confirmed", tone: "ok" };
  if (/sent|deliver|ok|success/.test(text)) return { label: "Email sent", tone: "ok" };
  return { label: titleCase(status), tone: "neutral" };
}

function AlertRow({ alert, onOpen, onDelete }) {
  const url = evidenceUrl(alert.snapshot_path);
  const delivery = deliveryBadge(alert.alert_status);
  const species = titleCase(alert.species) || "Wildlife";

  return (
    <li className="feed-row">
      <Thumb
        src={url}
        alt={`Snapshot of ${species}`}
        size={76}
        fallback={<PawPrint size={26} aria-hidden="true" />}
        onClick={() => onOpen(alert)}
      />
      <div className="feed-main">
        <strong>{species} detected</strong>
        <span>
          {alert.confidence != null ? `${percent(alert.confidence)} sure` : "Confidence not recorded"}
          {alert.event_type ? ` · ${titleCase(alert.event_type)}` : ""}
        </span>
      </div>
      <div className="feed-meta">
        <Badge tone={delivery.tone}>{delivery.label}</Badge>
        <time dateTime={alert.timestamp} title={formatDateTime(alert.timestamp)}>
          {formatClock(alert.timestamp)}
        </time>
      </div>
      <IconButton tone="danger" label={`Delete ${species} alert`} icon={<Trash2 size={17} />} onClick={() => onDelete([alert])} />
    </li>
  );
}

function AlertCard({ alert, onOpen, onDelete }) {
  const url = evidenceUrl(alert.snapshot_path);
  const delivery = deliveryBadge(alert.alert_status);
  const species = titleCase(alert.species) || "Wildlife";

  return (
    <li className="alert-card">
      <div className="alert-card-media">
        <Thumb
          src={url}
          alt={`Snapshot of ${species}`}
          size="100%"
          fallback={<PawPrint size={34} aria-hidden="true" />}
          onClick={() => onOpen(alert)}
        />
      </div>
      <div className="alert-card-body">
        <strong>{species}</strong>
        <span>
          {alert.confidence != null ? `${percent(alert.confidence)} sure` : "Confidence not recorded"}
          {" · "}
          {timeAgo(alert.timestamp)}
        </span>
        <Badge tone={delivery.tone}>{delivery.label}</Badge>
        <IconButton tone="danger" className="alert-card-delete" label={`Delete ${species} alert`} icon={<Trash2 size={16} />} onClick={() => onDelete([alert])} />
      </div>
    </li>
  );
}

const CLEAR_SCOPES = [
  { value: "day", label: "Older than 24 hours", hours: 24 },
  { value: "week", label: "Older than 7 days", hours: 24 * 7 },
  { value: "all", label: "Everything", hours: 0 },
];

// One dialog for every kind of deletion: a single alert, or a clear-out.
function DeleteAlertsDialog({ pool, single, onClose, onDone }) {
  const { deleteAlerts } = useAppData();
  const toast = useToast();
  const [scope, setScope] = useState("week");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const targets = useMemo(() => {
    if (single) return single;
    const rule = CLEAR_SCOPES.find((s) => s.value === scope);
    return rule.hours ? pool.filter((a) => !withinHours(a.timestamp, rule.hours)) : pool;
  }, [single, scope, pool]);

  async function confirm() {
    setBusy(true);
    setError("");
    try {
      const result = await deleteAlerts(targets.map((a) => a.id));
      toast({
        tone: "ok",
        title: result.count === 1 ? "Alert deleted" : `${result.count} alerts deleted`,
        message: result.onServer ? "Removed from your detection history." : "Removed from this app.",
      });
      onDone();
    } catch (err) {
      setError(err.message || "Couldn't delete these alerts.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <Dialog
      title={single ? "Delete this alert?" : "Clear past detections"}
      description={single ? "The detection and its snapshot link are removed from the list." : "Choose which past wildlife detections to remove."}
      onClose={onClose}
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>
            Keep
          </Button>
          <Button variant="danger" onClick={confirm} loading={busy} disabled={targets.length === 0}>
            {targets.length === 1 ? "Delete 1 alert" : `Delete ${targets.length} alerts`}
          </Button>
        </>
      }
    >
      {single ? (
        <div className="fixed-row">
          <span>{titleCase(single[0].species) || "Wildlife"}</span>
          <span>{formatDateTime(single[0].timestamp)}</span>
        </div>
      ) : (
        <>
          <Segmented label="What to delete" value={scope} onChange={setScope} options={CLEAR_SCOPES.map((s) => ({ value: s.value, label: s.label }))} />
          <p className="clear-count">
            {targets.length === 0 ? "Nothing matches this choice." : `${targets.length} ${plural(targets.length, "alert")} will be deleted.`}
          </p>
        </>
      )}
      {error && <Notice tone="bad">{error}</Notice>}
    </Dialog>
  );
}

export default function Alerts() {
  const { alerts, alertsState } = useAppData();
  const [speciesFilter, setSpeciesFilter] = useState("all");
  const [view, setView] = useState("list");
  const [limit, setLimit] = useState(PAGE_SIZE);
  const [viewing, setViewing] = useState(null);
  const [deleting, setDeleting] = useState(null); // { single } | { pool }

  const loading = alertsState.loading && !alertsState.data;
  const wildlife = useMemo(() => alerts.filter(isWildlifeAlert), [alerts]);
  const last24 = wildlife.filter((a) => withinHours(a.timestamp, 24)).length;
  const last7 = wildlife.filter((a) => withinHours(a.timestamp, 24 * 7)).length;
  const emailed = wildlife.filter((a) => deliveryBadge(a.alert_status).label === "Email sent").length;
  const failed = wildlife.filter((a) => deliveryBadge(a.alert_status).label === "Email failed").length;

  const speciesCounts = useMemo(() => countBy(wildlife, (a) => String(a.species || "").toLowerCase()), [wildlife]);
  const week = useMemo(() => lastDays(wildlife, 7), [wildlife]);
  const top = speciesCounts[0];

  const visible = speciesFilter === "all" ? wildlife : wildlife.filter((a) => String(a.species || "").toLowerCase() === speciesFilter);
  const shown = visible.slice(0, limit);

  const groups = useMemo(() => {
    const out = [];
    shown.forEach((alert) => {
      const label = dayLabel(alert.timestamp);
      const last = out[out.length - 1];
      if (last && last.label === label) last.items.push(alert);
      else out.push({ label, items: [alert] });
    });
    return out;
  }, [shown]);

  const viewingUrl = viewing ? evidenceUrl(viewing.snapshot_path) : null;

  function exportCsv() {
    downloadCsv(
      `wildlife-alerts-${new Date().toISOString().slice(0, 10)}.csv`,
      ["Time", "Species", "Confidence", "Event", "Status", "Snapshot"],
      visible.map((a) => [
        formatDateTime(a.timestamp),
        titleCase(a.species),
        a.confidence != null ? percent(a.confidence) : "",
        titleCase(a.event_type),
        titleCase(a.alert_status),
        evidenceUrl(a.snapshot_path) || "",
      ])
    );
  }

  return (
    <>
      <PageHead
        title="Wildlife alerts"
        description="Every time the camera confirms wildlife near the farm, it is recorded here with a snapshot. Open a snapshot to see what the camera saw."
        actions={
          <>
            <Button icon={<Download size={16} />} onClick={exportCsv} disabled={visible.length === 0}>
              Export CSV
            </Button>
            <Button variant="danger-ghost" icon={<Trash2 size={16} />} onClick={() => setDeleting({ pool: wildlife })} disabled={wildlife.length === 0}>
              Clear past detections
            </Button>
            <Button
              icon={<RefreshCw size={16} className={alertsState.loading ? "spin" : ""} />}
              onClick={() => alertsState.reload()}
              disabled={alertsState.loading}
            >
              Refresh
            </Button>
          </>
        }
      />

      {alertsState.error && (
        <Notice
          tone="bad"
          action={
            <Button size="small" onClick={() => alertsState.reload()}>
              Try again
            </Button>
          }
        >
          {alertsState.error}
        </Notice>
      )}

      {loading ? (
        <Skeleton lines={6} height={56} />
      ) : (
        <>
          <div className="stat-strip">
            <div className="stat" data-tone={last24 > 0 ? "bad" : "ok"}>
              <span className="stat-label">Last 24 hours</span>
              <strong className="stat-value">{last24}</strong>
              <span className="stat-detail">{last24 === 0 ? "All quiet" : plural(last24, "alert")}</span>
            </div>
            <div className="stat">
              <span className="stat-label">Last 7 days</span>
              <strong className="stat-value">{last7}</strong>
              <span className="stat-detail">{wildlife[0] ? `Latest ${timeAgo(wildlife[0].timestamp)}` : "None recorded"}</span>
            </div>
            <div className="stat">
              <span className="stat-label">Total recorded</span>
              <strong className="stat-value">{wildlife.length}</strong>
              <span className="stat-detail">{top ? `Most often: ${titleCase(top.key)} (${top.count})` : "Nothing yet"}</span>
            </div>
            <div className="stat" data-tone={failed > 0 ? "warn" : emailed > 0 ? "ok" : undefined}>
              <span className="stat-label">Emails sent</span>
              <strong className="stat-value">{emailed}</strong>
              <span className="stat-detail">{failed > 0 ? `${failed} failed to send` : "Owner alerts delivered"}</span>
            </div>
          </div>

          {wildlife.length === 0 && !alertsState.error ? (
            <EmptyState icon={<Bell size={24} />} title="No alerts yet">
              When the camera confirms wildlife near the farm, it is recorded here with a snapshot, and a pop-up appears in the app.
            </EmptyState>
          ) : (
            <>
              <section className="alerts-week" aria-label="Alerts over the last 7 days">
                <h2 className="mini-title">Last 7 days</h2>
                <DayBars days={week} />
              </section>

              <div className="alerts-toolbar">
                <Segmented
                  label="Filter by species"
                  value={speciesFilter}
                  onChange={(value) => {
                    setSpeciesFilter(value);
                    setLimit(PAGE_SIZE);
                  }}
                  options={[
                    { value: "all", label: "All", count: wildlife.length },
                    ...speciesCounts.slice(0, 5).map(({ key, count }) => ({ value: key, label: titleCase(key), count })),
                  ]}
                />
                <Segmented
                  label="Layout"
                  value={view}
                  onChange={setView}
                  options={[
                    { value: "list", label: "List", icon: <List size={15} aria-hidden="true" /> },
                    { value: "grid", label: "Snapshots", icon: <LayoutGrid size={15} aria-hidden="true" /> },
                  ]}
                />
              </div>

              <div style={{ marginTop: 26 }}>
                {visible.length === 0 ? (
                  <EmptyState icon={<Bell size={22} />} title="Nothing for this species">
                    Choose another species to see the rest of your alerts.
                  </EmptyState>
                ) : (
                  <>
                    {groups.map((group) => (
                      <section className="feed-section" key={group.label} aria-label={group.label}>
                        <h2 className="feed-day">{group.label}</h2>
                        <ul className={view === "grid" ? "alert-grid" : "feed"}>
                          {group.items.map((alert) =>
                            view === "grid" ? (
                              <AlertCard key={alert.id} alert={alert} onOpen={setViewing} onDelete={(single) => setDeleting({ single })} />
                            ) : (
                              <AlertRow key={alert.id} alert={alert} onOpen={setViewing} onDelete={(single) => setDeleting({ single })} />
                            )
                          )}
                        </ul>
                      </section>
                    ))}

                    {visible.length > shown.length && (
                      <div className="more-row">
                        <Button onClick={() => setLimit((n) => n + PAGE_SIZE)}>
                          Show more ({visible.length - shown.length} older)
                        </Button>
                      </div>
                    )}
                  </>
                )}
              </div>
            </>
          )}
        </>
      )}

      {deleting && (
        <DeleteAlertsDialog
          pool={deleting.pool}
          single={deleting.single}
          onClose={() => setDeleting(null)}
          onDone={() => setDeleting(null)}
        />
      )}

      {viewing && (
        <Dialog
          variant="wide"
          title={`${titleCase(viewing.species) || "Wildlife"} snapshot`}
          description={`${formatDateTime(viewing.timestamp)}${
            viewing.confidence != null ? ` · ${percent(viewing.confidence)} sure` : ""
          }`}
          onClose={() => setViewing(null)}
          footer={
            <>
              {viewingUrl && (
                <a className="btn btn-secondary" href={viewingUrl} target="_blank" rel="noopener noreferrer">
                  <ExternalLink size={16} aria-hidden="true" />
                  Open full size
                </a>
              )}
              <Button variant="danger-ghost" icon={<Trash2 size={16} />} onClick={() => { setDeleting({ single: [viewing] }); setViewing(null); }}>
                Delete
              </Button>
              <Button variant="primary" onClick={() => setViewing(null)}>
                Done
              </Button>
            </>
          }
        >
          {viewingUrl && <img className="snapshot" src={viewingUrl} alt={`${viewing.species} detected`} />}
        </Dialog>
      )}
    </>
  );
}
