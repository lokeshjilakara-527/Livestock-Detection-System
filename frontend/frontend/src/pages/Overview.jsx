import { useMemo } from "react";
import { AlertCircle, BellRing, Beef, Check, ChevronRight, Circle, Plus, ScanLine } from "lucide-react";
import { useAppData } from "../lib/AppData";
import { busiestHour, countBy, countBySpecies, hourLabel, isWildlifeAlert, lastDays, withinHours } from "../lib/domain";
import { formatDate, parseDate, percent, plural, timeAgo, titleCase } from "../lib/format";
import { useNotifications } from "../lib/notifications";
import { evidenceUrl } from "../services/api";
import DayBars from "../components/DayBars";
import {
  Button,
  EarTag,
  EmptyState,
  LinkButton,
  Notice,
  SectionHead,
  Skeleton,
  Thumb,
} from "../components/ui";
import "./watch.css";
import "./overview.css";

const byRegistered = (a, b) =>
  (parseDate(b.registered_at)?.getTime() ?? 0) - (parseDate(a.registered_at)?.getTime() ?? 0);

function describeStatus({ count, intrusions, notReady }) {
  if (intrusions.length > 0) {
    const latest = intrusions[0];
    return {
      tone: "bad",
      title: `${intrusions.length} wildlife ${plural(intrusions.length, "alert")} in the last 24 hours`,
      detail: `Most recent: ${titleCase(latest.species) || "an animal"}, ${timeAgo(latest.timestamp)}. Check the snapshots below.`,
    };
  }
  if (count === 0) {
    return {
      tone: "neutral",
      title: "No animals registered yet",
      detail: "Register an animal with a few photos or a short video so the cameras can recognise it.",
    };
  }
  if (notReady.length > 0) {
    return {
      tone: "warn",
      title: `${notReady.length} ${plural(notReady.length, "animal")} can't be recognised on camera yet`,
      detail: "Everything else is quiet. There have been no wildlife alerts in the last 24 hours.",
    };
  }
  return {
    tone: "ok",
    title: "All quiet on the farm",
    detail: `No wildlife alerts in the last 24 hours. All ${count} registered ${plural(count, "animal")} can be recognised on camera.`,
  };
}

function AttentionRow({ item }) {
  const Icon = item.icon;
  return (
    <li>
      <a className="att-row" href={`#${item.to}`}>
        <Thumb
          src={item.image}
          size={56}
          fallback={
            <span className={`att-icon tone-${item.tone}`}>
              <Icon size={22} aria-hidden="true" />
            </span>
          }
        />
        <span className="att-text">
          <strong>{item.title}</strong>
          <span>{item.detail}</span>
        </span>
        <span className="att-time">{item.time}</span>
        <ChevronRight size={16} className="att-go" aria-hidden="true" />
      </a>
    </li>
  );
}

function CheckRow({ done, title, detail, action }) {
  return (
    <li className={done ? "check-row is-done" : "check-row"}>
      <span className="check-mark" aria-hidden="true">
        {done ? <Check size={14} /> : <Circle size={14} />}
      </span>
      <span className="check-text">
        <strong>{title}</strong>
        <span>{detail}</span>
      </span>
      {!done && action}
      <span className="visually-hidden">{done ? "Done" : "Not done yet"}</span>
    </li>
  );
}

export default function Overview() {
  const { animals, animalsState, alerts, alertsState, health } = useAppData();
  const { settings, permission, requestDesktop } = useNotifications();
  const loading = animalsState.loading && !animalsState.data;

  const summary = useMemo(() => {
    const wildlife = alerts.filter(isWildlifeAlert);
    const intrusions = wildlife.filter((alert) => withinHours(alert.timestamp, 24));
    const notReady = animals.filter((animal) => !animal.has_embeddings);

    return {
      wildlife,
      intrusions,
      notReady,
      week: lastDays(wildlife, 7),
      weekTotal: wildlife.filter((alert) => withinHours(alert.timestamp, 24 * 7)).length,
      species: countBy(wildlife, (alert) => titleCase(alert.species)).slice(0, 5),
      peak: busiestHour(wildlife),
      bySpecies: countBySpecies(animals),
      recent: [...animals].sort(byRegistered).slice(0, 5),
    };
  }, [animals, alerts]);

  const { wildlife, intrusions, notReady, week, weekTotal, species, peak, bySpecies, recent } = summary;
  const status = describeStatus({ count: animals.length, intrusions, notReady });
  const ready = animals.length - notReady.length;
  const latest = wildlife[0];

  const attention = [
    ...intrusions.slice(0, 4).map((alert) => ({
      key: `intrusion-${alert.id}`,
      tone: "bad",
      icon: AlertCircle,
      image: evidenceUrl(alert.snapshot_path),
      title: `${titleCase(alert.species) || "Wildlife"} detected`,
      detail:
        alert.confidence != null
          ? `Confirmed with ${percent(alert.confidence)} confidence`
          : "Confirmed wildlife intrusion",
      time: timeAgo(alert.timestamp),
      to: "/alerts",
    })),
    ...(notReady.length > 0
      ? [
          {
            key: "not-ready",
            tone: "warn",
            icon: Beef,
            title: `${notReady.length} ${plural(notReady.length, "animal")} can't be recognised yet`,
            detail: `${notReady
              .slice(0, 3)
              .map((animal) => animal.name || animal.animal_id)
              .join(", ")}${notReady.length > 3 ? " and more" : ""} still need reference data.`,
            time: "",
            to: "/animals?filter=missing",
          },
        ]
      : []),
  ];

  const maxCount = bySpecies[0]?.count || 1;
  const maxWild = species[0]?.count || 1;
  const notifyOn = settings.desktop && permission === "granted";

  return (
    <>
      <header className="ov-hero" data-tone={status.tone}>
        <div className="ov-hero-text">
          <h1>{loading ? "Checking the farm…" : status.title}</h1>
          <p>{loading ? "Loading your animals and alerts." : status.detail}</p>
        </div>
        <div className="page-actions">
          <LinkButton to="/live" variant="primary" icon={<ScanLine size={16} />}>
            Open live view
          </LinkButton>
          <LinkButton to="/register" icon={<Plus size={16} />}>
            Register animal
          </LinkButton>
        </div>
      </header>

      {animalsState.error && (
        <Notice
          tone="bad"
          action={
            <Button size="small" onClick={() => animalsState.reload()}>
              Try again
            </Button>
          }
        >
          {animalsState.error}
        </Notice>
      )}

      {!loading && (
        <div className="stat-strip">
          <div className="stat">
            <span className="stat-label">Animals registered</span>
            <strong className="stat-value">{animals.length}</strong>
            <span className="stat-detail">
              {animals.length === 0 ? "None yet" : `${bySpecies.length} ${plural(bySpecies.length, "species", "species")}`}
            </span>
          </div>
          <div className="stat" data-tone={animals.length > 0 ? (notReady.length === 0 ? "ok" : "warn") : undefined}>
            <span className="stat-label">Ready for camera</span>
            <strong className="stat-value">
              {ready}
              <small className="stat-of"> / {animals.length}</small>
            </strong>
            <span className="stat-detail">{notReady.length === 0 ? "Everyone can be recognised" : `${notReady.length} need reference data`}</span>
          </div>
          <div className="stat" data-tone={intrusions.length > 0 ? "bad" : "ok"}>
            <span className="stat-label">Wildlife, 24 hours</span>
            <strong className="stat-value">{intrusions.length}</strong>
            <span className="stat-detail">{intrusions.length === 0 ? "All quiet" : plural(intrusions.length, "alert")}</span>
          </div>
          <div className="stat">
            <span className="stat-label">Wildlife, 7 days</span>
            <strong className="stat-value">{weekTotal}</strong>
            <span className="stat-detail">{latest ? `Last seen ${timeAgo(latest.timestamp)}` : "None recorded"}</span>
          </div>
        </div>
      )}

      <div className="ov-grid">
        <div className="ov-main">
          <section aria-labelledby="attention-title">
            <div className="section-head">
              <h2 id="attention-title">Needs attention</h2>
              <a className="text-link" href="#/alerts">
                All alerts
                <ChevronRight size={15} aria-hidden="true" />
              </a>
            </div>

            {loading ? (
              <Skeleton lines={4} height={56} />
            ) : attention.length === 0 ? (
              <div className="ov-clear">
                <span className="ov-clear-icon">
                  <Check size={20} aria-hidden="true" />
                </span>
                <div>
                  <strong>Nothing needs attention</strong>
                  <p>New wildlife alerts appear here, and as a pop-up the moment they happen.</p>
                </div>
              </div>
            ) : (
              <ul className="att-list">
                {attention.map((item) => (
                  <AttentionRow key={item.key} item={item} />
                ))}
              </ul>
            )}
          </section>

          <section aria-labelledby="week-title">
            <div className="section-head">
              <h2 id="week-title">Wildlife this week</h2>
              <span className="section-note">{alertsState.loading && !alertsState.data ? "Loading" : `${weekTotal} in 7 days`}</span>
            </div>
            <DayBars days={week} />
            <p className="insight">
              {peak
                ? `Most sightings happen between ${hourLabel(peak.hour)}. Consider checking the cameras around then.`
                : wildlife.length === 0
                  ? "No wildlife has been recorded yet."
                  : "Not enough sightings yet to spot a pattern."}
            </p>
          </section>

          {species.length > 0 && (
            <section aria-labelledby="seen-title">
              <div className="section-head">
                <h2 id="seen-title">What has been seen</h2>
                <span className="section-note">All time</span>
              </div>
              <ul className="species-list" aria-label="Wildlife seen by species">
                {species.map(({ key, count }) => (
                  <li key={key}>
                    <div className="species-row">
                      <span>{key}</span>
                      <strong>{count}</strong>
                    </div>
                    <div className="bar bar-bad" aria-hidden="true">
                      <i style={{ width: `${(count / maxWild) * 100}%` }} />
                    </div>
                  </li>
                ))}
              </ul>
            </section>
          )}
        </div>

        <div className="ov-side">
          <section aria-labelledby="herd-title">
            <SectionHead title="Your herd" to="/animals" linkLabel="All animals" />
            <span id="herd-title" className="visually-hidden">
              Herd summary
            </span>

            {loading ? (
              <Skeleton lines={4} />
            ) : animals.length === 0 ? (
              <EmptyState
                icon={<Beef size={22} />}
                title="No animals yet"
                action={
                  <LinkButton to="/register" variant="primary" icon={<Plus size={16} />}>
                    Register animal
                  </LinkButton>
                }
              >
                Register your first animal to start recognising it on camera.
              </EmptyState>
            ) : (
              <>
                <ul className="species-list" aria-label="Animals by species">
                  {bySpecies.map(({ species: name, count }) => (
                    <li key={name}>
                      <div className="species-row">
                        <span>{titleCase(name)}</span>
                        <strong>{count}</strong>
                      </div>
                      <div className="bar" aria-hidden="true">
                        <i style={{ width: `${(count / maxCount) * 100}%` }} />
                      </div>
                    </li>
                  ))}
                </ul>

                <div className="ready-card">
                  <div className="species-row">
                    <span>Recognised on camera</span>
                    <strong>
                      {ready} of {animals.length}
                    </strong>
                  </div>
                  <div
                    className="meter"
                    role="img"
                    aria-label={`${ready} of ${animals.length} animals have reference data`}
                  >
                    <i style={{ width: `${(ready / animals.length) * 100}%` }} />
                  </div>
                </div>
              </>
            )}
          </section>

          <section aria-labelledby="setup-title">
            <div className="section-head">
              <h2 id="setup-title">Farm checklist</h2>
            </div>
            <ul className="check-list">
              <CheckRow
                done={health === "online"}
                title="LiveStock service is running"
                detail={health === "online" ? "Connected and responding." : "Start the backend so detections can be saved."}
              />
              <CheckRow
                done={animals.length > 0}
                title="Register your animals"
                detail={animals.length > 0 ? `${animals.length} registered.` : "Add photos or a short video of each one."}
                action={
                  <LinkButton to="/register" className="btn-small">
                    Register
                  </LinkButton>
                }
              />
              <CheckRow
                done={animals.length > 0 && notReady.length === 0}
                title="Everyone has reference data"
                detail={notReady.length === 0 ? "All animals can be recognised." : `${notReady.length} still need photos.`}
                action={
                  <LinkButton to="/animals?filter=missing" className="btn-small">
                    Review
                  </LinkButton>
                }
              />
              <CheckRow
                done={notifyOn}
                title="Desktop notifications"
                detail={
                  notifyOn
                    ? "You'll be alerted even when this tab is in the background."
                    : permission === "denied"
                      ? "Blocked in the browser settings."
                      : "Get alerted when this tab is in the background."
                }
                action={
                  permission !== "denied" &&
                  permission !== "unsupported" && (
                    <Button size="small" icon={<BellRing size={14} />} onClick={requestDesktop}>
                      Turn on
                    </Button>
                  )
                }
              />
            </ul>
          </section>

          {recent.length > 0 && (
            <section aria-labelledby="recent-title">
              <div className="section-head">
                <h2 id="recent-title">Recently registered</h2>
              </div>
              <ul className="recent-list">
                {recent.map((animal) => (
                  <li key={animal.animal_id}>
                    <a href={`#/animals/${encodeURIComponent(animal.animal_id)}`}>
                      <EarTag id={animal.animal_id} />
                      <span className="recent-name">
                        <strong>{animal.name || "Unnamed"}</strong>
                        <span>
                          {titleCase(animal.species)}
                          {animal.breed ? `, ${animal.breed}` : ""}
                        </span>
                      </span>
                      <time>{formatDate(animal.registered_at)}</time>
                    </a>
                  </li>
                ))}
              </ul>
            </section>
          )}
        </div>
      </div>
    </>
  );
}
