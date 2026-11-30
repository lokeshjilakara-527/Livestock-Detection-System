import { useCallback, useMemo, useState } from "react";
import { Beef, Download, ScanLine } from "lucide-react";
import { useAppData } from "../lib/AppData";
import { downloadCsv, lastDays } from "../lib/domain";
import { formatDate, formatDateTime, parseDate, percent, plural, timeAgo, titleCase } from "../lib/format";
import { useResource } from "../lib/useResource";
import { livestockApi } from "../services/api";
import DayBars from "../components/DayBars";
import { Badge, Button, EarTag, EmptyState, LinkButton, Notice, PageHead, Skeleton } from "../components/ui";
import "./watch.css";
import "./animals.css";

const PAGE_SIZE = 20;

export default function AnimalRecord({ animalId }) {
  const { animals, animalsState } = useAppData();
  const animal = animals.find((item) => item.animal_id === animalId);
  const [limit, setLimit] = useState(PAGE_SIZE);

  const fetchHistory = useCallback(() => livestockApi.getAnimalHistory(animalId), [animalId]);
  const history = useResource(fetchHistory);
  const data = history.data;

  const waitingForAnimal = animalsState.loading && !animalsState.data;
  const detections = useMemo(
    () =>
      [...(data?.detections ?? [])].sort(
        (a, b) => (parseDate(b.timestamp)?.getTime() ?? 0) - (parseDate(a.timestamp)?.getTime() ?? 0)
      ),
    [data]
  );

  const stats = useMemo(() => {
    const confidences = detections.map((row) => Number(row.confidence)).filter(Number.isFinite);
    return {
      total: data?.detection_count ?? detections.length,
      last: detections[0],
      first: detections[detections.length - 1],
      average: confidences.length ? confidences.reduce((a, b) => a + b, 0) / confidences.length : null,
      week: lastDays(detections, 7),
    };
  }, [data, detections]);

  if (!animal && !waitingForAnimal) {
    return (
      <EmptyState
        icon={<Beef size={24} />}
        title={`No animal with ID ${animalId}`}
        action={
          <LinkButton to="/animals" variant="primary">
            Back to animals
          </LinkButton>
        }
      >
        It may have been deleted, or the ID in the address is mistyped.
      </EmptyState>
    );
  }

  function exportCsv() {
    downloadCsv(
      `${animalId}-sightings.csv`,
      ["Time", "Species", "Confidence", "Track"],
      detections.map((row) => [formatDateTime(row.timestamp), titleCase(row.species), percent(row.confidence, 1), row.track_id ?? ""])
    );
  }

  const shown = detections.slice(0, limit);

  return (
    <>
      <PageHead
        back={{ to: "/animals", label: "All animals" }}
        title={
          <span className="record-title">
            {animal?.name || "Animal"}
            <EarTag id={animalId} />
          </span>
        }
        description={
          animal
            ? `${titleCase(animal.species)}${animal.breed ? `, ${animal.breed}` : ""}. Registered on ${formatDate(animal.registered_at)}.`
            : undefined
        }
        actions={
          animal && (
            <Badge tone={animal.has_embeddings ? "ok" : "warn"}>
              {animal.has_embeddings ? "Recognised on camera" : "Not ready for recognition"}
            </Badge>
          )
        }
      />

      {history.error && (
        <Notice
          tone="bad"
          action={
            <Button size="small" onClick={() => history.reload()}>
              Try again
            </Button>
          }
        >
          {history.error}
        </Notice>
      )}

      {animal && (
        <dl className="profile-grid">
          <div>
            <dt>Animal ID</dt>
            <dd>{animal.animal_id}</dd>
          </div>
          <div>
            <dt>Species</dt>
            <dd>{titleCase(animal.species) || "—"}</dd>
          </div>
          <div>
            <dt>Breed</dt>
            <dd>{animal.breed || "—"}</dd>
          </div>
          <div>
            <dt>Registered</dt>
            <dd>{formatDate(animal.registered_at)}</dd>
          </div>
        </dl>
      )}

      {history.loading && !data ? (
        <Skeleton lines={5} height={40} />
      ) : data ? (
        <>
          <div className="stat-strip">
            <div className="stat">
              <span className="stat-label">Camera sightings</span>
              <strong className="stat-value">{stats.total}</strong>
              <span className="stat-detail">{stats.total === 0 ? "Not seen yet" : `${plural(stats.total, "time")} recognised`}</span>
            </div>
            <div className="stat" data-tone={stats.last ? "ok" : undefined}>
              <span className="stat-label">Last seen</span>
              <strong className="stat-value stat-value-sm">{stats.last ? timeAgo(stats.last.timestamp) : "—"}</strong>
              <span className="stat-detail">{stats.last ? formatDateTime(stats.last.timestamp) : "No sightings yet"}</span>
            </div>
            <div className="stat">
              <span className="stat-label">Average confidence</span>
              <strong className="stat-value">{stats.average != null ? percent(stats.average) : "—"}</strong>
              <span className="stat-detail">How sure the camera was</span>
            </div>
            <div className="stat">
              <span className="stat-label">First seen</span>
              <strong className="stat-value stat-value-sm">{stats.first ? formatDate(stats.first.timestamp) : "—"}</strong>
              <span className="stat-detail">{stats.first ? timeAgo(stats.first.timestamp) : "No sightings yet"}</span>
            </div>
          </div>

          {detections.length === 0 ? (
            <EmptyState icon={<ScanLine size={22} />} title="No sightings yet">
              Start the live view and keep this animal in front of the camera. Each time it is recognised, it shows up here.
            </EmptyState>
          ) : (
            <div className="record-split">
              <section aria-labelledby="sightings-title">
                <div className="section-head">
                  <h2 id="sightings-title">Camera sightings</h2>
                  <Button size="small" icon={<Download size={15} />} onClick={exportCsv}>
                    Export CSV
                  </Button>
                </div>
                <div className="table-wrap">
                  <table className="table table-stack">
                    <thead>
                      <tr>
                        <th>Time</th>
                        <th>Species</th>
                        <th>Confidence</th>
                        <th>Track</th>
                      </tr>
                    </thead>
                    <tbody>
                      {shown.map((row) => (
                        <tr key={row.id}>
                          <td data-label="Time">{formatDateTime(row.timestamp)}</td>
                          <td data-label="Species">{titleCase(row.species)}</td>
                          <td data-label="Confidence">{percent(row.confidence, 1)}</td>
                          <td data-label="Track">{row.track_id ?? "—"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                {detections.length > shown.length && (
                  <div className="more-row">
                    <Button onClick={() => setLimit((n) => n + PAGE_SIZE)}>Show more ({detections.length - shown.length} older)</Button>
                  </div>
                )}
              </section>

              <section aria-labelledby="week-title">
                <div className="section-head">
                  <h2 id="week-title">Last 7 days</h2>
                </div>
                <DayBars days={stats.week} tone="ok" unit="sighting" />
              </section>
            </div>
          )}
        </>
      ) : null}
    </>
  );
}
