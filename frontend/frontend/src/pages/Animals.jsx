import { useMemo, useState } from "react";
import { Activity, ArrowUpDown, Beef, Download, LayoutGrid, List, Pencil, Plus, RefreshCw, Search, Trash2 } from "lucide-react";
import { useAppData } from "../lib/AppData";
import { countBySpecies, downloadCsv } from "../lib/domain";
import { formatDate, parseDate, plural, titleCase } from "../lib/format";
import { go, useRoute } from "../lib/router";
import { livestockApi } from "../services/api";
import { useToast } from "../components/Toasts";
import Dialog from "../components/Dialog";
import {
  Badge,
  Button,
  EarTag,
  EmptyState,
  Field,
  IconButton,
  LinkButton,
  Notice,
  PageHead,
  Segmented,
  Skeleton,
  cx,
} from "../components/ui";
import "./watch.css";
import "./animals.css";

function compare(a, b, key) {
  if (key === "registered_at") {
    return (parseDate(a[key])?.getTime() ?? 0) - (parseDate(b[key])?.getTime() ?? 0);
  }
  return String(a[key] ?? "").localeCompare(String(b[key] ?? ""), undefined, {
    numeric: true,
    sensitivity: "base",
  });
}

function SortHeader({ label, sortKey, sort, onSort }) {
  const active = sort.key === sortKey;
  return (
    <th aria-sort={active ? (sort.dir === "asc" ? "ascending" : "descending") : "none"}>
      <button
        type="button"
        className={cx("th-sort", active && "is-sorted")}
        onClick={() => onSort(sortKey)}
      >
        {label}
        <ArrowUpDown size={13} aria-hidden="true" />
      </button>
    </th>
  );
}

function EditDialog({ animal, onClose, onSaved }) {
  const toast = useToast();
  const [name, setName] = useState(animal.name || "");
  const [breed, setBreed] = useState(animal.breed || "");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function submit(event) {
    event.preventDefault();
    setBusy(true);
    setError("");

    try {
      await livestockApi.updateAnimal(animal.animal_id, {
        name: name.trim() || null,
        breed: breed.trim() || null,
      });
      toast({ tone: "ok", title: "Changes saved", message: `${animal.animal_id} was updated.` });
      onSaved();
    } catch (err) {
      setError(err.message || "Couldn't save the changes.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <Dialog
      variant="drawer"
      title="Edit animal"
      description="Change how this animal appears in your records."
      onClose={onClose}
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>
            Cancel
          </Button>
          <Button variant="primary" type="submit" form="edit-animal-form" loading={busy}>
            Save changes
          </Button>
        </>
      }
    >
      <form id="edit-animal-form" className="form-stack" onSubmit={submit}>
        <div className="fixed-row">
          <span>Animal ID</span>
          <EarTag id={animal.animal_id} />
        </div>
        <Field label="Name">
          <input value={name} onChange={(event) => setName(event.target.value)} placeholder="For example, Lakshmi" />
        </Field>
        <Field label="Breed">
          <input value={breed} onChange={(event) => setBreed(event.target.value)} placeholder="For example, Gir" />
        </Field>
        {error && <Notice tone="bad">{error}</Notice>}
      </form>
    </Dialog>
  );
}

function DeleteDialog({ animal, onClose, onDeleted }) {
  const toast = useToast();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function confirm() {
    setBusy(true);
    setError("");

    try {
      await livestockApi.deleteAnimal(animal.animal_id);
      toast({ tone: "ok", title: "Animal deleted", message: `${animal.animal_id} was removed.` });
      onDeleted();
    } catch (err) {
      setError(err.message || "Couldn't delete this animal.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <Dialog
      title={`Delete ${animal.name || animal.animal_id}?`}
      description="This removes the profile and its reference data. You can't undo this."
      onClose={onClose}
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>
            Keep animal
          </Button>
          <Button variant="danger" onClick={confirm} loading={busy}>
            Delete animal
          </Button>
        </>
      }
    >
      <div className="fixed-row">
        <span>{titleCase(animal.species)}</span>
        <EarTag id={animal.animal_id} />
      </div>
      {error && (
        <div style={{ marginTop: 14 }}>
          <Notice tone="bad">{error}</Notice>
        </div>
      )}
    </Dialog>
  );
}

export default function Animals() {
  const route = useRoute();
  const { animals, animalsState } = useAppData();

  const [search, setSearch] = useState("");
  const [species, setSpecies] = useState("all");
  const [sort, setSort] = useState({ key: "registered_at", dir: "desc" });
  const [view, setView] = useState("table");
  const [editing, setEditing] = useState(null);
  const [deleting, setDeleting] = useState(null);

  const onlyNotReady = route.query.get("filter") === "missing";
  const loading = animalsState.loading && !animalsState.data;
  const speciesOptions = useMemo(() => countBySpecies(animals), [animals]);
  const notReadyCount = animals.filter((animal) => !animal.has_embeddings).length;
  const latestAnimal = useMemo(
    () =>
      [...animals].sort(
        (a, b) => (parseDate(b.registered_at)?.getTime() ?? 0) - (parseDate(a.registered_at)?.getTime() ?? 0)
      )[0],
    [animals]
  );

  const rows = useMemo(() => {
    const term = search.trim().toLowerCase();
    const direction = sort.dir === "asc" ? 1 : -1;

    return animals
      .filter((animal) => {
        if (species !== "all" && animal.species?.toLowerCase() !== species) return false;
        if (onlyNotReady && animal.has_embeddings) return false;
        if (!term) return true;
        return [animal.animal_id, animal.name, animal.species, animal.breed].some((value) =>
          value?.toLowerCase().includes(term)
        );
      })
      .sort((a, b) => direction * compare(a, b, sort.key));
  }, [animals, search, species, onlyNotReady, sort]);

  const filtered = search.trim() !== "" || species !== "all" || onlyNotReady;

  function toggleSort(key) {
    setSort((current) =>
      current.key === key
        ? { key, dir: current.dir === "asc" ? "desc" : "asc" }
        : { key, dir: key === "registered_at" ? "desc" : "asc" }
    );
  }

  function exportCsv() {
    downloadCsv(
      `animals-${new Date().toISOString().slice(0, 10)}.csv`,
      ["Animal ID", "Name", "Species", "Breed", "Registered", "Camera recognition"],
      rows.map((a) => [
        a.animal_id,
        a.name || "",
        titleCase(a.species),
        a.breed || "",
        formatDate(a.registered_at),
        a.has_embeddings ? "Ready" : "Not ready",
      ])
    );
  }

  function clearFilters() {
    setSearch("");
    setSpecies("all");
    if (onlyNotReady) go("/animals");
  }

  return (
    <>
      <PageHead
        title="Animals"
        description="Everyone registered on your farm. Open an animal to see when the camera last spotted it and how often."
        actions={
          <>
            <Button icon={<Download size={16} />} onClick={exportCsv} disabled={rows.length === 0}>
              Export CSV
            </Button>
            <Button
              icon={<RefreshCw size={16} className={animalsState.loading ? "spin" : ""} />}
              onClick={() => animalsState.reload()}
              disabled={animalsState.loading}
            >
              Refresh
            </Button>
            <LinkButton to="/register" variant="primary" icon={<Plus size={16} />}>
              Register animal
            </LinkButton>
          </>
        }
      />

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

      {loading ? (
        <Skeleton lines={6} height={44} />
      ) : animals.length === 0 && !animalsState.error ? (
        <EmptyState
          icon={<Beef size={24} />}
          title="No animals registered yet"
          action={
            <LinkButton to="/register" variant="primary" icon={<Plus size={16} />}>
              Register animal
            </LinkButton>
          }
        >
          Add an animal with a few photos or a short video, and the cameras will start recognising it.
        </EmptyState>
      ) : (
        <>
          <div className="stat-strip">
            <div className="stat">
              <span className="stat-label">Registered</span>
              <strong className="stat-value">{animals.length}</strong>
              <span className="stat-detail">
                {latestAnimal ? `Latest: ${latestAnimal.name || latestAnimal.animal_id}` : "No animals yet"}
              </span>
            </div>
            <div className="stat" data-tone="ok">
              <span className="stat-label">Ready for camera</span>
              <strong className="stat-value">{animals.length - notReadyCount}</strong>
              <span className="stat-detail">Can be recognised in live view</span>
            </div>
            <div className="stat" data-tone={notReadyCount > 0 ? "warn" : undefined}>
              <span className="stat-label">Need reference data</span>
              <strong className="stat-value">{notReadyCount}</strong>
              <span className="stat-detail">{notReadyCount > 0 ? "Add more photos to fix" : "Nothing missing"}</span>
            </div>
            <div className="stat">
              <span className="stat-label">Species</span>
              <strong className="stat-value">{speciesOptions.length}</strong>
              <span className="stat-detail">
                {speciesOptions[0] ? `Most: ${titleCase(speciesOptions[0].species)} (${speciesOptions[0].count})` : "—"}
              </span>
            </div>
          </div>

          <div className="toolbar">
            <label className="search">
              <Search size={17} aria-hidden="true" />
              <span className="visually-hidden">Search animals</span>
              <input
                type="search"
                value={search}
                onChange={(event) => setSearch(event.target.value)}
                placeholder="Search by name, ID or breed"
              />
            </label>

            <Segmented
              label="Filter by species"
              value={species}
              onChange={setSpecies}
              options={[
                { value: "all", label: "All", count: animals.length },
                ...speciesOptions.map(({ species: key, count }) => ({
                  value: key,
                  label: titleCase(key),
                  count,
                })),
              ]}
            />

            <label className="check">
              <input
                type="checkbox"
                checked={onlyNotReady}
                onChange={() => go(onlyNotReady ? "/animals" : "/animals?filter=missing")}
              />
              Not ready for recognition ({notReadyCount})
            </label>

            <Segmented
              label="Layout"
              value={view}
              onChange={setView}
              options={[
                { value: "table", label: "Table", icon: <List size={15} aria-hidden="true" /> },
                { value: "cards", label: "Cards", icon: <LayoutGrid size={15} aria-hidden="true" /> },
              ]}
            />
          </div>

          {rows.length === 0 ? (
            <EmptyState
              icon={<Search size={22} />}
              title="No animals match"
              action={<Button onClick={clearFilters}>Clear filters</Button>}
            >
              Try a different search, or clear the filters to see everyone.
            </EmptyState>
          ) : view === "cards" ? (
            <>
              <ul className="animal-cards">
                {rows.map((animal) => (
                  <li className="animal-card" key={animal.animal_id}>
                    <div className="animal-card-top">
                      <EarTag id={animal.animal_id} />
                      <Badge tone={animal.has_embeddings ? "ok" : "warn"}>{animal.has_embeddings ? "Ready" : "Not ready"}</Badge>
                    </div>
                    <a className="animal-card-name" href={`#/animals/${encodeURIComponent(animal.animal_id)}`}>
                      {animal.name || "Unnamed"}
                    </a>
                    <p>
                      {titleCase(animal.species) || "Unknown species"}
                      {animal.breed ? ` · ${animal.breed}` : ""}
                    </p>
                    <small>Registered {formatDate(animal.registered_at)}</small>
                    <div className="animal-card-actions">
                      <LinkButton to={`/animals/${encodeURIComponent(animal.animal_id)}`} className="btn-small" icon={<Activity size={15} />}>
                        History
                      </LinkButton>
                      <IconButton label={`Edit ${animal.name || animal.animal_id}`} icon={<Pencil size={17} />} onClick={() => setEditing(animal)} />
                      <IconButton
                        label={`Delete ${animal.name || animal.animal_id}`}
                        tone="danger"
                        icon={<Trash2 size={17} />}
                        onClick={() => setDeleting(animal)}
                      />
                    </div>
                  </li>
                ))}
              </ul>
              <p className="table-foot">
                Showing {rows.length} of {animals.length} {plural(animals.length, "animal")}
                {filtered ? " (filtered)" : ""}
              </p>
            </>
          ) : (
            <div className="table-wrap">
              <table className="table table-stack">
                <thead>
                  <tr>
                    <SortHeader label="Animal" sortKey="name" sort={sort} onSort={toggleSort} />
                    <SortHeader label="ID" sortKey="animal_id" sort={sort} onSort={toggleSort} />
                    <SortHeader label="Species" sortKey="species" sort={sort} onSort={toggleSort} />
                    <th>Breed</th>
                    <SortHeader label="Registered" sortKey="registered_at" sort={sort} onSort={toggleSort} />
                    <th>Camera recognition</th>
                    <th>
                      <span className="visually-hidden">Actions</span>
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((animal) => (
                    <tr key={animal.animal_id}>
                      <td data-label="Animal">
                        <a className="animal-link" href={`#/animals/${encodeURIComponent(animal.animal_id)}`}>
                          {animal.name || "Unnamed"}
                        </a>
                      </td>
                      <td data-label="ID">
                        <EarTag id={animal.animal_id} />
                      </td>
                      <td data-label="Species">{titleCase(animal.species) || "—"}</td>
                      <td data-label="Breed">{animal.breed || "—"}</td>
                      <td data-label="Registered">{formatDate(animal.registered_at)}</td>
                      <td data-label="Recognition">
                        <Badge tone={animal.has_embeddings ? "ok" : "warn"}>
                          {animal.has_embeddings ? "Ready" : "Not ready"}
                        </Badge>
                      </td>
                      <td className="cell-actions">
                        <IconButton
                          label={`View history for ${animal.name || animal.animal_id}`}
                          icon={<Activity size={17} />}
                          onClick={() => go(`/animals/${encodeURIComponent(animal.animal_id)}`)}
                        />
                        <IconButton
                          label={`Edit ${animal.name || animal.animal_id}`}
                          icon={<Pencil size={17} />}
                          onClick={() => setEditing(animal)}
                        />
                        <IconButton
                          label={`Delete ${animal.name || animal.animal_id}`}
                          tone="danger"
                          icon={<Trash2 size={17} />}
                          onClick={() => setDeleting(animal)}
                        />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="table-foot">
                Showing {rows.length} of {animals.length} {plural(animals.length, "animal")}
                {filtered ? " (filtered)" : ""}
              </p>
            </div>
          )}
        </>
      )}

      {editing && (
        <EditDialog
          animal={editing}
          onClose={() => setEditing(null)}
          onSaved={() => {
            setEditing(null);
            animalsState.reload();
          }}
        />
      )}

      {deleting && (
        <DeleteDialog
          animal={deleting}
          onClose={() => setDeleting(null)}
          onDeleted={() => {
            setDeleting(null);
            animalsState.reload();
          }}
        />
      )}
    </>
  );
}
