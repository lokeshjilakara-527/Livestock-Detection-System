import { useEffect, useMemo, useRef, useState } from "react";
import { Film, ImagePlus, Plus, ScanLine, Trash2, Upload, X } from "lucide-react";
import { useAppData } from "../lib/AppData";
import { SPECIES, countBySpecies } from "../lib/domain";
import { formatDate, parseDate, percent, plural, titleCase } from "../lib/format";
import { go } from "../lib/router";
import { livestockApi } from "../services/api";
import { useToast } from "../components/Toasts";
import { Button, Field, LinkButton, Notice, PageHead, Segmented, cx } from "../components/ui";
import "./register.css";

const PHOTO_TYPES = ["image/jpeg", "image/png", "image/webp"];
const VIDEO_EXTENSIONS = [".mp4", ".avi", ".mov", ".mkv", ".webm"];
const MAX_PHOTOS = 20;
const MIN_IMAGES = 2;
const MAX_PHOTO_BYTES = 10 * 1024 * 1024;
const MAX_VIDEO_BYTES = 500 * 1024 * 1024;
const BEST_CROPS = 8;

const fileKey = (file) => `${file.name}|${file.size}|${file.lastModified}`;
const cropKey = (crop) => `${crop.track_id}|${crop.species}`;

function formatSize(bytes) {
  return bytes >= 1e6 ? `${(bytes / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(bytes / 1e3))} KB`;
}

const ID_PREFIX = { cow: "COW", buffalo: "BUF", goat: "GOAT", sheep: "SHEEP", camel: "CAMEL" };

// Suggest the next free ear-tag ID, following the pattern already used for that species.
function suggestId(species, animals) {
  const taken = new Set(animals.map((animal) => String(animal.animal_id || "").toUpperCase()));
  const same = animals.filter((animal) => animal.species?.toLowerCase() === species);
  let prefix = ID_PREFIX[species] || species.slice(0, 3).toUpperCase();
  let digits = 3;

  for (const animal of same) {
    const match = /^([A-Za-z]+)(\d+)$/.exec(animal.animal_id || "");
    if (match) {
      prefix = match[1].toUpperCase();
      digits = Math.max(digits, match[2].length);
      break;
    }
  }

  for (let n = 1; n < 10000; n += 1) {
    const id = `${prefix}${String(n).padStart(digits, "0")}`;
    if (!taken.has(id)) return id;
  }
  return "";
}

function Step({ number, title, hint, children }) {
  return (
    <section className="step">
      <header className="step-head">
        <span className="step-n" aria-hidden="true">
          {number}
        </span>
        <div>
          <h2>{title}</h2>
          {hint && <p>{hint}</p>}
        </div>
      </header>
      {children}
    </section>
  );
}

function DropZone({ icon, title, hint, onPick, onFiles }) {
  const [over, setOver] = useState(false);

  return (
    <button
      type="button"
      className={cx("dropzone", over && "is-over")}
      onClick={onPick}
      onDragOver={(event) => {
        event.preventDefault();
        setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={(event) => {
        event.preventDefault();
        setOver(false);
        if (event.dataTransfer.files?.length) onFiles(event.dataTransfer.files);
      }}
    >
      <span className="dropzone-icon" aria-hidden="true">
        {icon}
      </span>
      <strong>{title}</strong>
      <span>{hint}</span>
    </button>
  );
}

export default function Register() {
  const toast = useToast();
  const { animals, animalsState } = useAppData();

  const [form, setForm] = useState({ id: "", name: "", species: "cow", breed: "" });
  const [errors, setErrors] = useState({});
  const [mode, setMode] = useState("photos");

  const [photos, setPhotos] = useState([]);
  const [video, setVideo] = useState(null);
  const [session, setSession] = useState("");
  const [crops, setCrops] = useState([]);
  const [selected, setSelected] = useState([]);

  const [mediaError, setMediaError] = useState("");
  const [submitError, setSubmitError] = useState("");
  const [extracting, setExtracting] = useState(false);
  const [busy, setBusy] = useState(false);

  const photoInput = useRef(null);
  const videoInput = useRef(null);
  const mediaRef = useRef(null);
  const urlsRef = useRef({ photos: [], video: "" });

  // Keep the latest preview URLs so they can be released on unmount.
  useEffect(() => {
    urlsRef.current = { photos: photos.map((p) => p.url), video: video?.url || "" };
  });

  useEffect(
    () => () => {
      urlsRef.current.photos.forEach((url) => URL.revokeObjectURL(url));
      if (urlsRef.current.video) URL.revokeObjectURL(urlsRef.current.video);
    },
    []
  );

  const setField = (key) => (event) => {
    const value = event.target.value;
    setForm((current) => ({ ...current, [key]: value }));
    setErrors((current) => ({ ...current, [key]: undefined }));
  };

  // ---------- Photos ----------
  function addPhotos(fileList) {
    const incoming = Array.from(fileList || []);
    if (incoming.length === 0) return;
    setMediaError("");

    const wrongType = incoming.find((file) => !PHOTO_TYPES.includes(file.type));
    if (wrongType) {
      setMediaError(`${wrongType.name} isn't a JPG, PNG or WEBP image.`);
      return;
    }
    const tooBig = incoming.find((file) => file.size > MAX_PHOTO_BYTES);
    if (tooBig) {
      setMediaError(`${tooBig.name} is larger than 10 MB.`);
      return;
    }

    const known = new Set(photos.map((p) => fileKey(p.file)));
    const fresh = incoming
      .filter((file) => !known.has(fileKey(file)))
      .map((file) => ({ file, url: URL.createObjectURL(file) }));

    const room = MAX_PHOTOS - photos.length;
    const kept = fresh.slice(0, Math.max(0, room));
    fresh.slice(kept.length).forEach((p) => URL.revokeObjectURL(p.url));

    if (fresh.length > kept.length) {
      setMediaError(`You can add up to ${MAX_PHOTOS} photos. The extra ones were skipped.`);
    }
    setPhotos((current) => [...current, ...kept]);
  }

  function removePhoto(url) {
    URL.revokeObjectURL(url);
    setPhotos((current) => current.filter((p) => p.url !== url));
    setMediaError("");
  }

  function clearPhotos() {
    photos.forEach((p) => URL.revokeObjectURL(p.url));
    setPhotos([]);
    setMediaError("");
  }

  // ---------- Video ----------
  function resetCrops() {
    setSession("");
    setCrops([]);
    setSelected([]);
  }

  function pickVideo(fileList) {
    const file = fileList?.[0];
    if (!file) return;
    setMediaError("");

    const extension = file.name.slice(file.name.lastIndexOf(".")).toLowerCase();
    if (!VIDEO_EXTENSIONS.includes(extension)) {
      setMediaError("Choose an MP4, AVI, MOV, MKV or WEBM video.");
      return;
    }
    if (file.size > MAX_VIDEO_BYTES) {
      setMediaError("That video is larger than 500 MB. Trim it and try again.");
      return;
    }

    if (video?.url) URL.revokeObjectURL(video.url);
    resetCrops();
    setVideo({ file, url: URL.createObjectURL(file) });
  }

  function clearVideo() {
    if (video?.url) URL.revokeObjectURL(video.url);
    setVideo(null);
    resetCrops();
    setMediaError("");
  }

  async function findAnimals() {
    if (!video) return;
    setMediaError("");
    resetCrops();
    setExtracting(true);

    try {
      const result = await livestockApi.extractVideoCrops(video.file);
      const list = Array.isArray(result.crops) ? result.crops : [];
      if (!result.session_id || list.length === 0) {
        throw new Error("No clear animals were found. Try a brighter video where the animal stays in view.");
      }
      setSession(result.session_id);
      setCrops(list);
    } catch (err) {
      setMediaError(err.message || "The video couldn't be processed.");
    } finally {
      setExtracting(false);
    }
  }

  const groups = useMemo(() => {
    const map = new Map();
    crops.forEach((crop) => {
      const key = cropKey(crop);
      if (!map.has(key)) map.set(key, { key, species: crop.species, track: crop.track_id, crops: [] });
      map.get(key).crops.push(crop);
    });
    return [...map.values()].map((group, index) => ({
      ...group,
      label: `Animal ${index + 1}`,
      crops: [...group.crops].sort((a, b) => Number(b.confidence) - Number(a.confidence)),
    }));
  }, [crops]);

  const activeKey = useMemo(() => {
    const first = crops.find((crop) => crop.crop_id === selected[0]);
    return first ? cropKey(first) : null;
  }, [crops, selected]);

  function adoptSpecies(species) {
    if (SPECIES.includes(species)) setForm((current) => ({ ...current, species }));
  }

  function toggleCrop(crop) {
    setMediaError("");
    if (selected.includes(crop.crop_id)) {
      setSelected((current) => current.filter((id) => id !== crop.crop_id));
      return;
    }
    if (activeKey && activeKey !== cropKey(crop)) {
      setMediaError("Pick images of one animal at a time. Clear your selection to switch animals.");
      return;
    }
    if (selected.length >= MAX_PHOTOS) {
      setMediaError(`You can use up to ${MAX_PHOTOS} images.`);
      return;
    }
    setSelected((current) => [...current, crop.crop_id]);
    adoptSpecies(crop.species);
  }

  function selectGroup(group) {
    setMediaError("");
    setSelected(group.crops.slice(0, BEST_CROPS).map((crop) => crop.crop_id));
    adoptSpecies(group.species);
  }

  // ---------- Submit ----------
  async function submit(event) {
    event.preventDefault();
    setSubmitError("");

    const id = form.id.trim().toUpperCase();
    const next = {};

    if (!id) next.id = "Enter an ID for this animal.";
    else if (animals.some((animal) => animal.animal_id?.toUpperCase() === id)) {
      next.id = `${id} is already registered. Use a different ID.`;
    }
    if (!form.name.trim()) next.name = "Give the animal a name.";
    if (!form.breed.trim()) next.breed = "Enter the breed.";

    let media = "";
    if (mode === "photos") {
      if (photos.length < MIN_IMAGES) media = `Add at least ${MIN_IMAGES} photos of the animal.`;
    } else if (!session) {
      media = "Choose a video, then find the animals in it.";
    } else if (selected.length < MIN_IMAGES) {
      media = `Select at least ${MIN_IMAGES} images of the same animal.`;
    } else {
      const first = crops.find((crop) => crop.crop_id === selected[0]);
      if (first && !SPECIES.includes(first.species)) {
        media = `The video shows a ${first.species}, which can't be registered as livestock.`;
      }
    }

    setErrors(next);
    setMediaError(media);

    if (Object.keys(next).length > 0) {
      window.requestAnimationFrame(() => document.querySelector('.reg-form [aria-invalid="true"]')?.focus());
      return;
    }
    if (media) {
      mediaRef.current?.scrollIntoView({ block: "center", behavior: "smooth" });
      return;
    }

    setBusy(true);
    try {
      const details = { animal_id: id, name: form.name.trim(), species: form.species, breed: form.breed.trim() };
      let result;

      if (mode === "photos") {
        const body = new FormData();
        Object.entries(details).forEach(([key, value]) => body.append(key, value));
        photos.forEach((photo) => body.append("photos", photo.file));
        result = await livestockApi.registerAnimalWithPhotos(body);
      } else {
        result = await livestockApi.registerAnimalFromVideo({
          ...details,
          session_id: session,
          crop_ids: selected,
        });
      }

      toast({
        tone: "ok",
        title: `${details.name} is registered`,
        message: result?.message || `${id} will now be recognised by the cameras.`,
      });
      animalsState.reload();
      go("/animals");
    } catch (err) {
      setSubmitError(err.message || "Registration didn't go through. Try again.");
    } finally {
      setBusy(false);
    }
  }

  const suggestedId = useMemo(() => suggestId(form.species, animals), [form.species, animals]);
  const herd = useMemo(() => countBySpecies(animals), [animals]);
  const latest = useMemo(
    () =>
      [...animals]
        .sort((a, b) => (parseDate(b.registered_at)?.getTime() ?? 0) - (parseDate(a.registered_at)?.getTime() ?? 0))
        .slice(0, 3),
    [animals]
  );

  const photoCount = photos.length;
  const working = busy || extracting;

  return (
    <>
      <PageHead
        back={{ to: "/animals", label: "All animals" }}
        title="Register an animal"
        description="Give the animal an ID and show the system what it looks like. The cameras use this to tell it apart from the rest of the herd."
      />

      <div className="reg-grid">
        <form className="reg-form" onSubmit={submit} noValidate>
          <Step number="1" title="About the animal" hint="These details appear in your records.">
            <div className="fields">
              <Field
                label="Animal ID"
                error={errors.id}
                hint={
                  suggestedId && !form.id ? (
                    <>
                      Printed on the ear tag.{" "}
                      <button
                        type="button"
                        className="suggest-chip"
                        onClick={() => setForm((current) => ({ ...current, id: suggestedId }))}
                      >
                        Use {suggestedId}
                      </button>
                    </>
                  ) : (
                    "Printed on the ear tag. Each animal needs its own ID."
                  )
                }
              >
                <input
                  value={form.id}
                  onChange={setField("id")}
                  placeholder={suggestedId || "COW003"}
                  maxLength={50}
                  autoComplete="off"
                  aria-invalid={errors.id ? "true" : undefined}
                />
              </Field>
              <Field label="Name" error={errors.name}>
                <input
                  value={form.name}
                  onChange={setField("name")}
                  placeholder="Lakshmi"
                  autoComplete="off"
                  aria-invalid={errors.name ? "true" : undefined}
                />
              </Field>
              <Field label="Species">
                <select value={form.species} onChange={setField("species")}>
                  {SPECIES.map((species) => (
                    <option key={species} value={species}>
                      {titleCase(species)}
                    </option>
                  ))}
                </select>
              </Field>
              <Field label="Breed" error={errors.breed}>
                <input
                  value={form.breed}
                  onChange={setField("breed")}
                  placeholder="Gir"
                  autoComplete="off"
                  aria-invalid={errors.breed ? "true" : undefined}
                />
              </Field>
            </div>
          </Step>

          <div ref={mediaRef}>
            <Step
              number="2"
              title="Show what it looks like"
              hint="Add clear photos of this one animal, or upload a short video and pick the best frames."
            >
              <Segmented
                label="How to add reference images"
                value={mode}
                onChange={(value) => {
                  setMode(value);
                  setMediaError("");
                }}
                options={[
                  { value: "photos", label: "Photos", icon: <ImagePlus size={15} aria-hidden="true" /> },
                  { value: "video", label: "Video", icon: <Film size={15} aria-hidden="true" /> },
                ]}
              />

              <div className="media-body">
                {mediaError && <Notice tone="bad">{mediaError}</Notice>}

                {mode === "photos" ? (
                  <>
                    <input
                      ref={photoInput}
                      type="file"
                      accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp"
                      multiple
                      hidden
                      onChange={(event) => {
                        addPhotos(event.target.files);
                        event.target.value = "";
                      }}
                    />

                    {photoCount === 0 ? (
                      <DropZone
                        icon={<Upload size={24} />}
                        title="Choose photos or drop them here"
                        hint={`JPG, PNG or WEBP. ${MIN_IMAGES} to ${MAX_PHOTOS} photos, up to 10 MB each.`}
                        onPick={() => photoInput.current?.click()}
                        onFiles={addPhotos}
                      />
                    ) : (
                      <>
                        <div className="media-bar">
                          <div>
                            <strong>
                              {photoCount} {plural(photoCount, "photo")} added
                            </strong>
                            <br />
                            <small>
                              {photoCount < MIN_IMAGES
                                ? `Add ${MIN_IMAGES - photoCount} more to continue`
                                : "More angles help recognition"}
                            </small>
                          </div>
                          <div className="media-bar-actions">
                            <Button size="small" variant="ghost" icon={<Trash2 size={15} />} onClick={clearPhotos}>
                              Remove all
                            </Button>
                          </div>
                        </div>
                        <ul className="photo-grid">
                          {photos.map((photo, index) => (
                            <li className="photo-tile" key={photo.url}>
                              <img src={photo.url} alt={`Reference photo ${index + 1}`} />
                              <span className="photo-no">{index + 1}</span>
                              <button
                                type="button"
                                className="photo-remove"
                                aria-label={`Remove photo ${index + 1}`}
                                onClick={() => removePhoto(photo.url)}
                              >
                                <X size={14} />
                              </button>
                            </li>
                          ))}
                          {photoCount < MAX_PHOTOS && (
                            <li>
                              <button
                                type="button"
                                className="photo-add"
                                style={{ width: "100%" }}
                                onClick={() => photoInput.current?.click()}
                              >
                                <Plus size={20} aria-hidden="true" />
                                Add more
                              </button>
                            </li>
                          )}
                        </ul>
                      </>
                    )}
                  </>
                ) : (
                  <>
                    <input
                      ref={videoInput}
                      type="file"
                      accept=".mp4,.avi,.mov,.mkv,.webm,video/*"
                      hidden
                      onChange={(event) => {
                        pickVideo(event.target.files);
                        event.target.value = "";
                      }}
                    />

                    {!video ? (
                      <DropZone
                        icon={<Film size={24} />}
                        title="Choose a video or drop it here"
                        hint="MP4, AVI, MOV, MKV or WEBM, up to 500 MB. Keep one animal in view."
                        onPick={() => videoInput.current?.click()}
                        onFiles={pickVideo}
                      />
                    ) : (
                      <div className="video-card">
                        <video src={video.url} controls preload="metadata" />
                        <div className="media-bar">
                          <div>
                            <strong>{video.file.name}</strong>
                            <br />
                            <small>{formatSize(video.file.size)}</small>
                          </div>
                          <div className="media-bar-actions">
                            <Button size="small" variant="ghost" icon={<Trash2 size={15} />} onClick={clearVideo}>
                              Remove video
                            </Button>
                            <Button
                              variant="primary"
                              size="small"
                              icon={<ScanLine size={15} />}
                              loading={extracting}
                              disabled={busy}
                              onClick={findAnimals}
                            >
                              {extracting ? "Scanning video…" : crops.length ? "Scan again" : "Find animals in video"}
                            </Button>
                          </div>
                        </div>
                        {extracting && (
                          <Notice tone="info">
                            Looking through the video for animals. Longer clips take longer, so this can take a minute.
                          </Notice>
                        )}
                      </div>
                    )}

                    {groups.length > 0 && (
                      <div>
                        <div className="media-bar" style={{ marginBottom: 14 }}>
                          <div>
                            <strong>
                              {selected.length} of {MAX_PHOTOS} selected
                            </strong>
                            <br />
                            <small>
                              {groups.length > 1
                                ? "Pick images of one animal. Use the same animal that you are registering."
                                : "Pick the clearest images, at least 2."}
                            </small>
                          </div>
                          {selected.length > 0 && (
                            <Button size="small" variant="ghost" onClick={() => setSelected([])}>
                              Clear selection
                            </Button>
                          )}
                        </div>

                        {groups.map((group) => (
                          <section className="crop-group" key={group.key} aria-label={group.label}>
                            <div className="crop-group-head">
                              <h3>
                                {group.label}{" "}
                                <span>
                                  {titleCase(group.species)} · {group.crops.length} {plural(group.crops.length, "image")}
                                </span>
                              </h3>
                              <Button
                                size="small"
                                disabled={group.crops.length < MIN_IMAGES}
                                onClick={() => selectGroup(group)}
                              >
                                Select the clearest {Math.min(BEST_CROPS, group.crops.length)}
                              </Button>
                            </div>
                            <div className="crop-grid">
                              {group.crops.map((crop) => {
                                const picked = selected.includes(crop.crop_id);
                                const locked = !!activeKey && activeKey !== group.key;
                                return (
                                  <label
                                    key={crop.crop_id}
                                    className={cx("crop", picked && "is-picked", locked && "is-locked")}
                                  >
                                    <input
                                      type="checkbox"
                                      checked={picked}
                                      disabled={locked}
                                      onChange={() => toggleCrop(crop)}
                                    />
                                    <img
                                      src={crop.image_data}
                                      alt={`${crop.species} at ${crop.time_seconds} seconds`}
                                      loading="lazy"
                                    />
                                    <small>
                                      {crop.time_seconds}s · {percent(crop.confidence)}
                                    </small>
                                  </label>
                                );
                              })}
                            </div>
                          </section>
                        ))}
                      </div>
                    )}
                  </>
                )}
              </div>
            </Step>
          </div>

          {submitError && <Notice tone="bad">{submitError}</Notice>}

          <div className="form-actions">
            <LinkButton to="/animals" variant="ghost">
              Cancel
            </LinkButton>
            <Button variant="primary" type="submit" icon={<Plus size={16} />} loading={busy} disabled={working}>
              {busy ? "Registering…" : "Register animal"}
            </Button>
          </div>
        </form>

        <aside className="reg-aside" aria-label="Tips">
          <h2>{mode === "photos" ? "Good photos" : "A good video"}</h2>
          <p>
            {mode === "photos"
              ? "The system builds a profile from what it sees. Clear, varied photos make it more reliable."
              : "The system finds animals in the clip and lets you choose the sharpest frames."}
          </p>
          <ul className="tips">
            {mode === "photos" ? (
              <>
                <li>Show the whole animal, not just the head.</li>
                <li>Take photos from several angles.</li>
                <li>Keep the animal in focus and in daylight.</li>
                <li>Only one animal in each photo.</li>
                <li>Use between {MIN_IMAGES} and {MAX_PHOTOS} photos.</li>
              </>
            ) : (
              <>
                <li>Keep the animal in view and in focus.</li>
                <li>Film in good light with a steady camera.</li>
                <li>Pick frames of one animal only.</li>
                <li>Choose at least {MIN_IMAGES} clear frames.</li>
                <li>The species is set from what the video shows.</li>
              </>
            )}
          </ul>

          <h2 className="aside-sub">Already on your farm</h2>
          {animals.length === 0 ? (
            <p>This will be your first animal.</p>
          ) : (
            <>
              <p>
                {animals.length} {plural(animals.length, "animal")} registered:{" "}
                {herd.map(({ species, count }) => `${count} ${titleCase(species).toLowerCase()}`).join(", ")}.
              </p>
              <ul className="aside-recent">
                {latest.map((animal) => (
                  <li key={animal.animal_id}>
                    <strong>{animal.animal_id}</strong>
                    <span>
                      {animal.name || "Unnamed"} · {formatDate(animal.registered_at)}
                    </span>
                  </li>
                ))}
              </ul>
            </>
          )}
        </aside>
      </div>
    </>
  );
}
