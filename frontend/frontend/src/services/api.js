export const API_BASE_URL =
  import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

function describeFailure(data) {
  if (data && typeof data === "object") {
    const detail = data.detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      return detail.map((item) => item?.msg || JSON.stringify(item)).join(" ");
    }
    return JSON.stringify(data);
  }
  return data || "The request failed.";
}

async function request(endpoint, options = {}) {
  let response;

  try {
    response = await fetch(`${API_BASE_URL}${endpoint}`, options);
  } catch {
    const error = new Error(
      `Can't reach the LiveStock service at ${API_BASE_URL}. Check that it is running.`
    );
    error.offline = true;
    throw error;
  }

  const contentType = response.headers.get("content-type");

  const data = contentType?.includes("application/json")
    ? await response.json()
    : await response.text();

  if (!response.ok) {
    const error = new Error(describeFailure(data));
    error.status = response.status;
    throw error;
  }

  return data;
}

// Public URL of a saved wildlife snapshot.
export function evidenceUrl(path) {
  if (!path) return null;
  const filename = String(path).split(/[\\/]/).pop();
  return `${API_BASE_URL}/wildlife-alerts/${encodeURIComponent(filename)}`;
}

export const livestockApi = {
  // Service health check.
  getHealth: () => request("/health"),

  // Send a browser webcam frame to the existing FastAPI YOLO inference route.
  processLiveFrame: (image) =>
    request("/live/frame", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image }),
    }),

  // Get all registered animals
  getAnimals: () => request("/animals/registered"),
  getAlertHistory: (limit = 100) => request(`/history/alerts?limit=${limit}`),
  // Remove saved wildlife alerts. Older services may not support this yet;
  // the app then hides them on this device instead (see AppData).
  deleteAlert: (id) =>
    request(`/history/alerts/${encodeURIComponent(id)}`, { method: "DELETE" }),
  getAnimalHistory: (id, limit = 100) =>
    request(`/history/animals/${encodeURIComponent(id)}?limit=${limit}`),

  // Update an animal
  updateAnimal: (id, details) =>
    request(`/animals/registered/${encodeURIComponent(id)}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(details),
    }),

  // Delete an animal
  deleteAnimal: (id) =>
    request(`/animals/registered/${encodeURIComponent(id)}`, {
      method: "DELETE",
    }),

  // Register an animal using multiple photos
  registerAnimalWithPhotos: (formData) =>
    request("/animals/photos/register", {
      method: "POST",
      body: formData,
    }),

  // Upload a video and extract animal crops
  extractVideoCrops: (videoFile) => {
    const formData = new FormData();
    formData.append("video", videoFile);

    return request("/animals/video/crops", {
      method: "POST",
      body: formData,
    });
  },

  // Register an animal using selected video crops
  registerAnimalFromVideo: (details) =>
    request("/animals/register", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(details),
    }),
};
