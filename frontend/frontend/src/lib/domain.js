import { parseDate, titleCase } from "./format";

export const SPECIES = ["cow", "buffalo", "goat", "sheep", "camel"];

export function withinHours(value, hours) {
  const date = parseDate(value);
  return !!date && Date.now() - date.getTime() <= hours * 3600 * 1000;
}

export function timestampOf(item) {
  return parseDate(item?.timestamp)?.getTime() ?? 0;
}

export function countBySpecies(animals) {
  const counts = new Map();
  animals.forEach((animal) => {
    const key = animal.species?.toLowerCase();
    if (key) counts.set(key, (counts.get(key) || 0) + 1);
  });
  return [...counts.entries()]
    .map(([species, count]) => ({ species, count }))
    .sort((a, b) => b.count - a.count || a.species.localeCompare(b.species));
}

// Count items by any key, biggest group first.
export function countBy(items, getKey) {
  const counts = new Map();
  items.forEach((item) => {
    const key = getKey(item);
    if (key) counts.set(key, (counts.get(key) || 0) + 1);
  });
  return [...counts.entries()]
    .map(([key, count]) => ({ key, count }))
    .sort((a, b) => b.count - a.count || String(a.key).localeCompare(String(b.key)));
}

function localKey(date) {
  const pad = (n) => String(n).padStart(2, "0");
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`;
}

// The last `days` calendar days (oldest first) with how many items fall on each.
export function lastDays(items, days = 7) {
  const today = new Date();
  const buckets = [];
  for (let i = days - 1; i >= 0; i -= 1) {
    const date = new Date(today.getFullYear(), today.getMonth(), today.getDate() - i);
    buckets.push({
      key: localKey(date),
      label: date.toLocaleDateString("en-IN", { weekday: "long", day: "numeric", month: "short" }),
      short: i === 0 ? "Today" : date.toLocaleDateString("en-IN", { weekday: "short" }),
      count: 0,
    });
  }
  const index = new Map(buckets.map((bucket) => [bucket.key, bucket]));
  items.forEach((item) => {
    const date = parseDate(item.timestamp);
    const bucket = date && index.get(localKey(date));
    if (bucket) bucket.count += 1;
  });
  return buckets;
}

// The hour of day with the most items, or null when there is nothing to say.
export function busiestHour(items) {
  const hours = new Array(24).fill(0);
  let total = 0;
  items.forEach((item) => {
    const date = parseDate(item.timestamp);
    if (date) {
      hours[date.getHours()] += 1;
      total += 1;
    }
  });
  if (total < 3) return null;
  const max = Math.max(...hours);
  return { hour: hours.indexOf(max), count: max };
}

export function hourLabel(hour) {
  const next = (hour + 1) % 24;
  const fmt = (h) => {
    const suffix = h >= 12 ? "pm" : "am";
    const twelve = h % 12 === 0 ? 12 : h % 12;
    return `${twelve} ${suffix}`;
  };
  return `${fmt(hour)} to ${fmt(next)}`;
}

export const isWildlifeAlert = (alert) => alert.category === "intrusion";

// Short name for a live detection: the registered ID when known.
export function detectionTitle(detection) {
  if (detection.identity_status === "registered" && detection.animal_id) {
    return detection.animal_id;
  }
  if (detection.identity_status === "review" && detection.animal_id) {
    return `Review ${detection.animal_id}`;
  }
  if (detection.identity_status === "unknown") {
    return `Unknown ${detection.animal}`;
  }
  return titleCase(detection.animal);
}

// Download rows as a spreadsheet-friendly CSV file.
export function downloadCsv(filename, headers, rows) {
  const escape = (value) => {
    const text = value == null ? "" : String(value);
    return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
  };
  const body = [headers, ...rows].map((row) => row.map(escape).join(",")).join("\r\n");
  const blob = new Blob([`﻿${body}`], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}
