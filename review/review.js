"use strict";

const element = (id) => document.getElementById(id);
const review = element("review");
const sampleImage = element("image");
const previous = element("previous");
const next = element("next");
const exportButton = element("export");
const choices = {
  correct: [...element("correct").querySelectorAll("button")],
  realism: [...element("realism").querySelectorAll("button")],
};
const token = /^[a-zA-Z0-9_-]{1,80}$/;
const imagePath = /^images\/[a-zA-Z0-9_-]{1,100}\.(?:png|jpe?g|webp)$/;
let round;
let manifestSha;
let storageKey;
let storageAvailable = true;
let index = 0;
let imageReady = false;
const ratings = new Map();

function validateRound(value) {
  if (!value || value.schema !== 1 || typeof value.id !== "string" || !token.test(value.id) ||
      !Array.isArray(value.items) || !value.items.length) {
    throw new Error("Invalid round manifest");
  }
  const ids = new Set();
  for (const item of value.items) {
    if (!item || typeof item.id !== "string" || !token.test(item.id) || ids.has(item.id) ||
        typeof item.text !== "string" || !item.text.trim() ||
        typeof item.image !== "string" || !imagePath.test(item.image)) {
      throw new Error("Invalid sample in round manifest");
    }
    ids.add(item.id);
  }
  return value;
}

function finished(rating) {
  return typeof rating?.correct === "boolean" && Number.isInteger(rating.realism) &&
    rating.realism >= 1 && rating.realism <= 5;
}

function storageFailed() {
  storageAvailable = false;
  element("saved").textContent = "Browser storage is unavailable. Export before closing this page.";
}

function restore() {
  try {
    const saved = JSON.parse(localStorage.getItem(storageKey) ?? "null");
    if (!saved) return;
    for (const item of round.items) {
      const rating = saved.ratings?.[item.id];
      if (!rating) continue;
      const fields = {};
      if (typeof rating.correct === "boolean") fields.correct = rating.correct;
      if (Number.isInteger(rating.realism) && rating.realism >= 1 && rating.realism <= 5) {
        fields.realism = rating.realism;
      }
      if (Object.keys(fields).length) ratings.set(item.id, fields);
    }
    if (Number.isInteger(saved.index) && saved.index >= 0 && saved.index <= round.items.length) {
      index = saved.index;
    }
  } catch {
    storageFailed();
  }
}

function save() {
  if (!storageAvailable) return;
  try {
    localStorage.setItem(storageKey, JSON.stringify({index, ratings: Object.fromEntries(ratings)}));
  } catch {
    storageFailed();
  }
}

function showError(message) {
  element("error").textContent = message;
  element("error").hidden = !message;
}

function refreshControls() {
  const item = round.items[index];
  const rating = ratings.get(item?.id);
  const count = [...ratings.values()].filter(finished).length;
  element("progress").textContent = item
    ? `Line ${index + 1} of ${round.items.length} · ${count} rated`
    : `${count} of ${round.items.length} rated`;
  element("meter").max = round.items.length;
  element("meter").value = count;
  previous.disabled = index === 0;
  next.disabled = !imageReady || !finished(rating);
  next.textContent = index === round.items.length - 1 ? "Finish" : "Next";
  exportButton.disabled = count === 0;
  for (const [field, buttons] of Object.entries(choices)) {
    for (const button of buttons) {
      const selected = field === "correct" ? button.dataset.value === "yes" : Number(button.dataset.value);
      button.setAttribute("aria-pressed", String(rating?.[field] === selected));
      button.disabled = !imageReady;
    }
  }
}

function render() {
  const item = round.items[index];
  review.hidden = !item;
  element("complete").hidden = Boolean(item);
  showError("");
  imageReady = false;
  if (item) {
    element("target-text").textContent = item.text;
    sampleImage.src = item.image;
    imageReady = sampleImage.complete && sampleImage.naturalWidth > 0;
  }
  refreshControls();
}

function move(offset) {
  if ((offset < 0 && index === 0) || (offset > 0 && next.disabled)) return;
  index += offset;
  save();
  render();
  const heading = document.querySelector(index === round.items.length ? "#complete h2" : "h1");
  heading.tabIndex = -1;
  heading.focus({preventScroll: true});
}

function rate(field, value) {
  if (!imageReady || !round.items[index]) return;
  const {id} = round.items[index];
  ratings.set(id, {...ratings.get(id), [field]: value});
  save();
  refreshControls();
}

sampleImage.addEventListener("load", () => {
  if (review.hidden) return;
  imageReady = sampleImage.naturalWidth > 0;
  showError("");
  refreshControls();
});
sampleImage.addEventListener("error", () => {
  if (review.hidden) return;
  imageReady = false;
  showError("This image could not be loaded. Reload the page to try again.");
  refreshControls();
});
for (const button of choices.correct) {
  button.addEventListener("click", () => rate("correct", button.dataset.value === "yes"));
}
for (const button of choices.realism) {
  button.addEventListener("click", () => rate("realism", Number(button.dataset.value)));
}
previous.addEventListener("click", () => move(-1));
next.addEventListener("click", () => move(1));
element("revisit").addEventListener("click", () => move(-1));
document.addEventListener("keydown", (event) => {
  if (review.hidden || event.altKey || event.ctrlKey || event.metaKey || event.repeat) return;
  const key = event.key.toLowerCase();
  if (key === "y" || key === "n") rate("correct", key === "y");
  if (/^[1-5]$/.test(key)) rate("realism", Number(key));
  if (key === "arrowleft" || key === "arrowright") {
    event.preventDefault();
    move(key === "arrowleft" ? -1 : 1);
  }
});

exportButton.addEventListener("click", () => {
  const data = {
    schema: 1,
    round: round.id,
    manifest_sha256: manifestSha,
    ratings: round.items.flatMap(({id}) => {
      const rating = ratings.get(id);
      return finished(rating) ? [{id, ...rating}] : [];
    }),
  };
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2) + "\n"], {type: "application/json"}));
  const link = document.createElement("a");
  link.href = url;
  link.download = `heocr-${round.id}-ratings.json`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

async function load() {
  try {
    const response = await fetch("round.json", {cache: "no-store"});
    if (!response.ok) throw new Error("Unavailable round manifest");
    const bytes = await response.arrayBuffer();
    round = validateRound(JSON.parse(new TextDecoder().decode(bytes)));
    const digest = await crypto.subtle.digest("SHA-256", bytes);
    manifestSha = [...new Uint8Array(digest)].map((value) => value.toString(16).padStart(2, "0")).join("");
    storageKey = `heocr-review-v1:${round.id}:${manifestSha}`;
    restore();
    element("meter").hidden = false;
    element("tools").hidden = false;
    render();
  } catch {
    element("progress").textContent = "Round unavailable";
    showError("Open the round from a private HTTPS or local server with its round.json and images.");
  }
}

load();
