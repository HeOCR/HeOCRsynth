"use strict";

const element = (id) => document.getElementById(id);
const review = element("review");
const sampleImage = element("image");
const previous = element("previous");
const next = element("next");
const retry = element("retry");
const pending = [];
const choices = {
  correct: [...element("correct").querySelectorAll("button")],
  realism: [...element("realism").querySelectorAll("button")],
};
const token = /^[a-zA-Z0-9_-]{1,80}$/;
const imagePath = /^images\/[a-zA-Z0-9_-]{1,100}\.(?:png|jpe?g|webp)$/;
let round;
let manifestSha;
let saving = false;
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

function identity() {
  return {schema: 1, round: round.id, manifest_sha256: manifestSha};
}

async function post(change) {
  const response = await fetch("ratings", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({...identity(), ...change}),
    keepalive: true,
  });
  if (!response.ok) throw new Error("Rating was not saved");
  return response.json();
}

async function restore() {
  const response = await fetch("ratings", {cache: "no-store"});
  if (!response.ok) throw new Error("Ratings are unavailable");
  let saved = await response.json();
  if (saved.round !== round.id || saved.manifest_sha256 !== manifestSha) {
    throw new Error("Ratings belong to a different round");
  }
  // Import choices from an older page on this origin. The server keeps any
  // fields it already has, including any edits made in another tab.
  let legacy;
  const storageKey = `heocr-review-v1:${round.id}:${manifestSha}`;
  try {
    legacy = JSON.parse(localStorage.getItem(storageKey) ?? "null");
  } catch {
    // The disk-backed review works when legacy browser storage is unavailable.
  }
  if (legacy) {
    const oldRatings = round.items.flatMap(({id}) => {
      const old = legacy.ratings?.[id];
      const row = {id};
      if (typeof old?.correct === "boolean") row.correct = old.correct;
      if (Number.isInteger(old?.realism) && old.realism >= 1 && old.realism <= 5) {
        row.realism = old.realism;
      }
      return Object.keys(row).length > 1 ? [row] : [];
    });
    if (oldRatings.length) {
      const position = Number.isInteger(legacy.index) && legacy.index >= 0 && legacy.index <= round.items.length
        ? legacy.index : 0;
      saved = await post({legacy: oldRatings, index: position});
      try {
        localStorage.removeItem(storageKey);
      } catch {
        // The import is idempotent if browser storage remains read-only.
      }
    }
  }
  index = saved.index;
  for (const {id, ...rating} of saved.ratings) ratings.set(id, rating);
}

async function flush() {
  if (saving || !pending.length) return;
  saving = true;
  retry.hidden = true;
  element("saved").textContent = "Saving…";
  try {
    while (pending.length) {
      await post(pending[0]);
      pending.shift();
    }
    element("saved").textContent = "Saved";
  } catch {
    element("saved").textContent = "Changes could not be saved. Retry before closing this page.";
    retry.hidden = false;
  } finally {
    saving = false;
  }
}

function save(change) {
  pending.push(change);
  void flush();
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
  save({index});
  render();
  const heading = document.querySelector(index === round.items.length ? "#complete h2" : "h1");
  heading.tabIndex = -1;
  heading.focus({preventScroll: true});
}

function rate(field, value) {
  if (!imageReady || !round.items[index]) return;
  const {id} = round.items[index];
  ratings.set(id, {...ratings.get(id), [field]: value});
  save({change: {id, [field]: value}});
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

retry.addEventListener("click", flush);
window.addEventListener("beforeunload", (event) => {
  if (!pending.length) return;
  event.preventDefault();
  event.returnValue = "";
});

async function load() {
  try {
    const response = await fetch("round.json", {cache: "no-store"});
    if (!response.ok) throw new Error("Unavailable round manifest");
    const bytes = await response.arrayBuffer();
    round = validateRound(JSON.parse(new TextDecoder().decode(bytes)));
    const digest = await crypto.subtle.digest("SHA-256", bytes);
    manifestSha = [...new Uint8Array(digest)].map((value) => value.toString(16).padStart(2, "0")).join("");
    await restore();
    element("meter").hidden = false;
    element("tools").hidden = false;
    render();
  } catch {
    element("progress").textContent = "Round unavailable";
    showError("Open the round with its private review server.");
  }
}

load();
