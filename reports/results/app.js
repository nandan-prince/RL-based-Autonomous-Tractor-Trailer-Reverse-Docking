"use strict";

const data = window.resultsData;
const get = (id) => document.getElementById(id);
const groups = {
  "compact-matched": "Matched compact starts",
  "compact-showcase": "Compact showcases",
  "yard-open": "Open yard",
  "yard-stress": "Detour and S-curves",
  "yard-noise-probe": "Noise replays",
};
const outcomes = {
  success: "Docked", out_of_bounds: "Out of bounds",
  time_limit: "Timed out", jackknife: "Jackknifed", collision: "Collision",
};
const rungs = {
  b0: "B0 · Fixed reverse, original reward",
  b0r: "B0r · Fixed reverse, redesigned reward",
  b1: "B1 · Signed speed",
  b2: "B2 · Planned reference routes",
  b3: "B3 · Obstacle training",
  b4: "B4 · Hard-layout fine-tune",
};
const noteKey = "trailer-docking-submission-notes-v1";
let notes;
try {
  notes = JSON.parse(localStorage.getItem(noteKey)) || {};
} catch {
  notes = {};
}
let activeReplay;

function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (className) element.className = className;
  return element;
}

function appendRow(body, items) {
  const row = body.insertRow();
  for (const item of items) {
    const cell = row.insertCell();
    if (item instanceof Node) cell.append(item);
    else cell.textContent = item;
  }
  return row;
}

function methodLabel(key) {
  return key === "nmpc" ? "NMPC" : `PPO · ${key}`;
}

function format(value, decimals) {
  const number = Number(value);
  return value !== "" && Number.isFinite(number) ? number.toFixed(decimals) : "—";
}

function selectReplay(replay) {
  activeReplay = replay;
  const video = get("replay-video");
  video.src = `../../${replay.video}`;
  get("run-label").textContent = replay.case;
  get("run-meta").textContent = [
    methodLabel(replay.method), outcomes[replay.outcome] ?? replay.outcome,
    `Seed ${replay.episode_seed}`, `${format(replay.maneuver_time, 1)} s`,
  ].join(" · ");
  get("video-link").href = video.src;
  get("tracking-link").href = `../../${replay.tracking_csv}`;
  get("run-note").value = notes[replay.video] ?? "";
  get("note-status").textContent = "";
}

function populateFilters() {
  for (const [key, label] of Object.entries(groups)) {
    get("group").add(new Option(label, key));
  }
  for (const key of [...new Set(data.replays.map((row) => row.method))].sort()) {
    get("method").add(new Option(methodLabel(key), key));
  }
  for (const key of [...new Set(data.replays.map((row) => row.outcome))].sort()) {
    get("outcome").add(new Option(outcomes[key] ?? key, key));
  }
}

function renderReplays() {
  const search = get("search").value.trim().toLowerCase();
  const selectors = ["group", "method", "outcome"];
  const tbody = get("replay-rows");
  const matching = data.replays.filter((replay) =>
    selectors.every((key) => !get(key).value || get(key).value === replay[key]) &&
    [replay.case, methodLabel(replay.method), groups[replay.group], replay.episode_seed]
      .join(" ").toLowerCase().includes(search)
  );
  tbody.replaceChildren();
  for (const replay of matching) {
    const name = node("button", replay.case);
    name.type = "button";
    name.addEventListener("click", () => {
      selectReplay(replay);
      const previous = tbody.querySelector('[aria-current="true"]');
      previous?.removeAttribute("aria-current");
      name.closest("tr").setAttribute("aria-current", "true");
      get("replay-video").scrollIntoView({ block: "nearest" });
    });
    const row = appendRow(tbody, [
      name, methodLabel(replay.method),
      node("span", outcomes[replay.outcome] ?? replay.outcome, replay.outcome === "success" ? "dock" : "miss"),
      format(replay.maneuver_time, 1), format(replay.final_dock_distance_m, 2), format(replay.path_mae_m, 2),
    ]);
    if (replay === activeReplay) row.setAttribute("aria-current", "true");
  }
  get("replay-count").textContent = `${matching.length} of ${data.replays.length} runs`;
}

function renderEvidence() {
  const matched = data.replays.filter((replay) => replay.group === "compact-matched");
  const pairedScore = (method) => {
    const runs = matched.filter((replay) => replay.method === method);
    return `${runs.filter((replay) => replay.outcome === "success").length}/${runs.length}`;
  };
  const counts = [
    [data.replays.length, "Gymnasium videos"],
    [new Set(data.replays.map((replay) => replay.case)).size, "Frozen cases"],
    [pairedScore("nmpc"), "Compact NMPC docks"],
    [pairedScore("compact-arc90-final"), "Compact PPO docks"],
  ];
  for (const [value, label] of counts) {
    const card = node("div");
    card.append(node("strong", value), node("span", label));
    get("summary").append(card);
  }
  for (const result of data.noise) {
    appendRow(get("noise-rows"), [
      result.level === "L0" ? "Exact state" : result.level,
      format(result.position, 2),
      result.heading === result.hitch ? result.heading : `${result.heading} / ${result.hitch}`,
      `${result.ppo}/${result.trials}`, `${result.nmpc}/${result.trials}`,
    ]);
  }
  for (const [key, label] of Object.entries(rungs)) {
    const counts = ["open", "obst", "hard"].map((condition) => {
      const result = data.ladder.find((row) => row.rung === key && row.condition === condition);
      return result ? `${result.successes}/${result.episodes}` : "—";
    });
    appendRow(get("ladder-rows"), [label, ...counts]);
  }
  for (const [name, policy] of Object.entries(data.policies)) {
    const link = node("a", name);
    link.href = `../../models/best_policies/${policy.artifact}`;
    appendRow(get("policy-rows"), [
      link, policy.training_scenario, policy.action_size, policy.observation_size,
      policy.source?.experiment_id ?? "—",
    ]);
  }
  get("missing-policy").textContent = Object.entries(data.missing)
    .map(([name, description]) => `${name} · ${description}`).join(" ");
}

get("save-note").addEventListener("click", () => {
  const draft = get("run-note").value.trim();
  if (draft) notes[activeReplay.video] = draft;
  else delete notes[activeReplay.video];
  try {
    localStorage.setItem(noteKey, JSON.stringify(notes));
    get("note-status").textContent = "Saved in this browser.";
  } catch {
    get("note-status").textContent = "Browser storage is unavailable. Export to keep this note.";
  }
});
get("export-notes").addEventListener("click", () => {
  const draft = get("run-note").value.trim();
  const exportData = { ...notes };
  if (draft) exportData[activeReplay.video] = draft;
  else delete exportData[activeReplay.video];
  const url = URL.createObjectURL(new Blob([JSON.stringify(exportData, null, 2)], { type: "application/json" }));
  const link = node("a");
  link.href = url;
  link.download = "trailer-docking-notes.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
get("search").addEventListener("input", renderReplays);
for (const id of ["group", "method", "outcome"]) get(id).addEventListener("change", renderReplays);
populateFilters();
renderEvidence();
selectReplay(data.replays.find((replay) => replay.case === "showcase-arc90-original") ?? data.replays[0]);
renderReplays();
