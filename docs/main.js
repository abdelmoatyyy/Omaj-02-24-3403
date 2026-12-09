// Project page: fills the tables from data/site.json and starts the 3D view.
import { createScene } from "./scene.js";

const $ = (s) => document.querySelector(s);
const f3 = (v) => (v == null ? "" : v.toFixed(3));
const LABELS = ["equivalence", "forward", "backward", "other"];
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const top = (p) => p.indexOf(Math.max(...p));

// On GitHub Pages the address tells us which repository this is.
const user = location.hostname.match(/^(.+)\.github\.io$/)?.[1];
const repo = location.pathname.split("/")[1];
if (user && repo) {
  const url = `https://github.com/${user}/${repo}`;
  $("#repo-link").href = url;
  $("#clone").textContent = `git clone ${url}\ncd ${repo}`;
}
$("#flip").addEventListener("click", (e) => e.currentTarget.classList.toggle("turned"));

const data = await (await fetch("data/site.json")).json();
fillText(data);
startHero(data);

function table(el, head, rows) {
  el.innerHTML = `<thead><tr>${head.map((h) => `<th scope="col">${h}</th>`).join("")}</tr></thead><tbody>${rows
    .map((r) => `<tr class="${r.strong ? "strong" : ""}">${r.cells.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody>`;
}

function fillText(d) {
  const list = (a) => new Intl.ListFormat("en").format(a);
  $("#status").textContent = `These results combine ${list(d.status.models)}.` +
    (d.status.incomplete.length ? ` ${list(d.status.incomplete)} is not included yet, because its training is not complete.` : "");
  table($("#final-table"), ["Track", "Weighted F1", "95% interval", "SoftCons", "HardCons"], d.final.map((r) => ({
    cells: [r.Track, f3(r["Dev Weighted F1"]), `${f3(r.lo)} to ${f3(r.hi)}`, f3(r["Dev SoftCons"]), f3(r["Dev HardCons"])] })));
  const ab = d.ablation;
  table($("#ablation-table"), ["Variant", "Weighted F1", "SoftCons", "HardCons"], ab.map((r, i) => ({
    strong: i === 0, cells: [esc(r.variant), f3(r["dev Weighted F1"]), f3(r["dev SoftCons"]), f3(r["dev HardCons"])] })));
  const one = ab.find((r) => r.variant.startsWith("One input")), off = ab.find((r) => r.variant.startsWith("No NEG"));
  $("#ablation-text").textContent = `Reading both orders matters most for consistency: HardCons is ${f3(ab[0]["dev HardCons"])} with two readings and ${f3(one["dev HardCons"])} with one. ` +
    `Shifting the score of “other” changes little: without it, Weighted F1 is ${f3(off["dev Weighted F1"])} and HardCons ${f3(off["dev HardCons"])}.`;

  const later = (r) => (r.Status === "done" ? null : "not trained yet");
  table($("#training-table"), ["Change", "Weighted F1", "HardCons", "English", "Spanish", "Basque", "Mixed"], d.training_ablation.map((r) => ({
    cells: later(r) ? [esc(r.Variant), `<span class="wait">${later(r)}</span>`, "", "", "", "", ""]
      : [esc(r.Variant), f3(r["Dev Weighted F1"]), f3(r["Dev HardCons"]), f3(r["Dev F1 English"]), f3(r["Dev F1 Spanish"]), f3(r["Dev F1 Basque"]), f3(r["Dev F1 Mixed"])] })));
  table($("#seed-table"), ["Seed", "Weighted F1", "SoftCons", "HardCons"], d.seeds.map((r) => ({
    strong: typeof r.Seed === "string", cells: r.Status && r.Status !== "done" ? [r.Seed, `<span class="wait">not trained yet</span>`, "", ""]
      : [esc(r.Seed), f3(r["Dev Weighted F1"]), f3(r["Dev SoftCons"]), f3(r["Dev HardCons"])] })));
  const sum = (k) => d.errors[k].English + d.errors[k].Spanish + d.errors[k].Basque;
  const total = d.errors.reduce((s, _, i) => s + sum(i), 0);
  $("#error-text").textContent = `Direction itself is almost solved: in the three single-language tracks, only ${sum(3)} of ${total} errors confuse forward with backward. ` +
    `Most errors, ${sum(0) + sum(1)}, are about whether a pair belongs to “other” at all. ${d.hard_pairs} of ${d.dev_pairs} pairs fail in all three languages.`;
  $("#examples").innerHTML = d.hard_examples.map((e) => `<li><b>${esc(e.text1)} / ${esc(e.text2)}</b><span>True: ${nice(e.label)}. Predicted: ${nice(e.predicted)}.</span></li>`).join("");
  const L = ["English", "Spanish", "Basque"];
  $("#langs").innerHTML = `<table><thead><tr><th></th>${L.map((l) => `<th scope="col">${l}</th>`).join("")}</tr></thead><tbody>${d.by_language
    .map((r, i) => `<tr><th scope="row">${L[i]}</th>${r.map((v) => {
      const k = Math.min(1, Math.max(0, (v - 0.72) / 0.16));
      return `<td style="background:color-mix(in srgb,var(--ink) ${Math.round(k * 95 + 5)}%,#fff);color:${k > 0.55 ? "#fff" : "var(--ink)"}">${v.toFixed(2)}</td>`;
    }).join("")}</tr>`).join("")}</tbody></table><p class="note">Rows: language of phrase 1. Columns: language of phrase 2.</p>`;
  drawChart(d.systems);
}
function nice(l) { return { EQUIVALENCE: "equivalence", FORWARD_ENTAILMENT: "forward", BACKWARD_ENTAILMENT: "backward", NEGATIVE_OTHER: "other" }[l]; }

// Dot chart: one band per track, one dot per system, slightly apart so that close scores stay visible.
function drawChart(systems) {
  const tracks = ["English", "Spanish", "Basque", "Mixed"], show = systems.filter((s) => s.System !== "Random");
  const color = { Majority: "#a9b6c4", "TF-IDF": "#7f90a3", "XLM-R large": "#1769d2", "mDeBERTa base": "#e0a100", Ensemble: "#d4286e" };
  const narrow = innerWidth < 700, W = narrow ? 420 : 1000, left = narrow ? 70 : 90, x = (v) => left + v * (W - left - 20), row = 72, H = tracks.length * row + 34;
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Weighted F1 of every system by track. The numbers are in the README.">`;
  for (const v of [0, 0.2, 0.4, 0.6, 0.8, 1]) s += `<line x1="${x(v)}" x2="${x(v)}" y1="8" y2="${H - 30}" stroke="#a9c1d2"/><text x="${x(v)}" y="${H - 8}" text-anchor="middle">${v.toFixed(1)}</text>`;
  tracks.forEach((t, i) => {
    const y = 8 + row * (i + 0.5);
    s += `<text x="0" y="${y + 5}">${t}</text><line x1="${x(0)}" x2="${x(1)}" y1="${y}" y2="${y}" stroke="#a9c1d2"/>`;
    show.forEach((m, j) => { s += `<circle cx="${x(m[t])}" cy="${y + (j - (show.length - 1) / 2) * 11}" r="${m.System === "Ensemble" ? 8 : 6}" fill="${color[m.System]}" stroke="#eaf2f6" stroke-width="2"><title>${m.System}, ${t}: ${f3(m[t])}</title></circle>`; });
  });
  $("#chart").innerHTML = s + `</svg><ul class="key">${show.map((m) => `<li style="--c:${color[m.System]}">${m.System}</li>`).join("")}</ul>`;
}

function startHero(d) {
  let lang = "English", view = "given";
  const scene = createScene($("#stage"), [...document.querySelectorAll(".corner")], showTip);
  if (!scene) $("#stage").innerHTML = "";
  const update = (instant) => {
    const pts = d.points[lang], rev = pts.filter((p) => p.y !== 3), flip = [0, 2, 1, 3];
    const agree = rev.filter((p) => top(p.given) !== 3 && top(p.swapped) === flip[top(p.given)]).length;
    $("#caption").textContent = {
      given: `Each point is one of ${pts.length} ${lang} phrase pairs from the development set. The closer it is to a corner, the surer the model is of that label.`,
      swapped: `Now the model reads the phrases in the other order, and forward and backward should trade places. ${agree} of the ${rev.length} reversible pairs give a matching answer.`,
      both: "The system adds the two readings, so a doubtful answer in one order can be corrected by the other.",
    }[view];
    scene?.show(pts, view, instant);
    for (const b of document.querySelectorAll("[data-lang]")) b.setAttribute("aria-pressed", b.dataset.lang === lang);
    for (const b of document.querySelectorAll("[data-view]")) b.setAttribute("aria-pressed", b.dataset.view === view);
  };
  document.querySelector(".panel").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    if (b.dataset.lang) lang = b.dataset.lang; else view = b.dataset.view;
    update(false);
  });
  update(true);

  function showTip(i, px, py) {
    const tip = $("#tip");
    if (i == null) return (tip.hidden = true);
    const p = d.points[lang][i], sw = view === "swapped", truth = sw ? [0, 2, 1, 3][p.y] : p.y, guess = top(p[view]);
    tip.innerHTML = `<b>${esc(sw ? p.b : p.a)}</b><b>${esc(sw ? p.a : p.b)}</b><span>True: ${LABELS[truth]}. Model: ${LABELS[guess]}.</span>`;
    tip.hidden = false;
    const box = document.querySelector(".hero").getBoundingClientRect();
    const x = Math.min(px - box.left + 16, box.width - tip.offsetWidth - 12), y = Math.min(py - box.top + 16, box.height - tip.offsetHeight - 12);
    tip.style.transform = `translate(${Math.max(8, x)}px,${y}px)`;
  }
}
