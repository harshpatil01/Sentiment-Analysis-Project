import { sample, analyse } from "./reviews.mjs";

// Hero "incoming" panel: replays the fictional sample one review at a time,
// labelled by the same rules as the desk below. Text is set with textContent.
const SHOW = 4;
const EVERY_MS = 2400;
const list = document.getElementById("inbox");
const count = document.getElementById("inbox-count");
const pause = document.getElementById("inbox-pause");
const dot = document.querySelector(".inbox h2 i");
const rows = sample.map(analyse);
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
let next = 0;
let timer = 0;
let paused = false;

function item(row, fresh) {
  const li = document.createElement("li");
  li.dataset.tone = row.label;
  if (fresh) li.className = "new";
  const tone = document.createElement("span");
  tone.textContent = row.label;
  const text = document.createElement("q");
  text.textContent = row.text;
  const tags = document.createElement("small");
  tags.textContent = row.tags.join(" · ").toUpperCase();
  li.append(tone, text, tags);
  return li;
}
function push(fresh) {
  list.prepend(item(rows[next], fresh));
  while (list.children.length > SHOW) list.lastElementChild.remove();
  next = (next + 1) % rows.length;
  count.textContent = `${next || rows.length} of ${rows.length} triaged`;
}
function sync() {
  clearInterval(timer);
  const live = !paused && !reduced.matches;
  dot.classList.toggle("on", live);
  pause.hidden = reduced.matches;
  pause.textContent = paused ? "Play" : "Pause";
  if (live) timer = setInterval(() => push(true), EVERY_MS);
}
for (let i = 0; i < SHOW; i++) push(false);
pause.addEventListener("click", () => {
  paused = !paused;
  sync();
});
reduced.addEventListener("change", sync);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) clearInterval(timer);
  else sync();
});
sync();
