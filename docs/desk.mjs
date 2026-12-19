import { sample, batch, labels, summary, finalLabel, csv } from "./reviews.mjs";
const el = (id) => document.getElementById(id);
function node(tag, text) {
  const n = document.createElement(tag);
  n.textContent = text;
  return n;
}
let rows = batch(sample.join("\n")),
  mode = "Fictional sample",
  topic = "All reviews",
  tone = "",
  limit = 8;
function clear() {
  topic = "All reviews";
  tone = "";
  limit = 8;
  render();
}
function filter(parent, title, count, active, click) {
  const button = node("button", title);
  button.append(node("b", count));
  button.setAttribute("aria-pressed", active);
  button.onclick = () => {
    click();
    limit = 8;
    render();
    [...parent.children]
      .find((n) => n.firstChild.textContent === title)
      ?.focus({ preventScroll: true });
  };
  parent.append(button);
}
function render() {
  el("source").textContent = mode + " · " + rows.length + " reviews";
  const totals = summary(rows);
  el("topics").replaceChildren();
  for (const [name, count] of totals)
    filter(el("topics"), name, count, name === topic, () => {
      topic = name;
    });
  const selected = totals.find((r) => r[0] === topic);
  el("filters").replaceChildren();
  labels.forEach((name, i) =>
    filter(el("filters"), name, selected[i + 2], tone === name, () => {
      tone = tone === name ? "" : name;
    }),
  );
  const shown = rows
    .map((row, id) => ({ row, id }))
    .filter(
      ({ row }) =>
        (topic === "All reviews" || row.tags.includes(topic)) &&
        (!tone || finalLabel(row) === tone),
    );
  el("count").textContent = (tone || "All tones") + " · " + shown.length;
  el("rows").replaceChildren();
  if (!shown.length)
    el("rows").append(
      node("p", "No matches. Clear filters to see all reviews."),
    );
  for (const { row, id } of shown.slice(0, limit)) {
    const card = node("article", "");
    const line = node("div", "");
    line.className = "line";
    line.append(node("small", "#" + (id + 1) + " · " + row.tags.join(" / ")));
    const select = node("select", "");
    select.id = "tone-" + id;
    select.setAttribute("aria-label", "Label for review " + (id + 1));
    select.add(new Option(row.label + " (auto)", ""));
    for (const name of labels) select.add(new Option(name, name));
    select.value = row.override || "";
    select.onchange = () => {
      row.override = select.value || null;
      render();
      const target = el("tone-" + id) || el("clear");
      target.focus({ preventScroll: true });
    };
    line.append(select);
    card.append(line, node("blockquote", row.text));
    const signals = [
      ...row.positive.map((s) => "＋ " + s),
      ...row.negative.map((s) => "− " + s),
    ];
    card.append(node("p", signals.join("   ·   ") || "No matching words"));
    el("rows").append(card);
  }
  el("more").hidden = shown.length <= limit;
}
el("open").onclick = () => el("input").showModal();
el("cancel").onclick = () => el("input").close();
el("input").onclose = () => {
  el("error").textContent = "";
  el("text").value = "";
};
el("apply").onclick = () => {
  try {
    rows = batch(el("text").value);
    mode = "Pasted batch";
    clear();
    el("input").close();
  } catch (e) {
    el("error").textContent = e.message;
  }
};
el("more").onclick = () => {
  limit += 8;
  render();
};
el("clear").onclick = clear;
el("reset").onclick = () => {
  rows = batch(sample.join("\n"));
  mode = "Fictional sample";
  clear();
};
el("export").onclick = () => {
  const link = node("a", "");
  link.href = URL.createObjectURL(
    new Blob([csv(rows)], { type: "text/csv;charset=utf-8" }),
  );
  link.download = "review-totals.csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
};
render();
