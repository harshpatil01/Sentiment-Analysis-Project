export const sample = [
  "The coffee tastes great, but the bag arrived torn.",
  "My second delivery was late and the box was crushed.",
  "Fresh biscuits, excellent value. I would order again.",
  "The tea is too bitter. I’m disappointed with the taste.",
  "The new recipe seems different from last month.",
  "Support was helpful and the refund was fast.",
  "The seal was broken and the contents leaked.",
  "The price is too expensive for this size.",
  "I love the flavour and the packaging is sturdy.",
  "Delivery was not fast, but the product is good.",
  "I ordered the smaller bag this time.",
  "Customer service never replied. Awful experience.",
];
export const labels = ["Negative", "Mixed", "Unclear", "Positive"];
const good = new Set(
  "good excellent great love loved fresh delicious helpful affordable perfect fast nice amazing sturdy tasty happy easy".split(
    " ",
  ),
);
const bad = new Set(
  "bad poor awful terrible slow stale broken late overpriced expensive crushed damaged leaking leaked torn disappointed disappointing bitter hate hated bland missing rude worse worst horrible".split(
    " ",
  ),
);
const topics = [
  [
    "Packaging",
    /\b(box|seal|packaging|bag|bottle|leaked|leaking|torn|crushed)\b/i,
  ],
  ["Delivery", /\b(delivery|shipping|arrived|courier|shipment|late)\b/i],
  [
    "Taste",
    /\b(tastes?|flavou?rs?|bitter|stale|fresh|delicious|bland|recipe|tasty)\b/i,
  ],
  ["Value", /\b(price|value|overpriced|cost|expensive|affordable)\b/i],
  ["Service", /\b(service|support|refund|replied|helpful|rude)\b/i],
];
export function analyse(text) {
  const tokens =
    text
      .toLowerCase()
      .replaceAll("’", "'")
      .match(/[a-z]+(?:'[a-z]+)?|[.,!?;:]/g) || [];
  const positive = [],
    negative = [];
  tokens.forEach((word, i) => {
    if (!good.has(word) && !bad.has(word)) return;
    const previous = tokens[i - 1];
    const negated = [
      "not",
      "never",
      "no",
      "isn't",
      "wasn't",
      "don't",
      "didn't",
    ].includes(previous);
    const target = good.has(word) !== negated ? positive : negative;
    target.push(negated ? previous + " " + word : word);
  });
  const label = positive.length
    ? negative.length
      ? "Mixed"
      : "Positive"
    : negative.length
      ? "Negative"
      : "Unclear";
  const tags = topics
    .filter(([, pattern]) => pattern.test(text))
    .map(([name]) => name);
  return {
    text,
    label,
    positive,
    negative,
    tags: tags.length ? tags : ["Other"],
    override: null,
  };
}
export function batch(text) {
  if (text.length > 200000)
    throw Error("Keep the batch under 200,000 characters.");
  const lines = text
    .split(/\r?\n/)
    .map((x) => x.trim())
    .filter(Boolean);
  if (!lines.length || lines.length > 500)
    throw Error("Paste 1–500 reviews, one per line.");
  return lines.map(analyse);
}
export const finalLabel = (row) => row.override ?? row.label;
export function summary(rows) {
  const names = ["All reviews", ...topics.map(([name]) => name), "Other"];
  return names.map((name) => {
    const items =
      name === "All reviews" ? rows : rows.filter((r) => r.tags.includes(name));
    return [
      name,
      items.length,
      ...labels.map(
        (label) => items.filter((r) => finalLabel(r) === label).length,
      ),
      items.filter((r) => r.override !== null).length,
    ];
  });
}
export function csv(rows) {
  return [["Topic", "Reviews", ...labels, "Manual labels"], ...summary(rows)]
    .map((row) => row.join(","))
    .join("\r\n");
}
