// The answer view keeps its original citation and fact rows. Page diagnostics
// remain in the portable JSON for report verification and report extractor.
if (data.verification?.rules) {
  const saved = data.verification;
  const rules = {};
  for (const [id, rule] of Object.entries(saved.rules)) {
    if (!rule.scope || rule.scope[0] === "answer" || isCitation(rule)) rules[id] = rule;
  }
  const visible = rows => rows?.filter(row => Object.hasOwn(rules, row.rule));
  data = {...data, verification: {...saved, rules, rows: visible(saved.rows), cases: visible(saved.cases),
    by_scenario: Object.fromEntries(Object.entries(saved.by_scenario || {}).map(([id, rows]) => [id, visible(rows)]))}};
}
const $ = (id) => document.getElementById(id);
function el(tag, text, cls) {
  const n = document.createElement(tag);
  if (text != null) n.textContent = text;
  if (cls) n.className = cls;
  return n;
}
function option(value, text) {
  const n = el("option", text);
  n.value = value;
  return n;
}
function button(text, action, cls = "text-btn") {
  const n = el("button", text, cls);
  n.type = "button";
  n.onclick = action;
  return n;
}
function details(title) {
  const n = el("details");
  n.append(el("summary", title));
  return n;
}
function modal(title) {
  $("dialog-title").textContent = title;
  $("dialog-body").replaceChildren();
  if (!$("dialog").open) $("dialog").showModal();
  return $("dialog-body");
}
const stepName = (k) => (k === "final" ? "Final answer" : "Answer " + k);
const number = (n) =>
  new Intl.NumberFormat("en-US", { maximumFractionDigits: 1 }).format(n);
const pct = (n, total) => (total ? number((100 * n) / total) + "%" : "—");
const interval = (v, unit) => (v ? v.map(number).join(" to ") + unit : "—");
const percentRange = (v) => (v ? v.map(number).join("–") + "%" : "—");

function setupMetricPicker(labels, webLabels, onSelect) {
  const rank = $("metric-rank"), web = $("metric-web"), compact = $("metric-compact");
  const verify=$("metric-check");
  const checks=Object.keys(labels).filter(key=>key.startsWith("verification:"));
  verify.hidden=!checks.length;
  const ranks = Object.keys(labels).filter(key => key.startsWith("hits@"));
  const keys = ["recommended", ...ranks, "mentioned", ...checks, ...Object.keys(webLabels)]
    .filter(key => Object.hasOwn(labels, key));
  for (const key of keys) {
    compact.add(option(key, labels[key]));
    if (checks.includes(key)) verify.add(option(key,labels[key]));
    if (key.startsWith("hits@")) rank.add(option(key, labels[key]));
    if (Object.hasOwn(webLabels, key)) web.add(option(key, labels[key]));
  }
  rank.hidden = !ranks.length;
  web.hidden = !Object.keys(webLabels).length;
  $("metric-r").onclick = () => onSelect("recommended");
  $("metric-m").onclick = () => onSelect("mentioned");
  for (const select of [web, rank, verify, compact]) select.onchange = event => onSelect(event.target.value);
  return metric => {
    $("metric-r").setAttribute("aria-pressed", metric === "recommended");
    $("metric-m").setAttribute("aria-pressed", metric === "mentioned");
    const ranked = metric.startsWith("hits@"), webEvent = Object.hasOwn(webLabels, metric);
    rank.value = ranked ? metric : "";
    rank.dataset.active = String(ranked);
    verify.value = checks.includes(metric) ? metric : "";
    verify.dataset.active=String(checks.includes(metric));
    web.value = webEvent ? metric : "";
    web.dataset.active = String(webEvent);
    compact.value = metric;
  };
}

const gradeLabels = {
  match: "Correct", mismatch: "Incorrect", not_stated: "Not stated",
  ambiguous: "Ambiguous", not_exposed: "Module not presented", technical_unknown: "Technical unknown"
};
const readLabels = { module_answer: "Module answer", final_answer: "Final answer", each_answer: "Every reply" };
function isCitation(rule) {
  return rule?.type === "citations" || (rule?.type === "sources" && rule.scope?.[0] === "linked");
}
function checkGrade(rule, status) {
  if (isCitation(rule)) {
    if (status === "match") return "Cited";
    if (status === "mismatch") return "Not cited";
  }
  return gradeLabels[status];
}
function citationLink(url) {
  const link = el("a", url, "citation-link");
  if (/^https?:\/\//i.test(url)) {
    link.href = url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
  }
  return link;
}
function citationEvidence(box, grade) {
  for (const url of grade.matched_urls || [])
    box.append(el("small", "Cited page", "small"), citationLink(url));
}
function referenceLabel(rule, prefix = "", cls = "small") {
  if (!isCitation(rule)) return el("small", prefix + referenceText(rule), cls);
  const label = el("small", prefix, cls);
  const n = rule.any_of.length;
  const count = n + (n === 1 ? " source" : " sources");
  const open = button(count, () => {
    const body = modal("Expected sources · " + factName(rule));
    body.append(el("p", n === 1 ? "A link to this page counts as a citation." :
      "A link to any one of these pages counts as a citation.", "small"));
    const list = el("ol", null, "citation-sources");
    for (const url of rule.any_of) {
      const item = el("li");
      item.append(citationLink(url));
      list.append(item);
    }
    body.append(list);
  }, "text-btn under source-count");
  open.setAttribute("aria-haspopup", "dialog");
  open.setAttribute("aria-label", "View " + count + " for " + factName(rule));
  label.append(open);
  return label;
}
function recordText(fields) {
  function describe(value) {
    if (value == null) return "unspecified";
    if (typeof value === "object") return value.all;
    if (typeof value === "number" && Number.isSafeInteger(value)) return number(value);
    return String(value);
  }
  const entries = Object.entries(fields);
  if (entries.length === 1 && entries[0][0] === "fact") return describe(entries[0][1]);
  return entries.map(([name, value]) => name.replaceAll("_", " ") + " = " + describe(value)).join(" · ");
}
function referenceText(rule) {
  const x = rule.expected;
  if (rule.module === "record") return recordText(x);
  if (rule.module === "field") {
    if (Object.hasOwn(x, "const")) return JSON.stringify(x.const);
    const terms = [];
    if (x.enum) terms.push("one of " + x.enum.map(v => JSON.stringify(v)).join(", "));
    for (const [key, symbol] of [["minimum","≥"], ["maximum","≤"], ["exclusiveMinimum",">"], ["exclusiveMaximum","<"]]) {
      if (Object.hasOwn(x, key)) terms.push(symbol + " " + x[key]);
    }
    if (Object.hasOwn(x, "minLength")) terms.push("at least " + x.minLength + " characters");
    if (Object.hasOwn(x, "maxLength")) terms.push("at most " + x.maxLength + " characters");
    return terms.length ? terms.join(" · ") : (x.format || x.type) + " value";
  }
  if (rule.module !== "price") return x.value + " " + x.unit;
  return [x.amount + " " + x.currency, x.per && (x.per.value + " " + x.per.unit), x.period].filter(Boolean).join(" / ");
}

function showNormalization(box, grade) {
  for (const [i, step] of (grade.normalization || []).entries()) {
    if (step.selection) {
      const raw = recordText(step.raw), value = recordText(step.normalized);
      const label = {other_context:"Other context", qualified:"Qualified", no_value:"No value"}[step.selection] || "Observed";
      box.append(el("p", label + " · " + (raw === value ? raw : raw + " → " + value)));
      const claim = grade.claims?.[i];
      const quotes = new Set();
      for (const part of [claim?.subject, ...Object.values(claim?.fields || {})]) {
        for (const item of [part, ...(part?.headers || [])]) {
          if (item?.quote) quotes.add(item.ref + " · “" + item.quote + "”");
        }
      }
      for (const quote of quotes) box.append(el("blockquote", quote));
      continue;
    }
    const raw = String(step.raw);
    const value = step.normalized == null ? "Unresolved" : String(step.normalized);
    box.append(el("p", "Observed · " + (raw === value ? raw : raw + " → " + value)));
  }
}

function formattedReply(blob, fallback) {
  const box = el("div", null, "reply-markdown");
  const markup = data.reply_html?.[blob];
  if (!markup || typeof HTMLTemplateElement === "undefined") {
    box.textContent = data.texts[blob] || fallback || "Reply unavailable";
    return box;
  }
  // A local file picker can also load a report supplied by someone else.
  const template = document.createElement("template");
  template.innerHTML = markup;
  const tags = new Set("p br hr em strong blockquote ol ul li pre code h1 h2 h3 h4 h5 h6 table thead tbody tr th td a".split(" "));
  function copy(parent, node) {
    if (node.nodeType === 3) { parent.append(node.textContent); return; }
    if (!tags.has(node.localName)) return;
    const child = el(node.localName);
    if (node.localName === "a" && /^https?:\/\//i.test(node.getAttribute("href") || "")) {
      child.href = node.getAttribute("href");
      if (node.title) child.title = node.title;
    }
    if (node.localName === "ol" && node.hasAttribute("start")) child.start = node.start;
    for (const nested of node.childNodes) copy(child, nested);
    parent.append(child);
  }
  for (const node of template.content.childNodes) copy(box, node);
  return box;
}
