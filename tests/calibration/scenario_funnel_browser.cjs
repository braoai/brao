// Exercise the published viewer with its sibling JSON and its click handlers offline.
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");
const folder = fs.statSync(process.argv[2]).isDirectory() ? process.argv[2] : path.dirname(process.argv[2]);
const html = fs.readFileSync(path.join(folder, "funnel.html"), "utf8");
const data = JSON.parse(fs.readFileSync(path.join(folder, "report.json"), "utf8"));

class Element {
  constructor(tag = "div") {
    this.tag = tag;
    this.children = [];
    this.dataset = {};
    this.style = {};
    this.classList = { add() {}, toggle() {} };
  }
  append(...items) {
    for (const item of items) {
      this.children.push(item);
      if (item instanceof Element) item.parentElement = this;
    }
  }
  addEventListener(type, handler) { this["on" + type] = handler; }
  get lastElementChild() { return this.children.at(-1); }
  get firstElementChild() { return this.children[0]; }
  remove() {
    this.parentElement.children = this.parentElement.children.filter(item => item !== this);
  }
  add(item) {
    this.append(item);
  }
  child(tag) {
    const result = new Element(tag);
    this.append(result);
    return result;
  }
  createTHead() {
    return this.child("thead");
  }
  createTBody() {
    return this.child("tbody");
  }
  get tBodies() {
    return this.children.filter(c => c.tag === "tbody");
  }
  insertRow() {
    return this.child("tr");
  }
  insertCell() {
    return this.child("td");
  }
  get rows() {
    return this.children.filter((c) => c.tag === "tr");
  }
  get cells() {
    return this.children.filter((c) => ["td", "th"].includes(c.tag));
  }
  get firstChild() {
    return this.children[0];
  }
  replaceChildren(...items) {
    this.children = [];
    this.append(...items);
  }
  set textContent(text) {
    this.children = [String(text)];
  }
  get textContent() {
    return this.children.map((c) => c.textContent ?? c).join(" ");
  }
  *elements() {
    yield this;
    for (const child of this.children) if (child instanceof Element) yield* child.elements();
  }
  setAttribute() {}
  removeAttribute() {}
  showModal() {}
  click() {
    this.onclick?.();
  }
  focus() {}
  scrollIntoView() {}
}
const elements = new Map();
function element(id) {
  if (elements.has(id)) return elements.get(id);
  for (const root of elements.values()) {
    const found = Array.from(root.elements()).find((child) => child.id === id);
    if (found) return found;
  }
  elements.set(id, new Element());
  return elements.get(id);
}
let download;
function inspectSources(area, label) {
  const count = [...area.elements()].find(item => item.tag === "button" &&
    item.className.includes("source-count") && (!label || item.textContent === label));
  if (!count) return null;
  count.click();
  const links = [...element("dialog-body").elements()].filter(item => item.tag === "a");
  return {
    count: count.textContent, title: element("dialog-title").textContent,
    urls: links.map(link => link.href), labels: links.map(link => link.textContent)
  };
}
const location = { hash: "#view=discovery" };
const windowEvents = new Map();
const context = vm.createContext({
  data,
  document: {
    getElementById: element,
    querySelector: element,
    body: new Element(),
    createElement: (tag) => new Element(tag),
    createElementNS: (_, tag) => new Element(tag),
    createDocumentFragment: () => new Element(),
  },
  window: { addEventListener(type, fn) { windowEvents.set(type, fn); } },
  history: {
    replaceState(_, __, hash) {
      location.hash = hash;
    },
  },
  location,
  URLSearchParams,
  Blob,
  setTimeout() {},
  URL: {
    createObjectURL(blob) {
      download = blob;
      return "blob:local";
    },
  },
});
const script = html.split("<script>")[1].split("</script>")[0];
if (process.argv[3] === "verification-metric") {
  location.hash = process.argv[5] || "";
  vm.runInContext(script.split("const statusLine =")[0] + "\nrenderReport(data)", context);
  const picker = element("metric-check");
  picker.value = process.argv[4];
  picker.onchange({target: picker});
  const result = {
    hidden: picker.hidden, active: picker.dataset.active, metric: element("metric-compact").value,
    rows: element("rank-rows").textContent,
    web: element("metric-web").children.map(o => o.value),
  };
  const last = [...element("rank-rows").elements()].find(e => e.className === "final-row");
  if (last) [...last.elements()].find(e => e.className === "rate")?.click();
  result.detail = element("dialog-body").textContent;
  result.checks = [...element("verification-results").elements()]
    .filter(row => row.tag === "tr" && row.dataset.rule)
    .map(row => ({rule: row.dataset.rule, read: row.dataset.read, span: row.cells[0].rowSpan,
      cells: row.cells.map(cell => cell.textContent)}));
  element("metric-r").click();
  result.reset = picker.dataset.active;
  return process.stdout.write(JSON.stringify(result));
}
if (process.argv[3] === "primary") {
  const p = data.primary.comparisons[0];
  const prefix = data.primary.collection === "scenarios" ? "scenario:" : "";
  location.hash = "#" + new URLSearchParams({view:"compare", a:prefix+p.a, b:prefix+p.b});
  vm.runInContext(script.split("const statusLine =")[0] + "\nrenderReport(data)", context);
  return process.stdout.write(JSON.stringify({
    panel: element("primary-comparisons").textContent, rows: element("rank-rows").textContent
  }));
}
if (process.argv[3] === "provider-labels") {
  location.hash = "";
  vm.runInContext(script.split("const statusLine =")[0] + "\nrenderReport(data)", context);
  const headers = data.groups.map((group, i) => {
    const select = [...element("report-scope").elements()].find(e => e.tag === "select");
    select.value = String(i);
    select.onchange();
    return element("meta").textContent;
  });
  return process.stdout.write(JSON.stringify(headers));
}
if (process.argv[3] === "enumeration") {
  location.hash = "";
  vm.runInContext(script.split("const statusLine =")[0] + "\nrenderReport(data)", context);
  const snapshot = () => ({
    table: element("table-head").textContent,
    headings: element("rank-rows").rows.map(r => r.firstChild.textContent),
    details: [...element("rank-rows").elements()].filter(r => r.dataset.detail).map(r => [r.dataset.detail, r.firstChild.textContent]),
    cards: element("paths").children.length,
    outline: element("paths").textContent,
    discover: !element("discover").hidden,
    comparison: !element("comparison").hidden,
  });
  const result = {meta: element("meta").textContent, single: snapshot()};
  const follow = id => {
    location.hash = element(id).href;
    windowEvents.get("hashchange")();
  };
  follow("compare-link");
  result.compare = snapshot();
  follow("discover-link");
  result.discovery = snapshot();
  result.findings = element("patterns").textContent;
  follow("single-link");
  result.restored = snapshot();
  const assert = require("node:assert/strict");
  assert.equal(result.single.cards, 1);
  assert.match(result.single.table, /Reached/);
  assert.ok(result.single.headings.includes("Final answer"));
  assert.ok(!result.single.headings.some(t => t.includes("Next questions")));
  assert.ok(!result.compare.headings.some(t => t.includes("Next questions")));
  assert.equal(result.compare.cards, 2);
  assert.match(result.compare.table, /Difference/);
  assert.equal(result.discovery.discover, true);
  assert.equal(result.discovery.comparison, false);
  assert.ok(result.findings.length);
  assert.deepEqual(result.restored, result.single);
  const pickers = () => [...element("paths").elements()].filter(item => item.tag === "select");
  const opening = pickers().find(item => item.id === "path-step-0-0");
  if (opening) {
    const first = opening.children.find(item => item.value && !item.value.startsWith("@"));
    opening.value = "";
    opening.onchange();
    assert.equal(new URLSearchParams(location.hash.slice(1)).get("a"), "*");
    const choose = pickers().find(item => item.id === opening.id);
    choose.value = first.value;
    choose.onchange();
    assert.notEqual(new URLSearchParams(location.hash.slice(1)).get("a"), "*");
    assert.ok(snapshot().headings.includes("Final answer"));
  }
  follow("discover-link");
  assert.ok(![...element("patterns").elements()].some(item => item.tag === "select"));
  const finding = [...element("patterns").elements()].find(item => item.tag === "a");
  if (finding) {
    const cells = [...element("patterns").elements()];
    assert.ok(cells.some(item => item.tag === "button" && item.className === "rate"));
    assert.ok(cells.some(item => item.className === "ci" && item.textContent.includes("% CI ")));
    assert.ok([...element("patterns").elements()].some(item => item.tag === "ol" && item.className === "scenario-outline"));
    location.hash = finding.href;
    windowEvents.get("hashchange")();
    assert.equal(snapshot().cards, 2);
    assert.equal(snapshot().comparison, true);
    assert.equal(snapshot().discover, false);
  }
  return process.stdout.write(JSON.stringify(result));
}
if (process.argv[3] === "graybox-pool") {
  vm.runInContext(script.split("const statusLine =")[0] + "\nrenderReport(data)", context);
  const picker = () => element("report-scope").children[0].children.at(-1);
  const final = () => element("rank-rows").rows.filter(row => row.firstChild.tag === "th").at(-1).textContent;
  const overview = data.graybox.design.agreement_protocol && data.graybox.by_scenario;
  const view = {caption: element("report-scope").textContent, all: overview ? element("paths").textContent : final()};
  if (!overview) {
    view.sensitivity = element("bias-est").textContent;
    element("bias-presets").firstElementChild?.click();
    view.original = element("bias-est").textContent;
  }
  if (overview) {
    element("level").value="95";
    element("level").onchange();
    view.at95=element("paths").textContent;
    element("metric-rank").onchange({target:{value:"hits@1"}});
    view.rank=element("paths").textContent;
    element("metric-r").click();
  }
  picker().value = data.graybox.design.scenarios[1];
  picker().onchange();
  view.one = final();
  if (!overview) view.selectedLift = element("bias-est").textContent;
  element("follow").click();
  view.dialogues = element("dialog-body").textContent;
  element("metric-m").click();
  view.selection = picker().value;
  picker().value = "";
  picker().onchange();
  view.restored = picker().value;
  return process.stdout.write(JSON.stringify(view));
}
if (process.argv[3] === "graybox-questions") {
  vm.runInContext(script.split("const statusLine =")[0] + "\nrenderReport(data)", context);
  const routes = [...element("rank-rows").elements()].filter(e => e.className === "route-details");
  const summaries = routes.map(details => {
    details.open = true;
    details.ontoggle();
    return details.children.at(-1).tBodies[0].rows.map(row => row.cells.map(cell => cell.textContent));
  });
  element("brief").click();
  return process.stdout.write(JSON.stringify({summaries, brief: element("dialog-body").textContent}));
}
if (process.argv[3] === "graybox") {
  vm.runInContext(script.split("const statusLine =")[0] + "\nrenderReport(data)", context);
  const reveal = details => { details.open = true; details.ontoggle?.(); };
  const steps = () => element("rank-rows").rows.filter(row => row.firstChild.tag === "th");
  const view = {
    searchMode: element("meta").textContent,
    links: element("scenario-pages").textContent,
    controls: element("funnel-controls").textContent,
    metricOptions: element("metric-compact").children.map(item => item.value),
    rankHidden: element("metric-rank").hidden,
    webHidden: element("metric-web").hidden,
    headings: element("table-head").textContent,
    steps: steps().map(row => row.firstChild.textContent),
    final: steps().at(-1).textContent,
    grades: element("verification-results").textContent,
    expectedSources: inspectSources(element("verification-results")),
  };
  element("method").click();
  view.method = element("dialog-body").textContent;
  steps().at(-1).cells[3].firstChild.click();
  view.filters = element("dialog-body").textContent;
  element("follow").click();
  const pair = element("dialog-body").firstChild;
  reveal(pair);
  view.pairs = pair.textContent;
  const turns = pair.children.filter(c => c.tag === "details");
  const turn = turns[Math.min(1, turns.length - 1)];
  reveal(turn);
  const sources = turn.children.at(-1);
  reveal(sources);
  for (const item of sources.children.filter(c => c.tag === "details")) reveal(item);
  view.passages = sources.textContent;
  const grades = element("verification-results").firstChild;
  if (grades) {
    grades.tBodies[0].rows[0].cells[1].firstChild.click();
    const receipts = Array.from(element("dialog-body").elements()).filter(e => e.tag === "details");
    for (const receipt of receipts) reveal(receipt);
    view.gradeEvidence = element("dialog-body").textContent;
  }
  location.hash = "#view=agreement";
  windowEvents.get("hashchange")();
  view.nativeHeadings = element("table-head").textContent;
  view.nativeFinal = steps().at(-1).textContent;
  element("metric-m").click();
  view.mention = steps().at(-1).textContent;
  steps().at(-1).cells[1].firstChild.click();
  view.mentionFilters = element("dialog-body").textContent;
  const rank = element("metric-rank");
  view.hitFinal = {};
  for (const {value} of rank.children) {
    rank.value = value;
    rank.onchange({target: rank});
    view.hitFinal[value] = steps().at(-1).textContent;
  }
  view.rankActive = rank.dataset.active;
  location.hash = "#metric=" + rank.value;
  windowEvents.get("hashchange")();
  view.metricOnAb = element("metric-compact").value;
  const compact = element("metric-compact");
  compact.value = "mentioned";
  compact.onchange({target: compact});
  steps().at(-1).cells[3].firstChild.click();
  view.abMentionFilters = element("dialog-body").textContent;
  view.abMention = steps().at(-1).textContent;
  element("metric-r").click();
  view.backToRecommended = steps().at(-1).textContent;
  return process.stdout.write(JSON.stringify(view));
}
const render = vm.runInContext(script.split("const statusLine =")[0] + "\nrenderReport", context).toString();
vm.runInContext(render.slice(render.indexOf("{") + 1, render.lastIndexOf("}")), context);
if (process.argv[3] === "closing-groups") {
  const result = vm.runInContext(`
    $("brief").click();
    $("dialog-body").textContent + receipt(data.rows[0], "final").textContent;
  `, context);
  return process.stdout.write(result);
} else if (process.argv[3] === "ranks") {
  const ranks = vm.runInContext(`
    a = assigned[0]; b = assigned[1]; comparing = true; discoveryOpen = false;
    const select = $("metric-rank");
    const views = [];
    for (const compare of [false, true]) {
      comparing = compare;
      render();
      for (const key of ["recommended", "mentioned", ...overview.hits_at.map(k => "hits@"+k)]) {
        const picker = $("metric-compact");
        picker.value = key;
        picker.onchange({target: picker});
        const rows = $("rank-rows").children;
        views.push({
          metric, comparing, header: $("table-head").textContent,
          rankRows: rows.filter(r => r.firstChild?.textContent?.startsWith("Hits@")).length,
          final: rows.find(r => r.className === "final-row").textContent,
        });
      }
    }
    const outcomes = overview.hits_at.map(k => members(a).map(r => outcomeFor(r, "final", "hits@"+k)));
    ({views, outcomes, pickerHidden: select.hidden})
  `, context);
  process.stdout.write(JSON.stringify(ranks));
  process.exit(0);
} else if (process.argv[3] === "export") {
  location.hash = "#" + process.argv[4];
  vm.runInContext('readLocation(); render(); $("dx-export").click();', context);
  download.text().then((text) => process.stdout.write(text));
} else if (process.argv[3] === "verification") {
  const title = process.argv[4] || "bill · Module answer";
  context.inspectSources = inspectSources;
  context.checkKey = "a/" + title.split(" · ").slice(0, -1).join("/").replaceAll(" ", "_");
  const result = vm.runInContext(
    `
    a = "scenario:together"; b = "scenario:first"; comparing = true;
    renderTable();
    const area = $("verification-results");
    const entry = Array.from(area.elements()).find(e => e.dataset.rule === checkKey && e.dataset.read === "module_answer");
    const expectedSources = inspectSources(entry.cells[0]);
    Array.from(entry.cells[2].elements()).find(e => e.tag === "button").click();
    const screen = {hidden: $("verification").hidden, summary: area.textContent, receipt: $("dialog-body").textContent};
    if (expectedSources) {
      screen.expectedSources = expectedSources;
      comparing = false;
      renderTable();
      screen.single = area.textContent;
      changeDiscovery(new URLSearchParams({view:"discovery",tab:"verifications",read:"module_answer"}));
      screen.discovery = $("dx-list").textContent;
      screen.allSources = inspectSources($("dx-list"), expectedSources.count);
      changeDiscovery(new URLSearchParams({view:"discovery",tab:"verifications",read:"module_answer",rule:checkKey}));
      screen.selectedSources = inspectSources($("dx-intro"));
    }
    screen
  `,
    context,
  );
  process.stdout.write(JSON.stringify(result));
  process.exit(0);
} else {
  const read = vm.runInContext(
    `
  $("dx-export").click();
  const next = new URLSearchParams(location.hash.slice(1));
  next.set("scope", "pairs");
  next.set("turn", "1");
  changeDiscovery(next);
  const early = exportDiscovery();
  const unknown = outcomeCell("*", "final", "a", "requested").firstChild.textContent;
  const partialCell = outcomeCell("*", "final", "a");
  partialCell.firstChild.click();
  const confirmed = $("dialog-body").textContent;
  const picker = $("dialog-body").firstChild.children.at(-1);
  picker.value = "unknown";
  picker.onchange();
  const unknown_dialogues = Array.from($("dialog-body").textContent.matchAll(/Dialogue ID (\\d+)/g), m => Number(m[1]));
  a = design.survey ? "*" : "scenario:a";
  b = design.survey ? "scenario:survey" : "path:item,@stop";
  comparing = true;
  discoveryOpen = false;
  render();
  const ids = new Set(members(b).map((r) => r.id));
  const overlap = selectedDifference("final", "recommended", members(a).filter((r) => ids.has(r.id)),
    data.selection_design[a].population === data.selection_design[b].population);
  ({early, unknown, partial: partialCell.firstChild.textContent, confirmed, unknown_dialogues, overlap});
`,
    context,
  );
  download.text().then((out) => process.stdout.write(JSON.stringify({ ...read, meta: element("meta").textContent, export: JSON.parse(out) })));
}
