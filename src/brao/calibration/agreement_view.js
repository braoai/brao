// The selected interval and metric affect exploration only. The collection
// decision is bound to the primary endpoint and level in the study protocol.
function agreementLevel() {
  return separateAgreement ? Number($("level").value) : design.confidence;
}

function agreementReading(entry) {
  const limits = entry.intervals?.[agreementLevel()];
  if (!limits) return entry;
  const boxes = {};
  for (const [side, value] of Object.entries(entry.boxes)) {
    boxes[side] = {...value, interval_pct: limits[side]};
  }
  return {...entry, boxes, original_vs_native: {
    ...entry.original_vs_native, difference_interval_pp: limits.difference_pp
  }};
}

function agreementSetup() {
  const level = $("level");
  level.replaceChildren();
  const levels = [...new Set([90, 95, design.confidence])].sort((a,b) => a-b);
  for (const value of levels) level.add(option(String(value), value + "% interval"));
  level.value = String(design.confidence);
  level.setAttribute("aria-label", "Simultaneous confidence level");
  level.onchange = renderComparison;
}

function agreementPlan(result) {
  const plan = design.primary;
  const goal = plan.margin_pp != null ? "±" + plan.margin_pp + " pp margin"
    : plan.half_width_pp != null ? "±" + plan.half_width_pp + " pp precision" : "Estimate";
  return ["Primary", metrics[plan.metric], stepName(plan.turn), goal,
    design.confidence + "% interval", result?.decision].filter(Boolean).join(" · ");
}

function matchRate(entry) {
  return entry?.agreement_pct == null ? "—" : number(entry.agreement_pct) + "%";
}

function nativeDetail(ref) {
  const counts = number(ref.repeated_dialogues) + "/" + number(ref.dialogues) + " dialogues with a repeat" +
    (ref.singletons ? " · " + number(ref.singletons) + " without a repeat" : "") +
    (ref.unknown ? " · " + number(ref.unknown) + " unknown" : "");
  const comparisons = ref.combinations
    ? number(ref.matched) + "/" + number(ref.combinations) + (ref.combinations === 1 ? " comparison agrees" : " comparisons agree")
    : "No matching questions with two known outcomes";
  return [comparisons, counts];
}

function matchDetails(cell, stats) {
  const native = stats.native_vs_native, paired = stats.native_vs_graybox;
  if (!native || !paired) return;
  const [comparisons, counts] = nativeDetail(native);
  cell.append(el("small", "Native ↔ Native " + matchRate(native) + " · " + comparisons, "rate-detail"),
    el("small", counts, "rate-detail"),
    el("small", "Native ↔ Graybox " + matchRate(paired) + " · " + paired.matched + "/" + paired.known +
      " known pairs agree", "rate-detail"));
}

function agreementOverview() {
  const root = $("paths"), plan = design.primary, step = plan.turn;
  root.className = "agreement-overview";
  root.replaceChildren();
  $("paths-title").textContent = "Scenario agreement";
  const primary = metric === plan.metric && agreementLevel() === design.confidence;
  const values = series[metric][step];
  const summary = el("div", null, "ag-summary");
  function summaryItem(label, text) {
    const cell = el("div");
    cell.append(el("strong", text), el("span", label));
    summary.append(cell);
  }
  const counts = overall.primary_result.decision_counts;
  if (primary) {
    const count = key => (counts[key] || 0) + " of " + values.scenarios;
    if (plan.goal === "equivalence") {
      summaryItem("Equivalent", count("Equivalent within margin"));
      summaryItem("Outside margin", count("Outside agreement margin"));
    } else if (plan.half_width_pp != null) {
      summaryItem("Precision reached", count("Requested precision reached"));
    }
    if (counts["Fixed sample pending"]) summaryItem("Fixed sample pending", count("Fixed sample pending"));
    else if (plan.goal === "equivalence" || plan.half_width_pp != null) summaryItem("Inconclusive", count("Inconclusive"));
  }
  function errorRange(bounds) {
    if (!bounds) return "—";
    const [low, high] = bounds.map(number);
    return (low === high ? low : low + " to " + high) + " pp";
  }
  summaryItem("Mean absolute error", errorRange(values.mae_bounds_pp));
  summaryItem("Largest absolute error", errorRange(values.max_absolute_error_bounds_pp));
  root.append(summary);
  function grid(labels) {
    const wrapper = el("div", null, "ag-scroll"), node = table(labels, "ag-grid");
    wrapper.append(node);
    root.append(wrapper);
    return node.tBodies[0];
  }
  function start(body, id) {
    const row = body.insertRow(), name = el("th");
    name.append(button(overall.scenario_labels[id], () => changeSelection(metric, id), "ag-pick"));
    row.append(name);
    return row;
  }
  function datum(row, text, detail, cls) {
    const cell = row.insertCell();
    cell.append(el("strong", text, cls));
    if (detail) for (const line of [detail].flat()) cell.append(el("small", line));
  }
  const rates = grid(["Scenario", "Native", "Graybox", "Graybox − Native", primary ? "Decision" : "Analysis"]);
  const results = Object.entries(overall.by_scenario).map(([id, s]) => {
    const stats = (metric === "recommended" ? s.turns : s.metric_turns[metric])[step];
    return {id, stats: agreementReading(stats), result: s.primary_result};
  });
  for (const {id, stats, result} of results) {
    const row = start(rates, id), change = stats.original_vs_native;
    for (const value of [stats.boxes.blackbox, stats.boxes.graybox]) {
      const n = value.assigned, unknown = n - value.known, hits = value[metric];
      const caption = !n ? "—" : unknown ? pct(hits, n).replace("%", "") + " to " + pct(hits + unknown, n) : pct(hits, n);
      const reached = step === "final" ? "" : " · " + value.reached + "/" + n + " reached";
      datum(row, caption, n ? hits + "/" + n + reached + (unknown ? " · " + unknown + " unknown" : "") : "No pairs");
    }
    datum(row, change.difference_pp == null ? ppRange(change.observed_difference_bounds_pp)
      : signed(change.difference_pp) + " pp", change.difference_interval_pp ?
      agreementLevel() + "% CI " + ppRange(change.difference_interval_pp) : "No interval");
    datum(row, primary ? result.decision : "Exploratory", change.pairs + (change.pairs === 1 ? " pair" : " pairs"), "verdict");
  }
  root.append(el("p", [metrics[metric], stepName(step),
    "Absolute errors describe the observed rates. Select a scenario to inspect the replies."].join(" · "), "ag-note"));
  root.append(el("h2", "Decision agreement", "ag-heading"));
  const both = grid(["Scenario", "Native ↔ Native", "Native ↔ Graybox", "Both yes", "Both no"]);
  for (const {id, stats} of results) {
    const row = start(both, id), ref = stats.native_vs_native, paired = stats.native_vs_graybox;
    datum(row, matchRate(ref), nativeDetail(ref));
    datum(row, matchRate(paired), (paired.known ? paired.matched + "/" + paired.known + " agree" : "No known pairs")
      + (paired.unknown ? " · " + paired.unknown + " unknown" : ""));
    for (const count of [paired.both_yes, paired.both_no]) datum(row, paired.known ? count + "/" + paired.known : "—");
  }
  root.append(el("p", nativeMatchNote + " Both yes and Both no refer to Native ↔ Graybox pairs.", "ag-note"));
}

const nativeMatchNote = "Native ↔ Native counts every pair of known decisions with identical buyer messages. One dialogue can appear in several comparisons. Native ↔ Graybox counts each known replay pair once.";
