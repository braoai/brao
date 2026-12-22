// All primary intervals come from the frozen report. The live selectors only find exact matches.
const plannedResults = (() => {
  const plan = data.primary;
  if (!plan) return null;
  const panel = document.getElementById("primary-comparisons");
  const tag = (name, text, cls) => {
    const node = document.createElement(name);
    if (text != null) node.textContent = text;
    if (cls) node.className = cls;
    return node;
  };
  const n = plan.complete_repeats;
  const unit = "repeats per assignment";
  const progress = (plan.target ? n + "/" + plan.target : n) + " " + unit;
  const fixed = plan.method === "fixed";
  const confidence = plan.confidence + "% " + (fixed ? "CI" : "confidence sequence");
  const label = key => data.design?.scenario_labels?.[key] ||
    key.split(",").map(token => token.replaceAll("_", " ")).join(" → ");
  const metric = key => key[0].toUpperCase() + key.slice(1);
  const number = x => Math.abs(x) < 0.05 ? "0" : (x > 0 ? "+" : "−") + Number(Math.abs(x).toFixed(1));
  const range = (bounds, outward = false) => {
    if (!bounds) return "Pending";
    const [x,y] = bounds;
    if (!outward && x === y) return number(x) + " pp";
    return number(outward ? Math.floor(10*x)/10 : x) + " to " +
      number(outward ? Math.ceil(10*y)/10 : y) + " pp";
  };
  const cell = (node, title, detail) => {
    node.append(tag("strong", title), tag("div", detail, "ci"));
  };
  panel.hidden = false;
  panel.open = plan.family_size <= 3;
  panel.append(tag("summary", "Primary comparisons · " + plan.family_size + " · " + progress));
  const approach = fixed ? "Fixed sample" : "Sequential";
  const precision = plan.half_width_pp ?
    " · ±" + plan.half_width_pp + " pp " + (plan.precision_reached ? "reached" : "target") : "";
  panel.append(tag("p", approach + " · " + plan.sampling + " · " + plan.confidence +
    "% family confidence · Bonferroni" + precision, "hint"));
  if (plan.status === "pending") panel.append(tag("p", fixed ?
    "The primary interval will appear at the fixed target. Earlier differences are descriptive." :
    "Waiting for a complete block.", "hint"));
  const wrap = tag("div", null, "primary-scroll");
  const table = tag("table");
  const header = table.createTHead().insertRow();
  for (const name of ["Event", "A", "B", "A − B", confidence]) header.append(tag("th", name));
  const body = table.createTBody();
  for (const p of plan.comparisons) {
    const row = body.insertRow();
    const turn = p.turn === "final" ? "Final answer" : "Answer " + p.turn;
    cell(row.insertCell(), metric(p.metric), turn + (p.scope === "openings" ? " · openings" : ""));
    for (const side of ["a", "b"]) {
      const arm = p["arm_" + side];
      const count = arm.yes + "/" + arm.scheduled + (arm.unknown ? " · " + arm.unknown + " unknown" : "");
      cell(row.insertCell(), label(p[side]), count);
    }
    row.insertCell().textContent = range(p.observed_pp);
    const method = {newcombe:"Newcombe · approximate", normal_mixture:"Normal mixture", hoeffding:"Hoeffding"};
    cell(row.insertCell(), range(p.interval_pp,true), method[p.interval_method]);
  }
  wrap.append(table);
  panel.append(wrap, tag("p", "These comparisons use complete blocks and the original assignments. " +
    "The funnel and Autodiscovery also show exploratory intervals. Unknown outcomes allow either value.", "hint"));
  const fingerprint = keys => JSON.stringify([...keys].sort());
  return (a, b, step, event, level) => {
    const left = fingerprint(a), right = fingerprint(b);
    for (const p of plan.comparisons) {
      if (p.metric !== event || p.turn !== String(step) || Number(level) !== plan.confidence) continue;
      const x = fingerprint(p.left), y = fingerprint(p.right);
      const reverse = x === right && y === left;
      if (!reverse && !(x === left && y === right)) continue;
      const bounds = p.interval_pp;
      const note = bounds ? confidence + " " + range(reverse ? [-bounds[1],-bounds[0]] : bounds, true)
        : "pending · " + progress;
      return tag("div", "Primary · " + note, "primary-note");
    }
  };
})();
