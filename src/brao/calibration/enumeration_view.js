// Both enumeration designs use the scenario viewer and retain their sampling units.
function enumerationPage(params) {
  const view = params.get("view");
  if (view === "discovery" || view === "scenario") return view;
  return view === "compare" || view === "answer" || params.has("b") ? "compare" : "scenario";
}
// A selected prefix filters the saved paths. A forced next step is only a
// display convenience: the adapter still queries the original selection.
function enumerationPicker({paths, selected, relative, allowOther, describe, side, change, leading = [], suffix = []}) {
  const steps = [];
  let candidates = paths;
  for (let depth = 0; candidates.length; depth++) {
    const ids = [...new Set(candidates.map(path => path[depth]).filter(id => id != null))];
    if (!ids.length) break;
    const complement = relative && depth === selected.length;
    const forced = ids.length === 1 && candidates.every(path => path.length > depth);
    const current = complement ? "@relative" : selected[depth] || (forced ? ids[0] : "");
    const all = depth ? "All continuations" : "All openings";
    const [label, note] = complement ? [relative] : current ? describe(current) : [all];
    if (forced && !complement) {
      steps.push([label, note]);
    } else {
      const wrapper = document.createElement("label");
      wrapper.className = "step-picker";
      const word = document.createElement("span");
      word.textContent = label;
      const select = document.createElement("select");
      select.id = "path-step-" + side + "-" + depth;
      select.setAttribute("aria-label", (side ? "Branch B" : "Branch A") + ", " + (depth ? "question " + (depth + 1) : "opening question"));
      const options = [["", all], ...ids.map(id => [id, describe(id)[0]])];
      if (complement) options.push(["@relative", relative]);
      else if (!depth && allowOther) options.push(["@other", "Other openings"]);
      for (const [value, text] of options) {
        const opt = document.createElement("option");
        opt.value = value;
        opt.textContent = text;
        select.append(opt);
      }
      select.value = current;
      const prefix = candidates[0].slice(0, depth);
      select.onchange = () => {
        if (select.value === "@relative") return;
        change(select.value === "@other" ? ["@other"] : select.value ? [...prefix, select.value] : prefix);
        document.getElementById(select.id)?.focus();
      };
      wrapper.append(word, select);
      steps.push([wrapper, note]);
    }
    if (!current || complement) break;
    candidates = candidates.filter(path => path[depth] === current);
  }
  return funnelView.outline([...leading, ...steps, ...suffix], "Buyer questions");
}
function enumerationLayout(view) {
  funnelView.layout(view);
  document.body.classList.add("enumeration-report");
  document.getElementById("follow").hidden = view !== "compare";
  const section = document.getElementById("scenario-paths");
  const scope = document.getElementById("report-scope");
  if (scope.parentElement === section) section.before(scope);
  const controls = document.getElementById("funnel-controls");
  const host = view === "discovery" ? document.getElementById("pattern-metrics")
    : document.querySelector("#comparison .section-row");
  if (controls.parentElement !== host) host.append(controls);
}
function enumerationEnding(body, comparing) {
  if (!body.children.length) return null;
  const table = document.createElement("table");
  table.className = "route-breakdown";
  if (!comparing) {
    for (const row of body.children) {
      if (row.children.length > 1) row.lastElementChild.remove();
      for (const cell of row.children) cell.colSpan = row.children.length === 1 ? 2 : 1;
    }
  }
  table.append(body);
  return [table];
}

function enumerationRate({hits, total, unknown, observed, interval, confidence, compact, inspect}) {
  const box = document.createElement("div");
  const button = document.createElement("button");
  button.type = "button";
  button.className = "rate";
  button.onclick = inspect;
  const label = value => compact ? value.replace(" to ", "–") : value;
  button.textContent = total ? hits + "/" + total + " · " + label(observed) : "—";
  box.append(button);
  if ((unknown && !(compact && interval)) || !total) {
    const note = document.createElement("div");
    note.className = "ci";
    note.textContent = total ? unknown + " unknown" : "No assigned observations";
    box.append(note);
  }
  if (interval && total) {
    const ci = document.createElement("div");
    ci.className = "ci";
    ci.textContent = confidence + "% CI " + label(interval) + (compact && unknown ? " · " + unknown + " unknown" : "");
    box.append(ci);
  }
  return box;
}

function enumerationFindings(rows, confidence, describe, empty) {
  const body = document.getElementById("patterns");
  body.replaceChildren();
  document.getElementById("pattern-confidence").textContent = confidence + "% interval";
  function fullRow() {
    const cell = body.insertRow().insertCell();
    cell.colSpan = 4;
    return cell;
  }
  if (!rows.length) {
    fullRow().textContent = empty;
    return;
  }
  let shown = 0;
  function page() {
    const end = Math.min(shown + 25, rows.length);
    for (; shown < end; shown++) {
      const item = describe(rows[shown]);
      const row = body.insertRow();
      for (const [i, [steps, count]] of item.branches.entries()) {
        const cell = row.insertCell();
        cell.className = i ? "b" : "a";
        cell.append(funnelView.outline(steps, i ? "Branch B questions" : "Branch A questions"), count);
      }
      const difference = row.insertCell();
      const link = document.createElement("a");
      link.href = item.url;
      link.textContent = "Compare";
      link.className = "compare-finding";
      difference.append(item.gap, link);
      row.insertCell().textContent = item.interval;
    }
    if (shown < rows.length) {
      const cell = fullRow(), more = document.createElement("button");
      more.className = "outline";
      more.textContent = "Show more comparisons";
      more.onclick = () => { cell.parentElement.remove(); page(); };
      cell.append(more);
    }
  }
  page();
}
