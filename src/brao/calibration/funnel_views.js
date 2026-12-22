// The three collection designs supply their own observations and intervals.
const funnelView = (() => {
  const byId = id => document.getElementById(id);
  function node(tag, text, cls) {
    const n = document.createElement(tag);
    if (text != null) n.textContent = text;
    if (cls) n.className = cls;
    return n;
  }
  const pages = [["single-link", "scenario"], ["compare-link", "compare"], ["discover-link", "discovery"]];
  function layout(view) {
    const compare = view === "compare", discover = view === "discovery";
    document.body.classList.add("scenario-report");
    document.body.classList.toggle("single-view", !compare);
    byId("scenario-pages").hidden = false;
    byId("scenario-paths").hidden = byId("comparison").hidden = discover;
    byId("discover").hidden = !discover;
    byId("swap").hidden = !compare;
    byId("paths-title").textContent = compare ? "Compare scenarios" : "Buyer scenario";
  }
  function navigation(params, view, forPage = () => new URLSearchParams(params)) {
    const hash = "#" + params;
    if (location.hash !== hash) history.replaceState(null, "", hash);
    for (const [id, destination] of pages) {
      const target = forPage(destination);
      target.set("view", destination);
      const link = byId(id);
      link.href = "#" + target;
      if (destination === view) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    }
  }
  function card(side, comparing, select) {
    const box = node("div", null, "path route-card " + (side ? "b" : "a"));
    const label = node(select ? "label" : "div", null, "path-heading");
    if (comparing) label.append(node("span", side ? "Branch B" : "Branch A", "label"));
    if (select) {
      select.setAttribute("aria-label", side ? "Compare with" : "Select scenario or path");
      label.append(select);
    }
    if (select || comparing) box.append(label);
    return box;
  }
  function outline(steps, description) {
    const list = node("ol", null, "scenario-outline");
    list.setAttribute("aria-label", description);
    for (const [label, note] of steps) {
      const item = node("li");
      item.append(typeof label === "string" ? node("span", label) : label);
      if (note) {
        item.className = "last-question";
        item.append(node("span", note, "closing-note"));
      }
      list.append(item);
    }
    return list;
  }
  function table(comparing, metric) {
    const titles = comparing ? ["Buyer dialogue", "Branch A", "Branch B", "Difference · A minus B"]
      : ["Buyer dialogue", "Reached", metric];
    document.querySelector(".funnel colgroup").replaceChildren(...titles.map(() => node("col")));
    byId("table-head").replaceChildren(...titles.map(title => node("th", title)));
    byId("rank-rows").replaceChildren();
  }
  function difference(observed, interval) {
    const cell = node("td", null, "delta-cell");
    cell.append(node("strong", observed || "—", "delta"));
    if (interval) cell.append(node("div", interval, "ci"));
    return cell;
  }
  function answer({step, cells, detail, expanded, comparing, id}) {
    const final = step === "final";
    const row = node("tr", null, final ? "final-row" : "");
    row.dataset.turn = step;
    if (id) { row.id = id; row.tabIndex = -1; }
    row.append(node("th", final ? "Final answer" : "Answer " + step), ...cells);
    const body = byId("rank-rows");
    body.append(row);
    if (!detail) return;
    const disclosure = node("details", null, "route-details");
    disclosure.dataset.step = step;
    disclosure.open = expanded.has(step);
    disclosure.ontoggle = () => {
      if (!disclosure.isConnected) return;
      if (disclosure.open) expanded.add(step);
      else expanded.delete(step);
    };
    disclosure.append(node("summary", "How it ended"), ...detail);
    const extra = node("tr"), area = node("td");
    area.colSpan = comparing ? 4 : 3;
    area.append(disclosure);
    extra.append(area);
    body.append(extra);
  }
  return {layout, navigation, card, outline, table, difference, answer};
})();
