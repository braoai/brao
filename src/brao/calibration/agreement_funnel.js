function renderReport(data) {
  const agreement = data.agreement;
  if (!agreement) throw new Error("Choose an agreement report.");
  const byId = id => document.getElementById(id);
  const el = (tag, text, cls) => {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    if (cls) node.className = cls;
    return node;
  };
  const add = (parent, tag, text, cls) => parent.appendChild(el(tag, text, cls));
  const options = (select, entries) => {
    for (const [value, label] of entries) {
      const o = add(select, "option", label);
      o.value = value;
    }
  };
  const disclosures = (parent, label, cls) => {
    const node = add(parent, "details", null, cls);
    add(node, "summary", label);
    return node;
  };
  const fmt = number => number == null ? "—" : number.toLocaleString("en-US", {maximumFractionDigits: 1});
  const signed = n => (n > 0 ? "+" : "") + fmt(n);
  const bounds = (arr, pp) => arr ? arr.map(pp ? signed : fmt).join(" to ") + (pp ? " pp" : "%") : "—";
  const arms = ["bb", "wb"];
  const query = new URLSearchParams(location.hash.slice(1));
  const scopes = Object.keys(agreement.scenarios);
  let scope = scopes.includes(query.get("scenario")) ? query.get("scenario") : scopes[0];
  let metric = Object.hasOwn(agreement.metrics, query.get("metric")) ? query.get("metric") : "recommended";
  const datasets = ["answer-links", "search-sources"];
  const isSet = () => datasets.includes(metric);
  const level = fmt(agreement.confidence) + "% CI ";
  const scenarioSelect = byId("scope");
  options(scenarioSelect, scopes.map(key => [key, agreement.scenarios[key].label]));
  scenarioSelect.value = scope;
  byId("title").textContent = data.company + " · Search agreement";
  document.title = byId("title").textContent + " · brao";
  function link(parent, url) {
    const a = add(parent, "a", url);
    if (/^https?:\/\//i.test(url)) {
      a.href = url; a.target = "_blank"; a.rel = "noopener noreferrer";
    }
  }
  function table(parent, headers, cls = "evidence") {
    const wrap = add(parent, "div", null, "table-scroll");
    const table = add(wrap, "table", null, cls);
    const head = add(add(table, "thead"), "tr");
    headers.forEach(h => add(head, "th", h).scope = "col");
    return add(table, "tbody");
  }
  function urlList(parent, title, list) {
    const box = add(parent, "div");
    add(box, "strong", title);
    if (!list?.length) { add(box, "p", list ? "None" : "Unavailable", "info"); return; }
    const ul = add(box, "ul");
    for (const url of list) link(add(ul, "li"), url);
  }
  function replies(parent, pair, step) {
    const grid = add(parent, "div", null, "reply-columns");
    for (const arm of arms) {
      const ref = pair[arm].turns[step];
      const box = add(grid, "div");
      const d = disclosures(box, agreement.arms[arm] + " · Original reply");
      if (ref?.question) add(d, "p", ref.question);
      add(d, "div", data.texts[ref?.answer_blob] ?? "No saved reply at this step.", "verbatim");
      appendEntityEvidence(d, ref);
      if (ref?.run_key) add(d, "p", ref.run_key, "info wrap");
      const actions = data.web[ref?.run_key]?.actions || [];
      if (actions.length) {
        const tools = disclosures(d, "Recorded web actions · " + actions.length);
        for (const action of actions) {
          const line = add(tools, "p", null, "info wrap");
          add(line, "strong", action.kind + " ");
          line.append(action.query || action.url || "");
          if (action.error) line.append(" · " + action.error);
        }
      }
    }
  }
  function pairList(parent, panel, step, cell) {
    const rows = new Map(panel.pairs.map(row => [row.pair, row]));
    const admitted = new Map((cell.pairs || []).map(p => [p.pair, p]));
    for (const [id, row] of rows) {
      const diff = admitted.get(id);
      const event = arm => {
        const value = row[arm].turns[step]?.events?.[metric];
        return value === true ? "yes" : value === false ? "no" : "unknown";
      };
      const label = isSet() ? (
        !diff ? "outside the complete prefix" : !Object.values(diff.complete).every(Boolean) ? "incomplete URL evidence"
        : diff.common.length + " shared · " + (diff.jaccard_pct == null ? "both lists empty" : fmt(diff.jaccard_pct) + "% overlap")
      ) : "BB " + event("bb") + " · WB " + event("wb");
      const item = disclosures(parent, "Pair " + id + " · " + label, "pair");
      item.addEventListener("toggle", () => {
        if (!item.open || item.dataset.built) return;
        item.dataset.built = "1";
        if (diff) {
          const grid = add(item, "div", null, "url-columns");
          if (diff.observed) {
            for (const a of arms) urlList(grid, a.toUpperCase() + (diff.complete[a] ? " · complete" : " · partial or unavailable"), diff.observed[a]);
          } else {
            urlList(grid, "Only BB", diff.only_bb);
            urlList(grid, "Both", diff.common);
            urlList(grid, "Only WB", diff.only_wb);
          }
        }
        replies(item, row, step);
      });
    }
  }
  function urlTable(parent, cell) {
    const summary = disclosures(parent, "Page counts · " + cell.urls.length);
    summary.addEventListener("toggle", () => {
      if (!summary.open || summary.dataset.built) return;
      summary.dataset.built = "1";
      add(summary, "p", "One count per pair and page. Both counts the pairs that contain this page on both sides.", "info");
      const body = table(summary, ["Page", "BB", "WB", "Both"]);
      for (const entry of cell.urls) {
        const row = add(body, "tr");
        const td = add(row, "td");
        link(td, entry.url);
        for (const key of ["bb","wb","both"]) {
          const value = add(row, "td");
          if (!entry[key]) { value.textContent = "0"; continue; }
          const reveal = disclosures(value, String(entry[key]));
          reveal.addEventListener("toggle", () => {
            if (!reveal.open || reveal.dataset.built) return;
            reveal.dataset.built = "1";
            const ids = cell.pairs.filter(p => p.complete.bb && p.complete.wb && (
              p.common.includes(entry.url) || (key !== "both" && p["only_" + key].includes(entry.url))
            )).map(p => p.pair);
            add(reveal, "div", "Pair " + ids.join(", "), "info");
          });
        }
      }
    });
  }
  function selectors() {
    const controls = byId("metrics");
    controls.replaceChildren();
    const bar = add(controls, "div", null, "seg");
    function change(next) {
      if (!next) return;
      metric = next;
      show();
    }
    function metricButton(key) {
      const button = add(bar, "button", agreement.metrics[key]);
      button.setAttribute("aria-pressed", String(key === metric)); button.onclick = () => change(key);
    }
    function metricSelect(label, group) {
      const choices = Object.entries(agreement.metrics).filter(([key]) => group(key));
      if (!choices.length) return;
      const select = add(bar, "select");
      select.setAttribute("aria-label", label);
      options(select, [["", label], ...choices]);
      select.value = group(metric) ? metric : "";
      select.dataset.active = String(group(metric));
      select.onchange = () => change(select.value);
    }
    metricButton("recommended");
    metricSelect("Hits@k", key => key.startsWith("hits@"));
    metricButton("mentioned");
    metricSelect("Web evidence", key => key !== "recommended" && key !== "mentioned" && !key.startsWith("hits@"));
  }
  function numeric(cell, arm, target) {
    const v = cell[arm];
    const supported = !Object.hasOwn(data.signals, metric) || Object.hasOwn(agreement.scenarios[scope].web_metrics_by_arm[arm], metric);
    if (!supported) { add(target, "span", "Not reported", "rate"); return; }
    if (!v.starts) { add(target, "span", "—", "rate"); return; }
    add(target, "span", v.reached === 0 && !v.unknown ? "Step not reached · 0/" + v.starts : v.yes + "/" + v.starts + " · " + (v.rate_pct == null ? bounds(v.observed_bounds_pct, false) : fmt(v.rate_pct) + "%"), "rate");
    if (v.reached != null) add(target, "span", v.reached + "/" + v.starts + " reached this step", "rate-detail");
    if (v.unknown) add(target, "span", v.unknown + " unknown", "rate-detail");
    add(target, "span", level + bounds(v.interval_pct, false), "ci");
  }
  function renderStep(body, panel, step) {
    const cell = panel.steps[step][metric];
    const row = add(body, "tr", null, step === "final" ? "final-row" : "");
    add(row, "th", step === "final" ? "Final answer" : "Answer " + step).scope = "row";
    for (const arm of arms) {
      const td = add(row, "td");
      if (isSet()) {
        add(td, "span", cell[arm].mean_urls == null ? "—" : fmt(cell[arm].mean_urls) + " URLs", "rate");
        add(td, "span", cell[arm].known + " complete lists · " + cell[arm].unavailable + " unavailable", "ci");
      } else numeric(cell, arm, td);
    }
    const diff = add(row, "td");
    if (isSet()) {
      add(diff, "span", cell.pairs_with_overlap + "/" + cell.pairs_with_complete_lists + " pairs", "rate");
      add(diff, "span", "With a shared page · mean Jaccard " + (cell.mean_jaccard_pct == null ? "—" : fmt(cell.mean_jaccard_pct) + "%"), "ci");
      add(diff, "span", cell.both_empty + " pairs with two empty lists", "ci");
    } else {
      const value = cell.difference_pp == null ? bounds(cell.observed_difference_bounds_pp, true) : signed(cell.difference_pp) + " pp";
      if (Object.hasOwn(data.signals, metric) && arms.some(a => !Object.hasOwn(panel.web_metrics_by_arm[a], metric))) {
        add(diff, "span", "—", "rate");
      } else {
        add(diff, "span", value, "rate");
        if (cell.difference_interval_pp) add(diff, "span", level + bounds(cell.difference_interval_pp, true), "ci");
        add(diff, "span", "Both yes " + cell.both_yes + " · Both no " + cell.both_no +
          " · WB only " + cell.only_wb + " · BB only " + cell.only_bb + " · Unknown " + cell.unknown_pairs, "rate-detail");
        add(diff, "span", cell.matched + "/" + cell.paired_known + " known pairs agree", "rate-detail");
      }
    }
    const td = add(add(body, "tr"), "td");
    td.colSpan = 4;
    const drill = disclosures(td, isSet() ? "Pages and pair differences" : "Paired answers", "drill");
    drill.addEventListener("toggle", () => {
      if (!drill.open || drill.dataset.built) return;
      drill.dataset.built = "1";
      if (isSet()) urlTable(drill, cell);
      pairList(drill, panel, step, cell);
    });
  }
  function diagnostics(panel) {
    byId("collection").textContent = panel.completed + " paired receipts · " + (panel.started - panel.completed)
      + " unfinished pairs · " + (panel.planned - panel.started) + " unstarted";
    const area = byId("issues");
    area.replaceChildren();
    for (const pair of panel.unfinished) {
      add(area, "p", "Pair " + pair.pair + " · awaiting " + pair.missing_receipts.map(a => agreement.arms[a]).join(", "), "info");
    }
    if (!panel.errors.length) { add(area, "p", "No recorded errors.", "info"); return; }
    const body = table(area, ["Stage", "Cause", "Mode", "Occurrences", "Affected pairs"]);
    for (const error of panel.errors) {
      const row = add(body, "tr");
      add(row, "td", error.stage);
      const td = add(row, "td", error.cause);
      if (error.url) { td.append(" "); link(td, error.url); }
      add(row, "td", agreement.arms[error.arm]); add(row, "td", error.occurrences);
      const details = disclosures(add(row, "td"), error.pairs.length + " pairs");
      add(details, "p", "Pair " + error.pairs.join(", "));
      for (const key of error.run_keys) add(details, "div", key, "info wrap");
    }
  }
  function show() {
    const panel = agreement.scenarios[scope];
    if (!panel) return;
    history.replaceState(null, "", "#" + new URLSearchParams({scenario: scope, metric}).toString());
    byId("meta").textContent = [panel.provider, data.groups.find(g => g.provider === panel.provider)?.model || agreement.native_request?.model || "Model not recorded", panel.paired_prefix + " pairs in the comparison",
      agreement.status, ...(agreement.primary_result ? [agreement.primary_result.metric + " · " + agreement.primary_result.turn + " · " + agreement.primary_result.decision] : []), fmt(agreement.confidence) + "% intervals"].join(" · ");
    if (agreement.primary_result) {
      const p = agreement.primary_result;
      byId("meta").textContent += " · " + p.method + " " + p.goal +
        (p.margin_pp != null ? " ±" + p.margin_pp + " pp" : p.half_width_pp != null ? " ±" + p.half_width_pp + " pp" : "") +
        (p.difference_interval_pp ? " · " + level + bounds(p.difference_interval_pp, true) : "");
    }
    if (agreement.spent_usd != null) byId("meta").textContent += " · Spent $" + agreement.spent_usd.toFixed(2) +
      (agreement.budget_usd != null ? " of $" + agreement.budget_usd.toFixed(2) : "");
    const cards = byId("arms");
    cards.replaceChildren();
    for (const [i, arm] of arms.entries()) {
      const card = add(cards, "section", null, "path " + (i ? "b" : "a"));
      add(card, "strong", agreement.arms[arm], "mode-name");
      add(card, "span", panel.pairs.filter(row => row[arm].recorded).length + " saved dialogues", "path-count");
    }
    const score = agreement.calibration[panel.provider] || agreement.calibration;
    byId("calibration").hidden = !Object.hasOwn(score, "rmse_pp");
    const calibration = byId("calibration-values");
    calibration.replaceChildren();
    if (!byId("calibration").hidden) {
      add(calibration, "p", "Recommendation-rate RMSE across assigned scenarios · " + fmt(score.rmse_pp)
        + " pp · " + level + (score.rmse_interval_pp || []).map(fmt).join(" to ") + " pp");
      add(calibration, "p", score.inter_ccc == null ? score.inter_ccc_reason || "Inter-CCC unavailable."
        : "Inter-CCC · " + fmt(score.inter_ccc), "info");
    }
    selectors();
    byId("description").textContent = isSet()
      ? "Overlap uses the two lists from the same pair and answer. Mean Jaccard averages shared URLs divided by distinct URLs across pairs with a known, nonempty union."
      : "Both modes receive the same assigned scenario. The final row uses the recorded decision reply. Differences and agreement use matched pairs.";
    const container = byId("steps");
    container.replaceChildren();
    const body = table(container, ["Buyer dialogue", agreement.arms.bb, agreement.arms.wb, isSet() ? "Overlap" : "WB − BB"], "funnel step");
    Object.keys(panel.steps).forEach(step => renderStep(body, panel, step));
    diagnostics(panel);
  }
  scenarioSelect.onchange = () => { scope = scenarioSelect.value; show(); };
  show();
}
