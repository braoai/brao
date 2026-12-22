const design = data.design,
  overview = data.summary;
const reasonLabels = {
  scenario_stop: "Scenario ended on the last product question",
  survey_stop: "Buyer chose to stop",
  no_suitable_continuation: "No suitable continuation",
  closing_already_answered: "Closing already answered",
  closing_answer: "Closing question answered",
  comparison_conditions_unmet: "Comparison conditions unmet",
  pending: "Pending",
  provider_failure: "Provider error",
  selector_failure: "Buyer decision unknown",
  unknown_closing: "Closing evidence unknown",
};
const topics = (key) => overview.step_labels[key];
const isClosing = (key) =>
  key === "@decision" || key.startsWith("@comparison:");
const pathsById = new Map(overview.paths.map((path) => [path.id, path]));
function candidateLabel(key) {
  if (key === "@continue") return "Continue the assigned scenario";
  return topics(
    key.startsWith("@") ? overview.ending_steps[key.slice(1)] : key,
  );
}
function pathName(k) {
  if (k.startsWith("node:"))
    return k.slice(5).split("/").slice(1).map(topics).join(" → ");
  return pathsById.get(k).label;
}
function pathCaption(key) {
  const caption = document.createDocumentFragment();
  if (!key.startsWith("path:")) {
    caption.append(pathName(key));
    return caption;
  }
  const steps = key.slice(5).split(",");
  const lastQuestion = steps.length - (steps.at(-1) === "@stop" ? 2 : 1);
  steps.forEach((part, i) => {
    if (i) caption.append(" → ");
    const text = topics(part);
    caption.append(
      i === lastQuestion ? el("span", text, "closing-label") : text,
    );
  });
  return caption;
}
const keys = overview.paths.map((x) => x.id),
  assigned = keys.filter((k) => k.startsWith("scenario:")),
  actual = keys.filter((k) => k.startsWith("path:"));
const rowsById = new Map(data.rows.map((r) => [r.id, r]));
for (const [key, canonical] of Object.entries(data.group_aliases)) {
  data.tables[key] = data.tables[canonical];
}
let a, b, metric, comparing, discoveryOpen;
let discoveryFilters = new URLSearchParams();
const expandedSteps = new Set();
let pathLimit = 5;
let shareSortSide = 0;
let inventoryOpen = Boolean(overview.survey_total);
const metrics = {
  recommended: "Recommended",
  ...Object.fromEntries(overview.hits_at.map(k => ["hits@" + k, "Hits@" + k])),
  mentioned: "Mentioned",
  ...data.grade_labels,
  ...data.web_labels,
};
const level = $("level");
level.replaceChildren(
  ...data.confidence_keys.map((key) => option(key, Number(key) + "% interval")),
);
function readLocation() {
  const p = new URLSearchParams(location.hash.slice(1));
  const valid = (key) => Object.hasOwn(data.group_aliases, key);
  a = valid(p.get("a")) ? p.get("a") : assigned[0] || "*";
  b = valid(p.get("b")) ? p.get("b") : null;
  comparing = p.get("view") === "compare";
  discoveryOpen = p.get("view") === "discovery";
  const root = a.replace(/^node:/, "").split("/")[0];
  if (comparing && !b)
    b =
      assigned.find((k) => k !== root) || actual.find((k) => k !== root) || "*";
  metric = overview.metrics.includes(p.get("metric"))
    ? p.get("metric")
    : "recommended";
  const savedLevel = (n) =>
    data.confidence_keys.find((key) => Number(key) === n);
  level.value =
    savedLevel(Number(p.get("ci"))) ?? savedLevel(design.confidence);
}
$("title").textContent = data.company + " · Buyer dialogue funnel";
$("meta").textContent = [
  "Scenarios",
  buyerModeLabel(design.buyer_mode),
  data.synthetic ? "Illustrative data" : data.model || "Model not recorded",
  design.provider + " · " + searchModeLabel(design.harness),
  overview.admitted + " assigned dialogues",
  overview.unknown_final + " final outcomes unknown",
].join(" · ");
$("close").onclick = () => $("dialog").close();
function members(k) {
  return data.members[data.group_aliases[k]].map((id) => rowsById.get(id));
}
function answerAt(row, step) {
  if (step === "final")
    return data.reply_continuations[row.id].final === "@unknown"
      ? null
      : row.turns.at(-1);
  return row.turns[Number(step) - 1];
}
function outcomeFor(row, step, metricKey) {
  if (metricKey.startsWith("verification:")) return data.grade_values?.[row.id]?.[step]?.[metricKey] ?? null;
  const answer = answerAt(row, step);
  if (!answer)
    return data.reply_continuations[row.id].final === "@unknown" ? null : false;
  if (metricKey.startsWith("hits@")) {
    return productHit(answer.recommended, answer, Number(metricKey.slice(5)));
  }
  const value = Object.hasOwn(data.web_labels, metricKey)
    ? data.web[answer.run_key]?.signals?.[metricKey]
    : answer[metricKey];
  return typeof value === "boolean" ? value : null;
}
function replyList(k, step, filter, metricKey, initialOutcome) {
  const body = modal(pathName(k) + " · " + stepName(step));
  const starts = members(k).filter(
    (row) => (!filter || filter(row)) && (!metricKey?.startsWith("verification:") ||
      Object.hasOwn(data.grade_values[row.id][step], metricKey)),
  );
  const receipts = el("div");
  if (metricKey) {
    const check = data.tables[k]?.[step]?.[metricKey]?.[level.value]?.verification;
    if (check) body.append(el("p", "Verification · " + verificationBreakdown(check), "small"));
    const label = el("label", metrics[metricKey] + " · ");
    const select = el("select");
    const choices = { yes: true, no: false, unknown: null };
    for (const [value, title] of [
      ["yes", check ? "Matched" : "Confirmed"],
      ["no", check ? "Did not match" : "Known no"],
      ["unknown", "Unknown"],
      ["all", "All starts"],
    ])
      select.add(option(value, title));
    select.value = initialOutcome;
    select.onchange = () =>
      show(
        select.value === "all"
          ? starts
          : starts.filter(
              (row) =>
                outcomeFor(row, step, metricKey) === choices[select.value],
            ),
      );
    label.append(select);
    body.append(label);
    select.onchange();
  } else show(starts);
  body.append(receipts);
  function show(selected) {
    receipts.replaceChildren(el("p", selected.length + (selected.length === 1 ? " dialogue" : " dialogues"), "small"));
    for (const row of selected) receipts.append(receipt(row, step));
  }
}
function receipt(r, step) {
  const d = details(
    "Dialogue ID " +
      r.id +
      " · " +
      (reasonLabels[r.end_reason] || r.end_reason),
  );
  d.className = "receipt";
  const at = step === "final" ? r.outcome_turn : Number(step);
  d.append(
    el("p", "Assigned · " + pathName("scenario:" + r.scenario), "small"),
    el("p", "Actual · " + r.observed_path.map(topics).join(" → "), "small"),
  );
  if (r.ending?.conditions?.length) {
    const evidence = details("Closing conditions");
    for (const check of r.ending.conditions) {
      const subject =
        check.subject === "alternatives"
          ? "At least " + check.min + " rival(s) " + check.status
          : check.name + " " + check.status;
      const detail = check.turns?.length
        ? " · answer " + check.turns.join(", ")
        : check.observed?.length
          ? " · " + check.observed.join(", ")
          : "";
      evidence.append(
        el(
          "p",
          subject +
            " · " +
            (check.met === true
              ? "met"
              : check.met === false
                ? "unmet"
                : "unknown") +
            detail,
          "small",
        ),
      );
      for (const line of groupEvidence(check)) evidence.append(el("p", line, "small"));
    }
    d.append(evidence);
  }
  r.turns.forEach((s, i) => {
    const q = details(i + 1 + ". " + s.prompt);
    q.open = i + 1 === at;
    const answer = formattedReply(s.answer_blob);
    q.append(el("p", "Run key · " + s.run_key, "small"), answer);
    if (s.first_mention === true)
      q.append(
        el(
          "p",
          s.company_named_by_buyer
            ? "First mention after the buyer named the company"
            : "First spontaneous mention",
          "small",
        ),
      );
    for (const note of productNotes(s)) q.append(el("p", note, "small"));
    appendEntityEvidence(q, s);
    const trace = data.web[s.run_key];
    if (trace) {
      const w = details("Web evidence");
      w.append(el("pre", JSON.stringify(trace, null, 2), "code"));
      q.append(w);
    }
    for (const route of r.routing.filter((z) => z.parent_reply === s.run_key)) {
      q.append(
        el(
          "p",
          "Eligible · " +
            ((route.eligible || []).map(candidateLabel).join(", ") ||
              "None recorded"),
          "small",
        ),
        el(
          "p",
          "Next · " + topics(data.reply_continuations[r.id][i + 1]),
          "small",
        ),
      );
      if (route.required_continuation)
        q.append(el("p", "All surveyed topics were marked unsuitable. The buyer drew from the observed topics because the survey offered no early finish.", "small"));
      for (const key of route.excluded || [])
        q.append(
          el(
            "p",
            candidateLabel(key) +
              " · " +
              (route.reasons?.[key] || "Previously ruled out"),
            "small",
          ),
        );
    }
    d.append(q);
  });
  return d;
}
function rootOf(key) {
  return key.replace(/^node:/, "").split("/")[0];
}
function selectBranch(side, key) {
  if (side) b = key;
  else a = key;
  render();
}
function closingNote(text = "Closing question") {
  return el("span", text, "closing-note");
}
function scenarioOutline(box, key, root) {
  const scenario = root.startsWith("scenario:") ? root.slice(9) : null;
  const stopped = Object.hasOwn(data.stop_turns, key);
  const priority = !stopped && design.priorities[scenario];
  if (!priority && !stopped && !root.startsWith("path:")) return;
  const list = el("ol", null, "scenario-outline");
  list.setAttribute(
    "aria-label",
    priority ? "Assigned questions" : "Observed questions",
  );
  function add(key, note) {
    const item = el("li");
    item.append(el("span", topics(key)));
    if (note) {
      item.className = "last-question";
      item.append(closingNote(note));
    }
    list.append(item);
  }
  const end = design.scenario_endings[scenario];
  const steps = stopped
    ? key.split("/").slice(1)
    : priority
      ? [...priority, overview.ending_steps[end]]
      : root.slice(5).split(",");
  if (stopped && steps.length === 1) return;
  const stopsOnTopic = steps.at(-1) === "@stop" && steps.length > 1;
  for (const [i, key] of steps.entries()) {
    if (stopsOnTopic && key === "@stop") continue;
    const lastTopic = stopsOnTopic && i === steps.length - 2;
    add(
      key,
      design.survey_modules?.[key] ? "Survey" : isClosing(key) ? "Closing question" : lastTopic ? "Last question" : null,
    );
  }
  box.append(list);
  const survey = priority && overview.surveys_by_scenario?.[scenario];
  if (survey) {
    const details = el("details");
    details.append(el("summary", "Survey paths · " + survey.complete + " complete · " + survey.incomplete + " incomplete"));
    for (const [path, count] of Object.entries(survey.paths)) {
      const row = el("div", null, "small");
      row.append(pathCaption(path), document.createTextNode(" · " + count + "/" + survey.complete + " · " + pct(count, survey.complete)));
      details.append(row);
    }
    box.append(details);
  }
  const rule = priority && design.closing_parts[end]?.rule;
  if (rule)
    box.append(
      el(
        "p",
        rule.fallback === "stop"
          ? "If the comparison conditions are unmet, the dialogue ends on the previous answer."
          : "If the comparison conditions are unmet, the buyer asks the open recommendation question.",
        "small",
      ),
    );
}
function selectPaths() {
  const host = $("paths");
  host.replaceChildren();
  $("paths-title").textContent = comparing
    ? "Compare scenarios"
    : "Buyer scenario";
  $("swap").hidden = !comparing;
  for (const [side, key] of comparing
    ? [
        [0, a],
        [1, b],
      ]
    : [[0, a]]) {
    const root = rootOf(key);
    const change = (newKey) => selectBranch(side, newKey);
    const box = el("div", null, "path route-card " + (side ? "b" : "a"));
    const label = el("label", null, "path-heading");
    if (comparing)
      label.append(el("span", side ? "Branch B" : "Branch A", "label"));
    const select = el("select");
    select.setAttribute(
      "aria-label",
      side ? "Compare with" : "Select scenario or path",
    );
    select.add(option("*", "All dialogues"));
    for (const [title, values] of [
      ["Assigned scenarios", assigned],
      ["Actual paths", actual],
    ]) {
      if (!values.length) continue;
      const group = el("optgroup");
      group.label = title;
      for (const value of values) group.append(option(value, pathName(value)));
      select.append(group);
    }
    select.value = root;
    select.onchange = () => change(select.value);
    label.append(select);
    box.append(label);
    const entry = pathsById.get(root);
    scenarioOutline(box, key, root);
    box.append(
      el(
        "p",
        entry.starts +
          " dialogues · " +
          pct(entry.starts, overview.admitted) +
          " of starts",
        "path-count",
      ),
      el(
        "p",
        overview.autodiscovery.formation_notes[
          data.selection_design[key].formation
        ],
        "small",
      ),
    );
    if (entry.survey_total && root.startsWith("path:"))
      box.append(
        el(
          "p",
          "Intended in the survey · " +
            entry.survey_count +
            "/" +
            entry.survey_total,
          "small",
        ),
      );
    if (key !== root) {
      const pinned = el("div", null, "pinned-branch");
      pinned.append(
        el(
          "span",
          "Pinned · " +
            pathName(key) +
            " · " +
            members(key).length +
            "/" +
            entry.starts,
        ),
        button("Clear pin", () => change(root)),
      );
      box.append(pinned);
    }
    host.append(box);
  }
  $("swap").onclick = () => {
    [a, b] = [b, a];
    render();
  };
}
function rateLabel(v) {
  if (v.unknown && v.unknown === v.starts) return v.unknown + " unknown";
  if (v.unknown) return v.hits + "/" + v.starts + " · " + percentRange(v.observed);
  return v.hits + "/" + v.starts + " · " + pct(v.hits, v.starts);
}
function outcomeCell(key, step, side, metricKey = metric) {
  const td = el("td", null, "sample-cell " + side);
  td.dataset.side = comparing
    ? side === "a"
      ? "Branch A"
      : "Branch B"
    : metrics[metricKey];
  if (!key) {
    td.textContent = "—";
    return td;
  }
  const v = data.tables[key][step][metricKey][level.value];
  if (!v.observed) {
    td.append(el("span", "—"), el("div", v.verification ? "No scheduled check" : "No reply at this step", "ci"));
    return td;
  }
  const allUnknown = v.unknown === v.starts;
  const defaultOutcome = allUnknown ? "unknown" : v.verification && !v.hits ? "no" : "yes";
  td.append(
    button(
      rateLabel(v),
      () => replyList(key, step, null, metricKey, defaultOutcome),
      "rate",
    ),
    el(
      "div",
      level.value +
        "% CI " +
        percentRange(v.interval) +
        (v.unknown && !allUnknown ? " · " + v.unknown + " unknown" : ""),
      "ci",
    ),
  );
  return td;
}
function diff(x, y, sharedUnknown = 0, sameByDesign = false) {
  if (!x?.observed || !y?.observed) return null;
  if (sameByDesign) return { observed: [0, 0], interval: [0, 0] };
  const n = x.starts,
    m = y.starts;
  const shared = sharedUnknown * Math.min(n, m);
  return {
    observed: [
      (100 * (x.hits * m - (y.hits + y.unknown) * n + shared)) / (n * m),
      (100 * ((x.hits + x.unknown) * m - y.hits * n - shared)) / (n * m),
    ],
    interval: [x.interval[0] - y.interval[1], x.interval[1] - y.interval[0]],
  };
}
function selectedDifference(step, metricKey, shared, sameByDesign) {
  return diff(
    data.tables[a][step][metricKey][level.value],
    data.tables[b][step][metricKey][level.value],
    shared.filter((row) => (!metricKey.startsWith("verification:") || Object.hasOwn(data.grade_values[row.id][step],metricKey)) && outcomeFor(row, step, metricKey) === null).length,
    sameByDesign,
  );
}
function deltaText(v) {
  return v
    ? (Math.abs(v[1] - v[0]) < 0.001
        ? number(v[0])
        : v.map(number).join(" to ")) + " pp"
    : "—";
}
function pinIcon() {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS(ns, "path");
  path.setAttribute("d", "M8 3h8l-1 2v4l3 4v2H6v-2l3-4V5z M12 15v6");
  path.setAttribute("transform", "rotate(35 12 12)");
  svg.append(path);
  return svg;
}
function pinControl(entry, side, step) {
  const pin = entry?.branches[0];
  if (!pin) return null;
  const pressed = pin.unpin_to != null;
  const label =
    (pressed ? "Unpin branch" : "Pin branch") +
    " · " +
    pathName(pin.id) +
    (comparing ? (side ? " · Branch B" : " · Branch A") : "");
  const control = button(
    null,
    () => {
      expandedSteps.add(step);
      selectBranch(side, pin.unpin_to ?? pin.id);
      const area = document.querySelector(
        '.route-details[data-step="' + step + '"]',
      );
      const card = $("paths").children[side];
      (
        area?.querySelector(
          '.branch-pin[data-side="' + side + '"][aria-pressed="true"]',
        ) ||
        area?.querySelector("summary") ||
        card.querySelector(".pinned-branch button") ||
        card.querySelector("select")
      ).focus({ preventScroll: true });
    },
    "branch-pin",
  );
  control.dataset.side = String(side);
  control.title = label;
  control.setAttribute("aria-label", label);
  control.setAttribute("aria-pressed", String(pressed));
  control.append(pinIcon());
  return control;
}
function showsTurn(key, step) {
  if (step === "final" || step === "opening") return true;
  const stop = data.stop_turns[key];
  return (stop == null || Number(step) <= stop) &&
    data.turn_visibility[data.group_aliases[key]][step].visible;
}
function scenarioOutcomeCell(key, step, side) {
  const visible = showsTurn(key, step);
  const cell = outcomeCell(visible ? key : null, step, side);
  if (step !== "final") {
    const closing = data.turn_visibility[data.group_aliases[key]][step].closing_replies;
    if (closing) {
      const note = visible
        ? "Includes " + closing + (closing === 1 ? " closing reply" : " closing replies")
        : "Shown in Final answer";
      cell.append(el("small", note, "ci"));
    }
  }
  return cell;
}
function breakdown(field, step, sides, column) {
  const table = el("table", null, "route-breakdown");
  table.dataset.field = field;
  const hdr = el("tr");
  hdr.append(el("th", column));
  const sortSide = comparing ? shareSortSide : 0;
  for (const [i, title] of (comparing
    ? ["Branch A", "Branch B"]
    : ["Dialogues"]
  ).entries()) {
    const th = el("th");
    th.scope = "col";
    if (i === sortSide) th.setAttribute("aria-sort", "descending");
    if (comparing) {
      const sort = button(
        title + (i === sortSide ? " ↓" : ""),
        () => {
          expandedSteps.add(step);
          shareSortSide = i;
          renderTable();
          document
            .querySelector(
              '.route-breakdown[data-field="' +
                field +
                '"] .share-sort[data-side="' +
                i +
                '"]',
            )
            .focus({ preventScroll: true });
        },
        "share-sort",
      );
      sort.dataset.side = String(i);
      sort.setAttribute(
        "aria-label",
        "Sort by " + title + " share, highest first",
      );
      th.append(sort);
    } else th.textContent = title;
    hdr.append(th);
  }
  table.append(hdr);
  const counts = sides.map((group) =>
    showsTurn(group, field) ? data.continuations[group][field] : {},
  );
  const choices = [
    ...new Set(counts.flatMap((entries) => Object.keys(entries))),
  ];
  const hits = (side, key) => counts[side]?.[key]?.starts || 0;
  choices.sort(
    (x, y) =>
      hits(sortSide, y) - hits(sortSide, x) ||
      hits(1 - sortSide, y) - hits(1 - sortSide, x) ||
      topics(x).localeCompare(topics(y)) ||
      x.localeCompare(y),
  );
  for (const k of choices) {
    const line = el("tr");
    const heading = el("th");
    heading.append(el("span", topics(k)));
    if (field !== "final" && isClosing(k)) heading.append(closingNote());
    line.append(heading);
    for (const [side, group] of sides.entries()) {
      const cell = el("td");
      if (!showsTurn(group, field)) {
        cell.textContent = "—";
        line.append(cell);
        continue;
      }
      const detail = counts[side][k];
      const n = detail?.starts || 0,
        total = members(group).length;
      const share = n + "/" + total + " · " + pct(n, total);
      cell.append(
        n
          ? button(share, () =>
              replyList(
                group,
                step,
                (r) => data.reply_continuations[r.id][field] === k,
              ),
            )
          : el("span", share),
      );
      const pin = pinControl(detail, side, step);
      if (pin) (comparing ? cell : heading).append(pin);
      line.append(cell);
    }
    table.append(line);
  }
  return table;
}
function verificationEvidence(items, ruleName, grade, gradeTitle) {
  const body = modal(ruleName + " · " + gradeTitle);
  for (const x of items.filter(x => !grade || x.status === grade)) {
    const row = rowsById.get(x.dialogue_id);
    const rule = data.verification.rules[x.rule];
    const section = el("section", null, "receipt");
    section.append(el("h3", "Dialogue " + x.dialogue_id + (x.turn ? " · Answer " + x.turn : "")));
    if (isCitation(rule)) {
      section.append(el("p", checkGrade(rule, x.status)));
    } else {
      const refLine = el("p", "Expected " + referenceText(rule));
      if (rule.source) {
        const link = el("a", "Source · " + rule.source.as_of);
        if (/^https?:\/\//i.test(rule.source.url)) link.href = rule.source.url;
        refLine.append(" · ", link);
      }
      section.append(refLine);
    }
    if (rule.source?.excerpt) section.append(el("blockquote",rule.source.excerpt));
    citationEvidence(section, x);
    if (x.reason) section.append(el("p", x.reason));
    showNormalization(section, x);
    if (!x.normalization && x.observed_values?.length)
      section.append(el("p", "Observed · " + x.observed_values.map(v => rule.field ? JSON.stringify(v) : referenceText({
        module: rule.module, expected: {...rule.expected, amount:v, value:v}
      })).join(" / ")));
    for (const c of x.claims || []) {
      if (c.fields) continue;
      const values = c.evidence ? [c.evidence] : c.numbers;
      const evidence = [c.subject, ...values.flatMap(n => [n, ...(n.headers || [])]), c.unit, c.period, c.per].filter(Boolean);
      const quotes = [...new Set(evidence.map(e => e.ref + " · “" + e.quote + "”"))];
      section.append(el("p", c.subject.value + " · " + c.form + " · " + (c.evidence ? JSON.stringify(c.value) : c.numbers.map(n => n.value).join(" + "))));
      for (const line of quotes) section.append(el("blockquote", line));
    }
    const answer = x.turn ? (row.turns[x.turn-1] || row.failed_turn) : null;
    if (answer) section.append(el("p", answer.prompt));
    section.append(receipt(row, String(x.turn || "final")));
    body.append(section);
  }
}
function renderTable() {
  const body = $("rank-rows");
  body.replaceChildren();
  const sides = comparing ? [a, b] : [a];
  const bIds = new Set(comparing ? data.members[data.group_aliases[b]] : []);
  const shared = comparing ? members(a).filter((row) => bIds.has(row.id)) : [];
  const sameByDesign =
    comparing &&
    data.selection_design[a].population === data.selection_design[b].population;
  let note = metric.startsWith("verification:")
    ? "Rates count matches across starts assigned the check. Select a rate to see comparable answers, matches and saved replies."
    : "Rates use all starts in the selection. Final answer uses the last reply in each finished dialogue. Select a count to inspect its outcomes.";
  if (sameByDesign)
    note += " These selections identify the same population by design.";
  else if (shared.length)
    note +=
      " The selections share " +
      shared.length +
      " starts. The observed difference matches outcomes by dialogue ID. Its confidence interval uses simultaneous bounds for both rates.";
  $("rate-note").textContent = note;
  const titles = comparing
    ? ["Buyer dialogue", "Branch A", "Branch B", "Difference · A minus B"]
    : ["Buyer dialogue", "Reached", metrics[metric]];
  document
    .querySelector(".funnel colgroup")
    .replaceChildren(...titles.map(() => el("col")));
  $("table-head").replaceChildren(...titles.map((t) => el("th", t)));
  for (const step of data.steps) {
    if (!sides.some((key) => showsTurn(key, step))) continue;
    const tr = el("tr", null, step === "final" ? "final-row" : null),
      head = el("th", stepName(step));
    const extra = details(
      step === "final" ? "How it ended" : "Next questions",
    );
    tr.append(head);
    if (!comparing) {
      const { reached } = data.tables[a][step][metric][level.value];
      // Reach uses all starts even when only some have a scheduled check.
      const reachedCell = el("td", reached + "/" + data.members[data.group_aliases[a]].length, "sample-cell");
      reachedCell.dataset.side = "Reached";
      tr.append(reachedCell);
    }
    sides.forEach((key, index) =>
      tr.append(scenarioOutcomeCell(key, step, index ? "b" : "a")),
    );
    if (comparing) {
      const d = sides.every(key => showsTurn(key, step))
        ? selectedDifference(step, metric, shared, sameByDesign)
        : null;
      const td = el("td", null, "delta-cell");
      td.append(
        el("strong", deltaText(d?.observed), "delta"),
        el("div", d ? level.value + "% CI " + deltaText(d.interval) : "", "ci"),
      );
      if (a.startsWith("scenario:") && b.startsWith("scenario:")) {
        const primary = plannedResults?.([a.slice(9)], [b.slice(9)], step, metric, level.value);
        if (primary) td.append(primary);
      }
      tr.append(td);
    }
    body.append(tr);
    const row = el("tr"),
      area = el("td");
    area.colSpan = titles.length;
    extra.className = "route-details";
    extra.dataset.step = step;
    extra.open = expandedSteps.has(step);
    extra.ontoggle = () => {
      if (!extra.isConnected) return;
      if (extra.open) expandedSteps.add(step);
      else expandedSteps.delete(step);
    };
    if (
      step === "1" &&
      sides.some(
        (key) =>
          Object.keys(data.continuations[rootOf(key)].opening).length > 1,
      )
    ) {
      extra.append(breakdown("opening", step, sides, "Opening question"));
    }
    const table = breakdown(
      step,
      step,
      sides,
      step === "final" ? "How it ended" : "Continuation",
    );
    extra.append(table);
    area.append(extra);
    row.append(area);
    body.append(row);
  }
  renderVerification(sides, sameByDesign);
}
function pathList() {
  const host = $("report-scope");
  host.hidden = false;
  host.className = "route-inventory";
  host.replaceChildren();
  const d = details("Observed paths · " + actual.length);
  d.open = inventoryOpen;
  d.ontoggle = () => {
    if (d.isConnected) inventoryOpen = d.open;
  };
  const select = el("select");
  select.setAttribute("aria-label", "Top observed paths");
  [3, 5, 10, Math.max(11, actual.length)].forEach((n, i) =>
    select.append(option(n, i === 3 ? "Show all" : "Top " + n)),
  );
  select.value = pathLimit;
  select.onchange = () => {
    pathLimit = Number(select.value);
    pathList();
  };
  d.append(select);
  const table = el("table", null, "route-breakdown"),
    head = el("tr");
  head.append(
    ...[
      "Actual path",
      ...(overview.survey_total ? ["Survey · intended"] : []),
      "Study · observed",
    ].map((s) => el("th", s)),
  );
  table.append(head);
  const picked = overview.paths
    .filter((x) => x.id.startsWith("path:"))
    .slice(0, pathLimit);
  const surveyTotal = overview.survey_total || 0;
  for (const row of [
    ...picked,
    {
      id: "other",
      starts: overview.admitted - picked.reduce((s, x) => s + x.starts, 0),
      survey_count:
        surveyTotal - picked.reduce((s, x) => s + (x.survey_count || 0), 0),
    },
  ]) {
    const tr = el("tr"),
      h = el("th");
    if (row.id === "other") h.textContent = "Other / unresolved";
    else {
      const link = button(null, () => {
        a = row.id;
        render();
      });
      link.append(pathCaption(row.id));
      h.append(link);
    }
    tr.append(h);
    if (overview.survey_total)
      tr.append(
        el(
          "td",
          row.survey_count +
            "/" +
            surveyTotal +
            " · " +
            pct(row.survey_count, surveyTotal),
        ),
      );
    tr.append(
      el(
        "td",
        row.starts +
          "/" +
          overview.admitted +
          " · " +
          pct(row.starts, overview.admitted),
      ),
    );
    table.append(tr);
  }
  d.append(table);
  host.append(d);
}
function updateNavigation(params, view) {
  history.replaceState(null, "", "#" + params);
  for (const [id, destination] of [
    ["single-link", "scenario"], ["compare-link", "compare"], ["discover-link", "discovery"],
  ]) {
    const target = destination === "discovery"
      ? new URLSearchParams(discoveryFilters)
      : new URLSearchParams();
    for (const key of ["a", "b", "metric", "ci"]) {
      if (params.has(key)) target.set(key, params.get(key));
    }
    target.set("view", destination);
    $(id).href = "#" + target;
    if (destination === view) $(id).setAttribute("aria-current", "page");
    else $(id).removeAttribute("aria-current");
  }
}
function render() {
  document.body.classList.add("scenario-report");
  document.body.classList.toggle("single-view", !comparing);
  $("scenario-pages").hidden = false;
  $("scenario-paths").hidden = discoveryOpen;
  $("comparison").hidden = discoveryOpen;
  $("discover").hidden = !discoveryOpen;
  if (discoveryOpen) {
    renderDiscovery();
    return;
  }
  selectPaths();
  pathList();
  renderTable();
  showMetric(metric);
  const view = comparing ? "compare" : "scenario";
  const p = new URLSearchParams({ view, a, metric, ci: level.value });
  if (b) p.set("b", b);
  updateNavigation(p, view);
}
const showMetric = setupMetricPicker(metrics, data.web_labels, selected => {
  metric = selected;
  render();
});
level.onchange = render;
$("brief").onclick = () => {
  const body = modal("Buyer brief");
  body.append(el("p", design.buyer_brief));
  for (const [name, part] of Object.entries(design.closing_parts)) {
    const rule = part.rule;
    const company = rule?.conditions?.company,
      rivals = rule?.conditions?.alternatives,
      groupRule = groupRuleText(rivals);
    body.append(
      el("h3", topics(overview.ending_steps[name])),
      el(
        "p",
        (rule?.question || part.question).replace("{options}", () =>
          part.competitor
            ? [data.company, part.competitor].join(", ")
            : data.company + " and the eligible rivals",
        ),
      ),
    );
    if (rule)
      body.append(
        el(
          "p",
          (company
            ? "The assistant must have " + company + " " + data.company + ". "
            : "") +
            (rivals
              ? "At least " +
                rivals.min +
                " eligible rival(s) must have been " +
                rivals.status +
                ". "
              : "") +
            (groupRule ? groupRule + " " : "") +
            (rule.fallback === "stop"
              ? "If a condition is unmet, the dialogue ends."
              : "If a condition is unmet, the buyer asks the open question."),
          "small",
        ),
      );
  }
};
$("method").onclick = () => {
  const body = modal("Method & data");
  body.append(
    el(
      "p",
      data.synthetic
        ? "Synthetic demonstration. No provider requests were made."
        : data.model + " · " + overview.admitted + " assigned starts.",
    ),
    el(
      "p",
      "Each start follows one path. A rejected topic stays excluded. Actual path comparisons describe the conversations that reached each path.",
    ),
    el(
      "p",
      "Intervals allow unknown results either value. They use independent starts per assigned scenario and cover the planned metrics, turns and routes together. Pooled bounds weight scenarios by their observed share in the selected group.",
    ),
  );
};
$("follow").onclick = () => {
  const body = modal("Plan more dialogues");
  body.append(
    el(
      "p",
      "Selected for follow-up · " +
        pathName(a) +
        (comparing ? " / " + pathName(b) : ""),
    ),
    el(
      "p",
      "Increase the total repeats or budget and preview the original scenario selection. A realized path depends on the replies the buyer receives.",
    ),
  );
};
indexVerificationReceipts();
window.addEventListener("hashchange", () => {
  readLocation();
  render();
});
readLocation();
render();
