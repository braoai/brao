// Display the aggregates and original receipts included in the offline scenario report.
const verificationReceipts = new Map();
let exportDiscovery = null;
const allCases = "@all";

function indexVerificationReceipts() {
  for (const item of data.verification?.rows || []) {
    const key = item.rule + "/" + item.read;
    if (!verificationReceipts.has(key)) verificationReceipts.set(key, new Map());
    const dialogues = verificationReceipts.get(key);
    if (!dialogues.has(item.dialogue_id)) dialogues.set(item.dialogue_id, []);
    dialogues.get(item.dialogue_id).push(item);
  }
}
function receiptsForCheck(key, read, ids) {
  const index = verificationReceipts.get(key + "/" + read);
  return index ? ids.flatMap((id) => index.get(id) || []) : [];
}
function factName(rule) {
  return (rule.field || rule.name).replaceAll("_", " ");
}
function caseLabel(rule) {
  if (rule.owner === "@study") return "Study";
  return overview.step_labels[rule.owner] || rule.owner.replaceAll("_", " ");
}
function blankTable(headers, title) {
  const wrap = el("div", null, "dx-table-wrap");
  const table = el("table", null, "dx-table");
  table.setAttribute("aria-label", title);
  const head = table.createTHead().insertRow();
  for (const title of headers) {
    const th = el("th", title);
    th.scope = "col";
    head.append(th);
  }
  wrap.append(table);
  return { wrap, head, body: table.createTBody() };
}
function openGrade(key, read, ids, grade) {
  const rule = data.verification.rules[key];
  verificationEvidence(receiptsForCheck(key, read, ids), factName(rule), grade,
    grade ? checkGrade(rule, grade) : "All outcomes");
}
function citationAction(key, read, ids, stat, grade = "match") {
  if (!isCitation(data.verification.rules[key]) || !stat?.starts) return null;
  return () => openGrade(key, read, ids, stat.hits ? grade : null);
}
function gradeLinks(cell, key, read, ids, counts, assigned) {
  const group = details("Grades & saved replies");
  if (assigned) {
    const matched = counts.match || 0;
    const comparable = matched + (counts.mismatch || 0);
    group.append(el("p", verificationBreakdown({assigned, comparable, matched}), "small"));
  }
  const links = el("div", null, "grade-links");
  for (const grade of Object.keys(gradeLabels)) {
    const label = checkGrade(data.verification.rules[key], grade);
    if (!counts[grade]) continue;
    links.append(button(label + " " + counts[grade], () => openGrade(key, read, ids, grade)));
  }
  group.append(links);
  cell.append(group);
}
function reportRate(cell, stat, action, ciLevel) {
  if (!stat || !stat.starts) {
    cell.textContent = "—";
    return;
  }
  const text = rateLabel(stat);
  cell.append(action ? button(text, action) : el("span", text, "measure"));
  const notes = [];
  if (ciLevel && stat.interval) notes.push(ciLevel + "% CI " + percentRange(stat.interval));
  if (stat.unknown && stat.unknown < stat.starts) notes.push(stat.unknown + " unknown");
  if (notes.length) cell.append(el("small", notes.join(" · "), "small"));
}
function deltaRange(v) {
  const signed = (n) => (n > 0.049 ? "+" : "") + number(n).replace("-", "−");
  return (Math.abs(v[1] - v[0]) < 0.001 ? signed(v[0]) : v.map(signed).join(" to ")) + " pp";
}
function appendDifference(row, delta) {
  if (!delta) {
    row.insertCell().textContent = "—";
    row.insertCell().textContent = "—";
    return;
  }
  row.insertCell().append(el("strong", deltaRange(delta.observed), "measure"));
  row.insertCell().textContent = deltaRange(delta.interval);
}
function addBranchNames(head, selections) {
  if (selections.length === 2)
    selections.forEach((g, i) => head.cells[i + 2].append(el("small", pathName(g), "small")));
}
function renderStudyChecks(area, groups, cases, ids) {
  if (!cases.length) return;
  const disclosure = details("Study-wide checks on individual replies");
  const { wrap, head, body } = blankTable(
    ["Check", "Measure", ...(groups.length === 2 ? ["Branch A", "Branch B"] : [pathName(groups[0])])],
    "Study-wide checks by branch",
  );
  body.parentElement.classList.add("dx-facts-by-reply");
  addBranchNames(head, groups);
  for (const { key, rule, stats } of cases) {
    const block = body.rows.length ? body.parentElement.createTBody() : body;
    if (isCitation(rule)) {
      const row = block.insertRow();
      row.insertCell().append(el("strong", factName(rule)), referenceLabel(rule));
      row.insertCell().textContent = "Replies citing an expected page / known replies";
      stats.forEach((stat, i) => {
        const cell = row.insertCell();
        if (stat?.cited_of_known[1]) {
          const grade = stat.cited_of_known[0] ? "match" : "mismatch";
          cell.append(button(stat.cited_of_known.join("/"), () => openGrade(key, "each_answer", ids[i], grade)));
        } else cell.textContent = "—";
        if (stat) {
          if (stat.counts.technical_unknown) cell.append(el("small", stat.counts.technical_unknown + " unknown", "small"));
          gradeLinks(cell, key, "each_answer", ids[i], stat.counts);
        }
      });
      continue;
    }
    const stated = block.insertRow(),
      correct = block.insertRow();
    const check = el("th");
    check.scope = "rowgroup";
    check.rowSpan = 2;
    check.append(el("strong", factName(rule)), el("small", "Expected " + referenceText(rule), "small"));
    stated.append(check);
    for (const [row, title] of [
      [stated, "Replies stating the claim / known replies"],
      [correct, "Correct / comparable replies"],
    ]) {
      const label = el("th", title);
      label.scope = "row";
      row.append(label);
    }
    for (const [i, stat] of stats.entries()) {
      const coverage = stated.insertCell(),
        accuracy = correct.insertCell();
      if (!stat) {
        coverage.textContent = accuracy.textContent = "—";
        continue;
      }
      coverage.textContent = stat.claims_of_known[1] ? stat.claims_of_known.join("/") : "—";
      accuracy.textContent = stat.correct_of_comparable[1] ? stat.correct_of_comparable.join("/") : "—";
      if (stat.counts.technical_unknown)
        coverage.append(el("small", stat.counts.technical_unknown + " unknown", "small"));
      if (stat.counts.ambiguous) accuracy.append(el("small", stat.counts.ambiguous + " ambiguous", "small"));
      gradeLinks(accuracy, key, "each_answer", ids[i], stat.counts);
    }
  }
  disclosure.append(wrap);
  area.append(disclosure);
}
function renderVerification(selections, sameByDesign) {
  const section = $("verification"),
    area = $("verification-results");
  const rules = Object.entries(data.verification?.rules || {});
  section.hidden = !rules.length;
  area.replaceChildren();
  if (section.hidden) return;
  const sides = selections.map((key) => data.group_aliases[key]);
  const ids = sides.map((k) => data.members[k]);
  const cases = [];
  for (const [key, rule] of rules) {
    for (const read of rule.read || ["each_answer"]) {
      const stats = sides.map((k) => data.verification_tables[k]?.[level.value]?.[key + "/" + read]);
      if (stats.some((s) => s?.observations)) cases.push({ key, rule, read, stats });
    }
  }
  const modules = cases.filter((c) => c.read !== "each_answer");
  const compare = selections.length === 2;
  const shared = compare && modules.some((c) => c.stats.every(Boolean));
  if (modules.length) {
    if (compare && !shared) {
      const present = sides.map((_, i) => new Set(modules.filter((c) => c.stats[i]).map((c) => c.key)));
      let note =
        "These questions checked different facts. A − B compares the same fact and expected answer in both branches.";
      if (present.some((keys) => !keys.size)) {
        note = "Only Branch " + (present[0].size ? "A" : "B") + " has saved checks for these questions.";
      } else if ([...present[0]].some((key) => present[1].has(key))) {
        note =
          "These branches checked the same fact in different replies. A − B compares two question answers or two final answers.";
      }
      area.append(el("p", note, "dx-foot"));
    }
    const headers = [
      "Case & expected value",
      "Answer checked",
      ...(compare ? ["Branch A · matched", "Branch B · matched"] : ["Matched"]),
    ];
    if (shared) headers.push("A − B", level.value + "% interval");
    const { wrap, head, body } = blankTable(headers, "Saved verification results by question and branch");
    addBranchNames(head, selections);
    // The same rule can be scheduled at the question and again at the close.
    // Group by rule ID, since different checks may share a question label.
    const names = new Map();
    for (const { key, rule, read, stats } of modules) {
      const row = body.insertRow();
      row.dataset.rule = key;
      row.dataset.read = read;
      if (names.has(key)) {
        names.get(key).rowSpan += 1;
      } else {
        const name = row.insertCell();
        name.rowSpan = 1;
        names.set(key, name);
        name.append(el("strong", caseLabel(rule)), referenceLabel(rule, factName(rule) + " · "));
      }
      const reply = row.insertCell();
      if (read === "module_answer") {
        const turns = new Set(receiptsForCheck(key, read, ids.flat()).map(item => item.turn).filter(Boolean));
        reply.textContent = turns.size === 1 ? "Answer " + [...turns][0] + " · When asked" : "When asked";
      } else reply.textContent = readLabels[read];
      const ciLevel = shared && stats.every(Boolean) ? null : level.value;
      stats.forEach((s, i) => {
        const cell = row.insertCell();
        reportRate(cell, s, citationAction(key, read, ids[i], s), ciLevel);
        if (s) gradeLinks(cell, key, read, ids[i], s.counts, s.starts);
        else cell.title = "No saved check for this fact and reply";
      });
      if (shared) {
        const [left, right] = stats;
        let sharedUnknown = 0;
        if (left?.unknown && right?.unknown) {
          const rightIds = new Set(ids[1]);
          sharedUnknown = receiptsForCheck(key, read, ids[0]).filter(
            (item) => item.status === "technical_unknown" && rightIds.has(item.dialogue_id),
          ).length;
        }
        appendDifference(row, diff(left, right, sharedUnknown, sameByDesign));
      }
    }
    area.append(wrap);
  } else if (rules.some(([, rule]) => rule.owner !== "@study")) {
    area.append(el("p", "No saved checks for the questions in these dialogues.", "dx-foot"));
  }
  renderStudyChecks(
    area,
    selections,
    cases.filter((c) => c.read === "each_answer"),
    ids,
  );
}

function changeDiscovery(params, focusId) {
  history.replaceState(null, "", "#" + params);
  renderDiscovery();
  if (focusId) $(focusId)?.focus({ preventScroll: true });
}
function discoveryField(host, params, key, title, choices, fallback) {
  const values = choices.map(([value]) => value);
  const chosen = [params.get(key), fallback, values[0]].find((value) => values.includes(value));
  if (chosen === undefined) {
    params.delete(key);
    return null;
  }
  const label = el("label", null, "dx-field"),
    select = el("select", null, "confidence");
  select.id = "dx-" + key;
  select.setAttribute("aria-label", title);
  for (const [value, name] of choices) select.add(option(value, name));
  select.value = chosen;
  select.onchange = () => {
    params.set(key, select.value);
    if (key === "scope") params.delete("minimum");
    changeDiscovery(params, select.id);
  };
  params.set(key, chosen);
  label.append(el("span", title), select);
  host.append(label);
  return chosen;
}
function minimumStartsField(host, params, fallback) {
  const parsed = Number(params.get("minimum"));
  const minimum = Number.isSafeInteger(parsed) && parsed > 0 ? parsed : fallback;
  const label = el("label", null, "dx-field"),
    input = el("input");
  input.id = "dx-minimum";
  input.type = "number";
  input.min = input.step = "1";
  input.value = String(minimum);
  input.onchange = () => {
    const n = Number(input.value);
    if (Number.isSafeInteger(n) && n > 0) {
      params.set("minimum", String(n));
      changeDiscovery(params, input.id);
    } else input.value = String(minimum);
  };
  params.set("minimum", String(minimum));
  label.append(el("span", "Minimum eligible starts"), input);
  host.append(label);
  return minimum;
}
function eventTitle(key, step) {
  return metrics[key] + " in " + (step === "final" ? "the final answer" : "answer " + step);
}
function eventOverview(host, groups, metricKey, step, params) {
  const panel = el("section", null, "dx-overview");
  panel.append(
    el("h3", metrics[metricKey] + " · Event at each answer"),
    el(
      "p",
      "A dialogue can count in several answers. Final answer uses its last substantive reply.",
      "dx-foot",
    ),
  );
  const { wrap, head, body } = blankTable(
    ["Branch", "Starts", ...data.steps.map(stepName)],
    "Event at each answer",
  );
  data.steps.forEach((key, index) => {
    const header = head.cells[index + 2];
    const choose = button(
      stepName(key),
      () => {
        params.set("turn", key);
        changeDiscovery(params, "column-" + key);
      },
      "dx-col-pick",
    );
    choose.dataset.answer = key;
    choose.id = "column-" + key;
    choose.setAttribute("aria-label", "Compare branches · " + eventTitle(metricKey, key));
    choose.setAttribute("aria-pressed", String(key === step));
    if (key === step) header.classList.add("dx-selected-col");
    header.replaceChildren(choose);
  });
  for (const g of groups) {
    const r = body.insertRow();
    r.insertCell().textContent = g.label;
    r.insertCell().textContent = g.stat.starts;
    for (const key of data.steps) {
      const s = g.columns[key],
        cell = r.insertCell();
      if (key === step) cell.classList.add("dx-selected-col");
      if (s.starts) {
        cell.append(
          button(String(s.hits), () =>
            replyList(g.id, key, null, metricKey, s.hits ? "yes" : s.unknown ? "unknown" : "no"),
          ),
        );
        if (s.unknown) cell.append(el("small", s.unknown + " unknown", "small"));
      } else cell.textContent = "—";
    }
  }
  panel.append(wrap);
  host.append(panel);
}
function receiptIds(group) {
  return group.members || data.members[data.group_aliases[group.id]];
}
function evidenceForGroup(group, metricKey, step, read) {
  const ids = receiptIds(group);
  if (group.rule)
    return receiptsForCheck(group.rule, read, ids).map((item) => ({
      dialogue_id: item.dialogue_id,
      run_key: item.run_key ?? null,
      rule: group.rule,
      revision: data.verification.rules[group.rule].revision,
      read,
      status: item.status,
      turn: item.turn ?? null,
    }));
  return ids.map((id) => {
    const row = rowsById.get(id);
    return {
      dialogue_id: id,
      run_key: answerAt(row, step)?.run_key ?? null,
      outcome: outcomeFor(row, step, metricKey),
    };
  });
}
function discoveryGroups(scope, assignment) {
  if (scope === "closings") return data.discovery.closing_groups[assignment] || [];
  const keys = scope === "pairs" ? actual : assigned;
  return keys.filter((k) => data.discovery.events[k]).map((id) => ({ id, label: pathName(id) }));
}
function discoveryPairs(groups, sort) {
  const items = [];
  let screened = 0;
  // Groups within the same scope partition independent starts. Each case is compared separately.
  const cases = new Map();
  for (const group of groups) {
    if (!cases.has(group.rule)) cases.set(group.rule, []);
    cases.get(group.rule).push(group);
  }
  for (const units of cases.values()) {
    for (const [index, left] of units.entries()) {
      for (let j = index + 1; j < units.length; j++) {
        const right = units[j],
          gap = diff(left.stat, right.stat);
        if (!gap) continue;
        screened++;
        const [low, high] = gap.observed;
        if (sort === "negative" && high >= 0) continue;
        items.push({ left, right, gap, score: low > 0 ? low : Math.min(0, high) });
      }
    }
  }
  const order = (value) => (sort === "absolute" ? -Math.abs(value) : sort === "descending" ? -value : value);
  const compareId = (a, b) => (a < b ? -1 : a > b ? 1 : 0);
  items.sort(
    (x, y) =>
      order(x.score) - order(y.score) ||
      compareId(x.left.rule || "", y.left.rule || "") ||
      compareId(x.left.id, y.left.id) ||
      compareId(x.right.id, y.right.id),
  );
  return { items, screened };
}
function discoveryPanelGroups(groups, rules, read, grade, ci, minStarts) {
  const eligible = [],
    hiddenGroups = new Set(),
    hiddenStarts = new Set();
  for (const group of groups)
    for (const key of Object.keys(data.discovery.verification[group.id] || {})) {
      if (!rules.includes(key)) continue;
      const stat = data.discovery.verification[group.id]?.[key]?.[read]?.[ci]?.[grade];
      if (!stat?.starts) continue;
      if (stat.starts < minStarts) {
        hiddenGroups.add(group.id);
        for (const item of receiptsForCheck(key, read, receiptIds(group))) hiddenStarts.add(item.dialogue_id);
      } else {
        eligible.push({ ...group, rule: key, stat });
      }
    }
  return { eligible, hiddenGroups, hiddenStarts };
}
function gradeSummary(cell, group, read) {
  const ids = receiptIds(group);
  if (!group.gradeCounts) {
    group.gradeCounts = {};
    for (const item of receiptsForCheck(group.rule, read, ids))
      group.gradeCounts[item.status] = (group.gradeCounts[item.status] || 0) + 1;
  }
  gradeLinks(cell, group.rule, read, ids, group.gradeCounts);
}
function showCase(host, rule) {
  host.append(
    el("h3", caseLabel(rule) + " · " + factName(rule)),
    referenceLabel(rule, "Expected "),
  );
  if (rule.source && /^https?:\/\//i.test(rule.source.url)) {
    const link = el("a", "Reference · " + rule.source.as_of);
    link.href = rule.source.url;
    const source = el("p", null, "small");
    source.append(link);
    host.append(source);
  }
}
function discoveryControls(params) {
  params.set("view", "discovery");
  const rules = Object.entries(data.verification?.rules || {}).filter(([, r]) => r.owner !== "@study" || r.read?.includes("final_answer"));
  rules.sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0));
  const hasVerifications = rules.length > 0 && overview.autodiscovery.views.includes("verifications");
  $("discovery-tabs").hidden = !hasVerifications;
  const facts = hasVerifications && params.get("tab") === "verifications";
  const tab = facts ? "verifications" : "events";
  params.set("tab", tab);
  for (const [id, name] of [
    ["dx-events", "events"],
    ["dx-facts", "verifications"],
  ]) {
    const control = $(id);
    control.setAttribute("aria-pressed", String(name === tab));
    control.onclick = () => {
      const next = new URLSearchParams();
      for (const k of ["a", "b", "metric", "ci"]) if (params.has(k)) next.set(k, params.get(k));
      next.set("view", "discovery");
      next.set("tab", name);
      changeDiscovery(next);
    };
  }
  const filters = $("dx-filters");
  filters.replaceChildren();
  const field = (key, title, choices, fallback) =>
    discoveryField(filters, params, key, title, choices, fallback);
  let metricKey = null,
    turn = null,
    caseKey = null,
    grade = null,
    read = null,
    assignment = null;
  const scopeOptions = [
    ["branches", "Assigned scenarios"],
    ["pairs", "Actual paths"],
  ];
  if (facts) {
    caseKey = field(
      "rule",
      "Verification case",
      [
        [allCases, "All shared checks"],
        ...rules.map(([key, r]) => [key, caseLabel(r) + " · " + factName(r)]),
      ],
      allCases,
    );
    scopeOptions.push(["closings", "Observed closing options"]);
  } else {
    metricKey = field("event", "Event", Object.entries(metrics), "recommended");
    turn = field(
      "turn",
      "Column to compare",
      data.steps.map((k) => [k, stepName(k)]),
      "final",
    );
  }
  const scope = field(
    "scope",
    facts ? "Compare" : "Group by",
    scopeOptions,
    overview.autodiscovery.default_scope,
  );
  const selectedRules = rules.map(([key]) => key).filter((key) => caseKey === allCases || key === caseKey);
  if (scope === "closings") {
    const scenarios = assigned
      .filter((k) => selectedRules.some((rule) => data.discovery.verification[k]?.[rule]?.final_answer))
      .sort();
    assignment = field(
      "assignment",
      "Within scenario",
      scenarios.map((k) => [k, pathName(k)]),
      scenarios[0],
    );
  }
  if (facts) {
    const reads = [["final_answer", "Final answer"]];
    if (scope !== "closings") reads.push(["module_answer", "Module answer"]);
    read = field("read", "Reply", reads, "final_answer");
    grade = field(
      "grade",
      "Count",
      [
        ["match", "Matched"],
        ["mismatch", "Mismatched"],
      ],
      "match",
    );
  }
  const advanced = details("Display options"),
    extraBody = el("div", null, "dx-extra-body");
  advanced.className = "dx-extra";
  advanced.open = params.get("more") === "1";
  advanced.append(extraBody);
  filters.append(advanced);
  const extra = (key, title, choices, fallback) =>
    discoveryField(extraBody, params, key, title, choices, fallback);
  const minimum = facts ? minimumStartsField(extraBody, params, scope === "closings" ? 3 : 1) : 1;
  const ci = extra(
    "ci",
    "Confidence",
    data.confidence_keys.map((k) => [k, k + "% interval"]),
    data.confidence_keys.find((k) => Number(k) === design.confidence),
  );
  const sort = extra(
    "sort",
    "Sort by",
    [
      ["absolute", "Largest gap"],
      ["descending", "Highest A − B"],
      ["ascending", "Lowest A − B"],
      ["negative", "Negative A − B only"],
    ],
    "absolute",
  );
  advanced.ontoggle = () => {
    if (!advanced.isConnected) return;
    if (advanced.open) params.set("more", "1");
    else params.delete("more");
    discoveryFilters = params;
    updateNavigation(params, "discovery");
  };
  const formation = (facts ? overview.autodiscovery.verification_scopes : overview.autodiscovery.scopes)[
    scope
  ];
  const settings = {
    view: tab,
    scope,
    sort,
    confidence: Number(ci),
    interval_scope: "per_comparison",
    group_formation: formation,
    interpretation: overview.autodiscovery.formation_notes[formation],
    ...(facts
      ? { rule: caseKey === allCases ? null : caseKey, grade, read, assignment, min_starts: minimum }
      : { turn, metric: metricKey }),
  };
  return { settings, rules, selectedRules, ci };
}
function renderPairRows(list, items, settings) {
  const { view, metric: metricKey, turn, grade, read, confidence } = settings;
  const facts = view === "verifications";
  list.append(
    el(
      "p",
      items.length +
        (items.length === 1 ? " comparison" : " comparisons") +
        " · " +
        (facts ? (grade === "match" ? "Matched" : "Mismatched") + " / applicable starts" : "share of starts in the selected column"),
      "dx-foot",
    ),
  );
  const showCaseName = facts && settings.rule === null;
  const { wrap, body } = blankTable(
    [
      ...(showCaseName ? ["Verification case"] : []),
      "Branch A",
      "Branch B",
      "A − B",
      confidence + "% interval",
    ],
    "Autodiscovery branch comparisons",
  );
  wrap.classList.add("dx-pairs");
  list.append(wrap);
  let shown = 0;
  const more = button("Show more comparisons", () => appendPage(), "outline");
  list.append(more);
  function appendPage() {
    const end = Math.min(shown + 50, items.length);
    for (const { left, right, gap } of items.slice(shown, end)) {
      const row = body.insertRow();
      if (showCaseName) {
        const rule = data.verification.rules[left.rule];
        row
          .insertCell()
          .append(
            el("strong", caseLabel(rule)),
            referenceLabel(rule, factName(rule) + " · "),
          );
      }
      for (const group of [left, right]) {
        const cell = row.insertCell();
        cell.append(el("strong", group.label, "dx-branch"));
        reportRate(
          cell,
          group.stat,
          facts
            ? citationAction(group.rule, read, receiptIds(group), group.stat, grade)
            : () =>
                replyList(
                  group.id,
                  turn,
                  null,
                  metricKey,
                  group.stat.hits ? "yes" : group.stat.unknown ? "unknown" : "no",
                ),
        );
        if (facts) gradeSummary(cell, group, read);
      }
      appendDifference(row, gap);
    }
    shown = end;
    more.hidden = shown === items.length;
  }
  appendPage();
}
function renderOtherChecks(list, groups, items, settings, params) {
  const { scope, read } = settings;
  const matched = new Set(items.flatMap((item) => [item.left, item.right]));
  const other = groups.filter((g) => !matched.has(g));
  if (other.length) {
    const block = details(
      other.length === 1
        ? "One eligible branch · " + other[0].label
        : "Other eligible branch results · " + other.length,
    );
    block.open = !items.length;
    for (const g of other) {
      const rule = data.verification.rules[g.rule],
        section = el("section");
      section.append(el("strong", g.label + " · " + caseLabel(rule) + " · " + factName(rule)));
      const rate = el("p");
      reportRate(rate, g.stat, citationAction(g.rule, read, receiptIds(g), g.stat, settings.grade));
      section.append(rate);
      gradeSummary(section, g, read);
      block.append(section);
    }
    list.append(block);
    if (!items.length && scope !== "closings" && other.length === 1 && data.discovery.closing_groups) {
      list.append(
        button("Inspect observed closing options", () => {
          params.set("scope", "closings");
          params.set("rule", other[0].rule);
          params.delete("minimum");
          changeDiscovery(params);
        }),
      );
    }
  }
}
function explainDiscovery(formation) {
  const method = $("dx-method");
  method.textContent =
    "Intervals on this screen apply to one pair at a time. brao allocates the error across both rates and across assigned scenarios when pooled. Check a finding selected from several comparisons on fresh independent starts. ";
  const source = el("a", "Howard et al. (2021)");
  source.href = "https://doi.org/10.1214/20-AOS1991";
  method.append(source);
  if (formation) method.append(" " + overview.autodiscovery.formation_notes[formation]);
}
function discoveryExport(settings, groups, items, screened, selectedRules, hiddenGroups, hiddenStarts) {
  const { metric: metricKey, turn, read, scope } = settings;
  const facts = settings.view === "verifications";
  const evidence = {};
  const idsByGroup = new Map();
  const groupStarts = {},
    results = groups.map((g) => {
      const receipts = evidenceForGroup(g, metricKey, turn, read);
      idsByGroup.set(
        g,
        receipts.map((item) => item.dialogue_id),
      );
      if (!evidence[g.id]) evidence[g.id] = [];
      for (const receipt of receipts) evidence[g.id].push(receipt);
      groupStarts[g.id] = receiptIds(g).length;
      const row = { id: g.id, label: g.label, ...g.stat };
      if (facts)
        Object.assign(row, { rule: g.rule, revision: data.verification.rules[g.rule].revision, read });
      if (scope === "closings") Object.assign(row, { options: g.options, kind: g.kind });
      return row;
    });
  const output = {
    schema: "brao.funnel-query.v1",
    ...settings,
    study: data.study,
    stage: data.stage,
    company: data.company,
    provider: design.provider,
    box: design.harness,
    source: overview.source,
    status: "exploratory",
    study_starts: overview.admitted,
    group_starts: groupStarts,
    comparisons_screened: screened,
    total: items.length,
    offset: 0,
    next_offset: null,
    evidence,
    items: items.map(({ left, right, gap, score }) => ({
      select_a: left.id,
      label_a: left.label,
      select_b: right.id,
      label_b: right.label,
      a: { ...left.stat, dialogue_ids: idsByGroup.get(left) },
      b: { ...right.stat, dialogue_ids: idsByGroup.get(right) },
      difference_pp: gap,
      signed_gap_pp: score,
      ...(facts ? { rule: left.rule, revision: data.verification.rules[left.rule].revision, read } : {}),
    })),
  };
  if (facts)
    Object.assign(output, {
      groups: results,
      groups_below_minimum: hiddenGroups.size,
      starts_below_minimum: hiddenStarts.size,
      rules: Object.fromEntries(selectedRules.map((key) => [key, data.verification.rules[key]])),
    });
  else output.overview = Object.fromEntries(groups.map((g) => [g.id, g.columns]));
  return output;
}
function renderDiscovery() {
  const params = new URLSearchParams(location.hash.slice(1));
  const { settings, rules, selectedRules, ci } = discoveryControls(params);
  const {
    view,
    rule: caseKey,
    metric: metricKey,
    grade,
    turn,
    read,
    sort,
    scope,
    assignment,
    min_starts: minimum,
  } = settings;
  const facts = view === "verifications";
  const list = $("dx-list"),
    intro = $("dx-intro");
  list.replaceChildren();
  intro.replaceChildren();
  intro.hidden = !facts;
  const roots = discoveryGroups(scope, assignment)
    .slice()
    .sort((x, y) => (x.id < y.id ? -1 : x.id > y.id ? 1 : 0));
  let groups,
    hiddenGroups = new Set(),
    hiddenStarts = new Set();
  if (facts) {
    ({
      eligible: groups,
      hiddenGroups,
      hiddenStarts,
    } = discoveryPanelGroups(roots, selectedRules, read, grade, ci, minimum));
    if (caseKey === null) {
      intro.append(
        el("h3", "Shared verification cases"),
        el("p", "Compare the same question, expected answer and reply stage across branches.", "dx-foot"),
      );
    } else showCase(intro, data.verification.rules[caseKey]);
    if (scope === "closings")
      intro.append(
        el(
          "p",
          "Each group contains dialogues with the same closing options. Earlier replies helped determine which options appeared.",
          "dx-foot",
        ),
      );
    if (hiddenGroups.size)
      intro.append(
        el("p", hiddenGroups.size + " groups below " + minimum + " eligible starts are hidden.", "dx-foot"),
      );
  } else {
    groups = roots.map((g) => {
      const columns = Object.fromEntries(
        data.steps.map((k) => [k, data.discovery.events[g.id][k][metricKey][ci]]),
      );
      return { ...g, columns, stat: columns[turn] };
    });
    eventOverview(list, groups, metricKey, turn, params);
    list.append(el("h3", eventTitle(metricKey, turn), "dx-pair-heading"));
  }
  const { items, screened } = discoveryPairs(groups, sort);
  if (items.length) {
    renderPairRows(list, items, settings);
  } else if (facts && !rules.length) {
    list.append(el("p", "This study has no question-level verification rules.", "dx-empty"));
  } else if (!groups.length) {
    list.append(el("p", "No eligible branches for this selection.", "dx-empty"));
  } else if (screened) {
    list.append(el("p", "No comparisons match this filter.", "dx-empty"));
  } else {
    list.append(
      el(
        "p",
        "A comparison needs two eligible branches" + (facts ? " with the same check and reply stage." : "."),
        "dx-empty",
      ),
    );
  }
  if (facts) renderOtherChecks(list, groups, items, settings, params);
  explainDiscovery(settings.group_formation);
  exportDiscovery = () =>
    discoveryExport(settings, groups, items, screened, selectedRules, hiddenGroups, hiddenStarts);
  $("dx-export").onclick = () => {
    const url = URL.createObjectURL(
      new Blob([JSON.stringify(exportDiscovery(), null, 2)], { type: "application/json" }),
    );
    const link = el("a");
    link.href = url;
    link.download = "autodiscovery.json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 500);
  };
  discoveryFilters = params;
  updateNavigation(params, "discovery");
}
