const overall = data.graybox, design = overall.design;
let panel = overall, dialogues = data.dialogues, selectedScenario = "";
const separateAgreement = design.agreement_protocol === "per-scenario-v1";
const claude = design.provider === "anthropic";
const modelName = claude ? "Claude" : "ChatGPT";
const modeLabel = claude ? "graybox (native search with brao page reads)" : searchModeLabel("graybox");
const sideLabels = {
  a: "A · Original pages",
  b: "B · Edited pages",
  blackbox: "Blackbox (native search)",
  graybox: "Graybox (baseline)",
};
const views = {
  ab: {label: "Page A/B", sides: ["a", "b"], contrast: "variant_vs_original", delta: "B − A"},
  agreement: {label: "Native agreement", sides: ["blackbox", "graybox"], contrast: "original_vs_native", delta: "Graybox − Blackbox"},
};
const replyOn = (turn, side) => (turn?.boxes ?? turn)?.[side];
const sideOf = record => record.box ?? record.arm;
const ratesFor = record => record.boxes ?? record.arms;
let scenario = panel.scenario_label || (design.scenario || "All scenarios").split("/").pop().replaceAll("_", " ");
const company = panel.company_label || data.company;
const urls = Object.keys(design.pages);
function urlCoverage(coverage) {
  const recorded = coverage.recorded_urls ?? coverage.snapshotted_urls;
  return recorded ? (coverage.url_counts_by_status.ok || 0) + "/" + recorded + " URLs returned text"
    : "No recorded URLs";
}
const pairById = new Map(dialogues.map(row => [row.pair, row]));
const metrics = panel.metrics || {recommended: "Recommended"};
let series, ordered, steps;
function weightedRate(value) {
  const bounds = value.observed_bounds_pct;
  if (!bounds) return "Awaiting scenarios";
  const [low, high] = bounds.map(number);
  return (low === high ? low : low + " to " + high) + "%";
}
function changeSelection(nextMetric, nextScenario) {
  const params = new URLSearchParams({view: design.comparison_kind, metric: nextMetric});
  if (nextScenario) params.set("scenario", nextScenario);
  history.replaceState(null, "", "#" + params);
  renderComparison();
}
function selectScenario(id) {
  const parts = overall.by_scenario;
  selectedScenario = parts && Object.hasOwn(parts, id) ? id : "";
  const selection = selectedScenario ? parts[selectedScenario] : null;
  panel = selection ? {...overall, ...selection, final_recommendation_conclusion: null} : overall;
  dialogues = selection ? data.dialogues.filter(r => r.scenario === selectedScenario) : data.dialogues;
  series = {recommended: panel.turns, ...panel.metric_turns};
  ordered = Object.keys(panel.turns).filter(key => key !== "final").sort((x, y) => Number(x) - Number(y));
  steps = [...ordered.filter(key => {
    if (separateAgreement && (key === design.primary.turn || panel.turns[key].native_vs_native?.dialogues)) return true;
    return dialogues.some(row => {
      const turn = turnAt(row, key);
      return turn && row.final_turn !== turn.turn;
    });
  }), "final"];
  if (!parts) {
    if (separateAgreement) {
      $("report-scope").hidden = false;
      $("report-scope").replaceChildren(el("span", agreementPlan(panel.primary_result), "small"));
    }
    return;
  }
  const control = $("report-scope");
  control.hidden = false;
  const label = el("label", "Scenario "), select = el("select", null, "confidence");
  select.id = "pool-scenario";
  select.add(option("", "All scenarios"));
  for (const key of design.scenarios) {
    const row = parts[key];
    const pairs = row.assigned + (row.assigned === 1 ? " pair" : " pairs");
    select.add(option(key, overall.scenario_labels[key] + " · " + pairs + (separateAgreement ? ""
      : " · " + (row.weight == null ? "—" : number(100 * row.weight) + "% weight"))));
  }
  select.value = selectedScenario;
  select.onchange = () => changeSelection(metric, select.value);
  label.append(select);
  const description = separateAgreement ? (selection ? "Selected scenario · " : "") + agreementPlan(panel.primary_result) : selection ? "Scenario estimate · Stopping decision applies to the pool"
    : (overall.weighting === "equal" ? "Equal scenario weights" : "Weighted by assigned pairs") +
      " · Metric rates are weighted. Counts show observed pairs.";
  control.replaceChildren(label, el("span", description, "small"));
  scenario = selection ? overall.scenario_labels[selectedScenario] : "All scenarios";
  $("paths-title").textContent = scenario;
}
let view, metric;

function turnAt(row, step) {
  const at = step === "final" ? row.final_turn : Number(step);
  return row.turns.find(turn => turn.turn === at && (step === "final" || (!turn.native_ending && !turn.modules?.includes("@decision"))));
}
function outcomeAt(row, step, side) {
  return row.outcomes[step]?.[side]?.[metric];
}
function signed(x) { return x > 0 ? "+" + number(x) : number(x); }
function ppRange(bounds) {
  if (!bounds) return "—";
  const [low, high] = bounds.map(signed);
  return (low === high ? low : low + " to " + high) + " pp";
}
function pairedCell(change, open, level = design.confidence) {
  const cell = el("td", null, "delta-cell");
  if (!change) { cell.textContent = "—"; return cell; }
  const label = change.difference_pp == null ? ppRange(change.observed_difference_bounds_pp)
    : signed(change.difference_pp) + " pp";
  cell.append(open ? button(label, open, "rate") : el("strong", label, "delta"));
  if (change.difference_interval_pp) cell.append(el("small",
    level + "% CI " + ppRange(change.difference_interval_pp), "ci"));
  return cell;
}
function disclosure(title, build, cls = "receipt") {
  const box = details(title);
  box.className = cls;
  box.ontoggle = () => {
    if (!box.open || box.dataset.built) return;
    box.dataset.built = "1";
    build(box);
  };
  return box;
}
function table(headings, cls) {
  const node = el("table", null, cls);
  const head = node.createTHead().insertRow();
  for (const name of headings) head.append(el("th", name));
  node.createTBody();
  return node;
}
function choice(parent, label, options, initial, draw) {
  const field = el("label", label + " "), select = el("select");
  for (const [value, name] of options) select.add(option(value, name));
  select.value = initial;
  const list = el("div");
  select.onchange = () => { list.replaceChildren(); draw(list, select.value); };
  field.append(select);
  parent.append(field, list);
  select.onchange();
}
function gradeEvidence(box, grade) {
  showNormalization(box, grade);
  if (grade.reason) box.append(el("p", grade.reason, "small"));
  const quotes = new Set();
  for (const claim of grade.claims || []) {
    if (claim.fields) continue;
    const fields = [claim.subject, claim.evidence, ...(claim.numbers || []), claim.unit, claim.period, claim.per];
    for (const field of fields) {
      if (field?.quote) quotes.add(field.quote);
      for (const header of field?.headers || []) if (header.quote) quotes.add(header.quote);
    }
  }
  for (const quote of quotes) box.append(el("blockquote", quote));
}
function showSources(parent, turn) {
  if (claude) {
    parent.append(el("h3", "Sources reported by native search"));
    parent.append(el("p", turn.native_urls.join("\n") || (turn.source_complete ? "None reported" : "Unavailable")));
    for (const side of view.sides.filter(side => side !== "blackbox")) {
      parent.append(el("h3", sideLabels[side] + " · Reported search sources"),
        el("p", replyOn(turn, side)?.search_sources?.join("\n") || (replyOn(turn, side)?.answer_blob ? "None reported" : "Awaiting reply")));
      parent.append(el("h3", sideLabels[side] + " · Page reads"));
      const reads = (turn.sources || []).filter(read => sideOf(read) === side);
      for (const read of reads) {
        const blob = read.variant_fragment_blob || read.original_fragment_blob;
        const caller = read.program_id ? " · Python" : read.caller === "direct" ? " · Direct" : "";
        const programError = read.program_result === "code_execution_tool_result_error" ||
          (read.return_code != null && read.return_code !== 0);
        const status = (read.changed ? "Edited passage" : read.status) + (programError ? " · Python failed" : "");
        parent.append(disclosure(read.url + caller + " · " + status,
          details => {
            if (programError) details.append(el("p", "Python did not finish successfully" +
              (read.return_code == null ? "." : " (exit code " + read.return_code + ")."), "small"));
            if (read.returned_chars != null) {
              const size = read.returned_chars.toLocaleString("en-US") + " characters";
              details.append(el("p", size + (read.truncated ? " · Truncated" : ""), "small"));
            }
            if (read.program_id && read.status === "ok") {
              const output = read.stdout_chars == null ? "Program output unavailable"
                : "Program output · " + read.stdout_chars.toLocaleString("en-US") + " characters";
              details.append(el("p", output + ". The text below was sent to Python for filtering.", "small"));
            }
            details.append(el("pre", data.texts[blob] || read.robots_error || read.error || read.status));
          }));
      }
      if (!reads.length) parent.append(el("p", replyOn(turn, side)?.answer_blob ? "No page reads" : "Awaiting reply"));
    }
    return;
  }
  if (!turn.source_complete) parent.append(el("p", "Incomplete native source list", "small"));
  if (!turn.native_urls.length) {
    parent.append(el("p", turn.used_native_web ? "No recorded source URLs" : "No recorded web activity", "small"));
    return;
  }
  const snapshots = new Map((turn.sources || []).map(source => [source.url, source]));
  for (const url of turn.native_urls) {
    const page = snapshots.get(url);
    const changed = turn.changed_urls?.includes(url);
    parent.append(disclosure(url + " · " + (changed ? "Changed passage" : page?.status || "Snapshot unavailable"), box => {
      if (!page) return;
      box.append(el("p", page.origin + " · " + page.status, "small"));
      box.append(el("h3", "Original passage"),
        el("pre", data.texts[page.original_fragment_blob] || page.error || "No readable passage"));
      if (changed) box.append(el("h3", "Edited passage"), el("pre", data.texts[page.variant_fragment_blob]));
    }));
  }
}
function pairedReply(box, turn) {
  box.append(el("p", turn.question));
  for (const side of view.sides) {
    const reply = replyOn(turn, side);
    box.append(disclosure(sideLabels[side], section => {
      if (turn.closing_grounded && side in turn.closing_grounded) {
        const status = turn.closing_grounded[side];
        section.append(el("p", status == null ? "Closing eligibility unknown" : status
          ? "Recorded closing fits this history" : "Recorded closing differs from this history", "small"));
      }
      if (reply?.run_key) section.append(el("p", "Run key · " + reply.run_key, "small"));
      for (const note of productNotes(reply)) section.append(el("p", note, "small"));
      appendEntityEvidence(section, reply);
      section.append(formattedReply(reply?.answer_blob, reply?.error));
    }));
  }
  box.append(disclosure(claude ? "Sources and page reads" : "Sources and passages · " + turn.native_urls.length, section => showSources(section, turn)));
}
function pairReceipt(row, step) {
  const status = design.comparison_kind === "agreement" ? "Blackbox and Graybox" : row.first_changed_turn ? "first changed passage at Answer " + row.first_changed_turn
    : row.exposure === "unchanged" ? (row.turns.length ? (claude ? "no edited passage returned" : "shared replies") : "no recorded questions") : "exposure unknown";
  const assigned = row.scenario ? (overall.scenario_labels[row.scenario] + " · ") : "";
  return disclosure("Pair " + row.pair + " · " + assigned + status, box => {
    if (row.issue) box.append(el("p", row.issue));
    if (step) {
      const turn = turnAt(row, step);
      if (turn) pairedReply(box, turn);
      else if (step === "final" && row.native_final?.outcome === "pruned") {
        box.append(el("p", "The native path ended before the final question. Its recorded recommendation outcome is a miss."));
      } else box.append(el("p", "No recorded reply at this answer."));
    } else {
      for (const turn of row.turns) box.append(disclosure("Answer " + turn.turn + " · " + turn.question,
        section => pairedReply(section, turn)));
    }
  });
}
function openPairs(step, side, initial = "all") {
  const parent = modal((step ? stepName(step) + " · " + metrics[metric] : "All paired dialogues") + (side ? " · " + sideLabels[side] : ""));
  const k = metric.slice(5);
  const [yes, no, difference] = metric === "recommended" ? ["Recommended", "Not recommended", "Recommendation differs"]
    : metric === "mentioned" ? ["Mentioned", "Not mentioned", "Mention differs"]
    : metric.startsWith("verification:") ? ["Matched", "Did not match", "Match differs"]
    : ["In the top " + k, "Outside the top " + k, metrics[metric] + " differs"];
  const choices = side ? [["all", "All pairs"], ["yes", yes], ["no", no], ["unknown", "Unknown"]]
    : [["all", "All pairs"], ["changed", difference], ["gains", sideLabels[view.sides[1]] + " only · " + yes],
      ["losses", sideLabels[view.sides[0]] + " only · " + yes], ["unknown", "Unknown"]];
  const rows = dialogues;
  if (!step) { for (const row of rows) parent.append(pairReceipt(row)); return; }
  const check = side && ratesFor(series[metric][step])[side]?.verification;
  if (check) parent.append(el("p", "Verification · " + verificationBreakdown(check), "small"));
  choice(parent, "Outcome", choices, initial, (list, filter) => {
    const matches = rows.filter(row => {
      if (filter === "all") return true;
      if (side) {
        const value = outcomeAt(row, step, side);
        return filter === (value == null ? "unknown" : value ? "yes" : "no");
      }
      const [left, right] = view.sides.map(key => outcomeAt(row, step, key));
      if (filter === "unknown") return left == null || right == null;
      if (filter === "changed") return left != null && right != null && left !== right;
      return filter === "gains" ? left === false && right === true : left === true && right === false;
    });
    list.append(el("p", matches.length + " of " + rows.length + " pairs", "small"));
    for (const row of matches) list.append(pairReceipt(row, step));
  });
}
function rateCell(step, side, index, value) {
  const cell = el("td", null, "sample-cell " + (index ? "b" : "a"));
  cell.dataset.side = sideLabels[side];
  const n = value.assigned, hits = value[metric], unknown = n - value.known;
  if (!n || value.scheduled === 0) { cell.textContent = "—"; return cell; }
  const pooled = overall.by_scenario && !selectedScenario;
  const caption = pooled ? weightedRate(value)
    : unknown ? hits + "/" + n + " · " + pct(hits, n).replace("%", "") +
      (value.verification ? "–" : " to ") + pct(hits + unknown, n)
    : step !== "final" && !value.reached && !unknown ? "Step not reached · 0/" + n
    : hits + "/" + n + " · " + pct(hits, n);
  cell.append(button(caption, () => openPairs(step, side, hits ? "yes" : unknown ? "unknown" : "no"), "rate"));
  if (pooled) cell.append(el("small", hits + "/" + n + " observed", "rate-detail"));
  const compact = value.verification && value.interval_pct;
  if (unknown && !compact) cell.append(el("small", unknown + " unknown", "rate-detail"));
  if (step !== "final") cell.append(el("small", value.reached + "/" + n + " reached this step", "rate-detail"));
  if (value.interval_pct) {
    const ci = compact ? percentRange(value.interval_pct) : interval(value.interval_pct, "%");
    const suffix = compact && unknown ? " · " + unknown + " unknown" : "";
    cell.append(el("small", agreementLevel() + "% CI " + ci + suffix, "ci"));
  }
  return cell;
}
function questionLabel(turn) {
  const ending = turn.native_ending;
  if (ending?.kind === "open") return "Open recommendation";
  if (ending?.kind === "named") {
    const rule = ending.conditions?.find(c => c.subject === "alternatives");
    if (rule) return company + " and " + rule.status + " competitors";
    if (ending.eligible?.length === 1) return company + " vs " + ending.eligible[0];
  }
  const modules = turn.modules.filter(key => key !== "@decision");
  return modules.length
    ? modules.map(key => panel.module_labels?.[key] || key.replaceAll("_", " ")).join(" + ")
    : turn.question;
}
function questionCounts(step, mode) {
  const counts = new Map();
  for (const row of dialogues) {
    const turn = mode === "brief" ? row.turns.find(t => t.turn === Number(step)) : turnAt(row, step);
    if (!turn && step !== "final") continue;
    const following = mode === "next" && turn ? row.turns.find(t => t.turn === turn.turn + 1) : turn;
    const pruned = row.native_final?.outcome === "pruned";
    const ended = turn && (row.final_turn === turn.turn || (pruned && turn === row.turns.at(-1)));
    const label = mode === "brief" ? turn.question : following ? questionLabel(following) : ended ? "No next question"
      : pruned && step === "final" ? "Native path ended before the final question" : "Question unknown";
    const closing = Boolean(following?.native_ending || following?.modules.includes("@decision"));
    const ending = following?.native_ending;
    const group = ending?.kind === "open" ? "@decision" : ending?.part || following?.modules;
    const key = mode === "brief" ? label : JSON.stringify([group, closing, label]);
    if (!counts.has(key)) counts.set(key, {label, closing, count: 0});
    counts.get(key).count++;
  }
  return [...counts.values()].sort((a, b) => b.count - a.count);
}
function questions(parent, step, mode) {
  const counts = questionCounts(step, mode), total = counts.reduce((sum, row) => sum + row.count, 0);
  const t = table([mode === "next" ? "Continuation" : "Buyer question", overall.by_scenario && !selectedScenario ? "Paired dialogues · unweighted" : "Paired dialogues"], "route-breakdown");
  for (const {label, closing, count} of counts) {
    const r = t.tBodies[0].insertRow(), heading = el("th", label);
    if (mode === "next" && closing) heading.append(el("span", "Closing question", "closing-note"));
    r.append(heading, el("td", count + "/" + total + " · " + pct(count, total)));
  }
  parent.append(t);
}
function answerTable() {
  const body = $("rank-rows");
  $("table-head").replaceChildren(...["Buyer dialogue", ...view.sides.map(side => sideLabels[side]), view.delta].map(name => el("th", name)));
  body.replaceChildren();
  for (const step of steps) {
    const stats = agreementReading(series[metric][step]), change = stats[view.contrast];
    const row = el("tr", null, step === "final" ? "final-row" : "");
    const heading = el("th", stepName(step));
    row.append(heading);
    view.sides.forEach((side, i) => row.append(rateCell(step, side, i, ratesFor(stats)[side])));
    const delta = pairedCell(change, () => openPairs(step, null, change.gains || change.losses ? "changed" : "all"), agreementLevel());
    if (view === views.agreement) {
      const decisions = stats.native_vs_graybox ?? change;
      const absent = change.pairs - decisions.pairs;
      delta.append(el("small", "Both yes " + decisions.both_yes + " · Both no " + decisions.both_no +
        " · Graybox only " + decisions.gains + " · Native only " + decisions.losses + " · Unknown " + decisions.unknown +
        (absent ? " · No native reply " + absent : ""), "rate-detail"));
    }
    if (separateAgreement) matchDetails(delta, stats);
    else delta.append(el("small", change.matched + "/" + change.known + " known pairs agree", "rate-detail"));
    if (step === "final" && view === views.ab && metric === "recommended" && panel.final_recommendation_conclusion)
      delta.append(el("small", panel.final_recommendation_conclusion, "rate-detail"));
    row.append(delta);
    body.append(row);
    const extra = body.insertRow().insertCell();
    extra.colSpan = 4;
    extra.append(disclosure(step === "final" ? "Closing questions" : "Next questions",
      box => questions(box, step, step === "final" ? "closing" : "next"), "route-details"));
  }
}
function factName(rule) {
  return [rule.name, rule.field].filter(Boolean).map(name => name.replaceAll("_", " ")).join(" · ");
}
function factReference(box, rule) {
  if (rule.description || rule.claim) box.append(el("p", rule.description || rule.claim));
  const ref = rule.source;
  if (ref) {
    const link = el("a", "Reference" + (ref.as_of ? " · " + ref.as_of : ""));
    if (/^https?:\/\//i.test(ref.url)) link.href = ref.url;
    box.append(link);
    if (ref.excerpt) box.append(el("blockquote", ref.excerpt));
  }
}
function checkedReply(box, grade) {
  if (!grade) return;
  citationEvidence(box, grade);
  gradeEvidence(box, grade);
  if (grade.run_key) box.append(el("p", "Run key · " + grade.run_key, "small"));
  // Verification points to the actual reply, including a dedicated closing.
  const turn = pairById.get(grade.pair)?.turns.find(t => grade.run_key
    ? replyOn(t, sideOf(grade))?.run_key === grade.run_key : t.turn === grade.turn);
  if (turn) box.append(el("p", turn.question), formattedReply(replyOn(turn, sideOf(grade))?.answer_blob));
}
function caseGrades(item, side) {
  return data.verification.rows.filter(row => (!selectedScenario || row.scenario === selectedScenario) && (side ? sideOf(row) === side : view.sides.includes(sideOf(row))) && row.rule === item.rule && row.read === item.read &&
    (item.turn == null || row.turn === item.turn));
}
function gradeLabel(grade) {
  if (grade?.status === "technical_unknown") {
    if (grade.reason === "awaiting_extraction") return "Awaiting verification";
    if (grade.reason === "unresolved_dialogue" || grade.reason === "missing_answer_text") return "Answer unavailable";
  }
  return checkGrade(data.verification.rules[grade?.rule], grade?.status || "technical_unknown");
}
function openGrades(item, side) {
  const rule = data.verification.rules[item.rule], rows = caseGrades(item, side);
  const parent = modal(factName(rule) + " · " + readLabels[item.read] + " · " + (side ? sideLabels[side] : view.delta));
  factReference(parent, rule);
  if (!side) {
    const pairs = new Map();
    for (const row of rows) {
      if (!pairs.has(row.pair)) pairs.set(row.pair, {});
      pairs.get(row.pair)[sideOf(row)] = row;
    }
    const change = item[view.contrast];
    const options = [["all", "All pairs"], ["changed", "Expected value matched on one side"],
      ["gains", sideLabels[view.sides[1]] + " only correct"], ["losses", sideLabels[view.sides[0]] + " only correct"],
      ["unknown", "Technical unknown"]];
    choice(parent, "Fact check", options, change.gains || change.losses ? "changed" : "all", (list, filter) => {
      const selected = [...pairs].filter(([, pair]) => {
        const [left, right] = view.sides.map(arm => pair[arm]?.status || "technical_unknown");
        if (filter === "all") return true;
        if ([left, right].includes("technical_unknown")) return filter === "unknown";
        const gain = left !== "match" && right === "match", loss = left === "match" && right !== "match";
        return filter === "changed" ? gain || loss : filter === "gains" ? gain : filter === "losses" && loss;
      });
      list.append(el("p", selected.length + " of " + pairs.size + " pairs", "small"));
      for (const [id, pair] of selected) list.append(disclosure("Pair " + id, box => {
        for (const arm of view.sides) box.append(disclosure(sideLabels[arm] + " · " + gradeLabel(pair[arm]),
          section => checkedReply(section, pair[arm])));
      }));
    });
    return;
  }
  const choices = [["all", "All outcomes"], ...Array.from(new Set(rows.map(gradeLabel)), label => [label, label])];
  choice(parent, "Fact check", choices, "all", (list, selected) => {
    for (const row of rows.filter(row => selected === "all" || gradeLabel(row) === selected)) {
      list.append(disclosure("Pair " + row.pair + " · " + gradeLabel(row), box => checkedReply(box, row)));
    }
  });
}
function verificationTable() {
  const saved = data.verification, parent = $("verification-results");
  parent.replaceChildren();
  const cases = selectedScenario ? saved?.by_scenario?.[selectedScenario] : saved?.cases;
  $("verification").hidden = !cases?.length;
  if ($("verification").hidden) return;
  const tbl = table(["Fact and answer", ...view.sides.map(side => sideLabels[side]), view.delta], "funnel");
  for (const item of cases) {
    const rule = saved.rules[item.rule], row = tbl.tBodies[0].insertRow();
    const heading = el("th", factName(rule));
    heading.title = rule.description || rule.claim || rule.name;
    heading.append(el("small", [panel.module_labels?.[rule.owner], readLabels[item.read] +
      (item.turn ? " " + item.turn : "")].filter(Boolean).join(" · "), "step-sub"),
      referenceLabel(rule, "Expected · ", "step-sub"));
    if (item.allocation) {
      const covered = Object.keys(item.allocation).map(key => overall.scenario_labels[key]);
      heading.append(el("small", covered.join(" · "), "step-sub"));
    }
    row.append(heading);
    view.sides.forEach((side, i) => {
      const v = ratesFor(item)[side], cell = el("td", null, "sample-cell " + (i ? "b" : "a"));
      cell.dataset.side = sideLabels[side];
      const counts = new Map();
      for (const grade of caseGrades(item, side)) {
        const label = gradeLabel(grade);
        counts.set(label, (counts.get(label) || 0) + 1);
      }
      const known = v.assigned - (v.grades.technical_unknown || 0);
      const label = isCitation(rule) ? "Cited" : "Matched expected value";
      const weighted = Object.hasOwn(v, "observed_bounds_pct");
      const count = v.correct + "/" + v.assigned;
      const rate = !known ? (counts.has("Awaiting verification") ? "Awaiting verification" : "Verification unavailable")
        : weighted ? weightedRate(v)
        : label + " · " + count + (known === v.assigned ? " · " + pct(v.correct, v.assigned) : "");
      cell.append(button(rate, () => openGrades(item, side), known ? "rate" : "rate-detail"));
      if (known && weighted) cell.append(el("small", label + " · " + count, "rate-detail"));
      if (known) cell.append(el("small", verificationBreakdown({...v, matched: v.correct}), "rate-detail"));
      const breakdown = Array.from(counts, ([label, n]) => label === "Awaiting verification"
        ? n + " pending" : label + " " + n);
      cell.append(el("small", breakdown.join(" · "), "rate-detail"));
      row.append(cell);
    });
    const hasGrades = view.sides.some(side => ratesFor(item)[side].assigned > (ratesFor(item)[side].grades.technical_unknown || 0));
    row.append(pairedCell(hasGrades ? item[view.contrast] : null, () => openGrades(item)));
  }
  parent.append(tbl);
}
function showMethod() {
  const panel = overall;
  const box = modal("Method & data"), coverage = panel.source_coverage;
  if (panel.derived_from) {
    box.append(el("h3", "Retrospective Agreement"),
      el("p", "These pairs reuse the native conversation and the reply to each question from A, the original pages in a completed A/B test. The edited replies are excluded."),
      el("p", "The equivalence check was added after collection. The A/B sample size was chosen for the page test.", "small"));
    const reviewed = (data.answer_reviews || []).reduce((n, review) => n + review.items.length, 0);
    if (reviewed) box.append(el("p", "Saved replies with reviewed labels · " + reviewed, "small"));
  }
  if (separateAgreement) box.append(el("h3", "Decision agreement"), el("p", nativeMatchNote));
  box.append(el("h3", "Target pages"));
  const list = el("ul", null, "plain-list");
  for (const url of urls) list.append(el("li", url));
  box.append(list, el("h3", "Matched dialogues"),
    el("p", claude ? "Claude answers the recorded buyer questions with live Anthropic search. brao returns the original or edited page when Claude calls its page-reading tool. Each side chooses its own searches and page reads." : design.comparison_kind === "agreement" ? "Each replay uses the native buyer questions and the source URLs recorded at each answer." : "Both replays use each native buyer question and its recorded source URLs. After the first changed passage, each version continues with its own replies."),
    el("p", "Intervals use matched dialogues for the difference and all assigned outcomes for each rate. Unknown outcomes can take either value."),
    el("h3", "Source snapshots"),
    el("p", urlCoverage(coverage) + " · " +
      coverage.incomplete_native_turns + " turns with incomplete native sources"),
    el("p", Object.entries(coverage.url_counts_by_status).map(([s, n]) => s.replaceAll("_", " ") + " " + n).join(" · "), "small"),
    el("p", panel.derived_from ? panel.seed_pairs + " pairs from the source report · " + panel.new_native_starts + " additional native dialogues saved during A/B · No new model calls"
      : panel.new_native_starts == null ? "Replay cost $" + panel.spent_usd.toFixed(2) : panel.seed_pairs + " pairs from the source report · " + panel.new_native_starts + " new native starts ($" + panel.new_native_spent_usd.toFixed(2) + ") · Replay $" + panel.replay_spent_usd.toFixed(2), "small"));
  if (design.page_callers && coverage.reads_by_caller) {
    const calls = coverage.reads_by_caller;
    // Include a disallowed attempt even though it could not return a page.
    const lines = [...new Set([...design.page_callers, ...Object.keys(calls)])].map(name => {
      const read = calls[name] || {attempted: 0, returned: 0};
      const label = name === "direct" ? "Direct" : name === "unknown" ? "Unknown" : "Python";
      return label + " · " + (read.attempted ? read.returned + "/" + read.attempted : "No requests");
    });
    box.append(el("h3", "Page reads returning text"), el("p", lines.join("   ·   ")),
      el("p", "Python can filter a page before Claude sees the program output. Counts include repeated requests.", "small"));
    if (!design.page_callers.includes("direct")) {
      box.append(el("p", "Only Python can retrieve page text in this study. Direct attempts return no text.", "small"));
    }
  }
  const over = Object.keys(coverage.search_requests?.above_limit || {}).length;
  if (over) box.append(el("p", "Searches exceeded the configured limit in " + over +
    (over === 1 ? " reply." : " replies.") + " The total cost includes these searches.", "small"));
  if (panel.interval_method) box.append(el("h3", "Paired intervals"), el("p", panel.interval_method + ". " + panel.interval_scope));
  if (panel.primary_result) {
    const p = panel.primary_result;
    const target = p.margin_pp != null ? "±" + p.margin_pp + " pp margin" : p.half_width_pp != null ? "±" + p.half_width_pp + " pp precision" : "";
    if (panel.precision_followup) {
      const first = panel.precision_followup.original_result;
      box.append(el("h3", "Original stopping point"), el("p",
        [first.decision, first.pairs + " pairs", design.confidence + "% interval " + ppRange(first.difference_interval_pp)].join(" · ")));
    }
    box.append(el("h3", panel.precision_followup ? "Estimate across all pairs" : p.by_scenario && separateAgreement ? "Primary outcome · All scenarios" : "Primary outcome"), el("p", [metrics[p.metric], stepName(p.turn), p.goal, target, p.method, p.decision].filter(Boolean).join(" · ")),
      el("p", p.by_scenario ? "The primary target applies separately to every scenario. The display level never changes the stopping rule."
        : design.confidence + "% interval " + ppRange(p.difference_interval_pp) + " · " + p.pairs + " pairs"),
      el("p", (panel.derived_from ? "Additional cost $" : "Spent $") + panel.spent_usd.toFixed(2) + (panel.budget_usd == null ? "" : " of $" + panel.budget_usd.toFixed(2))));

  }
  if (panel.power_plan) {
    const plan = panel.power_plan;
    box.append(el("h3", "Planned sample"),
      el("p", plan.pairs + " independent dialogues for a +" + plan.mde_pp + " pp change in final recommendations, assuming " +
        plan.discordance_pct + "% discordant pairs and " + plan.target_power_pct + "% target power."));
  }
}
function cards() {
  const paths = $("paths"), exposure = panel.exposure;
  paths.replaceChildren();
  for (const [i, side] of view.sides.entries()) {
    const card = el("div", null, "path route-card " + (i ? "b" : "a"));
    const head = el("div", null, "path-heading");
    const names = {a: ["Branch A", "Original pages"], b: ["Branch B", "Edited pages"], blackbox: ["Reference", "Native " + modelName], graybox: ["Baseline", modeLabel]};
    head.append(el("span", names[side][0], "label"), el("h3", names[side][1]));
    const count = dialogues.filter(row => replyOn(turnAt(row, "final"), side)?.answer_blob).length;
    card.append(head, el("p", count + "/" + panel.pairs + " final replies", "path-count"));
    if (side === "b") card.append(el("p", (exposure.changed || 0) + "/" + panel.pairs + " pairs received a changed passage" +
      (exposure.unknown ? " · " + exposure.unknown + " unknown" : ""), "path-count"));
    if (side === "a" && design.comparison_kind === "ab") card.append(el("p", urls.length + (urls.length === 1 ? " target page" : " target pages"), "path-count"));
    if (side === "blackbox") card.append(el("p", "Recorded native search", "path-count"));
    paths.append(card);
  }
}
function renderComparison() {
  const params = new URLSearchParams(location.hash.slice(1));
  const key = design.comparison_kind;
  selectScenario(params.get("scenario"));
  metric = Object.hasOwn(metrics, params.get("metric")) ? params.get("metric") : design.primary.metric;
  view = views[key];
  showMetric(metric);
  const nav = $("scenario-pages");
  nav.hidden = true;
  $("path-hint").hidden = key !== "ab" || !panel.proposal;
  $("path-hint").textContent = panel.proposal ? "Hypothesis · " + panel.proposal : "";
  if (separateAgreement && overall.by_scenario) {
    const overview = !selectedScenario;
    $("comparison").hidden = overview;
    $(overview ? "paths-heading" : "answers-heading").append($("funnel-controls"));
    if (overview) { agreementOverview(); return; }
    $("paths").className = "path-grid";
  }
  cards();
  answerTable();
  if (key === "ab") drawSensitivity();
  verificationTable();
}
document.body.classList.add("scenario-report", "graybox-report");
document.title = $("title").textContent = company + " · " + views[design.comparison_kind].label;
const allStatus = [...new Set([panel.stop_reason || panel.status, panel.derived_from && data.answer_reviews?.length ? "Reviewed labels" : null, panel.primary_result?.decision].filter(Boolean))].join(" · ");
$("meta").textContent = [modelName + " · " + modeLabel, design.model || "Model not recorded", panel.source_collection && panel.buyer_mode ? (panel.source_collection === "enumerate" ? "Enumerate" : "Scenarios") + " · " + panel.buyer_mode : null, panel.pairs + (overall.by_scenario ? " pairs across all scenarios" : " paired dialogues"), urlCoverage(panel.source_coverage), separateAgreement && overall.by_scenario ? "All scenarios · " + allStatus : allStatus].filter(Boolean).join(" · ");
$("paths-title").textContent = scenario;
$("swap").hidden = true;
if (separateAgreement) agreementSetup();
else {
  $("level").hidden = true;
  $("funnel-controls").append(el("span", design.confidence + "% interval", "label"));
}
const showMetric = setupMetricPicker(metrics, {}, selected => changeSelection(selected, selectedScenario));
$("rate-note").textContent = "Select a rate to read the replies, or a difference to inspect matched pairs.";
$("brief").onclick = () => {
  const box = modal("Buyer brief");
  box.append(el("h3", scenario));
  for (const key of ordered) { box.append(el("h3", stepName(key))); questions(box, key, "brief"); }
};
$("method").onclick = showMethod;
$("close").onclick = () => $("dialog").close();
$("follow").textContent = "Inspect paired dialogues";
$("follow").onclick = () => openPairs(null);
window.addEventListener("hashchange", renderComparison);
renderComparison();
if (design.comparison_kind === "ab" && new URLSearchParams(location.hash.slice(1)).has("sensitivity")) {
  requestAnimationFrame(() => $("sensitivity").scrollIntoView({block: "center", behavior: "instant"}));
}
