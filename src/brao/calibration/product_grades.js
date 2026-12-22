// Match rank_metrics.rank_hit. A missing competitor above the seller can
// change its exact position while leaving a wider top-k cutoff certain.
function productHit(recommended, reply, k) {
  const reviewed = reply?.reviewed_metrics?.["hits@" + k];
  if (typeof reviewed === "boolean") return reviewed;
  if (recommended === false) return false;
  if (recommended !== true) return null;
  if (Number.isInteger(reply?.rank) && reply.rank > 0) return reply.rank <= k;
  const bounds = reply?.rank_bounds;
  if (!Array.isArray(bounds) || bounds.length !== 2 || !bounds.every(Number.isInteger)) return null;
  const [lo, hi] = bounds;
  if (lo < 1 || hi < lo) return null;
  return hi <= k ? true : lo > k ? false : null;
}

// The rate counts every assigned check. Accuracy has a smaller denominator
// whenever an answer is missing, ambiguous or does not state the fact.
function verificationBreakdown({assigned, comparable, matched}) {
  return comparable + "/" + assigned + " comparable" +
    (comparable ? " · " + matched + "/" + comparable + " matched" : "");
}

function productNotes(reply) {
  const notes = [];
  if (reply?.rank) notes.push("Recommendation rank " + reply.rank);
  else if (reply?.rank_bounds) notes.push("Possible ranks " + reply.rank_bounds.join(" to "));
  else if (reply?.rank_issue) notes.push("Rank unknown");
  if (reply?.competitor_issue) notes.push("Incomplete competitor list");
  return notes;
}

// Each row is an extractor claim. Only the validated seller grade determines
// the metric. Render names and quotes as plain text in every report viewer.
function appendEntityEvidence(parent, reply) {
  const evidence = reply?.mention_evidence;
  if (!evidence?.entities?.length && !evidence?.entities_missing) return;
  const panel = document.createElement("details");
  function line(tag, text) {
    const node = document.createElement(tag);
    node.textContent = text;
    panel.append(node);
  }
  line("summary", "Entity evidence" + (evidence.entities?.length ? " · " + evidence.entities.length : ""));
  if (evidence.entities_missing) line("p", "The saved entity evidence is unavailable in this report.");
  if (evidence.pool_repaired) line("p", "A later extraction supplied the competitor list.");
  for (const row of evidence.entities || []) {
    const label = typeof row.name === "string" ? row.name : "";
    const name = row.canonical || label || "Unnamed product";
    const status = row.reviewed_issue ? "Reviewed · " + evidence.role.replaceAll("_", " ")
      : row.issue ? "Unresolved · " + row.issue.replaceAll("_", " ")
      : row.id ? "Registry ID · " + row.id : "Measured product";
    line("h4", name + " · " + status);
    if (row.match_method === "fallback") {
      const lookup = row.issue ? "Fallback attempted" : "Fallback match";
      line("p", lookup + " · " + row.match_fields.join(", "));
    }
    if (row.issue && row.candidate_ids?.length) line("p", "Candidate IDs · " + row.candidate_ids.join(", "));
    const role = typeof row.role === "string" ? row.role.replaceAll("_", " ") : "unknown";
    const rank = Number.isInteger(row.rank) && row.rank > 0 ? " · rank " + row.rank : "";
    line("p", "Extractor · " + (label && name !== label ? label + " · " : "") + role + rank);
    if (row.rank_issue) line("p", "Rank · " + row.rank_issue.replaceAll("_", " "));
    for (const [field, value] of Object.entries(row.attributes || {})) {
      line("p", field + " · " + (typeof value === "string" ? value : value == null ? "unknown" : JSON.stringify(value)));
    }
    if (row.quote) line("blockquote", (Number.isInteger(row.source) ? "[" + row.source + "] " : "") + row.quote);
  }
  parent.append(panel);
}
