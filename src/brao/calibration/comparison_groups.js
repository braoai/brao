// Render the rule and the recorded decision without consulting a live registry.
function groupRuleText({groups, unknown_groups} = {}) {
  if (groups && typeof groups === "object" && !Array.isArray(groups)) {
    return Object.entries(groups).map(([field, rule]) => {
      if (Array.isArray(rule)) return "Eligible " + field + " values · " + rule.join(", ") + ".";
      if (rule === "same") return "Require the same " + field + " as the seller.";
      return "Require a different " + field + " from the seller. " +
        (unknown_groups === "keep" ? "Keep" : "Exclude") + " options with unknown " + field + ".";
    }).join(" ");
  }
  if (groups === "other") return "Exclude the seller's group. Keep rivals with an unknown group.";
  if (groups === "same") return "Only rivals in the seller's group qualify.";
  if (Array.isArray(groups)) return "Eligible groups: " + groups.join(", ") + ".";
  return "";
}

function groupEvidence(check) {
  const reasons = {
    same_group: "same group as the seller",
    different_group: "different group from the seller",
    group_not_listed: "group outside the allowed list",
    unknown_group: "unknown group",
  };
  const lines = [];
  if (check.pool_complete === false) {
    const turns = check.incomplete_turns || [];
    const label = turns.length === 1 ? "Answer " : "Answers ";
    lines.push("Incomplete rival list" + (turns.length ? " · " + label + turns.join(", ") : "") +
      (check.met === true ? " · Verified rivals meet the minimum." : " · Minimum unresolved."));
  }
  for (const {name, group} of check.inferred_groups || []) {
    lines.push(name + " · Group from alias · " + group);
  }
  if (check.field_checks) {
    for (const {name, field, group, reason} of check.field_checks) {
      lines.push(name + " · " + field + " · " + (group || "unknown") + " · " +
        (reason ? "Excluded · " + (reasons[reason] || reason) : "Passed"));
    }
    return lines;
  }
  for (const {name, group, reason} of check.excluded || []) {
    lines.push(name + " · Excluded · " + (reasons[reason] || reason) + (group ? " (" + group + ")" : ""));
  }
  for (const name of check.ungrouped || []) lines.push(name + " · Eligible · unknown group");
  return lines;
}
