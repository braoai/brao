// The A/B contrast and the two tipping points come from the saved analysis.
// Changing the hypothetical B-minus-A bias never changes the reported study.
function drawSensitivity() {
  const box = $("sensitivity");
  const row = series[metric].final?.sensitivity;
  box.hidden = !row;
  if (!row) return;

  const picker = $("bias-change");
  const [lo, hi] = row.bias_change_at_interval_limits_pp;
  const [min, max] = row.bias_change_at_target_bounds_pp;
  const estimate = row.bias_change_at_target_pp;
  const primary = design.primary.metric === metric && design.primary.turn === "final" && !selectedScenario;
  $("bias-scope").textContent = " · Final answer · " + metrics[metric] + (primary ? " · Primary" : " · Exploratory");
  const pp = value => number(value) + " pp";
  const point = value => (Math.abs(value) < 1e-8 ? "0" : signed(value)) + " pp";
  // For a decline the slider moves the estimate up to zero. An unresolved
  // contrast may have a range of tipping points and no point estimate.
  const declining = max < 0;
  const direction = declining ? -1 : 1;
  const boundary = declining ? -hi : lo;
  const extent = Math.max(35, Math.ceil(Math.max(Math.abs(min), Math.abs(max)) / 5) * 5);
  const domain = Math.min(100, Math.ceil(Math.max(Math.abs(lo), Math.abs(hi),
    Math.abs(lo - direction * extent), Math.abs(hi - direction * extent)) / 10) * 10);
  const pos = n => (50 + n * 50 / domain) + "%";
  const shifted = (a, b, delta) => a - delta > 100 || b - delta < -100 ? null
    : [Math.max(-100, a - delta), Math.min(100, b - delta)];
  $("bias-prompt").textContent = declining ? "Assumed overstatement of the decline" : "Assumed overstatement of the lift";
  picker.max = String(extent);
  picker.value = String(Math.min(extent, Number(picker.value || Math.abs(row.example.bias_change_pp))));
  $("bias-max").textContent = pp(extent);
  $("bias-left").textContent = "−" + pp(domain);
  $("bias-right").textContent = "+" + pp(domain);
  $("bias-first").textContent = boundary > 0 ? pp(boundary) : "";
  $("bias-first-label").textContent = boundary > 0
    ? "of overstatement brings the " + (declining ? "upper" : "lower") + " limit to zero."
    : "The original interval already includes zero.";
  $("bias-second").textContent = estimate === null ? ppRange([min, max]) : estimate === 0 ? "" : pp(Math.abs(estimate));
  $("bias-second-label").textContent = estimate === null
    ? "is the range of bias changes that could erase the estimated effect."
    : estimate === 0 ? "The original estimate is zero." : "of overstatement brings the estimate to zero.";
  function update() {
    const n = Number(picker.value), delta = n * direction;
    const interval = shifted(lo, hi, delta), bounds = shifted(min, max, delta);
    $("bias-value").textContent = pp(n);
    picker.setAttribute("aria-valuetext", pp(n) + " of overstatement");
    $("bias-est").textContent = bounds ? (estimate === null ? ppRange(bounds) : point(estimate - delta)) : "Outside range";
    $("bias-interval").textContent = interval ? design.confidence + "% interval " + ppRange(interval) : "";
    $("bias-ci").hidden = !interval;
    $("bias-dot").hidden = estimate === null || !bounds;
    if (interval) {
      $("bias-ci").style.left = pos(interval[0]);
      $("bias-ci").style.width = (interval[1] - interval[0]) * 50 / domain + "%";
    }
    if (estimate !== null && bounds) $("bias-dot").style.left = pos(estimate - delta);
    $("bias-state").textContent = !bounds || !interval ? "This assumption puts the estimated change outside ±100 pp."
      : interval[0] > 0 ? "The interval stays above zero."
      : interval[1] < 0 ? "The interval falls below zero." : "The interval includes zero. No change is plausible.";
    for (const btn of $("bias-presets").children) btn.setAttribute("aria-pressed", String(btn.value === picker.value));
  }
  $("bias-presets").replaceChildren();
  for (const n of [0, 5, 10, 15, 20, 25]) {
    const btn = button(pp(n), () => { picker.value = String(n); update(); }, "bias-preset");
    btn.value = String(n);
    $("bias-presets").append(btn);
  }
  picker.oninput = update;
  update();
}
