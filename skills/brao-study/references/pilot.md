# Pilot a buyer study

**Contents**

- [Control and smoke](#control-and-smoke)
- [Set up the pilot](#set-up-the-pilot)
- [Measure unresolved outcomes](#measure-unresolved-outcomes)
- [Check product identity and closing options](#check-product-identity-and-closing-options)
- [Check page access before proposing an edit](#check-page-access-before-proposing-an-edit)
  - [Decide whether the edit could affect the outcome](#decide-whether-the-edit-could-affect-the-outcome)
- [Check verification coverage](#check-verification-coverage)
- [Give the seller a pilot report](#give-the-seller-a-pilot-report)

Use the pilot to answer two questions. Does the buyer follow the intended paths?
Can the report reliably identify the seller, its rivals and the facts that matter?
Smoke exercises a trial path. A pilot repeats each planned variant so you can
compare failure patterns across them.

## Control and smoke

```sh
brao check control "$STUDY" --dry-run
brao check control "$STUDY" --approve-usd "$CONTROL_USD"
brao check smoke "$STUDY" --dry-run
brao check smoke "$STUDY" --approve-usd "$SMOKE_USD"
```

Control runs the scenario selected by `control` on each configured native provider. Without that field, `check control` uses the first scenario in YAML order.
Read `report.out/.runs/<study name>/control_report.json` for competitor discovery. For a
multi-turn control, each provider group links to its turn-by-turn report and funnel.
Use its scenario ID with `brao plan sample-size` to price independent repeats of that control.
Count one final outcome per start. Test newly discovered comparisons on fresh dialogues.
With a single-message control, smoke exercises that control and a generated path if available.
With a multi-message control, smoke runs the control and the first other named scenario if present.
Pass the intended `--buyer-mode` to `brao check smoke` to preview how those scenarios progress.
To try a particular named journey, use `brao run scenarios "$STUDY" --scenario ID --repeats 1 --dry-run`.
Smoke, `run scenarios` and `enumerate` use the sole configured provider automatically.
With several, pass one, for example `--provider openai`. Smoke and named scenarios use native search.

Use the current dry-run's estimated cost per repeat and funded repeat count. If the
seller authorized $30 for the project and its control and smoke spent $4, up to $26
remains for the main study. A $10 stage allocation would limit that stage further.
`budget.usd_total` caps the study, and `--approve-usd` grants the current invocation's
allowance. Check forecasts for answering, extraction and adaptive routing.
For a named-scenario funnel, `overview.spent_usd` covers the collection stage.
Use the study ledger for total spend across stages and the next command's dry-run
for its forecast. A portable funnel on its own cannot establish the remaining project budget.

## Set up the pilot

1. Prepare a separate folder with its own `study.yml`, unique `name`, empty
   `storage.url` database, `storage.blobs` directory and `report.out`. Check where
   relative paths resolve, including the registry, prompts, pricing and survey files.
   Keep the main study's ledger and saved reports untouched.
2. Match the intended provider, assistant and reasoning, buyer mode, search box,
   domain filters, page reading, extractor, verification rules, questions and
   closings. Use provider defaults for search and read counts. Omit `analysis` in the
   pilot copy so a fixed target or stopping rule cannot override the small trial.
3. Use a starting range of **5–10 repeats per variant** if affordable. For a survey,
   these are draws per assigned scenario. Rare paths may never occur. For Enumerate studies, check the number
   of orders and the cost of a complete block before choosing the count.

Keep costs down by reducing the number of repeats. A pilot in another ledger
does not automatically update the main study's forecast. Compare the cost per
completed dialogue, failed attempts, outstanding estimates and grading costs
with the main dry-run. Use only a pilot with matching settings for budgeting.
When settings change, preview again and collect a small matching sample.

Set `PILOT` to the pilot YAML path and `MODE` to `scripted` or `adaptive`. Validate
and preview **one** collection, using the same selectors planned for the main study.
Add `--provider` when several assistants are configured.

```sh
brao validate "$PILOT" --strict
brao run scenarios "$PILOT" --buyer-mode "$MODE" --repeats 5 --dry-run
brao enumerate "$PILOT" --buyer-mode "$MODE" --repeats 5 --dry-run
```

Check the selected scenarios or orders in the preview. An explicit control can be
excluded from the default scenario selection. Run only the chosen command within
the approved allowance by replacing `--dry-run` with `--approve-usd "$PILOT_USD"`.
The repeat count includes saved repeats. Track project spend across ledgers,
counting control and smoke once. A separate ledger has its own budget counter.

[Check completion and remaining funds](recovery.md#check-completion) before interpreting the pilot.

## Measure unresolved outcomes

Point `REPORT` to the pilot funnel. Use `overview` and `paths` to choose a
scenario or full order as `PATH_ID`. Check each numbered answer and the final
answer separately. Repeat for `mentioned`, `recommended` and every configured
`hits@k` metric. Use the same selection for both counts.

```sh
brao report overview "$REPORT"
brao report paths "$REPORT"
brao report replies "$REPORT" --path "$PATH_ID" --turn final --metric mentioned
brao report replies "$REPORT" --path "$PATH_ID" --turn final --metric mentioned --outcome unknown
brao report answer "$REPORT" "$RUN_KEY"
```

Divide `total` from the `--outcome unknown` query by `total` from the same
`replies` query without that filter. Read every page using
`next_offset` and `--offset` when diagnosing causes. For scenario rows the saved
answer is under `reply`. Use the saved `run_key` to read the text when available.

- Separate a skipped question, missing provider reply, failed extraction and
  ambiguous identity. Report missing replies among attempted answers. For a
  parsing failure rate, use only replies that actually have assistant text.
- Inspect `mention_issue`, `rank_issue`, `rank_bounds` and `competitor_issue`
  where recorded. Count incomplete rival lists among replies assessed for rivals,
  including replies with a known seller result. A missing rank on a known negative
  is expected. A rank of 1–2 leaves Hits@1 unknown but settles Hits@3.
- Count distinct saved replies by `run_key` for a study-wide extraction audit.
  The final answer can appear in more than one view.
  Keep the original denominators for individual path metrics. Mark unavailable
  diagnostics and empty denominators as unassessed.

## Check product identity and closing options

For contextual extraction, run `brao report unresolved "$REPORT" > unresolved.json`.
Check `replies_with_entity_evidence` before interpreting a zero. Group rows by
`reason` and proposed fields. For `no_match`, distinguish a new product from a
missing spelling or a model mistake. For `ambiguous_match`, compare the candidate
IDs with the quote and look for a distinguishing field. Use the complete reply
when the passage leaves out the manufacturer or a shared list heading.
If buyers see distinctive model names without a manufacturer, consider
[`matching.fallback`](study-yaml.md#entity-registry). After enabling it,
inspect `fallback_matches` and sample replies marked `match_method: fallback`.
Check that the remaining aliases identify the right model on their own.

Read each unresolved case and sample both positives and negatives from every
variant. Compare the original wording with the seller ID and the registry
referenced by `category.entities`. Check spelling variants, model generations,
SKUs, abbreviations, kits and accessories. Record false positives and missed
mentions among the replies reviewed. A low unknown rate can hide both errors.
Test a proposed product alias against a reply naming only a sibling or accessory.
Use [dictionary aliases](study-yaml.md#filter-eligible-rivals-by-group) for the brand.

If the closing asks both which products qualify and which to try first, check
the two judgments separately. Several products can be recommended. A first
choice may depend on an existing license the buyer never said they owned.
Compare how similar conditions were graded in positive, negative and unknown
replies before attributing a drop to a page. For `duplicate_product`, compare
the roles and quotes for the same candidate ID. Adding an alias cannot resolve
a disagreement about whether the assistant recommended the product.

For named scenarios and surveys, inspect the assigned and actual closing.

```sh
brao report closing "$REPORT" --path "$PATH_ID" --details
```

For enumeration, omit `--details`. Review the observed questions before trying a
preview. Count skipped follow-ups among planned opportunities and open fallbacks
among starts assigned a conditional comparison. Separate planned open questions,
stops and unknown endings. Inspect `observed`, `field_checks`, `excluded`
and the options actually presented. For each filter, report the share of starts
with unknown values among starts where that filter ran. Open **Entity evidence**
or check `mention_evidence.entities` with `report answer`. Compare each product
and inferred attribute with the actual quote, especially near abbreviated model
codes, a change of manufacturer, or a bundle.
Check for a seller compared with itself, wrongly excluded rivals and a fallback
caused by a missed mention.
A wrong extraction can match one existing product and leave no unresolved row.
Use the sample of matched replies to catch these errors. After correcting the
registry, validate it and start a fresh pilot before scaling up.
[Closing receipts](report-queries.md#which-closing-question-did-buyers-ask)

Check the `alternatives` condition even when the comparison ran. Count starts
with `pool_complete: false` among those assessed, by scenario. Inspect
`competitor_issue` on the replies listed in `incomplete_turns`. A partial list
can meet the minimum while leaving a frequent competitor out of the draw.
If `met` is null, the condition is unresolved. A known false condition can
trigger the fallback. Count these outcomes separately. If a saved report lacks
the completeness fields, inspect the individual replies before drawing conclusions.
Look for abbreviated lists such as “Model X30 or X40” before adding an alias.
Check whether a bare code would match unrelated products.

## Check page access before proposing an edit

If the seller wants to change a specific page, look for it in the pilot before
recommending a larger test. Run `brao report sources "$REPORT" --search "$HOST"`
to find the recorded variants. Copy one exact URL into `PAGE_URL` and run
`brao report sources "$REPORT" --url "$PAGE_URL" --by-scenario`. Check the
question about the requirement and any earlier questions, as well as the decision.

- If `source` is frequent but `requested` is rare, inspect the queries and competing
  sources. The search result itself may have supplied enough information.
- If requests are frequent, check `returned` and the available text. A null count
  leaves delivery unresolved. A retrieved page can still omit the relevant fact.
- For Claude, open the saved run with `brao report answer "$REPORT" "$RUN_KEY"`.
  Inspect `web.actions` in order and `web.errors`. A fetch before a URL appears
  in an allowed context can fail with `url_not_in_prior_context`. Check
  provider errors for rejected requests. Count a citation separately from a
  page return. If the buyer would naturally request pricing links earlier,
  pilot that as a separate scenario and keep the original results separate.
  Check `returned` again on the later turn. A link in the assistant's previous
  reply does not guarantee that the next fetch will succeed.
  When code filters a fetched document, the program may receive the full page
  and pass along only a few excerpts. Use a [factual rule](verification.md#check-a-fact-through-the-page-pipeline)
  with `scope: [native, filtered, answer]` on that page to check the
  specific requirement when that evidence is available. The same number can
  describe different limits. If only the fetch is observable, leave the
  assistant's exposure to the claim unresolved.
- If the page rarely appears, look for regional URLs, resellers and third-party
  documentation before attributing the result to the seller's copy.
- If the reply cites conflicting limits, identify the exact page behind each
  number and check the plan, operation, units and date. A warning about
  reliability can look like a hard cap. Check which pages were returned before
  the decision. If the disputed page was outside the proposed edits, record
  a separate hypothesis and check its reach on fresh dialogues. Keep the
  original target list and counts intact.

Report the counts and missing evidence for each scenario. Treat proposed explanations
as hypotheses. [Worked URL example](report-queries.md#trace-one-page-across-buyer-questions)

[Trace a missing fact](verification.md#locate-a-missing-fact) before proposing a copy change.
A discrepancy caused by the simulator can make a page edit look more useful than it is.

### Decide whether the edit could affect the outcome

Before testing a page edit against final Recommended, read the decisions that
mention the problem. An explicit shortlist with a caveat already counts as a
recommendation. Removing the caveat alone leaves that outcome unchanged.
Read the whole final reply, including any backup choice after the main verdict.
If similar recommendations received different labels, show the quotes and
report the discrepancy separately from the saved rate.

When the brief gives different amounts for setup and later use, check which
amount the assistant applied to each limit. It can quote the import limit
correctly and still assume that all future records must be imported at once.

For each exclusion, check whether the assistant received the target page
and whether the disputed fact still mattered at the decision. A follow-up
search can resolve an earlier mistake. Count dialogues where both the page
and the unresolved objection appear. Use that count to screen the idea and
keep all assigned pairs in the A/B estimate.

If search behaviour differs across openings, check the exact buyer messages,
assistant model, reasoning effort and available tools. To test effort, run the
same openings in separate studies, changing only the assistant's `reasoning`.
Use fresh dialogues for each setting. Report how many first replies attempted
a search, then check seller sources and recommendations separately. A one-turn
pilot cannot tell you whether the final choice in a longer dialogue will change.

## Check verification coverage

For named scenarios, surveys and Enumerate, check `verification_rules` in
`brao report overview "$REPORT"` first. A portable report with no saved checks
has no verification rates. If you have the matching study files and ledger,
preview additional checks with `brao answers verify "$STUDY" --report "$REPORT" --dry-run`.
Enumerate scores local checks and cached claims during collection and automatically
pays only for primary verification outcomes.

For saved checks, select a scenario or a module path from `brao report paths "$REPORT"`.
Run `brao report verification "$REPORT" --a "$PATH_ID"`. For an order, a prefix
can select several paths. Review each rule, field and reply stage separately.
For control reports see [Run and inspect](verification.md#run-and-inspect).

Report `technical_unknown` and comparable results (`match` + `mismatch`) as
separate fractions of the checks assigned to that stage. For per-answer rules,
use the applicable answer records. Break out `not_exposed`, `not_stated` and
`ambiguous`. Inspect the claim and units or the cited URL. A missing factual
claim differs from a wrong value. An expected link missing from a complete
citation record is a mismatch.

When a verifier reports that a citation does not name the seller, inspect the
table headings and preceding sentences in the saved reply. Record any manual
finding separately. If a buyer relies on a calculation, check the arithmetic
using the assistant's own inputs as well as verifying the quoted values.

## Give the seller a pilot report

Before the main run, summarize in the seller's language. Show counts as well as
percentages. Use one row per variant and step, with separate columns for each k.

| Variant and step | Starts / replies | Mentioned unknown | Recommended unknown | Hits@k unknown | Incomplete rival lists |
|---|---|---|---|---|---|
| Scenario or order · answer number or final | Counts | n/N (%) | n/N (%) | n/N (%) | n/N assessed (%) |

- **Evidence.** Give representative reply keys or short quotes, affected metrics,
  alias and group errors, skipped steps, fallbacks and untested paths.
- **Verification.** Give technical failure and comparable shares by rule where available.
- **Budget.** Give spend so far, remaining approved funds and a fresh main-run forecast.
- **Recommendation.** Choose **proceed**, **correct and repeat** or **insufficient
  evidence**. Explain what could change the decision and the smallest useful next step.
  For instance, one unresolved final out of five can move that observed rate by
  20 percentage points before sampling uncertainty. Consider the seller's decision,
  systematic errors and differences between branches. Avoid a universal pass rate.

If corrections are needed, identify the exact registry entries or rules to change
and retest the affected cases in a fresh pilot. Preserve the original receipts.
Use fresh starts for the main comparison and report any pilot finding as exploratory.
