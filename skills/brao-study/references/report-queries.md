# Reading a funnel from the CLI

**Contents**

- [Locate the stage files](#locate-the-stage-files)
  - [Choose a query](#choose-a-query)
  - [Read a paired scenario pool](#read-a-paired-scenario-pool)
  - [Read the HTML funnel](#read-the-html-funnel)
- [Read planned differences](#read-planned-differences)
- [Read one reply](#read-one-reply)
  - [Claude tool attempts](#claude-tool-attempts)
  - [OpenAI web results](#openai-web-results)
- [Compare a pair](#compare-a-pair)
- [Find a hypothesis in a scenario funnel](#find-a-hypothesis-in-a-scenario-funnel)
  - [Evaluate a finding](#evaluate-a-finding)
  - [Unresolved entities](#unresolved-entities)
- [Which closing question did buyers ask?](#which-closing-question-did-buyers-ask)
- [Check a product claim](#check-a-product-claim)
- [Follow one question across steps](#follow-one-question-across-steps)
  - [Measure a later outcome in the same dialogues](#measure-a-later-outcome-in-the-same-dialogues)
- [Count URL events](#count-url-events)
  - [Trace one page across buyer questions](#trace-one-page-across-buyer-questions)
- [Compare page text in Agreement](#compare-page-text-in-agreement)
- [Web events by provider and box](#web-events-by-provider-and-box)
  - [Model history across buyer questions](#model-history-across-buyer-questions)
- [Who first named the company?](#who-first-named-the-company)
- [Comparing independent dialogue orders](#comparing-independent-dialogue-orders)
- [Inspecting a question graph](#inspecting-a-question-graph)
- [Follow-up plan export](#follow-up-plan-export)
- [Investigate an unknown recommendation](#investigate-an-unknown-recommendation)

Start with `brao report overview "$REPORT"`. [Check completion](recovery.md#check-completion)
before interpreting a result. Report queries work offline. Most emit one JSON
object. For plain reply text use `brao report answer` with `--format text`.
For paginated lists, pass `--offset` and `--limit` and follow `next_offset`
until it is null. Redirect stdout to save a result.

## Locate the stage files

To open a funnel from the study YAML, use `brao report open scenarios "$STUDY"` or `brao report open enumerate "$STUDY"`.
The shorthand `brao report open funnel "$STUDY"` opens a single available funnel,
including an older `funnel/` publication. It lists the choices when several are available.
For a specific mode use `brao report open enumerate "$STUDY" --buyer-mode scripted`.
To query it, resolve `report.out` relative to the YAML file for the run. For the [starter YAML](../assets/study.yml),
the root is `results/reports/` beside `study.yml`. With a nested page-study YAML, set its
`report.out` to the same resolved directory to publish the A/B alongside the buyer funnel.
For example, `ab/study.yml` would use `out: ../results/reports`.
SQLite and reply blobs have their own paths under `storage`.

| Seller's question | Path inside the report root |
|---|---|
| Where did the seller appear in named scenarios or a survey? | `scenarios/<buyer_mode>/` |
| Did order matter in independent dialogues? | `enumerate/<buyer_mode>/` |
| How closely did the simulation reproduce native answers? | `agreement/graybox/` |
| Did the reviewed pages improve the outcome? | `ab/<hypothesis-id>/`. A test without a named hypothesis uses the page study name. |
| Which companies appeared in the control? | `.runs/<study name>/control_report.json`. Its provider groups link to the corresponding funnels. |
| What happened during smoke? | `.runs/<study name>/smoke…_report.json` for the selected provider and box. |

```sh
REPORT=results/reports/scenarios/adaptive
brao report open "$REPORT"
brao report overview "$REPORT"
```

### Choose a query

| What you need | Query |
|---|---|
| Saved sample and selection | `overview`, then `primary` for a scenario or order report with a declared plan |
| Assigned scenarios and observed conversations | `paths`, `transitions` and `closing` |
| One event or two paths | `compare` with `--a` and optionally `--b` |
| The same question in different positions | [`compare --module`](#follow-one-question-across-steps) |
| The final answer after an earlier event | [`replies --where`](#measure-a-later-outcome-in-the-same-dialogues) |
| Claims and sources on each turn | [`verification`](verification.md#run-and-inspect), [`sources`](#count-url-events) and [`answer`](#read-one-reply) |
| Native replies versus the original A/B pages | [`agreement`](focused-studies.md#build-agreement-from-a-completed-ab-test) writes a separate report from saved replies |
| Native versus graybox page text | [`extractor`](#compare-page-text-in-agreement) for Agreement only |
| A paired decision | [`compare --pair`](#compare-a-pair) with the recorded pair number |

### Read a paired scenario pool

```sh
brao report overview "$REPORT"
brao report compare "$REPORT" --turn final --metric recommended
brao report compare "$REPORT" --scenario complete_setup --turn final --dialogue-ids
brao report verification "$REPORT" --scenario complete_setup
brao report errors "$REPORT" --scenario complete_setup
```

`study_type` identifies `scenarios`, `agreement` or `ab`. For Scenarios, `collection`
is `scenarios` (named or survey) or `enumerate`. For a paired study, the saved
`report.json` contains `graybox.scenarios` in assignment order, `graybox.scenario_labels`,
`graybox.source_collection`, `graybox.buyer_mode` and `graybox.allocation`.
For fixed samples, `planned_allocation` gives the plan. Each `dialogues[].scenario`
identifies the assignment. Pair numbers remain global when filtered. `source_dialogue`
identifies the original native dialogue, or is null for a fresh native pair.

**Agreement.** New reports have `design.agreement_protocol: per-scenario-v1`.
Open **All scenarios** or use `brao report compare "$REPORT" --metric recommended --turn final`.
Read `by_scenario[ID].turns.final.original_vs_native` for each signed difference.
With `--scenario ID` or a single scenario use `turns.final` directly. The header
and `primary_result` keep the declared goal and decision. The controls for
Recommended, Hits@k and Mentioned and the `--confidence` option select the saved
level, 90 or 95. Use `--confidence 95` to inspect the wider intervals in a 90% plan.
This leaves the original decision unchanged. Verification retains its own saved intervals.

On a pool, `turns.final.mae_pp` averages the absolute gaps across scenarios and
`max_absolute_error_pp` is the largest one. Read `worst_scenarios` for ties.
A +30 pp and a −30 pp gap give 30 pp on both measures. Unknowns can leave a range
in `mae_bounds_pp` and `max_absolute_error_bounds_pp`. These bounds describe missing
labels. The separate sampling intervals determine the decision. Missing assignments
leave the descriptive scores unavailable. Small samples can exaggerate absolute gaps.

For the selected metric and reply, inspect two descriptive match rates in each scenario.

* `native_vs_native` uses native dialogues with identical buyer messages
  through the selected reply. Each pair of known outcomes within a
  group counts once. With Y positive and N negative decisions, matching combinations
  equal Y(Y−1)/2 + N(N−1)/2. Sum counts over the groups before dividing by all
  within-group combinations. The combinations reuse dialogues. Never treat them
  as independent observations. Even a scripted closing can vary when the names
  or order of mentioned competitors change. Report `repeated_dialogues`,
  `singletons`, `unknown` and any missing result.
  For product metrics, `native_reference.source_dialogues` counts the original
  source, including unused repeats. `additional_dialogues` counts new native
  starts saved during collection. Replaying a source dialogue adds no repeat.
  At each step report `repeated_dialogues / dialogues` separately from
  `matched / combinations`. Three identical questions with known replies give
  three comparisons. Four give six. Verification uses the available paired grades.
  Older archives with only aggregate counts for unused source replies keep their
  frozen reference. Check `native_reference.source` before describing its scope.
* `native_vs_graybox` uses the replay pairs for that actual reply. `matched` is
  `both_yes` plus `both_no`. `agreement_pct` uses `known` as denominator.
  Read `unknown` separately. Structural misses outside the dialogue are excluded.
  The source can contain many more dialogues than the paid replays. Neither
  percentage establishes equivalence or validates the effect of a proposed edit.

**Page A/B.** The saved `weighting` and `allocation` determine the pooled result.
`observed_bounds_pct` contains weighted rate bounds under missing outcomes.
`interval_pct` also accounts for sampling uncertainty. Counts are actual observations.
Dividing pooled counts gives the repeats-weighted rate, which can differ from the
equal-weight result. A verification rule can cover only a subset of assignments.
Check its case allocation. A/B retains its original pooled decision when filtered.

For a completed page test, select a product metric and `--turn final`.
`turns.final.sensitivity` gives the assumed change in bias that would erase the
estimate and the changes that would bring either interval limit to zero.
`example` uses the opening slider assumption. It is separate from the primary
result. [Interpreting the thresholds](focused-studies.md#sensitivity-to-simulation-bias)

To rebuild the interactive viewer from a portable snapshot, run
`brao report funnel "$REPORT/report.json" --out ./viewer`.

The stable directories link to the latest report published for each location. Every
dialogue report contains `funnel.html` for the browser and `report.json` for CLI queries.
Standalone page-panel tests always write `report.json` and use the page study's
`report.formats` to select HTML and Markdown.
The header and `overview.buyer_mode` identify the recorded buyer. Check this even
when two reports come from the same YAML. Both modes can coexist for each collection.
A larger repeat target updates the same series. Publishing a different selection
updates only that collection and mode's link. Saved selections keep their own directories under
`.runs/<study name>/`. Use a selection's directory to pin an input such as a graybox
native source. To share a standalone dialogue report, export both files with
`brao report funnel "$REPORT" --out ./snapshot`.

To publish a saved main funnel again, use the original provider, box, selection
and buyer mode. For example, `brao report funnel "$STUDY" --stage enumerate --buyer-mode scripted`
uses the scripted Enumerate ledger. Use the same `--buyer-mode` on `brao answers recover`
and `brao answers reextract` to select replies from that run.

| Collection | Command | Archived stage directory |
|---|---|---|
| Manual scenarios or survey | `brao report funnel "$STUDY" --stage scenarios` (use the original named selection, or the original `--survey FILE` for a standalone draw) | `routes-<provider>-<box>-…` |
| Independent orders | `brao report funnel "$STUDY" --stage enumerate` | `orders-<provider>-<box>-…` |

For independent orders, match the brief and ending. brao also saves the adjacent
`<stage-id>_report.json` checkpoint. A query on a directory with several published
reports lists the choices.

### Read the HTML funnel

In graybox **Answer by answer**, each cell shows observed hits for the selected metric divided by all assigned starts. For example, `14/119 · 11.8%` with `1 unknown` beneath it means 14 observed hits and one unresolved outcome among the 119 starts.

In the metric picker, **Hits@k** follows **Recommended**, then **Mentioned**, **Verification** when configured and any available web events. Named scenarios and independent orders open on **Scenario funnel**. Choose **Compare scenarios** to see two selections side by side or **Autodiscovery** to scan all eligible comparisons. The header identifies the provider and its recorded answer model. For a graph with several providers, check the selected group and its model in `brao report overview "$REPORT"`.

In Enumerate funnels, select an opening and then a question at each fork. **All continuations** includes every path with the selected prefix. A single possible continuation appears automatically. In **Autodiscovery**, choose a metric such as **Hits@3** and a turn. Each path shows its count, rate and confidence interval. Select the rate to inspect the saved replies, or **Compare** to open both paths at that turn.

The named [scenario funnel](scenarios.md#read-the-scenario-funnel) shows which
continuations buyers actually took. An Enumerate report shows the closings
allowed by its assigned orders. A standalone decision offers only the open
question. Treat skipped and unresolved closings separately.

## Read planned differences

```sh
brao report overview "$REPORT"
brao report primary "$REPORT"
brao report compare "$REPORT" --a scenario:certification_first --b scenario:guest_first --turn final --metric recommended
```

An overview with `primary` identifies the frozen family. The dedicated command
returns the same results shown in **Primary comparisons** above the funnel.
`compare` adds `turns[].primary` when both selections, event, turn and confidence
match. Swapping the two selections reverses the sign and interval. The usual
`difference_pp` remains exploratory. Use `primary.interval_pp` for a planned conclusion.

- Read `complete_repeats`, `target`, `family_size`, `confidence` and `method`.
  A fixed plan with `status: pending` has no primary interval yet. Inspect
  `precision_reached` separately. A completed sample can miss its width goal.
- In each row, check `arm_a` and `arm_b` for yes, unknown and scheduled counts.
  `observed_pp` allows unknown outcomes either value. `interval_pp` adds sampling
  uncertainty. A positive lower bound favors A. If the interval spans zero,
  report which gains and losses remain plausible. A narrow interval around
  zero may rule out a commercially meaningful lift.
- When planning for precision,
  `comparisons[].planned_for_precision` gives the repeat count for each row.
  The largest count sets the family estimate. A fixed interval waits for the full target.
- Separate opening dialogues give independent starts. A fixed comparison of
  two individual paths with independent starts uses the approximate Newcombe
  score difference. Fixed comparisons of grouped openings use Hoeffding bounds.
  Each order within an opening gets equal weight. Sequential plans
  use a time-uniform normal mixture boundary with the same grouping of starts.
  Treat the inference as conditional on stable simulations and independent repeats.
  The family adjustment covers the declared contrasts, not other reports or
  hypotheses selected by scanning results.

## Read one reply

Choose a saved dialogue ID from `report replies` for a scenario or independent
order. For Agreement or A/B, copy a pair ID from `report compare --dialogue-ids`.
Dialogue IDs start at zero. Pair IDs start at one and can have gaps.

```sh
brao report answer "$REPORT" --dialogue 0 --turn 1
brao report answer "$AGREEMENT" --pair 2 --turn final --box blackbox
brao report answer "$AGREEMENT" --pair 2 --turn final --box graybox
brao report answer "$AB" --pair 2 --arm a
brao report answer "$AB" --pair 2 --arm b | jq -r '.text'
```

Each selection returns one JSON object. The default `--turn final` follows
the recorded decision to its actual answer number. A pending dialogue may
have no final reply. An Enumerate dialogue can end on an earlier answer.
Use `final` or the actual answer number in that case. In Agreement and A/B,
numbered turns select ordinary replies. Both `answer` and `compare` use
`--turn final` to select a dedicated closing question.
Check `text_available` before quoting `text`.
`rank` is the product's position in this reply's recommendation list.
If it is null, check `recommended`, `rank_bounds` and the saved `hits@K`
values. A recommendation can have an uncertain exact position.

`run_key` identifies the recorded model request. The same key can appear
on both sides when A/B shares a reply before the first changed passage.
`sources` lists distinct URLs from the selected side's search and page
requests or replay. It includes attempted requests, so check the evidence
before claiming a page was read or cited. For full evidence, pass the run key alone to
`brao report answer "$REPORT" "$RUN_KEY"`. For paired reports, inspect
`web_evidence.sources` there for saved replay passages. Use
[`report sources`](#count-url-events) to count the different events for a URL
across replies. A URL in the short answer view alone does not establish a search hit.

For Claude graybox, `brao report overview "$REPORT"` includes `source_coverage`.
`recorded_urls` counts distinct URLs in the page receipts. `snapshotted_urls`
counts those with at least one saved, nonempty passage. In older reports
`snapshotted_urls` included failed reads. Use `reads_by_status` for all attempts,
including repeats. `reads_by_caller` separates direct and programmatic reads and
counts `attempted` and `returned` for each recorded caller. Check `design.page_callers`
for the study's policy. A direct attempt under the Python-only policy is recorded
as `caller_not_allowed` without fetching the URL. In A/B the overview
covers both arms. Use [the detailed reply](focused-studies.md#claude-graybox-with-native-search)
to check each side. `search_requests.charged` counts paid searches in completed
graybox replies, including continuations. `spent_usd` also includes failed attempts.

In `brao report errors "$REPORT"`, `pages` describes failed page requests.
`program_errors` lists failures observed in server programs. One program
can process several URLs, so each entry includes its turn, box or arm, program ID,
exit code if reported, and URLs. The page can still count as returned to Python.
An encrypted result alone is not a program failure.

### Claude tool attempts

For Claude graybox use `report answer REPORT --pair N --turn T --box graybox`
or select the A/B side with `--arm a` or `--arm b`. In `page_reads`, `requested`
records a call and `returned` records a nonempty page passed to its caller.
`output_available` means the program's stdout was observable, possibly empty.
`output_unknown` includes encrypted or missing output. `processing_error`
flags an execution failure or a recognized JSON decode error reported for that
URL. This last signal uses an explicit error line in visible output. A null
value cannot prove successful processing. Several reads can share one program.

In new runs `tool_attempts` shows the ordered block types and IDs,
stop reasons and search usage. Check `failed_attempts` in `report errors` for
earlier failures even when a later attempt succeeded. Those traces do not add
observations to the funnel. These reports omit raw program output. If you enable
the [`filtered` factual scope](verification.md#check-a-fact-through-the-page-pipeline),
the configured verifier can receive program output and passages from other
pages read by the same program. In `report verification`, inspect
`evidence.items[].pages[].output_status` for a multi-page program and
`matching_urls` for pages supporting the same normalized fact. Use
`attribution` to distinguish a single candidate from duplicates or missing
evidence. The source of a program's conclusion can remain uncertain.
For returned pages, `tool_attempts[].pages[].page_path` can identify the
address without its query string or fragment. Two resources can share a path.
In `program_errors`, `server_tool_limit` means the execution service explicitly
reported a tool limit. A program can stop before it reads any page, so its
`urls` list can be empty. This signal alone cannot identify which tool hit
its limit. Check the calls and their search counts. The numbers used in cost
forecasts do not restrict how often the assistant can search or read.

In Claude graybox, look at `tool_attempts[].calls` in the selected reply.
When the provider rejects a continuation with HTTP 400 while one Python
program is waiting for pages and its siblings have finished, brao checks
the exact validation error and all tool IDs. For the recognized block orders
it can resubmit the same results once in the same container. The next
`request.recovery` is `completed_programs_first_v2` (v1 in older studies).
Version 2 can also keep a search with its waiting program when every search
has a matching result. Check `caller.tool_id` for the parent program. The
`assistant_block_order` lists the zero-based indices of the preceding
assistant blocks in the order sent. This uses the existing reservation
and does not repeat the page reads. The original response stays in the log.
Count the completed reply once. If the attempt failed, keep its reads
separate from any later successful attempt.

A `detection_timeout` in `program_errors` means a failed Python program
reported that status. A program may stop before it calls the page reader.
Check the URL receipts before drawing conclusions about page availability.
An empty URL list cannot identify a page the program meant to read.
An older `nonzero_exit` entry alone cannot establish a timeout.
Rebuilding older reports can recover diagnostics from saved responses.
With `trace_source: saved_response`, the request sequence is unknown and
`calls` is null.
Attempts without recorded traces remain unavailable.

### OpenAI web results

For a native OpenAI scenario or Enumerate reply, start with a dialogue and turn.
Use its key to read the detailed evidence from the saved report.

```sh
KEY=$(brao report answer "$REPORT" --dialogue 0 --turn 1 | jq -r '.run_key')
brao report answer "$REPORT" "$KEY" | jq '(.web // .web_evidence).web_search_calls'
```

Named scenarios store the trace under `web`. Enumerate uses `web_evidence`.
Each entry preserves the call order, `status`, `action` and any `results` returned by
[OpenAI Responses](https://developers.openai.com/api/reference/resources/responses/methods/create.md).
Check `action.type` for `search`, `open_page` or `find_in_page`. A text result can have
`url`, `title`, `snippet` and `snippet_chars` (the length of the saved text after redaction).
One URL can have different snippets across calls. Read each result's own URL.
`action.sources` can include additional URLs, so joining the two lists by position is unsafe.

An absent trace means this evidence is unavailable, including in older reports.
An empty trace means the recorded reply had no web call. For a particular call, missing
or null `results` means no result list was provided. An empty list means the provider
returned zero entries. A missing snippet leaves the content unknown.
These excerpts show what the API exposed. They cannot establish the complete model
context, a successful full-page read, or which facts influenced the answer.
Use [URL events](#count-url-events) for counts.

For Agreement or A/B, inspect `source_coverage.replay_turns` and
`source_coverage.actions_by_type` in `report overview`. The latter counts
actions, so repeated opens can exceed the number of distinct URLs. Get
the graybox reply's key, then inspect the actions and results. For a page
test, substitute `--arm a` or `--arm b` for `--box graybox`.

```sh
KEY=$(brao report answer "$REPORT" --pair 1 --turn 2 --box graybox | jq -r '.run_key')
brao report answer "$REPORT" "$KEY" | jq '.web_evidence |
  {replay_mode, replayed_actions, results: [.sources[] |
    {action_index, result_index, action, result, url, native_chars,
     passage_limit_chars, eligible, documents, original_fragment, variant_fragment}]}'
```

In `native_results` mode, `action_index` and `result_index` start at 1.
The latter restarts for each action. `result` keeps the supplied title, type
and URL when available. `source_only_urls` lists search sources without an
associated result. Check `results_state` for `missing`, `null`, `empty` or
`present`. A missing source list can leave source coverage unknown while
recorded actions remain replayable. In Agreement use the blackbox key for
the native `web_search_calls`. HTML groups passages by URL. Use the CLI
to check each result when a URL occurs more than once.
A `url_fallback` turn used snapshots. A `no_web` turn
added no tool results. The [replay guide](focused-studies.md#replay-a-chatgpt-dialogue-with-native-sources)
explains when a result can be replaced.

## Compare a pair

```sh
brao report compare "$AGREEMENT" --turn final --dialogue-ids
brao report compare "$AGREEMENT" --pair 2
brao report compare "$AGREEMENT" --pair 2 --turn final | jq '.boxes | map_values(.text)'
brao report compare "$AB" --pair 2 --turn 1 | jq '.arms | map_values(.text)'
```

Without `--pair`, use `turns.final.boxes` for Agreement and `turns.final.arms`
for A/B. Add `--dialogue-ids` to find pair numbers and their outcomes in
`pair_outcomes`. With `--pair`, the result contains only that pair. By default
`turns[]` lists each recorded question once. Selecting a turn puts the
question, outcomes and both replies at the top level. Use `--turn final`
for the closing question. A missing reply can be null even when the study
counts a confirmed early exit as a miss. Read `outcomes` for the event
selected by `--metric`.

For a selected turn read `boxes.blackbox.text` and `boxes.graybox.text` in
Agreement, or `arms.a.text` and `arms.b.text` in A/B. Each reply
includes its own `run_key`, `text`, `sources` and seller metrics.
For a failed replay, check `issue` and the turn's `used_native_web`,
`native_urls` and `source_complete`. These describe the recorded native
search even when a replay has no reply. In A/B, `changed_urls: null`
means the report lacks a comparison for that turn. An empty list means no
changed passage was recorded.

## Find a hypothesis in a scenario funnel

**Final recommendation.** For a manual study, compare assigned scenarios. Copy a `select_a` or `select_b` from the findings into `ASSIGNED`. The same ID goes in `compare --a` or `replies --path`.

```sh
brao report patterns "$REPORT" --view events --scope branches --metric recommended --turn final
brao report replies "$REPORT" --path "$ASSIGNED" --turn final --metric recommended --outcome no --limit 5
brao report answer "$REPORT" "$RUN_KEY"
```

Take `RUN_KEY` from `items[].reply.run_key`. The original question and answer show whether the seller was absent, considered and passed over, or actively rejected. A few replies can suggest a reason. To report how often it appeared, count it across a defined set of independent dialogues. Read `interval_scope` beside each interval. Autodiscovery reports intervals for individual pairs, and the scenario comparison can report a wider, study-wide interval. [Grouping, filters and intervals](scenarios.md#autodiscovery)

### Evaluate a finding

**Investigate an Autodiscovery finding.** In a named-scenario funnel, start with the seller’s
metric and answer stage. For example, run `brao report patterns "$REPORT" --view events --scope branches --turn final --metric hits@1 --dialogue-ids`
for first place on the final answer. For factual accuracy, use `--view verifications` and compare
the same rule at the same reply stage. Follow the finding’s `select_a` and `select_b` into
`report compare` for the same metric and turn or `report verification` for the same rule and stage.
Use the run keys in the finding’s evidence to read the buyer’s question and the assistant’s reply on each side.

**State what the evidence supports for each conclusion.** Give counts for each side, unknowns,
and the confidence level and interval for the difference in percentage points. Read `interval_scope`
to say whether the interval covers one comparison or the funnel’s comparisons together.
Count independent dialogue starts. If there are no comparable observations, say what was unmeasured.
If the interval includes zero, say the direction is inconclusive. If it lies on one side of zero,
say which direction it supports and whether the range is precise enough for the seller’s decision.
A finding selected by scanning scenarios is exploratory even when its interval excludes zero.
To confirm it, specify the metric, turn and scenarios before collecting fresh independent starts.

For example, with one dialogue per scenario, brao can report Hits@1 of 1/1 versus 0/1
and a 90% Autodiscovery interval of −95 to +100 percentage points for A minus B.
Tell the seller that the product ranked first in the one dialogue assigned to A and that
either scenario could lead over repeated runs. [Autodiscovery queries, evidence and interval scope](scenarios.md#autodiscovery)

For an edit aimed at final Recommended, inspect losses after the relevant question.
Use `brao report replies "$REPORT" --turn final --metric recommended --outcome no --verified RULE_A=match --verified RULE_B=match`
to find replies where both facts were correct. Compare `total` with
`total_before_verified`. Read what still concerned the buyer.
[From a finding to a page hypothesis](focused-studies.md#one-hypothesis-across-pages)

### Unresolved entities

```sh
brao report unresolved "$REPORT" > unresolved.json
brao report answer "$REPORT" "$RUN_KEY"
```

The first command exports every recorded unresolved row, including products
outside the registry, across all answers. It reads the saved results without
contacting a provider or consulting today's registry. Each reply counts once
by `run_key`, even when it also supplies the final answer. `total` counts rows and `by_reason` groups them by primary reason.
Use `--offset` and `--limit` to page through `items` without changing the totals.
Pass `next_offset` as the next offset until it is null. `fallback_matches`
counts uniquely resolved product rows matched with missing attributes, across
all audited replies. A separate rank issue can still put a matched row in `items`.

When a saved reply needs another extraction, `retry_issues` lists disputes
recorded during those attempts. It has its own `total`, `by_reason`, `items`
and `next_offset` using the same pagination flags. Each row links the original
`run_key` to a `retry_run_key` and `attempt`. Check `origin` for the first
disputed extraction (`original`) or a later attempt (`retry`). For example, an extractor may
first give one product two conflicting roles, then resolve the conflict on
another attempt. The earlier rows remain in `retry_issues.items`. Use only the
top-level `items` for current unresolved rows. The lists may overlap.
`retry_issues.unavailable_attempts` counts records whose saved evidence could
not be loaded. Older reports may have no retry history.

Check `replies_with_entity_evidence` and `replies_without_entity_evidence`
against `replies`. Older exports, alias-only studies and replies without a saved
extraction can have no evidence. Zero rows in that case tells you nothing about
the quality of the extraction.

Each item gives the run key, available dialogue or graph coordinates, turn,
proposed `name`, `attributes`, `role`, `rank`, passage `source`, `quote`,
`reason` and `candidate_ids`. A null quote means no valid passage was recorded.
For `no_match`, check whether a spelling or a product is missing. For
`ambiguous_match`, compare the listed IDs with the full reply. For
`missing_attributes`, check whether the reply identified the missing field.
An additional `rank_issue` can affect Hits@k even if the product is known.

Read `mention_evidence.entities` from `report answer` for all proposed and
accepted rows. For `report replies`, start with `items[].reply` in a named
scenario and `items[]` in enumeration. HTML shows **Entity evidence** for
each reply. `match_method` is `all_fields` or `fallback` when a lookup was
attempted. `match_fields` lists the fields used. HTML marks fallback rows.
A unique ID means the proposed fields match one registry entry.
Check the model's interpretation against the full reply, including successful
matches. Read the saved seller metrics for the scored outcome.

**Factual accuracy.** Scan for wrong statements shared across scenarios, then inspect one rule. Use the full rule ID from `overview`. A rule assigned to a single scenario is accessible through `verification` even when it produces no pair in Autodiscovery.

```sh
brao report patterns "$REPORT" --view verifications --scope branches --read final_answer --status mismatch
brao report verification "$REPORT" --a "$ASSIGNED" --rule "$RULE_ID" --read final_answer --limit 5
```

Open a key from `evidence.items[].run_key`. Add `--status mismatch`, `--status ambiguous` or `--status not_stated` to inspect one grade. For a module at one stage, report correct statements out of comparable statements (`match / (match + mismatch)`) for accuracy, and `match / assigned starts for the check` for the chance of receiving an explicit correct answer. If no statement was comparable, accuracy is unmeasured.

To count and open lost recommendations where **both checks passed on the same reply**, copy two full field or rule IDs from `overview.verification_rules`.

```sh
brao report replies "$REPORT" --path "$ASSIGNED" --turn final --metric recommended --outcome no \
  --verified "$RULE_A=match" --verified "$RULE_B=match" --limit 5
```

`total_before_verified` counts all starts meeting the path, turn and other reply filters, including those with no grade for the requested rules. `total` counts the starts whose selected reply has every requested grade. Both counts cover the full selection regardless of pagination. Open an example with `items[].reply.run_key`. A grade recorded only on an earlier reply belongs to that earlier turn. If the last product reply also serves as the final answer, it counts once.

Use this filter on named-scenario, survey or provider-specific control funnels with saved verification rules. A short rule name works when it identifies a single field. For grades without an associated reply, such as a module the buyer never reached, use `report verification`. [Verification grades](verification.md#interpret-the-block-under-final-answer)

For a page edit, inspect the candidate URL in the original reply's web evidence and check what the provider reports about access. A listing among search sources identifies a candidate page. Before projecting an A/B result onto the native provider, check graybox agreement for that buyer scenario and inspect which page fragments reached the assistant. Count every assigned pair for the overall effect. Page A/B currently measures recommendations. Using factual accuracy as its endpoint requires separate grading of the two arms against the same frozen rule. [Web events by provider](#web-events-by-provider-and-box) · [Page experiments](focused-studies.md#what-page-change-is-worth-testing)

## Which closing question did buyers ask?

On a named-scenario, survey or provider-specific control funnel, start with the counts for a whole branch.

```sh
brao report closing "$REPORT" --path "$ASSIGNED"
brao report closing "$REPORT" --path "$ASSIGNED" --details --limit 3
brao report closing "$REPORT" --path "$ASSIGNED" --kind "$CLOSING_MODULE" --limit 3
```

In `summary`, read `assigned_module`, `asked_module`, `status`, and `starts / assigned_starts`. The two `*_selection` fields give each module's YAML type. Each start appears once. The denominator is all starts with that assigned module in the selected branch. A fallback is counted under the open module actually asked. A recorded question can have a failed provider reply. `selection_starts` covers the entire branch. Survey assignments resolve the closing during the dialogue (`assignment_basis: survey_draw`). A selection spanning manual and survey starts has basis `mixed`. A null module means there was no recorded module at that stage.

Use the actual module ID with `--kind`, or choose a technical status. `@stop` is a recorded end without a closing question, including an unmet comparison with a stop fallback. `@skipped` means the dialogue ended before its assigned closing was asked. `@unknown` means the saved evidence cannot establish which question was asked. These strings are CLI filters. Use `--details` for unfiltered receipts or `--dialogue ID` for one. For a question that received an answer, open `question_run_key` with `report answer`. Filters and pagination preserve the denominator of the summary.

In the `alternatives` condition of a saved closing, `observed` contains the
eligible pool before the draw. `field_checks` gives each product, the field
tested, its value in `group` and an exclusion reason when it failed.
`company_fields` records the reference values. `excluded` shows rejected entries.
In named scenarios, inspect `items[].ending.conditions` with `--details`. In
Enumerate, inspect `dialogues.items[].saved_checks`. Check the options and
wording in **Recorded comparison conditions** in the HTML final answer.
Named scenarios use **Closing conditions**. For enumeration, `--kind` filters
the observed outcome. A conditional question that was skipped can have
`observed: skipped` and `recorded_kind: stop` when the dialogue ended there.
For the alternatives condition, `met` records whether the verified candidates
meet the minimum. `pool_complete` records whether all preceding rival lists
were available in full. `incomplete_turns` names the affected one-based answers.
With a partial list, `met: true` still allows a comparison. Check which products
actually entered the question. Older reports may lack these fields.
When comparing scenarios, check how often the buyer switched to the open fallback
and whether the extra question changed the eligible pool.

## Check a product claim

For enumerated orders the HTML shows the metric, counts and saved replies. Use the CLI for grades and supporting quotes. The command `brao report verification "$REPORT" --a "$OPENING" --b @other --rule "$RULE_ID"` compares the selected opening with the other openings. Use `report paths` for order prefixes and `report overview` for `verification_rules`. A [record](verification.md#check-one-fact-in-context) uses one ID for the entire assertion. In an answer receipt, inspect `claims[].fields` for the individual quotes and `normalization[].selection` for the context used to grade it.

For named scenarios and surveys, `brao report verification "$REPORT" --a "$PATH_A" --b "$PATH_B" --confidence 90` reads **Final answer → Verification** for the selected branches. Omit `--b` for one branch. A module check has an A−B difference when both branches checked the same case at the same stage. For factual rules scheduled at `each_turn`, read `claims_of_known` and `correct_of_comparable` in each branch. For `sources` with `scope: [linked]`, `cited_of_known` counts replies with an expected link out of comparable replies. Filter by `--rule pricing_docs_cited --read final_answer --status match` to see the actual URLs in `matched_urls`. Use `--rule "$RULE_ID" --read final_answer --status mismatch` to open grades, quotes and their saved answer keys. [Evidence queries and denominators](verification.md)

## Follow one question across steps

Use a module ID from the study, for example `guest_laptop`, in a scenario or
Enumerate funnel. A fresh collection is unnecessary for saved IDs.

```sh
brao report compare "$REPORT" --module guest_laptop --metric searched
brao report compare "$REPORT" --module guest_laptop --metric source --a certification,guest_laptop --b guest_laptop,certification --dialogue-ids
```

In the second command the selectors are two independent orders. For named scenarios
use `scenario:NAME`.
Omit `--turn` because the query finds the position on each side. With no selectors
it compares each earlier position with each later one. A single position produces
one column. With only `--a`, the same rule applies within that selection.
When both selectors are present each position in A is compared with
each position in B. Inspect `turns[].a.turn`, `buyer_questions` and the corresponding
fields in B before interpreting `difference_pp`. A combined message contributes one
reply even if it contains multiple modules. Add `--dialogue-ids` to trace the
observations behind each column.

To find the IDs, use `report overview`. Enumerate lists `module_ids`. Scenario studies list
`module_groups` and `module_selections`. Enumeration lists fallback IDs separately
in `fallback_modules`. Use `replies --where 'turn=final,question=open_choice'`
to select only the dialogues where that fallback was asked. A generated comparison
without a module ID can still be selected by its closing kind.

In a new funnel, `report replies` gives the ordered IDs in `items[].modules`
for enumeration and `items[].reply.modules` for scenario studies. For example,
`"modules": ["opening", "guest_laptop"]` means that
both modules were asked together. A separate `open_choice` question has
`"modules": ["open_choice"]`. Use the IDs saved in the report, including the
actual fallback on a conditional closing. Inspect the question text alongside
the IDs when comparing orders.

Enumerate groups use assigned orders. Compare `assigned` with `answered`.
In an adaptive enumeration a skipped intermediate step can
be followed by an answered step. Read the final result from `--turn final`
and use `replies --where` to count only actual replies to a module.
Scenario groups use the question actually asked,
including fallbacks. Check `starts` against `selected_starts` for branches where the
buyer could skip the question. A routed subset may have no interval. All these
comparisons are exploratory. Use `report primary` for a planned comparison.

### Measure a later outcome in the same dialogues

```sh
brao report replies "$REPORT" --where 'turn=2,question=guest_laptop,source=true' --turn final --metric recommended
brao report replies "$REPORT" --where 'turn=2,question=guest_laptop,searched=true,source=false' --turn final --metric recommended
brao report replies "$REPORT" --where 'turn=2,question=guest_laptop,searched=false' --turn final --metric recommended
brao report replies "$REPORT" --where 'turn=1,mentioned=true' --where 'question=guest_laptop,source=true' --turn final --metric recommended --outcome no --limit 5
```

Each `--where` takes a numbered `turn`, `turn=final`, a `question` ID, or both.
Use event keys from `overview` such as `recommended`, `mentioned`, a configured
`hits@3`, `searched`, `source`, `requested`, `returned`, `external_mention`, `external_link` or `linked`. Use `true`,
`false` or `unknown`. The aliases `yes` and `no` also work. A missing reply cannot
satisfy a negative event filter. With only a question ID, look at any step.
Within a clause all conditions must match one reply. Every clause must match
within one dialogue.

The outer `--turn` defaults to `final`. A filter on an earlier reply leaves the
target answer unchanged. Read `summary.total`, `summary.hits`, `summary.misses` and `summary.unknown` for
the whole filtered group. `rate_pct` gives the range if unknowns go either way.
It does not capture sampling uncertainty. The top-level `total`
reflects any `--outcome` filter and `items` contains one page of examples.
`summary.unit` is `dialogue` for scenario and Enumerate reports.
These queries describe associations in recorded replies. Source exposure can
follow an earlier preference for the seller.

## Count URL events

`brao report sources` reads one saved report offline. It recognizes named scenarios,
surveys, Enumerate orders and graybox Agreement or A/B. Check `report overview` first.
For question graphs or archived Agreement reports without graybox, find a group
in `overview.groups` and follow the [question graph instructions](#inspecting-a-question-graph).

Start with a distinctive path fragment to discover locale, hostname and query
variants. Copy the full `url` from the result before requesting a single page.
`sources` returns all matching URLs in one response. Narrow with `--search` or `--url`
instead of paginating.

```sh
brao report sources "$REPORT"
brao report sources "$REPORT" --scenario pilot_shortlist --scenario complete_setup --by-scenario
brao report sources "$REPORT" --path certification,kit_cost --search certified-hardware-android
brao report sources "$REPORT" --url "$PAGE_URL" --turn final
```

- Repeat `--scenario` for a union of assigned IDs. Selecting the same ID twice has no extra effect.
  For Enumerate, each full comma-separated order is an assignment. A simultaneous
  `--path` filter must intersect the selected assignments.
- `--path` filters the assigned order by prefix in Enumerate, including paired studies
  based on those orders. For named and survey scenarios use the sequence of observed
  modules. A merged opening can match its topic. Native scenario reports also accept
  an existing selection ID from `report paths`.
- `--url` uses the same HTTP(S) page identity as citation checks. The scheme and host
  are case-insensitive. Default ports, fragments and `utm_*` parameters are removed.
  Path case, trailing slashes and other query parameters matter. A domain-only search
  can match the URL you specify without creating a fictitious landing page in the
  unfiltered list. `--search` matches a case-insensitive literal substring of the
  normalized URL, including its path and query string. A domain query can
  match a page recorded elsewhere in the report. Only events in the selected
  replies contribute to the counts. An explicit subdomain or port narrows the match.
- `--turn 1` selects the first answer. A numbered closing answer has its own number.
  `--turn final` selects the recorded decision, which can reuse an earlier answer.
  A filtered `total` covers only the selected turn. For paired reports, use
  `--turn final` across `sources`, `compare` and `answer` to align dedicated closings.
  The latter two commands reserve numbered turns for ordinary questions.
- `--by-scenario` adds `by_scenario[ID]` with a separate count and URL list. Inspect
  the assigned dialogue or pair count when comparing scenarios of different sizes.
  `dialogues` and `pairs` count assignments even with `--turn`. Check how many
  reached that question before presenting a rate.

| Event | Evidence for this URL in one reply |
|---|---|
| `query` | A search query contained this page URL or explicitly named its domain. A bare `site:example.com` can match several recorded URLs, including subdomains. A full page URL matches only that page. |
| `source` | The provider included this URL among its reported search sources. |
| `requested` | The assistant asked to open, find text on or fetch this URL. A denied read still counts. |
| `returned` | The provider confirmed page retrieval, or a graybox reply received a nonempty passage. A redirect can have different requested and returned URLs. |
| `external_link` | The saved text of a different page contained a link to this URL. A company name alone does not identify a destination. |
| `linked` | The assistant cited or linked this URL in the reply. |

Each event counts at most once per reply and normalized URL. `total` sums the
numbered replies. `turns.final` is another view of the decision and never adds to
that sum. Multiple events can occur on one reply. The assistant can request
a page directly. Subtracting `requested` from `source` cannot tell you how many
search results the assistant ignored. An event value of `0` means no hits in the measurable replies. `null` means
there were no measurable replies for that event. If only some replies are missing,
`unknown` gives the missing count for each affected event. A recorded hit still
counts when the rest of the trace is incomplete. An absent URL row alone cannot
establish that a page was never shown. Some older traces establish a positive
seller event without preserving evidence of completeness for other URLs. Treat
those other URLs as unknown unless the saved trace establishes the outcome.

Read `urls[].total` and `urls[].turns` for Scenarios (`collection` is `scenarios`
or `enumerate`). Agreement puts those fields under `native` and `graybox`, and A/B
uses `a` and `b`. For `report compare --pair` the corresponding keys are
`boxes.blackbox`, `boxes.graybox`, `arms.a` and `arms.b`. These are raw event counts.
Equal weighting in a paired outcome comparison does not change the counts.
`sources` does not provide confidence intervals, run keys or a join between a
particular URL and a later recommendation. For seller-level events use
[`replies --where`](#follow-one-question-across-steps).

**Check the source of the evidence.** With OpenAI graybox, `source_selection: replayed`
means the queries and search sources come from the original native turn. The assistant
cannot request a page independently in replay, so `requested` is null.
In action replay, search snippets contribute neither a returned page nor
links discovered on a page. An address found only in `results` can appear in
the URL inventory. The `source` count still follows the search source list.
A returned passage establishes exposure to that passage only. The native OpenAI adapter records
opening requests without a retrieval receipt. With Claude graybox, `independent`
means each side can search and request pages separately. A `returned` event can
mean Python received the text for filtering. Check the
[page caller and program result](focused-studies.md#claude-graybox-with-native-search)
before attributing any passage to Claude's context. External links can be measured
in recorded Claude text fetches and the passages delivered by graybox. An uninspected
document, such as a PDF without saved text, leaves link coverage incomplete.
Some archives saved only a combined list of searched and opened pages. In those
archives `source` and `requested` can be unavailable even for a listed URL.
[OpenAI search sources](https://developers.openai.com/api/docs/guides/tools-web-search/) · [Claude web fetch results](https://platform.claude.com/docs/en/agents-and-tools/tool-use/web-fetch-tool)

### Trace one page across buyer questions

In the [Smartsheet example](../../../examples/smartsheet/README.md), the buyer
asks about row limits on turn 3 and makes a final choice on turn 4. In a checkout,
trace the same help article across those two replies.

```sh
REPORT=examples/smartsheet/reports/funnel
PAGE_URL=https://help.smartsheet.com/articles/2483463-large-scale-solutions-smartsheet
brao report sources "$REPORT" --search 2483463
brao report sources "$REPORT" --url "$PAGE_URL" --by-scenario
brao report sources "$REPORT" --url "$PAGE_URL" --scenario tracker_40k --turn 3
brao report sources "$REPORT" --url "$PAGE_URL" --scenario tracker_40k --turn final
```

The first command finds URLs for the article including its older path. The
second groups the exact URL by scenario. The last two select one turn at a time
in `urls[0].total`. Each row below covers 140 replies in `tracker_40k`.

| Reply | In search sources | Requested | Returned | Linked in reply |
|---|---:|---:|---:|---:|
| Row limits, turn 3 | 104 | 58 | 58 | 110 |
| Final choice, turn 4 | 1 | 0 | 0 | 87 |

A reply can cite an earlier source without fetching it again. Inspect the
preceding turns before attributing a recommendation to a new page read.
For a single dialogue, use `brao report answer "$REPORT" --dialogue 0 --turn 3`
and repeat with `--turn final`. Supply the returned `run_key` alone for full evidence.

## Compare page text in Agreement

`brao report extractor REPORT` reads a saved graybox Agreement folder or JSON offline. It makes no fetches or model calls. The query requires paired native and graybox data. Use `report sources` for navigation in any study, including A/B.

```bash
brao report extractor "$REPORT"
brao report extractor "$REPORT" --scenario pilot_shortlist --scenario complete_setup --by-scenario
brao report extractor "$REPORT" --scenario certification,kit_cost --turn 2
brao report extractor "$REPORT" --url "$PAGE_URL" --turn final
```

| Option | Selection |
|---|---|
| `--scenario ID` | Assigned scenario or a complete comma-separated Enumerate order. Repeat for a union. |
| `--turn N` or `--turn final` | One-based reply number or the recorded final answer. Without this option, each reply contributes once. |
| `--url URL` | Exact normalized HTTP(S) page URL. |
| `--by-scenario` | Add `by_scenario` with the same summaries per selected assignment. |

With no filters, `pairs` counts the assigned pairs, `summary` covers all page reads and `urls` groups the results by page. A pair can contribute several reads or none. Each comparable read has equal weight regardless of page length, scenario weighting or the number of times a URL occurs elsewhere. A URL read nine times contributes nine observations. The summary is computed directly from the reads. Do not average the URL rows.

OpenAI matches the pair, turn, action index, result index and normalized URL for `open_page` and `find_in_page`. Search snippets are fixed. An unchanged copy of a native result is excluded as `replayed_native`. Supply `--original-page URL=FILE` when collecting Agreement to evaluate independent extraction. Claude matches successive successful Web Fetch and graybox reads of the same URL within a pair and turn. A blocked request cannot consume a later successful read. Different navigation, missing text, unsupported content and missing archives can all reduce coverage. Check `unavailable` before interpreting a score. Earlier reports may lack the necessary evidence. Rebuilding the report from retained local data can restore some observations.

Keep the original study ledger and blobs available when building Agreement. Claude's Web Fetch text lives in the saved provider response. A native report copied into a different study directory can supply URLs while the corresponding text is unavailable. Once the scores have been computed, the Agreement JSON is enough to query them.

Read `summary.extracted` for scores on the full text and `summary.delivered` for scores on the returned passage. Check `delivered_to` separately. Claude may pass a page to Python and see only its program output. Use [`report verification` with a `filtered` rule](verification.md#check-a-fact-through-the-page-pipeline) to check a claim in a saved program output and check the supporting URLs.

| Field | How to interpret it |
|---|---|
| `comparable` | Count of reads with a native reference and the corresponding independently produced text at this stage. |
| `exact_match`, `length_ratio` | Share identical after Unicode NFKC and whitespace normalization, and mean ratio of normalized character counts (graybox divided by native). Case matters for equality. |
| `rouge_1`, `rouge_2`, `rouge_l` | Overlap of word counts, consecutive word-pair counts and longest common word subsequence. Words are case-folded Unicode letters and digits. [ROUGE](https://aclanthology.org/W04-1013/) |
| `links`, `numbers` | Overlap of distinct normalized HTTP(S) destinations and distinct decimal values in prose. Numbers in URLs are excluded. Numeric overlap cannot establish a unit, plan or price. |
| `verification` | Per [factual rule](verification.md#check-a-fact-through-the-page-pipeline), the number of native matches, comparable grades, preserved matches and their ratio. Requires `native` and the evaluated stage on that rule. Unknown and ambiguous grades stay separate. |

For the overlap metrics, precision measures how much graybox text also appears in the native reference. Recall measures how much of that reference survived. Each precision, recall and F1 is the arithmetic mean of the corresponding per-read scores. `n` gives their individual denominators. Undefined scores are `null` and excluded from means. A long document can have high recall and low precision against a short reference. If recall falls between stages, check the exact fact and the matched reads before blaming the context limit. Text overlap alone cannot establish that the assistant used a fact.

## Web events by provider and box

Look for `external_mention` and `external_link` in the saved web metrics.
Use `brao report answer` to inspect `web.third_party_pages` in named scenarios
or `web_evidence.third_party_pages` in Enumerate. A search result or a link
in the final answer alone is insufficient to establish third-party exposure.


This table lists the events brao can report for each answering provider. A checkmark
means the adapter can record the event when the corresponding tool and evidence are
available. A dash means the provider does not expose enough evidence for that metric.

| Web event (`--metric`) | OpenAI BB (`openai`) | Claude BB (`anthropic`) |
|---|:---:|:---:|
| `searched` · A web search was attempted | ✓ | ✓ |
| `query` · A search query named the company | ✓ | ✓ |
| `source` · The company site appeared among search sources | ✓ | ✓ |
| `requested` · A company page was requested | ✓ | ✓ |
| `returned` · A company page was returned | — | ✓ |
| `linked` · The answer cited or linked a company URL | ✓ | ✓ |
| `external_mention` · A third-party passage names the registered company or product | ✓ | ✓ |
| `external_link` · A third-party passage links to a registered company or product URL | ✓ | ✓ |

These last two events use Claude web fetch text or OpenAI text results attributed to
the same URL in a completed `open_page` or `find_in_page` action. Each reply counts
at most once per event. They exclude search snippets, the answer itself and pages
on the seller's registered domains (including subdomains and hosts of URL patterns).
Use unambiguous whole-name aliases for mentions. A bare URL alone can count as a link.
Destinations follow the same registry matching rules as `source`.
The URL-level `report sources` counts links from any other page, including first-party pages.
Inspect `third_party_pages[].url`, `.mention` and `.links` for attribution.
An observed hit survives a partial trace. Missing text such as an opaque PDF leaves
absence unknown. A complete trace with no third-party reads counts as no event.
A negative applies only to recorded passages. It says nothing about the rest of the site.

The `source` event means the provider reported the URL among its search sources.
OpenAI can report an attempt to open a page (`requested`). For Claude, `returned`
means the provider reported a successful retrieval. For native search, the seller's `linked` metric
uses provider-reported links. URL-level `sources` also counts literal links
preserved in reply text. Check `web_evidence.answer_links[].basis` for `reply_text`
when these disagree.

For a saved report, run `brao report overview "$REPORT"`. Named-scenario, survey
and independent-order funnels list the supported keys in `web_metrics`. A question
graph lists them separately in `groups[].web_metrics`. At the individual reply, `true` means the event was observed,
`false` means there was enough evidence to establish its absence, and `null` means
the evidence was insufficient. Read the reply with `brao report answer "$REPORT" "$RUN_KEY"`
to inspect the query, URL or citation behind a hit.

### Model history across buyer questions

Each assistant receives the prior exchanges in its own dialogue and branch. Native search carries Claude search and fetch blocks or OpenAI Responses items forward. Graybox retains the passages actually supplied to that arm. The adaptive buyer and graders see the visible transcript. A source retained in history does not count as a new search or page read.

Native OpenAI studies also save the [web results for each action](#openai-web-results)
when the provider returns them. Inspect the snippets before inferring what evidence was available.
The extra results stay out of subsequent questions. Check the third-party text in
`report.json` before sharing a report.

Keep the private study database and blobs together when resuming. A report folder alone is enough for inspection. Prior tool results can increase billable input. Check actual costs after the first complete dialogue.

When an assistant retracts an earlier factual claim or says it could not verify a source, inspect the previous turn's search and page receipts. The omission could reflect a retrieval failure or missing conversation context. Check these before proposing a page edit.

## Who first named the company?

On an enumerated order funnel, select the buyer path and turn
of interest. This example returns replies with a recorded company mention at the second
question. Use `--turn final` to inspect the effective final decision.

```sh
brao report replies "$REPORT" --path "$PATH_A" --turn 2 --metric mentioned --outcome yes
```

| `first_mention` | `company_named_by_buyer` | What the seller can say |
|---|---|---|
| `true` | `false` | The assistant first mentioned the company on its own at this reply. |
| `true` | `true` | The assistant first mentioned the company after the buyer had named it. |
| `false` | either | The company appeared earlier in the dialogue and is mentioned again here. |

The buyer field includes all buyer messages through the question that elicited the reply.
Naming the company or a registered alias in the opening question counts from turn 1.
A later named comparison counts from the turn the buyer actually asked it. When the
buyer accepted an earlier answer as final, both fields describe that answer at `source_turn`. Its `run_key`
identifies the same reply at both positions. Count it once when reporting first appearances.

A `null` means the corresponding fact is unknown. A turn with no source reply has
`null` in both fields. An unclassified earlier reply can leave `first_mention` unknown
even when the current mention is clear. In `brao enumerate`, `first_mention` uses the
labels from the original collection. A later recovery can supply a label in the
supplementary results while the original still shows `null`.

For a seller handoff, a short form is “On [provider], [company] first appeared at
[buyer question], before the buyer named it. On [path], the final decision recommended
it in [hits] of [scheduled] repeats, with [unknown] unresolved. The [level]% interval
is [limits].” Link the matching buyer question and provider reply, give actual
spend from the checkpoint and identify the collection if the project has several.

## Comparing independent dialogue orders

An `order_funnel` contains independent starts assigned to full orders. Set `REPORT` to the order stage directory or its `report.json`. Discover the requirement IDs and available next
questions with `paths`. Prefixes list IDs in buyer-message order. For a grouped
message use the question ID returned by the command.

```sh
# Use the requirement IDs returned by paths. These examples use Resend's three requirements.
brao report overview "$REPORT"
brao report paths "$REPORT"
brao report paths "$REPORT" --path support_delivery_lookup
brao report compare "$REPORT" --a support_delivery_lookup --b @other --metric recommended
brao report compare "$REPORT" --a support_delivery_lookup,editable_copy --b support_delivery_lookup,transactional_delivery --metric mentioned --turn 1 --confidence 95
```

`@other` selects the other openings. Quote `'*'` for all assigned orders. Each turn
returns the exact `path` selector for drilling into that column, including complements
such as `@other:support_delivery_lookup`. An identical opening question pools the independent starts into one `shared`
sample with a null difference until their wording diverges. At distinct histories the difference is A minus B in percentage
points. Both the observed range allowing missing outcomes and the simultaneous confidence
interval are returned. Rates weight each reviewed full order equally. The overview names
the last complete checkpoint and counts the partial starts outside it.

**Web evidence.** The keys in `overview.web_metrics` work with `compare`, `patterns`,
`replies` and `plan-more`. A hit for `source` or `returned` identifies a URL matched
to the seller's registry entry. Use [`report sources`](#count-url-events) for
specific pages, including third-party sites.
[Web events by provider and box](#web-events-by-provider-and-box)

```sh
brao report compare "$REPORT" --a support_delivery_lookup --b @other --metric source --turn final
brao report replies "$REPORT" --path support_delivery_lookup --metric source --outcome unknown
```

Counts show observed, known and unknown outcomes. Order rates use all assigned
dialogues, with bounds for missing evidence. With zero known observations the web
rate is null. Autodiscovery needs a known observation on each side. Web-event
intervals are simultaneous across the available web events, orders and turns,
with a separate error allowance from mentions and recommendations.

At the final turn, `final_decision.closings` gives the observed closing types, their
counts per assigned start and A minus B in percentage points. Each configured
`final_decision.hits_at` entry (for example `hits@3`) gives the count, assigned
starts, unknowns, possible rate and selected confidence interval on each side.
The interval allows a missing outcome or recommendation rank to take either value.
In enumeration, a zero-count row represents a question the plan allowed. A fixed
comparison does not generate an open question. A decision alone does not generate a
competitor comparison. Skipped and unknown rows reflect actual records. The interval
calculation still accounts for all four possible status codes. The rank intervals cover the
configured cutoffs across orders and answers. Each order is weighted by its share
of assigned starts. Overlapping order weights cancel in a difference.

For named scenarios or survey reports, read `final_ranks_and_closings.hits_at`. Across both
designs, `--metric hits@3` selects the same event for `compare`, `patterns` and
`replies`. Individual replies show an exact position when known or the supported range when available.

**Read the evidence.** Expand a continuation using its returned turn, path and question.
Starting at 1, `--turn` selects a buyer answer. `final` selects the study endpoint.
`dialogue_id` is the zero-based saved start ID. `source_turn` identifies the actual
reply, including an earlier substantive answer used at the endpoint.
At the final decision, `answered` counts actual closing replies and
`from_previous_reply` counts dialogues where the preceding answer was used, including stops when the comparison condition failed.
Both contribute one outcome per assigned start. Use `answered_at_turn` on an individual
receipt and `asked_question` in the observed closing record to trace the difference.

```sh
brao report replies "$REPORT" --path @other:support_delivery_lookup --turn final --question open --metric recommended --outcome yes --limit 3
brao report replies "$REPORT" --path support_delivery_lookup --turn final --rank 1
brao report answer "$REPORT" "$RUN_KEY"
brao report closing "$REPORT" --dialogue 0
brao report closing "$REPORT" --preview mentioned --dialogue 0
brao report transitions "$REPORT" --dialogue 0 --turn 2
```

For independent orders, `transitions --turn 2` shows how the buyer evaluated the
possible next questions **after** answer 2. Open the parent run with `report answer`.
Where recorded, `sample` distinguishes a complete block, partial collection and
supplementary recovery. Additional decisions are available under **Method & data**
in the order HTML. The main rate continues to use the last complete block.

Take `RUN_KEY` from `replies`. Rows with an unknown outcome can be inspected using
`--outcome unknown`. `answer` returns the saved text, classification, rank and web
evidence when available. A portable report can omit the original text. Use the full
local report for quotations. A native checkpoint uses the neighboring `<stage>/report.json` for verbatim text.

`closing` shows the frozen rule and the observed comparison, open question, skipped
question or unknown closing. With `--preview mentioned` or `--preview recommended` it
shows which conditions held on earlier replies, the eligible rivals, proposed wording
and YAML. Counts use all starts in the selection. The saved recommendation belongs to
the question actually asked. When a saved snapshot includes only the original rule, its preview availability is reported in the query result.

**Autodiscovery and follow-up.** The HTML section corresponds to `brao report patterns`.
Selecting a finding's title opens the same pair and turn as `brao report compare`
with its `select_a` and `select_b`. By default every distinct path through
the selected answer is compared to every other path once, in saved order. This includes
zero-hit pairs. Later questions enter the comparison only after they occur. Each path
at the final decision is a complete requirement order. Use `--scope branches` for
pooled branch summaries. `turn_sample` gives the counts across all assigned starts.
Choose `absolute`, `descending`,
`ascending` or `negative`. The signed gap is the end of the observed range nearest zero.
`difference_pp.observed` allows each unknown reply to have either outcome.
`difference_pp.interval` also includes sampling uncertainty at the chosen confidence
level. An interval containing zero leaves the direction unresolved. The dialogue plan is a local specification.
Live collection needs a separately funded operation.

```sh
brao report patterns "$REPORT" --turn final --metric recommended --sort negative --dialogue-ids
brao report patterns "$REPORT" --turn 2 --scope pairs
brao report patterns "$REPORT" --turn final --scope branches
brao report plan-more "$REPORT" --a support_delivery_lookup --b @other --turn final --half-width-pp 5
```

## Inspecting a question graph

Use the stage folder written by `brao report funnel` or its `report.json`.
For a `question_graph`, choose the view in `overview.groups` for the provider and
experimental arm you want. Pass its number to `--group`. Node IDs apply within that
view. Use `paths --visited` for questions with answers or omit the flag to include
unvisited questions. [Box, arm and report group](../SKILL.md#study-and-report-terms)

```sh
brao report paths "$GRAPH" --group 0 --visited
brao report paths "$GRAPH" --group 0 --parent "$NODE"
brao report paths "$GRAPH" --group 0 --node "$NODE"
brao report transitions "$GRAPH" "$NODE" --group 0
brao report replies "$GRAPH" --group 0 --node "$NODE" --metric mentioned --outcome yes
brao report answer "$GRAPH" "$RUN_KEY"
```

A node carries its recorded visibility and web counts, intervals when available, ranks
and first mentions. Follow the parent run key from a transition to see the reply that led
to the next question. A graph with no transition log reports `recorded: false`.
In web evidence, a null signal means the event was unknown. Sources, page requests,
readable returns and answer links are distinct observations. The graph can include starts
from an unfinished block and supplementary recoveries. For an order contrast use its
checkpoint denominator.

## Follow-up plan export

`brao report plan-more` prints a JSON proposal for a follow-up to a saved funnel.
For example, this query on a Resend order report selects the difference
in final recommendation rates between one opening and all the others.

```sh
brao report plan-more "$REPORT" --a support_delivery_lookup --b @other --turn final --half-width-pp 5
```

```json
{
  "schema": "brao.funnel-query.v1",
  "status": "offline proposal",
  "study": "resend-email-three-requirements-main-v1",
  "source_starts": 132,
  "target": "difference",
  "paths": [["support_delivery_lookup"], {"other_openings_than": "support_delivery_lookup"}],
  "turn": "final",
  "metric": "recommended",
  "confidence": 90.0,
  "half_width_pp": 5.0,
  "requires_new_budget": true
}
```

To collect fresh
dialogues, use the [study YAML](study-yaml.md) with the relevant collection command
and authorized budget.

## Investigate an unknown recommendation

Use the study configuration that owns the ledger. Match the report’s provider and box.

For [contextual extraction](study-yaml.md#product-identity-and-conditional-recommendations)
check the quoted passage against the full reply. `invalid_source_passage` means
the extracted passage number was invalid. A valid number does not establish that
the model interpreted the passage correctly. In abbreviated lists check the
manufacturer, generation and any shared family name. For kits, check whether
the model chose the main product or included accessories in the identity.
Use [the unresolved export](#unresolved-entities) to inspect unmatched,
ambiguous and incomplete rows. Exact duplicate rows count once.
Check each ranked product in the answer, including rivals.
For example, the model may have expanded a short name in a comparison table into a
different product name. A duplicate rank or a gap leaves the ranking unresolved.
At the reply level, `ambiguous_referent` means the seller's identity or role
remains unresolved. Check `mention_evidence.entities` for the cause. The model
may have returned `unclear`, two rows for one product (`duplicate_product`),
or a spelling the registry cannot match (`no_match`). Read the quote and
the original reply before attributing uncertainty to the assistant.
Inspect `mention_issue`, `rank_issue` and `competitor_issue` separately. A `partial`
result can have `names: null` and a valid seller recommendation. A missing list
does not imply an empty shortlist. Use `rank_bounds` for possible positions.
For example, `[2, 3]` means Hits@1 is false, Hits@2 is unknown and Hits@3 is true.
These are bounds for one answer, independent of the confidence interval across dialogues.
If multiple runs match, specify the buyer mode or the exact saved stage ID.

To test the current contextual extractor on an individual saved answer, run
`brao answers reextract "$STUDY" --stage enumerate --mention-method contextual --run-key KEY --include-successful --dry-run`.
Repeat `--run-key` to include additional answers. Replace `--dry-run` with an approved
allowance via `--approve-usd "$EXTRACTION_USD"` to get the revision's actual results.
Read `mentioned`, `mention_evidence` and
`mention_issue` alongside `recommended` and `rank`. The original collection keeps its
frozen measurement protocol.

Compare revisions by `run_key` and check that the source answer hashes match.
Re-extraction keeps the saved buyer messages, including the competitors named
in the recorded closing. It cannot show which closing a new live run would choose.
Count answers with conflicting labels separately from answers with missing labels.
When importing a native report for Agreement, brao uses the recommendation rules
recorded with its active labels. Use a matching study or a separate ledger if a
local run already uses different rules. Older question graphs that omit the
rule version need the original study ledger or a new export from that ledger.

**Independent orders** (`brao enumerate`).

For an `enumerate` checkpoint, `unfinished_dialogues` lists each outstanding assignment,
its saved reply keys and failing steps. `--apply` can finish started dialogues inside
their original block. The number completed appears in `resumed_starts`. A status of
`provider_action_required` means the API account needs attention before retrying.
To start the remaining assignments and collect further blocks, resume the original
collection command. Recoveries of outcomes already recorded as unknown stay supplementary.

```sh
brao answers recover "$STUDY" --stage enumerate --provider openai --json
brao answers recover "$STUDY" --stage enumerate --provider openai --dialogue 24 --apply --approve-usd 1
```

The dialogue IDs are zero-based. Each diagnosis identifies the buyer reply, extraction
or routing step and shows which replies are already on disk. A successful recovery
links to the outcome by run key. The original checkpoint retains its original denominator
and missing outcomes. Use the supplementary receipts to describe the recovered sample.
A missing web trace or an ambiguous company mention has its own evidence status.

If an incomplete rival list blocked a Enumerate closing, look for
`competitor_retry: true` in the preview. The forecast includes re-extracting
the saved reply and asking the remaining question. A repair must preserve
the seller's role, any known shortlist and the seller's possible positions.
If you see `conflicting_competitor_repair`, inspect both extractions. Repeating
the command will reuse the saved result and leave the closing unresolved.

If a missing contextual mention blocked the final question, review the saved reply
and supply `--mention-review FILE` to the same recovery command. The JSON object
contains `study`, `stage`, `company`, `reviewer` and a `labels` array. Each entry
contains its original `run_key`, `answer_blob`, a resolved `role` (`absent`,
`mentioned`, `recommended` or `ruled_out`) and a short verbatim `quote`. brao
checks the answer hash, verbatim passage and consistency with the saved rank,
then replays the saved closing rule. For entity-based contextual extraction,
the named reviewer takes responsibility for identifying an abbreviated name.
Choose a passage that shows which product was meant and inspect the full answer.
An eligible dialogue resumes with its saved history and its original buyer mode.
The review and recovered outcomes are supplementary. On the reviewed reply,
an explicitly unclear seller row keeps its original role and records
`reviewed_issue`. Read the reviewed role from `mention_evidence.role`. The
unresolved export keeps disputed competitors and rank issues, and continues
to count fallback matches. If the seller funds an extension, `--budget-usd` sets the lifetime ceiling for that stage including
recovery. The study ceiling and the invocation's `--approve-usd` still apply.
