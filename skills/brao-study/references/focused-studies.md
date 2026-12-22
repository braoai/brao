# Focused studies

**Contents**

- [How does visibility vary across reviewed orders?](#how-does-visibility-vary-across-reviewed-orders)
  - [When an assigned question is skipped](#when-an-assigned-question-is-skipped)
- [Could wording or grouping matter?](#could-wording-or-grouping-matter)
- [Plan the sample size for one event](#plan-the-sample-size-for-one-event)
- [Check graybox agreement](#check-graybox-agreement)
  - [Build Agreement from a completed A/B test](#build-agreement-from-a-completed-ab-test)
  - [Select a scenario pool](#select-a-scenario-pool)
  - [Agreement and A/B workers](#agreement-and-ab-workers)
  - [Read a search agreement report](#read-a-search-agreement-report)
  - [Choose a goal for one matched scenario](#choose-a-goal-for-one-matched-scenario)
  - [Plan a fixed effect from a paired pilot](#plan-a-fixed-effect-from-a-paired-pilot)
  - [Inspect a graybox document](#inspect-a-graybox-document)
  - [Claude graybox with native search](#claude-graybox-with-native-search)
  - [Replay a ChatGPT dialogue with native sources](#replay-a-chatgpt-dialogue-with-native-sources)
- [What page change is worth testing?](#what-page-change-is-worth-testing)
  - [Sensitivity to simulation bias](#sensitivity-to-simulation-bias)
  - [One hypothesis across pages](#one-hypothesis-across-pages)
- [Edit exposure](#edit-exposure)

Use these paths when they answer a specific seller question. Set `STUDY` to the buyer
study. Substitute the provider, reviewed scenario IDs and the seller's budget in the
examples. Preview the exact selection before collection. For a live run replace
`--dry-run` with `--approve-usd` and the approved invocation allowance.

## How does visibility vary across reviewed orders?

Use `brao enumerate` for a fresh independent conversation assigned to
each complete order. Use `brao report patterns` to compare full orders or groups
that start with the same question. The replies to that question are independent.
List the permuted questions in [`enumerate.modules`](study-yaml.md#optional-enumeration).
Common steps in `enumerate.shared` stay at the start or end. Separate shared steps
are automatic once reached. `--buyer-mode scripted` asks all
assigned questions directly. `--buyer-mode adaptive` evaluates suitability. The command
line overrides `buyer_mode` in YAML, which defaults to `adaptive`.

```sh
brao enumerate "$STUDY" --repeats 4 --dry-run
brao report funnel "$STUDY" --stage enumerate
```

### When an assigned question is skipped

With `brao enumerate --buyer-mode adaptive`, each start keeps its assigned order. If
a requirement is unsuitable, the buyer continues to the next scheduled step.
A separate shared closing is still asked. Another order gets its own fresh start.

| What the buyer or runner recorded | How **Final decision · Recommended** counts that start |
|---|---|
| An answer to the closing question | One if the company was recommended at any position, zero if the valid answer omitted or ruled it out. |
| The buyer explicitly accepted the preceding reply as answering the open closing question | Under the default `recommendation_endpoint: last_substantive`, use the recommendation in that reply. `explicit_final` counts only an actual closing reply. |
| The buyer rejected the assigned continuation and had no accepted final answer (`pruned`) | Zero. The buyer did not reach a decision recommending the company on that path. |
| A terminal failure in answering, routing or extraction left the final outcome unresolved (`unknown`) | Keep the outcome unknown. Its possible contribution ranges from zero to one. |

For example, suppose ten starts of one order gave three closing recommendations,
one recommendation in an accepted preceding reply, two closing replies without
a recommendation, three pruned dialogues and one unknown. The observed range is
4/10 to 5/10. The denominator includes every start of that order through the last
complete block. The confidence interval also accounts for sampling uncertainty.

## Could wording or grouping matter?

- **Several requirements in one message.** Define two [named scenarios](scenarios.md#set-up-a-manual-study)
  using the same modules in the same order. For example, compare
  `separate: [[opening, certification], guest_laptop, decision]` with
  `together: [[opening, certification, guest_laptop], decision]`.
  Use the scripted buyer so both requirements are asked in every dialogue.
  Compare the final decision across independent starts. The closing occurs
  on turn three in the first scenario and turn two in the second.
- **Order within one requirement.** For interchangeable list items in a clause, record
  their exact spans under `modules.<id>.list_items`. `brao check list-order` varies the list
  while holding the outer dialogue fixed. Each rendering receives a fresh native dialogue. The control keeps the submitted wording.
- **Responsive versus scripted buyer.** With native search, `brao check compare-modes`
  collects fresh starts for the two policies. Its company-level RMSE and inter-CCC
  describe agreement between the buyer modes. Review how often each path was reached.

```sh
brao run scenarios "$STUDY" --scenario separate --scenario together --buyer-mode scripted --dry-run
brao check compare-modes "$STUDY" --provider "$PROVIDER" --dry-run
```

For example, declare the exact spans inside the question module.

```yaml
modules:
  files:
    text: Buyers send PDFs and Excel sheets.
    list_items: {pdf: PDFs, excel: Excel sheets}
```

Include `files` in `enumerate.modules`. Select a staged order using its
`BRIEF/PATH` ID as `SCENARIO` and the module ID as `--clause`. This preview
swaps the two file formats while keeping the conjunction and other words fixed.

```sh
brao check list-order "$STUDY" --scenario "$SCENARIO" --clause files --blocks 1 --dry-run
```

## Plan the sample size for one event

Give `brao plan sample-size` the report folder or JSON from `brao run scenarios` and an assigned scenario ID from `report overview`. Choose a binary event and one chronological answer, or `final` for the last substantive reply in a completed dialogue. The defaults are `--metric recommended --turn final --denominator starts`. Use `mentioned`, a configured `hits@K`, or a web metric recorded by the native provider. The planner infers the provider when the report has only one.

```sh
brao plan sample-size "$REPORT" --scenario "$SCENARIO" --metric mentioned --turn 1 --half-width-pp 5
brao plan sample-size "$REPORT" --scenario "$SCENARIO" --metric hits@3 --turn final --denominator valid --budget-usd "$BUDGET_USD"
```

`starts` includes every assigned start. An observed early stop before the selected reply contributes zero. Missing evidence leaves the event unknown. `valid` counts only starts that received the selected reply and have a known value for this event. brao uses that fraction to convert eligible replies to expected starts. With 90% confidence and five points of half-width, the target is 289 independent observations. It covers every possible hit count in the fresh fixed sample. At 50% eligibility, 289 eligible replies require about 578 starts. The funnel also reports simultaneous intervals across many selections. [Binomial confidence limits](https://doi.org/10.1093/biomet/26.4.404)

The scenario forecast uses the recorded cost of replies, buyer routing and extraction for full dialogues in that assignment, even when the selected event is at Answer 1. Budget separately for fact verification. Missing prices leave the USD forecast unavailable. A native `control_report.json` prices its control repeats. A smoke report prices complete native rounds. Supply `--provider` for a report with several providers. Numbered turns and additional metrics need the underlying saved reply records. Use `--budget-usd` to see how many repeats or rounds fit at the measured price.

## Check graybox agreement

Set `NATIVE_REPORT` to a native Scenarios or Enumerate folder. Set `SCENARIO` to an assigned ID or full order.
Match the study, assistant model and reasoning level. Use the same questions and original pages
you plan to test. Agreement and A/B have separate budgets and reports.

```sh
brao run agreement "$STUDY" --box graybox --native-report "$NATIVE_REPORT" \
  --scenario "$SCENARIO" --pairs 4 --dry-run
```

Check the quote and replace `--dry-run` with `--approve-usd "$AGREEMENT_USD"` after approval.
A four-pair pilot checks the workflow. Use a separate planned collection to assess equivalence.
To regenerate a saved report, repeat the original agreement command with `--report-only`.

### Build Agreement from a completed A/B test

Use the original native report and the completed A/B folder or a reviewed
revision. Check `completed_pairs`, `pairs` and the fixed target in
`brao report overview "$AB_REPORT"`. Use a new directory for the output.

```sh
brao report agreement "$AB_REPORT" --native-report "$NATIVE_REPORT" \
  --ab-study "$PAGE_STUDY" --buyer-check "$STUDY" \
  --metric hits@1 --turn final --margin-pp 10 --confidence 90 \
  --out "$OUT"
brao report overview "$OUT"
brao report compare "$OUT" --metric hits@1 --turn final
brao report compare "$OUT" --metric recommended --turn final
brao report open "$OUT"
```

The command pairs the native conversation with the original pages in A.
B stays out of the comparison. It creates HTML and JSON without new model
calls, page requests or charges. Keep the original questions, native source
report and ledger together. If the A/B collector added native dialogues,
`--ab-study` is required to read those replies from the A/B ledger. It also
provides saved documents for `report extractor`. Include `--buyer-check` with
`--ab-study` for local source checks and cached factual grades. The command
looks for matching claims in both the A/B and original buyer ledgers.
[Recover pending facts](recovery.md#recover-pending-facts-in-retrospective-agreement)
separately. Report factual coverage alongside answer agreement.

The metric, turn and confidence default to the A/B settings. Choose an
answer metric explicitly if the original primary was a verification rule.
The equivalence margin defaults to ±10 percentage points. Explain the
business tolerance and evaluate each scenario separately. A retrospective
interval describes the saved baseline. The A/B sample size was chosen for
the page comparison. Report the original and reviewed results side by side
if [manual review](recovery.md#review-unknown-product-metrics) was added later.
A confidence interval that crosses the margin leaves equivalence unresolved.
Inspect the size of the gap and how often the two sides disagree before
recommending fresh collection.

### Select a scenario pool

Use `report overview` to find the native assignments. Choose the IDs or complete orders
from one report. A prefix, a realized survey path or a group selected by outcome cannot
define a paired population. Keep the provider, seller and native model fixed.

```sh
brao run agreement "$STUDY" --box graybox --native-report "$NATIVE_REPORT" \
  --scenario pilot_shortlist --scenario complete_setup \
  --pairs 8 --dry-run

brao study test "$PAGE_STUDY" --buyer-check "$STUDY" --graybox "$NATIVE_REPORT" \
  --scenario pilot_shortlist --scenario complete_setup --weighting equal \
  --metric recommended --turn final --goal improvement --pairs "$AB_PAIRS" \
  --budget-usd "$AB_USD" --dry-run
```

For an Enumerate input, replace the two selectors with
`--scenario certification,kit_cost --scenario kit_cost,certification`.
Each comma-separated value identifies one full order of the permuted modules.
The recorded opening, closing and buyer mode come from the source report.

Each launch has its own budget. In a new fixed study, `--pairs 8` plans eight
pairs across all selected scenarios. Keep the source, scenario order
and primary plan fixed on resume. The collector cycles through the saved assignments.
When eligible, new native dialogues can supply additional pairs after eligible saved
repeats run out. The preview prices these separately. A replay-only source cannot
supply new dialogues. For each scenario, Native ↔ Native uses the full source
and any additional native dialogues collected for the pairs. It requires no
extra calls. Only identical sequences of buyer messages can form a comparison.

**Agreement.** Use `--goal equivalence --margin-pp 10` to require every scenario's
interval to fit within ±10 pp. The simultaneous intervals split the error allowance
across the original K scenarios. A single interval
entirely above +10 or below −10 pp establishes a violation. Overlapping the boundary
leaves a scenario inconclusive. The most extreme observed gap alone cannot settle
equivalence. Use `--goal precision --half-width-pp 10` to target precision separately
for every scenario. With a sequential target the collector skips scenarios that have
reached a decision and continues with unresolved ones until a limit is reached.
A violation can therefore be known while other scenarios are still collecting.
Without a width target, sequential precision uses the available budget or pair cap.
`primary_result.unresolved_scenarios` lists outstanding decisions for a pool.
An older run frozen with assigned weights retains its original decision and stopping
rules, including on resume. Start a new study for the per-scenario protocol.

**Page A/B.** The primary estimate combines scenario differences using the declared
weights. With `--weighting equal`, each of K selected scenarios has weight 1/K.
With `--weighting repeats`, the weights follow assigned pair counts, including
unknowns. This mix can change as new pairs arrive. The endpoints of simultaneous
intervals are combined separately using those weights. If any selected scenario
has no assigned pairs, the weighted contrast is unavailable. Sequential stopping
uses the pooled interval. Check individual directions before generalizing.

The primary decision applies to the frozen metric, turn and confidence level.
Other selections in the browser or CLI are exploratory.
[Bonferroni method](https://www.itl.nist.gov/div898/handbook/prc/section4/prc473.htm) · [Confidence sequences](https://doi.org/10.1214/20-AOS1991)

### Agreement and A/B workers

`brao run agreement` and `brao study test` default to the assistant provider's
`concurrency` in the relevant study's `providers.yml`. An omitted provider
defaults to one worker. With `concurrency: {openai: 4, anthropic: 8}`, a Claude
run can process eight pairs at once. Use `--jobs 3` for a smaller batch.
For A/B the page study sets this limit. Fresh native collection also respects
the buyer study's limit. Each worker runs the turns and variants of one pair in order.

For sequential equivalence, improvement and precision with a width target, brao
checks the goal once a batch finishes. If the first of eight pairs would have
met the goal, the other seven still count and can change the decision.
Use `--jobs 1` to evaluate each pair before paying for the next one.
Existing plans frozen with a check after every pair keep that rule on resume.
With `--method fixed`, a free worker can start the next pair while slower pairs
are still running. brao assigns saved questions in order and reserves fresh
native dialogues in the planned scenario order. An interrupted assignment
keeps its slot on resume. The fixed decision waits for the planned sample.
Precision without a width target uses the available budget or pair cap.

The preview shows the worker limit. The collector can start fewer pairs when
fewer assignments remain or their estimated cost exceeds the available balance.
All workers share the study, stage and invocation limits. Admission uses cost
estimates. Already running calls can cost more than reserved. Leave headroom
below a spending ceiling and reduce workers near it. Each pair keeps its own
conversation. Pairs opening the same URL reuse the frozen document. The collector
saves each turn. In parallel fixed runs, it refreshes the report after roughly
one worker pool's worth of completed pairs and at the end. Sequential runs
publish after the batch settles. Budget for separate fact checks. In a retrospective
Agreement, `brao answers verify` uses the A/B study's concurrency for the buyer
provider. Other saved reports process verification requests serially.

After each pass, [check the report and remaining budget](recovery.md#check-completion)
even if the command exited successfully. Follow the [paired recovery steps](recovery.md#resume-agreement-or-ab)
for incomplete pairs or conditional comparisons. You can change `--jobs` within
the configured limit on resume. An interrupted tool continuation may require
restarting that answer, with the original charges still counted.

### Read a search agreement report

Set `REPORT` to the `agreement/graybox/` directory under the buyer study's `report.out`.

```sh
brao report overview "$REPORT"
brao report compare "$REPORT" --metric recommended --turn final
brao report errors "$REPORT"
brao report compare "$REPORT" --pair 1
```

The contrast is graybox minus blackbox. Inspect the paired counts, uncertainty and
source coverage. Use `--pair` with a recorded pair number to check the original
questions, answers and URLs. Use `report answer` with a reply's run key for
returned passages. A listed URL alone cannot establish
that the model received the relevant text. Check the stage status and unknowns even
when `report errors` lists no recorded pair issues or page failures.

For a page the seller wants to test, compare the same URL on both sides.
Set `PAGE_URL` to the recorded address and `REPORT` to the paired report directory.

```sh
brao report sources "$REPORT" --url "$PAGE_URL" --by-scenario
brao report compare "$REPORT" --turn final --dialogue-ids
```

Read `urls[].native` and `urls[].graybox` for Agreement. With `source_selection: replayed`,
OpenAI search sources come from the original question. Matching source counts follow
from the design. Compare reply outcomes and check what text graybox delivered.
With `independent`, Claude can choose different sources and open different pages.
Inspect `source`, `requested` and `returned` by turn to locate the divergence.
Use `--turn final` for the decision, then check earlier turns for prior exposure.

In an A/B report, compare `urls[].a` and `urls[].b`. Pick a pair number from
`pair_outcomes` and use `report compare --pair` to locate `changed_urls`. Read the
corresponding `run_key` with `report answer`. In `web_evidence.sources` inspect
`original_fragment` and `variant_fragment` where available. Confirm that the
specific edit survived passage selection. A recorded difference can concern other
text. A change in the pages Claude chose to open can itself be an outcome of an
earlier edit. Keep every assigned pair in the main estimate, including pairs
without exposure. [URL counts and unknowns](report-queries.md#count-url-events)

### Choose a goal for one matched scenario

**Fixed is the default for new Agreement and page A/B runs.** Plan one total
across scenarios and pass it as `--pairs N`. Without it, Agreement uses the
selected saved dialogues. A/B uses the page study's `measurement.repeats`,
bounded by the saved dialogues and with at least one pair per scenario.
An advanced power calculation can also supply the target. Confirm the printed
target and cost with `--dry-run` before spending. A fixed run checks its
primary goal at the full sample, even if an earlier estimate looks convincing.
Keep an interrupted run pending and resume toward that same total.

**Sequential is an advanced option.** When a seller would act on an early
decision, pass `--method sequential` explicitly. For example, to spend up to
$500 testing whether the edit helps, use `--method sequential --goal improvement
--budget-usd 500`. A clear decline also stops the run. Checkpoints follow the
[worker setting](#agreement-and-ab-workers). Use `--jobs 1` for a check after
each pair. A spending limit alone does not enable these checks.

For graybox agreement, use `--goal equivalence --margin-pp 10` to test
whether the simulation reproduces the native event rate within ten percentage points.
The entire interval must be inside the margin to establish equivalence, or entirely
beyond either edge to establish a material discrepancy. Also inspect both-yes, both-no
and the two kinds of disagreement. Opposite errors can cancel in the rate difference.

For a page test, `--goal improvement` indicates improvement when the paired
interval for B minus A is wholly above zero and decline when wholly below it.
For either study, `--goal precision --half-width-pp 10`
targets the distance from the observed difference to each endpoint. With unknowns,
brao protects every feasible observed difference. Omit `--half-width-pp` to report
the interval achieved at the fixed target or to use the available budget in
sequential mode. For OpenAI, a temporary source
failure leaves a pair pending during budget-only estimation or sequential agreement.
brao can replay the other independent pairs. The pending pair stays in the denominator and can resume when its source is available. Select `--metric recommended`,
`mentioned` or a configured `hits@K`, and `--turn final` or a positive answer number.
Choose one primary metric and turn for the selected scenario or pool.

Set `--budget-usd` to give the stage its own spending limit. Without it, the
study ceiling bounds the stage and all other spending in the study. Keep the
metric, turn, confidence, plan and native source selection on resume. Other
outcomes in the report are exploratory. In sequential mode, two Bernoulli
[confidence sequences](https://doi.org/10.1214/20-AOS1991) track gains and
losses at half the contrast's error allowance each. The preview can show the
number of gains needed with zero losses for one scenario.

Read `primary_result` in the graybox overview for the frozen metric, turn,
interval and decision. A fixed study shows interim progress with confidence
sequences. Wait for the fixed interval and decision before interpreting the effect.

### Plan a fixed effect from a paired pilot

Use the paired pilot for the same scenario, buyer mode, assistant, page versions
and primary outcome. Choose a **new study** for the main run. For example, if
the seller wants to estimate the change in first place at the final decision,
preview the required number of pairs and then the cost of the selected total.

```sh
brao plan sample-size "$PILOT_REPORT" --metric hits@1 --turn final \
  --confidence 90 --half-width-pp 10

brao study test "$PAGE_STUDY" --buyer-check "$STUDY" --graybox "$NATIVE_REPORT" \
  --scenario "$SCENARIO" --metric hits@1 --turn final --goal precision \
  --confidence 90 --half-width-pp 10 --pairs "$AB_PAIRS" --budget-usd "$AB_USD" --dry-run
```

The planner reads the pilot locally. It counts four outcomes per pair. The event
can occur in both answers, only B (gain), only A (loss) or neither answer.
For Agreement the direction is graybox minus native.
For example, if 30% of pairs have both hits, 50% only B, 10% only A and 10%
neither, the observed effect is +40 pp. At that mix the projection is **133
fresh pairs**. A 90% interval at 140 pairs with exactly that mix would run from
+30.3 to +48.6 pp. Both endpoints are within 10 pp of the estimated change.
The pilot can be a poor guide to future outcomes, especially with few pairs.

The second number, **271 fully scored pairs** at 90% and ±10 pp for one scenario,
bounds the distance to either endpoint for any complete outcome mix. It bounds
width only. The paired [Newcombe score interval](https://pubmed.ncbi.nlm.nih.gov/9839354/)
uses approximate coverage. With unknowns, brao bounds all possible completions
and withholds the pilot projection. For example, with 140 fixed pairs in one
scenario, even one missing primary outcome changes the 90% calculation. brao
extends the feasible range by 13.9 pp on each side, capped at ±100 pp. A
positive lower bound can still support an improvement while the ±10 pp
precision target remains unmet. Check for missing ranks when planning Hits@1,
even if every recommendation is known. Resolve missing labels where possible.
The advanced power calculation has its own gain/loss criterion.

For a pool, the command plans each scenario with a Bonferroni adjustment across
the selected scenarios. Repeat `--scenario` to choose a subset for a new plan.
Check the actual allocation of the **total** `--pairs` in the collection preview.
The pilot price is available for a single scenario when spend is recorded.
Use `--budget-usd` on the planner for a price illustration. In the fixed
collection preview, read **Estimated full sample cost**. It prices the saved
questions first, then includes native collection and replay for each additional
pair. This total covers the full plan from the beginning, including on resume.
Allow for optional verification and retries.
Neither preview collects answers or modifies the pilot.

### Inspect a graybox document

Start with [the provider limits](study-yaml.md#graybox-limits). The saved protocol
in `report overview` records `design.page_chars`, the applicable `turn_chars` or
`programmatic_page_chars`, and the fetch and extraction versions under
`design.documents`. Inspect the turn on which the page mattered. For A/B use
`--arm a` or `--arm b` in place of `--box graybox`.

```sh
brao report overview "$REPORT" | jq '.design | {page_chars,turn_chars,programmatic_page_chars,documents,input_forecast}'
KEY=$(brao report answer "$REPORT" --pair 1 --turn 2 --box graybox | jq -r '.run_key')
brao report answer "$REPORT" "$KEY" | jq '.web_evidence.sources[] |
  {url,status,documents,original_fragment,variant_fragment}'
```

Each source can carry `documents.original` or `documents.variant`. A shared
unchanged page uses the original. The following fields explain where information
might have disappeared.

| Stage | Saved evidence |
|---|---|
| HTTP download | `raw_blob`, `raw_bytes` and `media_type` describe the response body after download limits and secret removal. Check the HTTP status. When `raw_complete` is false, only a partial body was saved. Partial and unsupported documents skip extraction. |
| Full extraction | `extracted_blob` and `extracted_chars` describe the extracted text before the page and turn limits. An empty extraction has zero characters. A missing extraction has unknown content. |
| Local snapshot | `origin: supplied` identifies a file, with `provided_blob` and `provided_chars`. `raw_blob` points to the same file after secret removal. The full extraction has its own hash and character count. Older direct-text runs can have null raw and extracted fields. |
| Delivery | For recorded replies, `delivered_blob` points to the corresponding fragment. `delivered_chars` gives its length and `delivered_to` identifies `model` or `python`. Check the program output separately before claiming Claude saw a fact. |

In `brao report overview`, `design.documents.pages` lists the prepared URLs.
Compare `raw_sha256` and `extracted_sha256` for `original` and `variant` at each URL.
A file in this list can remain unread throughout a study. Use the turn's delivery
receipt to check what reached the caller. Matching extracted hashes mean both
versions gave the selector identical text. Different hashes can still produce
the same passage.

With Agreement, `--report-only` can rebuild from recorded evidence without
resupplying the original files. For more pairs, repeat the original selection
and supply the same documents.

The report includes the passages for recorded replies and content hashes. A
prepared passage remains private until its corresponding reply is saved.
Keep the study database and
its private `storage.blobs` directory to inspect full documents. Older runs can
have fragments without document metadata. A report rebuild cannot recover a
missing snapshot. Full text on disk does not establish exposure in an answer.

**Cost preview.** For OpenAI and direct Claude reads, the estimate starts with
the base input in `design.input_forecast` and adds current and previous passages
at about [four English characters per token](https://help.openai.com/en/articles/4936856-understanding-and-counting-tokens).
For saved OpenAI actions it counts the serialized results, including queries,
titles, URLs and any repeated snippets after limits. Each earlier action appears
again in the next question's history. A supplied passage can be shorter than
its budget. For A/B on saved actions, the preview runs both selections locally.
It counts one reply per turn until the first different passage and two from
that turn onward. An eligible read can still have identical selected text.
Claude can navigate independently, so the estimate always allows both arms.
For OpenAI URL-only archives, the forecast assumes 12,000 characters per URL
unless a specific window is configured. For new native dialogues,
`fresh_turn_chars` is the larger of 32,000 characters (or the explicit turn
window) and the largest saved turn payload in the seed. The collector checks
actual payload sizes, including earlier results, before replay.

For direct Claude reads, the forecast assumes three pages per turn and 12,000
characters per page unless an explicit page window is set. Before sending a
continuation, brao raises the reservation for longer known direct results.
With Python, [programmatic tool results stay in Python](https://platform.claude.com/docs/en/agents-and-tools/tool-use/programmatic-tool-calling).
The assistant sees the program output. The forecast assumes 60,000 input
tokens plus 30,000 for one continuation and 4,000 output tokens per reply.
The initial Claude estimate includes five searches. These values only affect
the price estimate. Actual usage can be higher or lower. Check the pilot
ledger for long documents, different languages and repeated tool use.

For A/B with fresh native dialogues, the forecast prices the buyer study's
native tools and extractor separately from the page study's replay and
extractor. The page study's price list and budget cover both.

### Claude graybox with native search

Use a native Claude Scenarios or Enumerate report. Enable `blackbox.page_reading` in the Anthropic settings in `providers.yml`. Supply the same buyer study and scenario, and select the Claude provider in the page study when testing edits.

```sh
brao run agreement "$STUDY" --provider anthropic --box graybox --native-report "$NATIVE_REPORT" \
  --scenario "$SCENARIO" --pairs 4 --dry-run
brao study test "$PAGE_STUDY" --buyer-check "$STUDY" --provider anthropic --graybox "$NATIVE_REPORT" \
  --scenario "$SCENARIO" --pairs 4 --dry-run
```

Claude decides whether to search using Anthropic's web search. A client tool reads the requested URL through brao. The baseline uses original pages. In the page test the edited arm receives a reviewed replacement only on a matching page read. Both arms can also answer directly or rely on native search results. The A/B forecast includes separate answers and native search costs for both versions.

With `blackbox.tool_execution: provider_default`, brao makes its client `web_fetch` available
only from Python, following the default caller of [Anthropic's web tools](https://platform.claude.com/docs/en/agents-and-tools/tool-use/server-tools).
By default each read gives the program the entire extracted page. The assistant
can also skip reading. With `tool_execution: direct`, brao sends the extracted
text straight to the assistant and disables dynamic filtering for native search.
Keep the provider settings consistent with the native study.

Inspect `design.continuations` for the continuation policy and
`design.page_result_format` for the response format. Python receives a JSON string. After `json.loads`, a successful text document has
`content.source.data`, a URL and, when available, a title and retrieval time.
An error has `type: web_fetch_tool_result_error` and an `error_code`.
Only successful page text contributes new links. Page limits and extractor
measures apply to the decoded text. This reproduces the text interface.
The client still uses brao's fetcher, access rules and extractor. Inspect
receipts for failures and truncation. PDF parity is untested.

The Claude reader adds a text header to nonempty HTML documents when supported
fields are present. Inspect `design.documents.html_metadata` for the allowlist.
The extractor reads the title, canonical URL, description and selected Open Graph
text from the HTML head of each original or edited snapshot. It uses the first
nonempty entry for each field. It does not open the canonical URL automatically.
Page review still limits edits to permitted visible content. Check whether a
claim already appears in the original description. A header can also move body
text beyond an explicit character cap. Both the extracted document and the
passage include the header before that cap is applied. The separate `content.title` field can still contain the full title. Plain text and Markdown
keep their original format.

Check `design.page_callers` in `brao report overview "$REPORT"` to see which
caller can read a page. A study uses one caller throughout. Keep the same
caller and passage limit for Agreement and A/B.

Claude can pause or request another batch of pages within a single reply.
brao keeps the active container and offers the same tools on every continuation.
The provider controls tool usage and the context window. Check charged searches,
read outcomes and program receipts before interpreting the answer.

Before each continuation, brao records charges from the previous request
and reserves another reply estimate against the available budgets. A budget
stop leaves the partial attempt in `report errors` and counts against the
attempt limit. If another attempt is available, the next run starts that
reply again and can repeat earlier tool calls. Check the remaining budget
before retrying an expensive reply. At the attempt limit the outcome remains
unknown. Keep the failed attempt out of the evidence for the completed reply.
An estimate cannot guarantee
the cost of a request already in flight.

Before a pilot, run `brao web audit "$STUDY" "$URL" --provider anthropic --dry-run`
from the collection environment. [Check access and verifier costs](verification.md#audit-pages-before-collection). A successful fetch establishes access for brao.
Only the study receipts establish which URLs Claude requested. An unlisted direct
caller gets `caller_not_allowed` and no page. An unknown URL gets `unobserved_url`
if absent from buyer messages and prior tool results. For `robots_unknown`, check
the audit's DNS and robots errors before attributing the failure to the site.
Check `brao report errors "$REPORT"` and preview remaining costs before retrying.

Inspect **Sources and page reads** or get one reply's full evidence in the CLI.

```sh
KEY=$(brao report answer "$REPORT" --pair 1 --turn 1 --box graybox | jq -r '.run_key')
brao report answer "$REPORT" "$KEY" | jq '.web_evidence.sources[] |
  {url, status, caller, returned_chars, truncated, program_id,
   search_in_same_program, program_result, return_code, stdout_chars}'
```

For A/B use `--arm a` or `--arm b` in place of `--box graybox`. Inspect the
original or variant fragment for the target detail. With a programmatic caller,
`returned_chars` measures the text sent to Python. `search_in_same_program` records
whether the same program also called web search. Multiple URLs can share a
`program_id`. `stdout_chars` describes the whole program's output and is null when
the output is encrypted or unavailable. Even a successful program can discard
the edit. Check the answer and any fact verification separately.
[Anthropic programmatic tool calling](https://platform.claude.com/docs/en/agents-and-tools/tool-use/programmatic-tool-calling)

### Replay a ChatGPT dialogue with native sources

Start with a published OpenAI Scenarios or Enumerate report.
Use the same buyer scenario, ChatGPT model and reasoning setting. Preview agreement on
original pages with its own spending ceiling:

```sh
brao run agreement "$STUDY" --box graybox --native-report "$NATIVE_REPORT" \
  --scenario "$SCENARIO" --pairs "$AGREEMENT_PAIRS" --budget-usd "$AGREEMENT_USD" --dry-run
```

To match the original text of a specific A/B target, pass `--original-page "URL=FILE"`
for each target. To test a page hypothesis accepted by `brao check propose`, preview
a separate collection:

```sh
brao study test "$PAGE_STUDY" --buyer-check "$STUDY" --scenario "$SCENARIO" \
  --graybox "$NATIVE_REPORT" --pairs "$AB_PAIRS" --goal improvement --budget-usd "$AB_USD" --dry-run
```

For early stopping, add `--method sequential` and use `--pairs` only if a cap
is needed. To continue a completed sequential graybox page A/B for estimation, change
`--goal improvement` to `--goal precision` on the same command. Keep the metric,
answer, confidence, pages and source report. Previous charges count toward
`--budget-usd`; for example, a $100 ceiling after $9 spent leaves $91.
Read the original pair count, estimate, interval and decision under
`precision_followup.original_result`. The updated `primary_result` includes those
pairs and every additional assigned pair. In HTML, open **Method & data** to see
both results. Resume the extension with its precision settings.

The OpenAI preview shows how many saved dialogues have at least one eligible
target read and when it first occurs. For page testing, check this count
before spending. If it is zero, inspect the native trace. A URL may appear
only in search, have no recorded text or fall outside the configured limit.
Check a new native pilot if the report predates result capture. Even an
eligible read earns exposure only if B receives different passage text.
To collect, keep the same `--budget-usd` and replace `--dry-run` with `--approve-usd "$INVOCATION_CAP"`.
The page study's total cap still applies. Resume with the same inputs. `--pairs`
caps the total across saved and fresh native dialogues. A sequential run with no
pair cap checks its goal after each [batch](#agreement-and-ab-workers). When it uses the last seed dialogue, it
continues the selected assignments through native search. Each additional pair has
its own native conversation. A and B share its questions and sources at every turn.
Native calls, buyer selection, extraction and replay draw on this stage’s balance.
The estimate can leave a balance below the cost to admit another pair.
Resume with the same report and configuration to finish a partial pair. The source
report remains available for other studies. Fresh collection requires a matching native Scenarios or Enumerate report. An agreement export supports replay of its saved traces.
Read `seed_pairs`, `new_native_starts`, `new_native_spent_usd`, `replay_spent_usd`
and `stop_reason` in `brao report overview`. Use `--report-only` to republish saved work.

OpenAI Graybox replays each native `search`, `open_page` or `find_in_page`
as a distinct tool result in the original order. One assistant
reply can use many results. The model cannot issue new web requests. Repeated
URLs retain their respective results. A turn without web activity adds only
the buyer question. Missing, null and empty result lists stay distinct. A
missing list inside a recorded call never triggers a live download.

Search snippets and titles stay fixed. For an eligible read, the requested
URL and result URL must both identify the same target after URL normalization.
The call must have completed and the text must be nonblank within the
[configured limits](study-yaml.md#graybox-limits). A search hit, a redirect
to another target and a link to a Markdown alternative cannot authorize
a replacement. Each page needs its own qualifying read. For Agreement,
pass `--original-page` to exercise local selection on the control. Without a
supplied original, the replay uses the native result. In A/B, both reviewed
texts use the same result budget. The selector scores contiguous windows by
distinct terms in the recorded find pattern or, otherwise, the buyer question.
It breaks ties in document order. Inspect the two passages. A changed
passage alone cannot establish that the specific edit survived selection.

If the native archive records only URLs for a turn, the preview flags that
turn. Both arms use the same unedited snapshots. For a test that needs an edit
on that turn, collect a native dialogue with a recorded page read.

Before a changed passage reaches the dialogue the arms share one reply. From
the first changed passage onward each arm keeps its own earlier questions and
replies. Each new tool result contains only the sources of that native turn.
A conditional closing keeps the recorded question. Inspect
`closing_grounded` to see whether its conditions and named options still fit
each arm's own earlier replies. This field applies to closings with a
mentioned-competitor rule. A fixed comparison already specifies the options.

```sh
brao report overview "$GRAYBOX_REPORT"
brao report compare "$GRAYBOX_REPORT" --turn final
brao report compare "$GRAYBOX_REPORT" --turn final --metric hits@1
brao report compare "$GRAYBOX_REPORT" --turn final --dialogue-ids
brao report compare "$GRAYBOX_REPORT" --turn 2 --metric mentioned --pair 1
brao report open "$GRAYBOX_REPORT"
```

Agreement compares native answers with the baseline replay. For multiple scenarios,
**All scenarios** shows each one at the primary answer. Select a scenario to inspect the
full sequence. **Page A/B** compares A with B.
Both reports offer **Recommended**, each configured **Hits@k**, and **Mentioned**.
The selected metric controls both rates, their paired difference, intervals
and dialogue filters at every answer. A recommendation with unknown rank leaves
Hits@k unknown unless the saved rank bounds or a saved cutoff establish the result. A known
absence from the recommendations is a miss at every cutoff.
A dedicated closing is shown under **Final answer**. Agreement also shows a numbered
step when it is the primary target or the available native dialogues have ordinary replies
there. Check how many pairs reached it. Select a count for replies and passages,
or a verification count for grades and quotes. In the CLI, `report compare` returns
`variant_vs_original` for page A/B and `original_vs_native` for each Agreement scenario.
For multiple scenarios, read `by_scenario[ID].turns` or select one with `--scenario ID`.

With `--turn final --dialogue-ids`, read `pair_outcomes` for one row per native
dialogue with its pair number and the selected event on both sides. A/B also
records exposure and the first changed turn. Use `--pair N` to read just that pair, with one entry per recorded
turn in `turns[]`. Add `--turn final` to read the replies at `boxes.blackbox` and
`boxes.graybox` in Agreement or `arms.a` and `arms.b` in A/B.
For a numbered turn the aggregate list includes every assigned pair. On each
side, read `reached` alongside `assigned`. A confirmed early end contributes zero, and missing evidence for a reached answer contributes an unknown. `report answer "$GRAYBOX_REPORT" RUN_KEY`
shows the saved reply and its links to the pair and source evidence. Pass the
full run key. Pair numbers start at 1. In grouped `report replies` results a
zero-based `repeat` identifies the same pair as `repeat + 1`.

Use graybox versus blackbox to check how well the original-page replay reproduces
recommendations through the dialogue. Use B minus A for the page edit's paired
change in recommendation rate, retaining all assigned pairs and unknowns. Read
the interval for the selected answer. The individual turns describe the same
dialogues. The pair detail includes the question, the paired replies and URLs.
Use each replay's run key with `report answer` to check page availability and
the delivered excerpts. For URL-only snapshots, a transient fetch failure
triggers a retry. A repeated failure, HTTP 429 or temporarily unavailable robots
rules can pause the affected pair. Resume with the same command after the
source is available. Published snapshots stay fixed across pairs.
A fixed run can finish with unknown outcomes if all scheduled pairs have been processed
and the native evidence is incomplete or replay retries are exhausted. The paired interval
allows for the missing outcomes. While collection is active, `--report-only` returns the
latest published checkpoint. Projected costs use estimated input and output lengths. The experiment keeps the observed search path
fixed, so changes in search visibility require a separate study.

See [OpenAI web results](report-queries.md#openai-web-results) to inspect
the recorded actions and the actual passages for an individual answer.
An empty `design.native_request_reported` means the source export did not include
the native model request settings. The model and reasoning in `design` describe the replay.

#### Inspect the extractor before testing a page

Use `brao report extractor "$GRAYBOX_REPORT" --by-scenario` on an Agreement report. Inspect both stage counts and the URLs that matter to the proposed edit. OpenAI replays search snippets. Supply the original for each target URL with `--original-page URL=FILE` to test independent extraction on native reads. For Claude, distinguish different navigation from missing text on the same read. Check the specific fact with `verification_rules` before interpreting a change in recommendations. [Extractor filters and metrics](report-queries.md#compare-page-text-in-agreement) · [Document checks](verification.md#check-a-fact-through-the-page-pipeline)

#### Advanced graybox power calculation

Power sizing assumes a single assigned scenario. For pools, specify a total pair
count or use the precision goal.

```sh
brao study test "$PAGE_STUDY" --buyer-check "$STUDY" --scenario "$SCENARIO" \
  --graybox "$NATIVE_REPORT" --mde-pp 10 --discordance-pct 20 --power 80 --confidence 95 --dry-run
```

The example assumes the page study used 95% confidence when its edits were reviewed.
Omit `--confidence` to use the level already saved for the reviewed pages.
In this example, expect a recommendation only in B in 15% of pairs and only in A
in 5%. That yields a net gain of 10 percentage points and 20% discordance across
all independent starts, including those with no changed passage. At **662 pairs**
the probability that the lower endpoint of the reported 95% B minus A interval
exceeds zero at that sample size is about 80%. This calculation assumes stable
gain and loss probabilities and fully classified pairs. For planning, take
discordance from a separate matched pilot or compare a range of plausible values.

brao averages the probability of demonstrating a gain over the possible counts
of gains and losses. It uses the two Bernoulli confidence sequences in the
published contrast. They allow repeated looks at the same chosen outcome. Select
the metric, answer, contrast and confidence before collection. Other turns,
metrics and facts in the report are exploratory unless planned separately.
The planned power applies to final recommendations. Verification has its own outcomes.
[Confidence sequences](https://doi.org/10.1214/20-AOS1991)

The preview prices replay and recommendation extraction from the recorded
questions and sources. When the report contains fewer native dialogues than
the target, it extrapolates from those available and reports the shortfall.
With a matching native Scenarios or Enumerate report, the same stage collects the additional native
dialogues and includes their charges in its cap. With a replay-only source, supply a
sufficient native sample before freezing the study. Optional fact verification is priced separately.
Keep the sizing options on the first paid invocation to freeze the target. A
retry uses the saved plan. A preview based on a finished pilot is prospective.
It preserves the original study and its recorded decision rule. In a powered
run, `report overview` returns the assumptions under `power_plan` and the HTML
lists them in **Method & data**.

#### Verify factual accuracy in a graybox page A/B

For an accuracy hypothesis, run the buyer study's existing fact checks on the
saved A and B replies. The page study pays for any uncached verification.

```sh
brao answers verify "$PAGE_STUDY" --buyer-check "$STUDY" --report "$GRAYBOX_REPORT" --dry-run
brao report verification "$GRAYBOX_REPORT" --rule "$RULE" --read final_answer
```

Replace `--dry-run` with the approved verification allowance to collect the
grades. The HTML and CLI show correct and comparable counts for the same fact
and reply stage. Compare the paired change in confirmed-correct answers across
assigned checks alongside the share that stated a comparable claim.

## What page change is worth testing?

Start with a buyer need, a specific page and the reply where the seller lost a recommendation
or the assistant misstated a fact. Use the native funnel to check search sources and links.
In [graybox agreement](#check-graybox-agreement), check which passages the tool
returned from the original pages and whether Python filtered the text. If the target
rarely contributes text, check page access and discuss the likely reach of the edit
with the seller before spending on A/B.

Use the separate page study configuration `PAGE_STUDY`. Its `check.panel` needs a reviewed
case catalog with the frozen digest, requirements, models and provider configuration.
Select the same seller, measured provider, assistant and reasoning level as the buyer study.
Set `experiment.providers` explicitly. Confirm the [product facts](seller-questions.md#product-facts)
and point `facts.sheet` to the confirmed sheet. Optional `check.proposal_prompt` and
`check.review_prompt` paths override the packaged page templates.

For a single URL you can set `target.url` and pass `--page original.txt --model "$MODEL"` to
`brao check propose`. Choose one reviewed variant for graybox. A named hypothesis keeps the
proposed changes, evidence and URLs together. Allow separately for review, agreement and A/B.
Cap each paid invocation with `--approve-usd`. An effect in native search requires a fresh
measurement after publication. [Pre-study robots.txt audit](verification.md#audit-pages-before-collection)

### Sensitivity to simulation bias

Start from the completed page test. Read the matching metric, turn and scenario
in `brao report compare "$AB_REPORT" --metric hits@1 --turn final`. Use the
saved `turns.final.variant_vs_original` values. Adapt the query to the seller's
outcome. For a pool, keep the declared weights and check each scenario too.
For a fixed study, wait for the full sample before interpreting the interval.

In the A/B funnel choose Recommended, Hits@k or Mentioned and expand
**Sensitivity to simulation bias** below the final answer. The slider starts
at an illustrative 10 pp overstatement. Set it to zero to assume the same
graybox bias on both versions. For an observed decline, overstating its
size means a negative change in bias. The saved contrast stays unchanged.

In `turns.final.sensitivity`, read `bias_change_at_target_pp` for the
zero-effect threshold and `bias_change_at_interval_limits_pp` for the two
interval thresholds. `example.bias_change_pp` is a signed assumption.
Quote it alongside `example.conditional_effect_pp` and
`example.conditional_interval_pp`. With unresolved outcomes use
`example.conditional_bounds_pp` instead of a missing point estimate.

Call the observed graybox lift D and its interval [L, U]. Ask how much the
simulation might overstate the lift. For an assumed overstatement of δ
percentage points, subtract δ from D and both limits. A negative δ means
understatement. If D is unknown, shift both `observed_difference_bounds_pp`
endpoints and show the range. Keep a missing interval unavailable.

For example, with a lift of 18 points and a 90% interval from 7 to 29, an
assumed overstatement of 10 points leaves 8 points with an interval from
−3 to 19. The lower limit reaches zero at 7 points and the estimate reaches
zero at 18. For a minimum useful lift of T, subtract T from each tipping point.
If the original interval already includes zero, say so. If the estimate is
negative, explain how much understatement would bring it to zero.

With matching Agreement data, show the measured graybox minus native gap
on A separately. Never substitute that gap or the equivalence margin for δ.
The seller needs to know that the effect in native search is still unobserved.
Use fixed assumptions as illustrations and identify who chose them. More
repeats of the original pages can only refine the original gap.

### One hypothesis across pages

Use one hypothesis when the seller wants to measure the effect of releasing the edits together.
In the separate page study set the vendor, hypothesis file and crawl settings under `target`.

```yaml
target:
  vendor: resend
  hypothesis: hypotheses/team-workflow.yml
  crawl: {same_site_depth: 1, max_pages: 10}
```

In `hypotheses/team-workflow.yml`, paths to UTF-8 snapshots are relative to that file.
`control` and `variant` are complete source files in the same format for each URL.
For HTML (`.html` or `.htm`), supply both files with balanced markup. Change visible
copy using the tags and attributes permitted by governance. Leave scripts, hidden
content and the surrounding template intact. For one block inserted between HTML
sections, the reviewer sees both pages in context and grades the added text.
This also works on single-line HTML. Broader rewrites can require review of
every visible block. The review includes text that extraction may omit. For Markdown (`.md`,
`.markdown`) and plain text (`.txt`), omit `variant` to have the author draft B.
Each target URL must belong to the seller in the study registry. [Hypothesis JSON Schema](../assets/page-hypothesis.schema.json)

For HTML, both versions use the same [Trafilatura extraction](https://aclanthology.org/2021.acl-demo.15/)
as an HTTP page. A static filter removes scripts, templates and explicitly
hidden elements. It cannot evaluate external stylesheets or run JavaScript.
For a Markdown snapshot use native Markdown syntax for tables and links.
Embedded HTML in local Markdown is rejected. Fenced code examples are allowed.
Keep new links on the same host. The reviewer sees the visible HTML copy
and changed link destinations. For Markdown, the checks cover both the
source of the edit and its rendered wording. Markdown and plain text retain
their UTF-8 text in replay.
The proposal preview checks size and extraction before paid review.
Extraction precedes every page limit and passage selection. Use the
original file for each corresponding `--original-page URL=FILE` in Agreement.

For example, list both `/pricing` and `/pricing.md` when the proposal revises both.
Keep the HTML versions under the first URL and the Markdown versions under the
second. The reader never switches between them automatically. URLs that differ
only by fragments or tracking parameters beginning with `utm_` count as one page. In Claude A/B
one arm may follow the link while the other stops. OpenAI keeps the native path.

For a single insertion, supply the whole B page with the new passage on its own lines.
brao checks that removing that passage restores the original. The reviewer sees both
pages and verifies the inserted claims in context. The accepted page record includes
the exact `reviewed_insertion`. Other rewrites receive a factual review of every block.

```yaml
id: team_workflow
proposal: Show how support can investigate a missing password reset email.
pages:
  - url: https://resend.com/migrate/sendgrid
    control: pages/migration-current.txt
    variant: pages/migration-edited.txt
  - url: https://resend.com/changelog/improved-bounced-and-delivery-details
    control: pages/delivery-current.txt
    variant: pages/delivery-edited.txt
```

```sh
brao validate "$PAGE_STUDY" --strict
brao check propose "$PAGE_STUDY" --review-model "$REVIEWER" --dry-run
brao check propose "$PAGE_STUDY" --review-model "$REVIEWER" --approve-usd "$PROPOSE_USD"
brao study test "$PAGE_STUDY" --buyer-check "$STUDY" --scenario "$SCENARIO" \
  --graybox "$NATIVE_REPORT" --pairs 4 --dry-run
```

Set `REVIEWER` to a priced `provider/model` ID. For example, `anthropic/claude-sonnet-5-5`
uses the configured Anthropic API key environment variable or, if Anthropic is used only
for review, `ANTHROPIC_API_KEY`. With a supplied B for every page, only the reviewer runs.
If any page needs a draft, add `--model "$AUTHOR"` from a configured provider. When brao
writes a draft, its factual reviewer uses a different provider. If the author's
provider has a measured assistant in the panel, `--review-model` defaults to that
assistant's `extractor`. For a supporting provider such as Gemini, specify
`--review-model` explicitly. Resuming the same page study reuses the saved model choices.

The reviewer uses native structured output when the installed adapter supports the model.
Otherwise brao sends the schema in the prompt. Both paths validate the same typed result.
For a short edit with known output usage, `--review-max-tokens N` caps each factual review,
including retries. The preview prices that limit. A cutoff leaves the page unverified.

The reviewer checks each page against the seller's confirmed fact sheet. brao verifies
the entire cited passage verbatim. In `proposals.json`, a long passage has a shortened
`quote` and a `matched_span` giving the start and exclusive end character offsets into
the cited fact's scoped statement. The full reviewer response is saved in the run ledger. A
rejection on any page excludes the whole variant. Check `accepted` and `rejected` in `proposals.json`.
Inspect `rejected_pages` for the failed pages. An `outcome` of `unavailable`
can indicate an exhausted author or reviewer. The CLI records each URL and the hashes
of its A and B texts before collection. Use a fresh page-study name for a revised release.

Use `brao report overview "$REPORT"` and `brao report compare "$REPORT" --pair N` on
`ab/<hypothesis-id>/`. Inspect the exposure counts in the overview and both
replies in the pair. Use `report answer` with each run key for the passages
returned by the tool. A programmatic read sends the passage to Python, which can
filter it before Claude sees the output. The primary effect is B minus A for the chosen event across all
assigned pairs. Estimating the separate effect of a page requires additional experimental
conditions.


## Edit exposure

Run the planned `brao study test` with `--dry-run` before paying. For a page A/B the preview
groups the saved sample by scenario and reviewed URL, up to and including the primary turn.
Read `source`, `requested` and `returned` separately. Counts are dialogues, even for repeated
reads. Missing receipts leave negative events unknown. A normally finished dialogue
with no edit stays in the denominator even when it ends before the selected turn.
A numeric turn excludes a dedicated closing. Use `--turn final` to include the closing.
The forecast excludes future top-ups. The cost estimate still covers the full dialogue.

- OpenAI preserves native search results. Only a completed `open_page` or `find_in_page`
  with matching text can receive the edit. The preview applies the same extractor, action
  and passage limits as replay. Check eligible dialogues, different text and new wording.
  Zero different passages in the saved sample is a reason to revisit the experiment.
- Claude chooses pages live. The native sample tells you what was requested in the past.
  The preview checks the domain policy first and compares both versions at each enabled
  reader limit **if requested**. A blocked domain cannot return the edit.
  Check the pilot for actual requests. A result returned to Python can be filtered again.
- `brao report overview "$AB_REPORT"` shows `edit_exposure.by_scenario`.
  `changed_pairs` counts distinct pairs with a different passage returned to B by the
  chosen turn. `unknown_pairs` covers incomplete outcomes without a confirmed change.
  Per-URL `model` and `python` counts can overlap. A prepared fragment without a B
  reply cannot establish delivery. Check `report answer --pair N --turn T --arm b`.
- `new_wording` counts distinct pairs per URL with at least one passage containing
  three consecutive words of B absent from the entire extracted A, ignoring case and punctuation. This is a conservative diagnostic
  for new wording, with limited sensitivity to deletions or short edits. It cannot prove
  comprehension or identify a specific fact. Inspect the passage and run a scoped
  verification for that fact. A change in the selected window alone can also produce
  different text. Never remove unexposed pairs from the primary comparison.

The preview makes no additional model calls. Warnings leave the decision to launch with
the researcher. To see the counts from a saved pilot and inspect a particular reply, run

```sh
brao report overview "$AB_REPORT" | jq '.edit_exposure.by_scenario'
brao report answer "$AB_REPORT" --pair 1 --turn final --arm b
```

Check earlier replies too. A passage delivered at an earlier step can affect the final
answer even when the last step has no page read.
