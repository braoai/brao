---
name: brao-study
description: Use brao to study how AI evaluates a company or product as a buyer asks follow-up questions. Plan, run, resume or analyze repeatable experiments from briefs or surveys. Compare scenarios and question orders, trace recommendations and sources, verify facts, audit pages, check native versus graybox Agreement or run page A/B tests.
---

# Trace how AI evaluates a company or product, turn by turn

Start with the seller's research question. From the buyer's first question to
the final decision, track when the product enters or leaves the shortlist.
Compare recommendations when buyers add a requirement or ask the same questions
in a different order. Check which sources support the assistant's claims.
When testing a page edit, measure its effect on the final recommendation in
a simulation of native search.

Speak the seller's language and preserve the language of the buyer's messages.
With a saved report, start with `brao report overview "$REPORT"`.
Only open the guides needed for the task.

| Task | Guide |
|---|---|
| Turn a brief or seller conversation into working files | [Seller questions and product facts](references/seller-questions.md) |
| Define models, entities, budgets, question orders or primary comparisons | [Study YAML](references/study-yaml.md) · [Starter](assets/study.yml) · [Schema](assets/study.schema.json) |
| Write questions and closings or import a survey | [Named scenarios](references/scenarios.md) · [Google Forms](references/scenarios.md#import-google-forms) |
| Run control, smoke and a pilot before scaling | [Pilot checks](references/pilot.md) |
| Check progress, retry a failed step or regrade replies | [Completion, budget and recovery](references/recovery.md) |
| Have a reviewer resolve unknown Mentioned, Recommended or Hits@k labels | [Blind review of saved replies](references/recovery.md#review-unknown-product-metrics) |
| Find reports, compare paths, inspect replies and web events | [Report queries](references/report-queries.md) · [Present the results](#present-the-results) |
| Audit pages, trace a missing fact or check sources | [Verification](references/verification.md) · [Where a fact disappeared](references/verification.md#locate-a-missing-fact) |
| Explain native search and simulation | [How Blackbox and Graybox work](#how-blackbox-and-graybox-work) |
| Test wording, plan pairs or measure a page edit | [Focused studies](references/focused-studies.md) · [Agreement](references/focused-studies.md#check-graybox-agreement) · [A/B](references/focused-studies.md#what-page-change-is-worth-testing) |

Use the public CLI. Check flags and defaults with `brao --help` or the exact
subcommand's `--help`, for example `brao report sources --help`. In commands,
`STUDY` is the buyer YAML path and `REPORT` is the [published report directory](references/report-queries.md#locate-the-stage-files).
Resolve each relative path from the YAML file that declares it.
In a source checkout, the [Smartsheet walkthrough](../../examples/smartsheet/README.md)
connects a native funnel, Agreement and a paired page test. Check each report's
verification coverage separately. A later retry can resolve a grade in one
snapshot while an earlier snapshot of the same reply still shows it as unknown.

## Before spending

- Use the seller's approved scope and USD limit. Preview paid work with
  `--dry-run` and inspect what the command would collect, reuse and charge.
  Include retries and fact checks. A page URL bound to an `audit` group can
  incur verifier charges even without `--verify`.
- `budget.usd_total` caps the study. Where supported, `--budget-usd` on a
  collection command caps that stage across resumes. `--approve-usd` covers
  one invocation across all workers. Without it, `budget.confirm_above_usd` is the automatic allowance.
  Track total authorization across folders, including pilots. Ask only for
  missing decisions or additional funds.
- Use matching provider settings and actual pilot costs to check the forecast.
  A separate ledger starts with configured prices. Leave headroom for unfinished
  requests. Keep API keys in the environment and private study data with the seller.

## Check completion after every collection pass

Run `brao report overview "$REPORT"` on the saved funnel even after **exit code 0**.
A successful command can leave a partial sample. Identify the study, model,
assignments and buyer mode before reporting any result. For control and smoke,
inspect their [stage files](references/report-queries.md#locate-the-stage-files).

1. For Agreement and A/B, read `status` and `stop_reason`. Compare `pairs`
   assigned, `completed_pairs` finished and `planned_pairs` targeted when set.
   Read `primary_result` for the metric, turn, known count and decision. Check
   `primary_result.unknown`, including the breakdown by scenario when available.
2. For Scenarios and Enumerate, check starts per assignment, pending or excluded
   starts and the last complete checkpoint. Use `brao report primary "$REPORT"`
   when a primary plan exists. Count unknowns for the selected metric and turn.
3. Check spend, remaining approval, outstanding reservations and which steps
   can be recovered. An unknown grade and an unfinished dialogue are different
   issues. Follow [recovery by collection](references/recovery.md#check-completion)
   before retrying. Keep the frozen target. Report a pending fixed study as progress.
4. If a saved reply still has an unknown Mentioned, Recommended or Hits@k
   grade, follow [manual review in Recovery](references/recovery.md#review-unknown-product-metrics).
   Resolve only what the text supports. Show the original and reviewed estimates
   together. Describe a review added after seeing results as a sensitivity analysis.

## Design the buyer study

Preserve the supplied brief, thresholds, alternatives and negations. For a new
brief ask what the buyer would say first, what matters next and how they would
decide. Review the messages, closing rule and comparison with the seller. Keep
the seller out of an organic discovery question unless the buyer named them.

Whenever the seller's question implies a specific comparison, propose it as
primary before the main collection. Name the scenarios or orders, metric and
turn. For Agreement or A/B, propose the primary metric and turn for the paired
study. [Example and planning choices](references/seller-questions.md#prepare-the-buyer-study)

- Give the study a unique name, ledger, blob store and output directory.
  Set `company` to the exact entity ID. Review product aliases, sibling models
  and which manufacturers qualify as rivals. For ambiguous names consider
  `brao plan mentions "$STUDY" --method contextual` before the first collection.
- Set one `models` entry per measured provider. Confirm the assistant, reasoning,
  buyer, extractor and any factual verifier. Use a different provider for the
  extractor. Gemini can perform supporting tasks. Keep the key variable names
  and tool settings in the provider file.
- Write questions under `modules` and label the assignments in `scenario_labels`.
  `[a, b, c]` gives three messages. `[[a, b], c]` gives two. Keep all wording
  outside the intended comparison fixed. Review the actual opening and closing.
- For a comparison after an organic mention, use `selection: mentioned` in a
  separate last message. Require an eligible rival and set `fallback` to an
  open decision module if desired. Count unresolved conditions separately
  from known unmet conditions. A survey follows the frozen response snapshot.

## How Blackbox and Graybox work

**Blackbox** records how the assistant answers buyers with the provider's
native tools. **Graybox** simulates the same buyer conversation while giving
brao control over the text returned for selected page reads.

| Provider | Blackbox | Graybox |
|---|---|---|
| [OpenAI](references/focused-studies.md#replay-a-chatgpt-dialogue-with-native-sources) | The assistant uses OpenAI's native web search and chooses which pages to open. | brao replays each turn's recorded web actions in order. Search snippets stay fixed. Only matching `open_page` or `find_in_page` results with text can carry an edit. |
| [Anthropic](references/focused-studies.md#claude-graybox-with-native-search) | Claude uses native web search and, when enabled, Anthropic's Web Fetch. | Claude still decides when to search and which URLs to read. brao handles `web_fetch`, so the pages Claude opens can differ between runs. |

Check `brao report overview "$REPORT"` before resuming. `design.method` identifies
`openai-graybox` or `anthropic-graybox`. `design.brao_version` records the release
at collection and `design.protocol_hash` identifies the frozen protocol.
Let the CLI check compatibility. [Recovery and budget](references/recovery.md#resume-agreement-or-ab)

**Agreement** compares Graybox with Blackbox on the original pages, scenario
by scenario. For OpenAI, supply the original snapshots with `--original-page`
to check brao's passage selection. Otherwise the replay can reuse native text.
For [decision repeatability](references/report-queries.md), count the original
and additional native dialogues. State separately how many had an identical
repeat and how many comparisons agreed. A dialogue can enter many comparisons.
**A/B** compares original pages (A) with reviewed edits (B) in Graybox. Close
agreement on the baseline rate alone cannot establish that an edit will have
the same effect in native search.

When an A/B test has already finished, [reuse its native and A replies](references/focused-studies.md#build-agreement-from-a-completed-ab-test)
with `brao report agreement` before proposing another paid run. Label the result
as a retrospective check and keep any reviewed revision separate. Check factual
coverage in both boxes. For **Awaiting verification**, [verify the saved
replies](references/recovery.md#recover-pending-facts-in-retrospective-agreement)
before considering a new collection.
When a seller asks whether a simulated lift could carry over to native search,
[open Sensitivity to simulation bias](references/focused-studies.md#sensitivity-to-simulation-bias)
below the final answer in the A/B report or read `turns.final.sensitivity` in
`brao report compare`.
Explain how much extra bias would erase the estimated lift and how much
would bring its lower interval limit to zero. Label both as conditional.

## Choose a collection and sample

| Question | Collection |
|---|---|
| What happens in specified buyer journeys or survey paths? | `brao run scenarios` starts each selected assignment independently. A reserved `control` is excluded by default when other scenarios exist. |
| Does it matter if the buyer states two requirements together? | Compare two [named scenarios](references/focused-studies.md#could-wording-or-grouping-matter) with `brao run scenarios --buyer-mode scripted`. Keep the wording, order and closing identical. |
| Does question order matter? | `brao enumerate` starts a fresh dialogue for every order in each repeat. Keep the same closing and check its reach. |
| Does the original simulation reproduce native behavior? | `brao run agreement` compares graybox with native replies per assigned scenario. |
| Does a page edit change the outcome? | `brao study test` compares B with A on the same buyer questions in graybox. |

For named scenarios and orders, `--buyer-mode scripted` asks the scheduled
questions. `adaptive` can skip unsuitable follow-ups. Both apply the closing
rules. The flag overrides `buyer_mode` in YAML, which defaults to `adaptive`.
Use the same mode for planning, collection and resume. Modes have separate
starts and reports within the study budget.

For a new design, use [control and smoke](references/pilot.md#control-and-smoke)
to discover rivals, check routing and estimate cost. Then try a separate pilot
of 5–10 repeats per variant if affordable. Review correct and unresolved entity
matches, ranks, actual closing options, verification coverage and page reads.
Report any blockers before scaling. Keep pilot outcomes separate from a fresh test.

- **Explore** with the funnel and Autodiscovery when the seller wants to find
  patterns. Start with a small pilot. Omit `analysis` if there is no primary
  question. Reaching the same precision with simultaneous funnel intervals
  can require substantially more dialogues and a larger budget than a focused
  fixed comparison. With a primary plan, both exploratory views remain available
  on the same dialogues at no additional collection cost.
- **Fixed** is the default for planned comparisons. For scenarios and orders,
  declare `analysis.primary_comparisons`. For pairs, choose one primary metric
  and turn. Set confidence and precision or sample size in advance. Collect
  the full target and report the interval, even if wider than requested.
- **Sequential** is for decisions that can change during collection. For example,
  stop a page test early on evidence of improvement within a fixed budget.
  Check the actual stopping rule and worker batch size. Monitoring spend and
  errors alone is compatible with a fixed design.

For [primary comparisons](references/study-yaml.md#primary-comparisons), match
the selectors in planning and collection. Add `--enumerate` to sample planning
for orders. Use `--budget-usd` on the planner to estimate affordable precision.
For pairs use the [matched pilot method](references/focused-studies.md#plan-a-fixed-effect-from-a-paired-pilot).

```sh
brao validate "$STUDY" --strict
brao plan sample-size "$STUDY" --buyer-mode "$MODE"
brao run scenarios "$STUDY" --buyer-mode "$MODE" --dry-run
```

Choose `MODE` first and specify `--provider` when needed. For orders, preview
`brao enumerate "$STUDY" --buyer-mode "$MODE" --dry-run` instead. Check the
funded count. To collect, replace `--dry-run` with `--approve-usd "$APPROVED_USD"`.
`--repeats` and `--pairs` include saved assignments. Use `--jobs` within the
configured concurrency limit. Then [check completion](#check-completion-after-every-collection-pass).

## Interpret the evidence

Read the declared primary results first. Report counts, denominator, unknowns
and confidence intervals for each conclusion. Count independent dialogue starts.
Explain the sign of the difference and whether the interval excludes changes
that matter to the seller. If it spans zero, the direction remains uncertain.

- Recommended includes an endorsement with a prerequisite. It implies Mentioned.
  A feature description alone is a mention. Use Hits@k for position. Inspect
  the whole reply when assessing a conditional offer, backup or rejection.
- Compare assigned scenarios before conditioning on observed questions. Earlier
  replies can determine who reaches a closing. Report reach and actual options.
  Treat gaps found by scanning [Autodiscovery](references/scenarios.md#autodiscovery)
  as exploratory. Confirm a selected hypothesis on fresh starts.
- Trace a surprising result to the buyer's words, the assistant's reply and
  the relevant web events. Quote both sides. A URL in search results does not
  establish a page read. A page read alone cannot establish that the assistant
  received or used a particular fact.

## Check facts and test a change

[Audit page access and extraction](references/verification.md#audit-pages-before-collection)
with `brao web audit "$STUDY" "$PAGE_URL" --dry-run`. In a dialogue, `verify`
selects replies and `scope` selects evidence. Use `sources` for local URL
checks and `factual` for a dated claim. Compare the same claim on the same URL
and turn across available stages. A missing measurement is unknown.

For a page test, select the assignment and primary metric before collecting.
Check [Agreement](references/focused-studies.md#check-graybox-agreement) on
the original pages. Review native reads and the exact passage delivered.

Save one [hypothesis](references/focused-studies.md#one-hypothesis-across-pages)
with all target URLs. Obtain the named reviewer's confirmation of facts and
the seller's approval of B. Give Agreement and A/B their own budgets. Inspect
[edit exposure](references/focused-studies.md#edit-exposure) before scaling.
Keep all assigned pairs in the estimate. Describe the result as a simulated
effect. Confirm native impact separately after publication.

## Present the results

1. Answer the seller's question in their language. Name the company, model and
   scenario. Give the counts, unknowns, interval and actual spend. State what
   the evidence supports and what remains uncertain. For discovery, show when
   the product first appeared without a buyer prompt. Quote a relevant reply.
2. Link to the [interactive HTML report](references/report-queries.md#locate-the-stage-files)
   and offer to open it. If the seller asks to see it, run `brao report open "$REPORT"`
   for that exact collection and buyer mode. Keep the local server running
   while they inspect it and share the URL printed by the CLI.
3. Give a short route to the evidence using the actual view, scenario labels,
   metric and turn. For example, in **Compare scenarios**, select the two
   orders, choose **Recommended** and open the count under **Final answer**
   to read the replies. For a planned difference, point to **Primary comparisons**.
   In Agreement, start with **All scenarios** when available and select one
   scenario to follow the conversation. In A/B, explain the sign of B minus A.
   Report the direction of the effect and the achieved precision separately.
   A positive lower bound supports an improvement. To support an improvement
   above a business threshold, the lower bound must exceed that threshold.

Keep `funnel.html` and `report.json` together. If the seller opens the HTML
file directly, tell them to select the adjacent JSON file when prompted.
Review private data and third-party text before sharing outside the study.

## Study and report terms

| Term | Meaning in brao |
|---|---|
| Provider | The service running the assistant under study. Use `openai/` for ChatGPT or `anthropic/` for Claude in `models[].assistant`. The corresponding CLI options are `--provider openai` and `--provider anthropic`. |
| Box | The [search setup](#how-blackbox-and-graybox-work) used for a dialogue. It stays the same even on a turn without a search. |
| Arm | A page A/B serves original pages in A and reviewed edits in B. Both arms use graybox for the same provider. |
| Buyer path | A sequence of buyer questions. In the funnel, Branch A and Branch B are the paths or sets of paths selected for comparison. Both can come from the same arm. |
| Report group | A numbered view in a saved question graph. Find the provider and box or arm in `brao report overview "$REPORT"` and pass that view's `group` number to `--group`. |
