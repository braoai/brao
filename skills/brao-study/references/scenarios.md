# Named buyer journeys and survey paths

**Contents**

- [Set up a manual study](#set-up-a-manual-study)
- [Import Google Forms](#import-google-forms)
  - [Design the questionnaire](#design-the-questionnaire)
  - [Create and inspect the snapshot](#create-and-inspect-the-snapshot)
  - [Run a named scenario](#run-a-named-scenario)
- [Read the scenario funnel](#read-the-scenario-funnel)
- [Autodiscovery](#autodiscovery)

## Set up a manual study

Define the questions once under `modules` and refer to their IDs in top-level scenarios.

```yaml
modules:
  opening: {text: "Which video bars should we consider for a Microsoft Teams room?"}
  certification: Which products are certified for medium rooms?
  guest_laptop: Can guests use the room camera and microphones over one cable?
  decision: {selection: decision, question: "Which products would you try first?"}
  mentioned_rivals:
    selection: mentioned
    priority: [Poly Studio X52]
    conditions: {company: mentioned, alternatives: {min: 1, status: mentioned}}
    question: "Considering {options}, which would you try first?"
    fallback: decision
  vs_poly:
    selection: fixed
    competitor: Poly Studio X52
    question: "Considering {options}, which would you try first?"
scenarios:
  full_brief: [[opening, certification, guest_laptop, decision]]
  certification_first: [[opening, certification], guest_laptop, mentioned_rivals]
  direct_comparison: [[opening, certification], guest_laptop, vs_poly]
  single_question: [guest_laptop]
scenario_labels:
  full_brief: All requirements in one question
  certification_first: Starting with Teams certification
  direct_comparison: Comparing two specific models
control: full_brief
```

The example sends the control in one message. The two comparison scenarios each have up to three turns. The first turn combines the opening and certification wording in the order written. The final module determines whom the buyer can name. A group is evaluated and asked together. Choose `--buyer-mode adaptive` to ask the first suitable remaining group after each reply. A rejected group stays excluded. With `--buyer-mode scripted`, the buyer asks every assigned group in order. Both modes apply the same closing rules. Each saved answer records the exact question and the module IDs it contained.

A fixed comparison names the seller and the specified rival. A conditional comparison reads the earlier assistant replies. brao draws the display order of the names per start and reuses it on retry. `priority` selects which eligible rivals to include. Both comparison modules must be the last, separate message. The rule runs automatically. On a known unmet condition the default is to finish on the last answer. To ask an open question, set `fallback` to the ID of a `selection: decision` module. Missing evidence that could change the choice leaves the closing unknown.

A standalone `selection: decision` module is asked automatically. It can also end a grouped message, as in the one-message control above. When the scenario ends with ordinary topics, the last actual reply is the final answer. `single_question` therefore asks exactly one question. Include each scenario's opening explicitly if wanted.

Preview with `brao run scenarios "$STUDY" --dry-run`. Use a repeatable `--scenario certification_first` to select assignments by name. By default brao runs all scenarios. If you reserve a `control` and other scenarios exist, it skips the control. Without a reserved baseline, `check control` follows the first scenario. Set `scenario_labels` to describe the task in the report. Use the original IDs in commands. `--repeats N` is the total starts per assignment including saved starts. Use `--jobs` within the provider ceiling and the usual `--approve-usd` allowance.

## Import Google Forms

### Design the questionnaire

Give respondents one shared buying situation. Create one single-choice question per conversation turn, or a multiple-choice grid with one row per turn. Ask “What would you ask first?” and then “After asking that, what would you ask next?” Offer topics in the buyer's language. Ask each person to use a topic at most once. Retain one row per respondent so brao can count what followed the **entire** preceding sequence. Per-position totals cannot recover those transitions.

Choose the actions the survey should measure. Use the same labels across turns. Leave later questions optional when someone can finish early.

| Respondent chooses | Mapping value | Result during collection |
|---|---|---|
| A product topic | A text module ID | Ask that module's question and use the new reply to evaluate continuations. |
| Ask for a recommendation | `"@decision"` or a closing module ID | Ask the open question and finish. The shortcut uses the open module named `decision` or the sole open module. Use a specific ID when several are available. |
| Compare the finalists | A `fixed` or `mentioned` module ID | Apply that module's comparison and fallback rules and finish. |
| Finish the conversation | `"@stop"` | End the whole dialogue immediately. An initial stop asks zero questions when the survey opens the dialogue. |
| Move on to the next part of the interview | `"@continue"` | Return to the scenario. Filling all the survey steps with topics has the same effect. |
| Missing or uninterpretable response | Blank or `"@unknown"` | Exclude the incomplete submission from the distribution and count it in `incomplete_responses`. Trailing blanks after an explicit ending are valid. |

Both early finish and recommendation are optional survey choices. A survey containing only topics runs to the end of its paths. brao never assigns positive weight to an unobserved exit. When importing, a repeated topic, unknown label or filled step following a terminal choice identifies a response to correct.

### Create and inspect the snapshot

`brao plan google-forms` accepts a Forms **edit URL**, a Drive **folder URL**, a local **CSV**, or a local directory containing one responses CSV. In Forms use **Responses → More → Download responses (.csv)** and unzip the download if necessary. If a local folder holds several CSVs, pass the desired file. The local import needs no Google credentials. [Google Forms response export](https://support.google.com/docs/answer/139706)

For an online source set `BRAO_GOOGLE_ACCESS_TOKEN` to an OAuth access token for an account authorized to read responses. Enable the Google Forms API and use the scopes `https://www.googleapis.com/auth/forms.body.readonly` and `https://www.googleapis.com/auth/forms.responses.readonly`. Folder lookup also uses the Drive API and `https://www.googleapis.com/auth/drive.metadata.readonly`. When several forms are present, choose one with `--form FORM_ID`. Repeat `--step` in chronological order using unique headers, question titles or, for online forms, question IDs. For a grid use its row title or `Grid title [Row title]`. [Forms responses API](https://developers.google.com/workspace/forms/api/reference/rest/v1/forms.responses/list) · [Drive file listing](https://developers.google.com/workspace/drive/api/reference/rest/v3/files/list)

From the study directory, with the buyer's module IDs already defined:

```sh
brao plan google-forms study.yml ./responses \
  --step "First question" --step "Second question" --step "Third question" \
  --mapping mapping.yml --out surveys/resend-buyers.json
```

The mapping is a flat YAML dictionary of exact response labels. For example:

```yaml
Editing our email templates: templates
Looking up an undelivered message: delivery
I would ask for a recommendation: "@decision"
I would finish here: "@stop"
```

The command prints every observed complete path, its count, percentage of complete responses and ending. Add `--json` to read `paths[].scenario`, `count`, `share_pct` and `ending` programmatically. A path with zero buyer questions has a null scenario. Each nonempty bracketed list can also be used as an ordinary named scenario to collect independent starts on that priority order. Selecting a single list changes the population from the whole survey to that assignment. The snapshot contains module IDs, counts, endings, study name and incomplete count. Save it alongside the study. A later import can use a new filename; continue an existing collection with its original distribution.

### Run a named scenario

```yaml
modules:
  buyer_questions: {survey: surveys/resend-buyers.json, label: Buyer survey}
scenarios:
  customer_led: [opening, buyer_questions, mentioned_options]
  manual: [opening, templates, delivery, mentioned_options]
```

Supply existing definitions for `opening`, the topic IDs and the closing. Use `[buyer_questions]` for a standalone survey, `[opening, buyer_questions]` for a common opening, or `[buyer_questions, mentioned_options]` to add a seller-defined closing. One survey module can appear as its own step in each assignment. Keep the surrounding topics distinct from those inside its snapshot. The path to the snapshot is relative to the study YAML. Apply `verify` to the underlying question modules. The survey module itself never sends a question.

```sh
brao run scenarios study.yml --scenario customer_led --scenario manual --repeats 10 --dry-run
brao run scenarios study.yml --scenario customer_led --scenario manual --repeats 10 --approve-usd "$STUDY_USD"
brao report overview "$REPORT"
brao report compare "$REPORT" --a scenario:customer_led --b scenario:manual --turn final --metric recommended
```

Ten repeats here request ten independent starts in each assignment. The survey draws one path per start. With `--buyer-mode scripted`, each draw uses all observed choices at that prefix and their original frequencies. With `--buyer-mode adaptive`, the simulator first assesses the available topics against the conversation. brao draws from the remaining empirical counts; an explicit recommendation or stop keeps its observed weight. If 60 buyers chose B after A, 30 chose C and ten stopped, excluding B gives C a 30/40 chance and stopping a 10/40 chance. When the questionnaire offered no early finish and the simulator rules out every observed topic, brao uses the original counts for that step and records `required_continuation`. If the questionnaire did offer a finish and no observed continuation is suitable, the dialogue ends with `no_suitable_continuation`. A sampled, explicit respondent stop is recorded as `survey_stop`. For online imports the importer reads the offered choices. For CSV, include the finish label in the mapping even if nobody chose it. A recorded stop also establishes that the option was offered. A technical failure remains eligible for diagnosis or recovery.

Inspect `surveys_by_scenario` in the overview for intended path counts and the complete and incomplete respondent totals for each assignment. In the HTML, expand **Survey paths** under the assigned scenario. Use **Next questions** or `brao report transitions` for what the simulated buyers actually did. A report containing one survey assignment also shows the intended and observed shares together in its Top paths list. Mixed collections keep each survey's denominator separate. Reuse the same selection and snapshot to add starts. The separate `--survey FILE` shortcut runs the snapshot alone, with an implicit end after its last topic.

**Runnable synthetic example.** The 12 sample submissions give 11 complete responses across five paths. After certification and guest access, four respondents chose equipment and two requested a recommendation. All three respondents who opened with equipment and then asked about guest access chose to finish. The other submission was incomplete. [Study YAML](../assets/survey-study.yml) · [CSV](../assets/google-forms-responses.csv) · [Mapping](../assets/google-forms-mapping.yml) · [Expected snapshot](../assets/surveys/video-bar-buyers.json)

```sh
ASSETS=skills/brao-study/assets
brao plan google-forms "$ASSETS/survey-study.yml" "$ASSETS/google-forms-responses.csv" \
  --step "First question" --step "Second question" --step "Third question" --step "Fourth question" \
  --mapping "$ASSETS/google-forms-mapping.yml" --out "$ASSETS/surveys/video-bar-buyers.json"
brao run scenarios "$ASSETS/survey-study.yml" --scenario customer_led --scenario fixed_order --repeats 2 --dry-run
```

## Read the scenario funnel

One HTML contains **Scenario funnel** for one branch, **Compare scenarios** for two and **Autodiscovery** for scanning the collected results. The scenario outline shows the buyer’s questions vertically. The saved rule supplies the closing label, for example **Open recommendation**, **Resend and mentioned competitors** or **Resend vs Postmark**. The receipt retains the exact wording and order of names.

Open **Next questions** under any numbered answer. Shares use all starts in the selection. **No next question** counts dialogues that ended at that answer, including an unmet comparison with `fallback: stop`. An actual fallback question appears under **Open recommendation**. **Ended before this turn** counts starts that had already finished. **Continuation unknown** indicates missing evidence. Select a count to inspect its reasons and replies.

Pin a path in order. With one opening you can pin its continuation under **Answer 1**. With several openings select one under **Opening question** first. After each pin, the next answer offers its own continuations. Select a filled pin to undo that step and its descendants, or **Clear pin** to restore the full selection. A pinned **No next question** ends the numbered rows for that side. **Final answer** stays visible. In comparison the other side can continue, with a dash on the side that ended. Tables sort by descending Branch A share and let you select Branch B to sort by its share.

**Final answer** uses the last substantive reply in each finished dialogue. If the third reply always answers a dedicated closing question, the funnel shows **Answer 1**, **Answer 2** and **Final answer**. When one branch received a third product question, its **Answer 3** remains visible. A branch that only received its closing there points to **Final answer**. If a single branch mixes product and closing replies at turn 3, **Answer 3** includes both and identifies how many were closings. **Reached** counts saved replies. Unknown outcomes contribute to the displayed range of possible rates. A technical interruption can leave the endpoint unresolved.

Survey runs open on all survey starts. The Top list shows **Survey · intended** for the path and closing chosen by respondents and **Study · observed** for the path and closing actually reached. Taking a fallback can move a simulated dialogue to another row. The remaining row includes paths outside the list and unresolved starts. Autodiscovery scans all observed paths, including their closings, independently of the Top limit. A comparison of actual paths describes the subset that reached each path. The provider’s early answer helped determine that subset. For an edit hypothesis, inspect the replies and check the proposed change on fresh starts. [Montgomery, Nyhan and Torres](https://doi.org/10.1111/ajps.12357)

Set `REPORT` to the saved `routes-…/` folder or its `report.json`. In `report compare`, each answer’s `next_a` and `next_b` list labels and counts in descending frequency. A `branches[].id` offers a pin from the current prefix. A filled pin also has `unpin_to`, the selection that removes it. Start with `openings_a` or `openings_b` when several openings exist. `stop_after_a` and `stop_after_b` give the turn of a pinned stop. Zero means the buyer stopped before receiving any reply.

`--turn all` follows the visible rows across both sides. For a numbered turn, `display_a` and `display_b` identify whether the row is visible for that side and how many replies at that position were closings. An explicit `--turn 3` reads the third chronological reply even when the funnel displays it under **Final answer**. In `transitions`, `choice` is the candidate picked by the routing rule and `observed_next` is the question that received a reply, a stop or an unknown continuation. Read `end_reason` and `ending.conditions` with `report closing` to explain a stop.

```sh
brao report overview "$REPORT"
brao report paths "$REPORT"
brao report paths "$REPORT" --top 5
brao report paths "$REPORT" --path scenario:certification_first
brao report compare "$REPORT" --a scenario:certification_first
brao report compare "$REPORT" --a scenario:certification_first --b scenario:direct_comparison --turn all
brao report replies "$REPORT" --path scenario:certification_first --turn 1 --next guest_laptop
brao report transitions "$REPORT" --path scenario:certification_first --turn 1
brao report closing "$REPORT" --path scenario:certification_first
brao report replies "$REPORT" --path scenario:certification_first --turn final
brao report closing "$REPORT" --path scenario:certification_first --kind decision --limit 3
brao report replies "$REPORT" --turn final --question mentioned_rivals --metric recommended --outcome yes
brao report answer "$REPORT" "$RUN_KEY"
```

In **Compare scenarios**, the observed A−B range allows for unresolved classifications. A shared dialogue ID has the same outcome on both sides. Assigned scenarios, paths and their pins use simultaneous bounds across the funnel. `overlap.same_by_design` marks selections that the frozen design establishes are identical, including all starts versus the sole assigned survey scenario. Their difference and interval are exactly zero. A rare path can have a wide interval even when many dialogues started. [NIST on simultaneous confidence bounds](https://www.itl.nist.gov/div898/handbook/prc/section4/prc473.htm)

For named scenarios and surveys, `closing --kind MODULE_ID` and `replies --turn final --question MODULE_ID` select the question the buyer actually asked. The status filters are `@stop`, `@skipped` and `@unknown`. A stop can end on a product reply. Check `end_reason`, the closing receipt and the saved prompt to explain a particular start. [Closing counts and denominators](report-queries.md#which-closing-question-did-buyers-ask)

Use `paths --top N` to reproduce the HTML **Observed paths** list. Divide each row’s
`starts` by `study_starts` for its share in the study. For survey runs, divide
`survey_count` by `survey_total` for the share among respondents with complete paths.
`other_or_unresolved` covers the starts and survey responses outside the displayed Top N.

To open the replies behind a continuation count, pass its key from `next_a` or
`next_b` to `replies --next`, using that side’s path and answer number. For example,
`--turn 1 --next guest_laptop` returns the **first** replies after which the buyer asked
about access. Use `--next @stop` for **No next question**, `--turn opening` for
the opening choice, and `--turn final` for **How it ended**. Pinning the branch
is optional. Use the resulting `reply.run_key` with `report answer` to read the
text and web evidence. For per-provider metric names, see `overview.web_metrics`.

## Autodiscovery

**Conversion events** compares the share of starts showing the selected event in a particular answer. The overview gives counts for each chronological answer and for the final reply. Selecting a column sets the answer for every pair below. A dialogue can appear in several columns. Its closing reply can be both its third chronological reply and its final reply. For a seller asking “How often are we recommended at the end?”, select `recommended` and `final`. Use `hits@1` for first position and `hits@3` for any of the first three. `overview.hits_at` lists the configured cutoffs. The final rows and `report compare` use all starts in the selection. `final_ranks_and_closings.hits_at` contains the results for every enabled cutoff, including the interval and the A minus B difference when two scenarios are selected.

```sh
brao report patterns "$REPORT" --view events --turn final --metric recommended --dialogue-ids
brao report patterns "$REPORT" --view events --turn 2 --metric mentioned --scope pairs --sort descending
```

**Verifications** compares grades for the same saved fact, expected value and reply stage. It scans shared module checks by default. To inspect one, take its full ID from `report overview` under `verification_rules`. Use `--status match` for confirmed correct and `--status mismatch` for confirmed incorrect. Both use starts assigned the check. A case that occurs in only one branch can still supply evidence for that branch. Study-wide checks on individual replies appear under **Final answer → Verification**.

```sh
brao report patterns "$REPORT" --view verifications --read final_answer --dialogue-ids
brao report patterns "$REPORT" --view verifications --rule "$RULE_ID" --read module_answer --status mismatch
brao report patterns "$REPORT" --view verifications --rule "$RULE_ID" --scope closings --path "$ASSIGNED_SCENARIO" --min-starts 3
```

Use `--sort absolute` for the largest gaps in either direction, `descending` for the highest A−B and `ascending` for the lowest. `negative` keeps pairs whose observed gap stays below zero even when unresolved grades or events take either value. This filter uses the observed gap. Read `difference_pp.interval` for sampling uncertainty. Choose a saved `--confidence` from `report overview`. CLI output supports `--limit` and `--offset` when many paths qualify.

| Group by | Which buyers enter a group |
|---|---|
| `--scope branches` | All starts assigned to that scenario before the first reply. Manual studies default to this grouping. |
| `--scope pairs` | Starts that completed the same observed path and ending. Survey studies default to this grouping. |
| `--scope closings` in Verifications | Group starts within one assignment (such as `scenario:certification_first`) by their recorded closing, including stops and unknowns. The same set of rivals in a different order forms one group. This view checks the final answer. Groups need three applicable starts by default. Use `--min-starts 1` to include single starts. |

Use the assigned scenarios to compare complete buyer journeys. Actual paths and closing options can depend on previous replies. A gap in those groups describes the buyers who reached them. When a finding suggests an edit, record the scenario, turn, event or verification case, numerators, denominators, unknowns and the original replies that illustrate the proposed change.

`report patterns --dialogue-ids` returns the receipts behind the selected measure. Use a finding’s `select_a` and `select_b` as keys in `evidence`. For an event, select receipts by `outcome`. For a verification, select the finding’s `rule` and the desired `status` from the saved grades. Open any returned `run_key` with `brao report answer "$REPORT" "$RUN_KEY"`. To inspect that pair’s grades and quotations together, use the same selection IDs with `brao report verification "$REPORT" --a "$PATH_A" --b "$PATH_B" --rule "$RULE_ID" --read final_answer`. This also works for the closing groups. [Inspect verification evidence](verification.md#run-and-inspect)

Each Autodiscovery interval applies to one pair at the chosen confidence. Selecting the largest gap across many pairs invites chance findings. Confirm the selected contrast on fresh independent starts. When reporting an interval from `report compare` or `report verification`, read `interval_scope`. If either selection is an observed closing group (`closing:…`) or its complement (`other:closing:…`), `per_comparison` preserves that pair’s interval. For assigned scenarios, paths and pins, `study_wide` covers the funnel’s comparisons simultaneously and can give wider bounds for the same observed rates.
