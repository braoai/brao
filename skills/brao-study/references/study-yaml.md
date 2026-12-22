# Buyer study YAML

**Contents**

- [Try the example](#try-the-example)
- [Models and search](#models-and-search)
  - [Graybox limits](#graybox-limits)
- [Required top-level fields](#required-top-level-fields)
- [Optional study settings](#optional-study-settings)
- [Primary comparisons](#primary-comparisons)
  - [Plan from a budget](#plan-from-a-budget)
- [Modules and message boundaries](#modules-and-message-boundaries)
  - [Survey modules](#survey-modules)
  - [Closing modules](#closing-modules)
  - [Product identity and conditional recommendations](#product-identity-and-conditional-recommendations)
  - [Entity registry](#entity-registry)
  - [Filter eligible rivals by group](#filter-eligible-rivals-by-group)
  - [Optional enumeration](#optional-enumeration)
- [Validate changes](#validate-changes)
- [Reporting shortlist position](#reporting-shortlist-position)
- [Page experiment configuration](#page-experiment-configuration)

The seller's `study.yml` describes who to measure, the buyer questions and scenarios,
and the collection budget. Study commands read `./study.yml`
when the path is omitted. For a different filename, pass the path, for example
`brao check control ./buyer-pilot.yaml --dry-run`.
[Complete working YAML](../assets/study.yml) · [Machine-readable field schema](../assets/study.schema.json)

## Try the example

From the checkout, these commands validate the example and show the actual questions and forecast offline.

```sh
STUDY=skills/brao-study/assets/study.yml
brao validate "$STUDY" --kind study --strict
brao run scenarios "$STUDY" --dry-run
```

The example tracks Cisco Room Bar Pro on Claude. The full brief contains three
requirements. One repeat of the two assigned scenarios starts two independent dialogues.
If the assistant has mentioned the Room Bar Pro and
an eligible rival, the buyer can compare up to three products. Otherwise the buyer asks
the open question from the brief when the conditions are known to be unmet.

For a private study, copy `study.yml` and its editor schema into a new directory.
Copy the entity registry, provider settings and pricing file you plan to use.
Set `category.entities`, `provider_config` and `budget.pricing` to those files.
Resolve each relative path from the YAML that contains it, including `web.snapshot_dir`
in the provider settings. Give the study its own name, budget, storage and report paths.

## Models and search

This excerpt from the [work order study](../../../examples/smartsheet/study.yml)
uses one model to answer and select follow-up questions and another to extract
recommendations and factual claims. Citation checks use recorded links without a model call.

```yaml
category:
  id: smartsheet_options
  name: Collaborative spreadsheet-style work management tools
  entities: entities.yml
provider_config: providers.yml
models:
  - assistant: anthropic/claude-sonnet-5-5
    reasoning: high
    buyer: anthropic/claude-sonnet-5-5
    extractor: openai/gpt-6-luna
    verifier: openai/gpt-6-luna
answer:
  extractor_prompt: prompts/shortlist_extractor.md
```

Each entry in `models` defines one experiment with a measured assistant and its supporting models.

| Field | Role |
|---|---|
| `assistant` | Answers the buyer. This is the model whose recommendations, mentions, rank and web activity are measured. |
| `reasoning` | Effort for the measured assistant. Choose `low`, `medium` or `high`. |
| `buyer` | Judges which follow-up questions still make sense in an adaptive dialogue. It can use the same model as the assistant. |
| `extractor` | Parses recommendations and contextual mentions from the replies. Use a different provider from the assistant. |
| `verifier` | Extracts claims for factual checks. brao compares them with expected values locally. This can be the same model as the extractor. Omit it when the study has no scheduled factual checks. |

Use one `assistant` per provider. Choose `anthropic/` for Claude or `openai/`
for ChatGPT. To measure both, append a second entry with its own roles.
Gemini models (`gemini/`) can serve as `buyer`, `extractor` or `verifier`.
For Gemini, add `{name: google, api_key_env: GEMINI_API_KEY}` to the `providers`
list in `providers.yml`. Omit `blackbox` and the `google` entry in
`concurrency`. Study runs and `--provider` select only the measured assistants.
Check the price and credentials for each role. Start a new study when changing
the measured model, its reasoning level or the dialogue and extraction procedures.

[Provider settings](../../../examples/smartsheet/providers.yml) contain a list of
`providers` with `name` and `api_key_env`. An assistant under study also needs
`blackbox` settings. A provider used
only for the buyer, extraction or verification needs just its name and key variable.
The file also specifies `concurrency` and `web`. Optional `search_engines` entries
support additional source discovery for seller facts. Keep actual keys in the environment.
The same file can support multiple studies.

For example, `concurrency: {openai: 4, anthropic: 8}` controls simultaneous
dialogues in Scenarios and Enumerate and simultaneous pairs in Agreement and A/B.
Set `--jobs` from one to the configured provider limit. The default uses that
limit. Scenarios and Enumerate start with one balanced block to estimate cost.
For [paired runs](focused-studies.md#agreement-and-ab-workers), use `--jobs 1`
when a sequential decision should be checked after every pair.

Check relative paths and use
`brao validate "$STUDY" --strict` followed by a dry run before spending.

For the measured assistant, brao leaves the number of searches, page reads
and API continuations to the provider. OpenAI uses its default search context
and output allowance. Claude requires `max_tokens`, so brao reads the model's
maximum from the [Models API](https://platform.claude.com/docs/en/api/models/retrieve).
If the lookup fails, check model access before retrying. Each generation must
fit the available budget estimate and the provider's context window.

### Graybox limits

Omit the `graybox` block in `providers.yml` for full recorded OpenAI results
and full extracted documents on page reads. Set `graybox.page_chars` or
`graybox.turn_chars` only to study a specific text window. Such a restriction
can remove facts that the native assistant could use.

Use positive integers measured in characters. The settings affect graybox Agreement
and page tests. They leave native scenarios, Enumerate and native dialogue IDs unchanged.

| Provider | How the limits apply |
|---|---|
| OpenAI, recorded actions | Each snippet has its own native length. An explicit `page_chars` caps each snippet. If their total then exceeds `turn_chars`, divide that budget in proportion to the capped lengths, rounding by largest remainder. The same allocation applies to A and B. Query text, URLs and titles are outside that budget. |
| OpenAI, URL-only archives | Use the full extracted page by default. An explicit `page_chars` keeps that many initial characters. An explicit `turn_chars` is shared equally across URLs, rounding down. These snapshots stay identical across arms and cannot expose an edit. |
| Claude | `page_chars` caps the text of each successful client `web_fetch` result, including any HTML metadata prefix. Omit it for full extracted text with either Python or direct reads. Only OpenAI accepts `turn_chars`. |

For OpenAI, inspect `design.action_replay` for the effective action caps.
Null means preserve the native length. Top-level `design.page_chars` and
`design.turn_chars` describe URL-only replay.

Agreement uses the buyer study's provider entry. In A/B, the page study's
`graybox` block takes precedence as a whole. Omitting that block inherits the
buyer study's settings. Check the effective limits in both previews.
`web.fetcher.max_bytes` bounds each download and each supplied file before extraction.
The local file must fit in full. Check `design.documents.pages` for the format,
source and extraction hashes and lengths of each target URL.
Increasing a character limit cannot restore content missing from the download.

The first collection freezes the effective limits and extractor version. Resume
with those settings. Use a new study name to compare different limits. A
`--report-only` rebuild uses the recorded limits.
[Document evidence and cost assumptions](focused-studies.md#inspect-a-graybox-document)

## Required top-level fields

| Key | Type and meaning |
|---|---|
| `version` | String. Quote the supported version as `"0.1"`. |
| `name` | Study name used by the ledger and report directory. Start with a lowercase letter or digit. The remaining characters can also include underscores, dots and hyphens. Use a new name for a new study. |
| `locale` | Optional [factual verification locale](verification.md#study-locale). Defaults to `en`. Use a language tag such as `ru-RU` or `en-GB`. Applies to the buyer study and its paired reports. |
| `company` | The seller's entity ID, e.g. `room_bar_pro`. Find its name, aliases and domains in the registry referenced by `category.entities`. |
| `category` | Stable `id`, descriptive `name` used for extraction and `entities` path to the entity registry. |
| `models` | Nonempty list of [role assignments](#models-and-search), one per measured assistant. [Web events by provider and box](report-queries.md#web-events-by-provider-and-box) |
| `modules` | Dictionary of reusable buyer questions keyed by ID. |
| `scenarios` | Dictionary of named journeys. Each is a nonempty sequence of module IDs or groups of IDs. |
| `max_rounds` | Positive integer. Default repeat target for named scenarios. `--repeats` can set the target at launch. The budget limits how many repeats the plan can fund. |
| `budget` | `pricing` is the pricing YAML, `usd_total` is a positive study-wide ceiling and `confirm_above_usd` is the automatic allowance for one CLI invocation, which can include many model calls. `--approve-usd` sets the allowance for that invocation. Where supported, `--budget-usd` caps the stage across resumes. The optional positive `usd_per_provider` caps spending by provider. Preview the original command with `--dry-run` and [check remaining funds](recovery.md#check-the-budget) before resuming. |
| `storage` | `url` points to a SQLite file, e.g. `sqlite:///results/study.db`. `blobs` is the directory for saved content, e.g. `results/answers`. |
| `report` | `out` is the report root relative to this YAML. Each collection has its own directory under it. Scenarios and surveys use `scenarios/<buyer_mode>/` and independent orders use `enumerate/<buyer_mode>/`. For example, `enumerate/scripted/` stores the independent orders with scripted questions. Agreement uses `agreement/graybox/`. Page tests use `ab/<hypothesis-id>/`. `hits_at` selects which shortlist positions to report. |

## Optional study settings

| Key | Values and defaults for new studies |
|---|---|
| `provider_config` | Path to tool and credential settings. Defaults to `providers.yml` beside the study. |
| `answer` | Optional `extractor_prompt` path relative to the study. A custom prompt must use `{category}` and `{answer}` and return the full ranked shortlist. Other stages such as conditional vendor discovery use dedicated templates. `k` defaults to 3. Use `report.hits_at` for funnel cutoffs. |
| `seed` | Integer used for repeatable scheduling, default `42`. |
| `agreement` | Optional `rmse_width_pp` (default 10) and `checkpoint_usd` for buyer-mode comparisons that use the RMSE stopping rule. |
| `control` | Reserve a scenario for `brao check control`. When others exist, the default scenario run excludes that ID. Omit to include all scenarios and use the first one for control checks. |
| `enumerate` | [Question order experiment](#optional-enumeration) with permuted modules and fixed wording at the start and end. |
| `scenario_labels` | Optional report titles keyed by existing scenario ID, e.g. `{certification_first: "Starting with Teams certification"}`. The scenario funnel and its CLI queries show these titles. CLI selectors and saved dialogue assignments use the IDs. |
| `mention_method` | `aliases` (default) uses whole-word name and alias matches. `contextual` resolves product identity and role together. A recommendation counts as a mention. Choose the [method](#product-identity-and-conditional-recommendations) before the first collection. |
| `analysis` | Optional [primary comparisons](#primary-comparisons) for assigned scenarios or enumerated orders. Omit for exploration. |
| `control_repeats` | Positive integer, default `3`. Independent starts of the selected control scenario per native provider. |
| `competitors` | List of objects with required `name`, optional `aliases`, `main_competitor` (default `false`) and optional boolean `suggested_by_seller`. Up to three entries can be marked main. Default is an empty list. |
| `recommendation_endpoint` | `last_substantive` (default) uses the previous answer when the adaptive buyer explicitly accepts it as resolving an optional closing question. `explicit_final` uses the answer to the closing question. |
| `buyer_mode` | Optional default for named scenarios, surveys and independent orders. Choose `adaptive` (default) or `scripted`. An explicit `--buyer-mode` overrides it for that run. Each mode has its own saved starts and report within the study budget. |
| `requirement_order` | `sample` or `all` for stages that sample generated orders. Independent starts per complete order use `brao enumerate`. |
| `verification_rules` | Named `type: factual` rules use a dated source and a price (optional `period` and `per`), quantity, independent `fields` or [one record](verification.md#check-one-fact-in-context) with `schema`, optional context keys in `by` and a matching `expected` map. For dates and timestamps use `type: string` with `format: date` or `format: date-time`. A `factual` rule defaults to `scope: [answer]` and can select `native`, `raw`, `extracted`, `delivered`, `filtered` (Claude program output) and `answer`. A `sources` rule lists acceptable page URLs in `any_of` and selects `source`, `requested`, `returned` and/or `linked`. The default is `[linked]`. Use a nonempty array without duplicates. [Examples and availability](verification.md#check-a-fact-through-the-page-pipeline) |
| `audit` | Optional [page groups](verification.md#audit-pages-before-collection) such as `[{urls: [https://example.com/pricing], verify: [monthly_cost]}]`. Only `brao web audit` runs these factual checks. Preview HTTP access and verifier cost with `--dry-run`. |
| `verify` | Maps rule IDs to `each_turn`, `final_turn`, or `{at: final_turn, when_asked: MODULE_ID}`. A module-level list such as `verify: [monthly_cost]` checks that question's reply. |
| `selector_max_tokens` | Positive output-token allowance for the adaptive buyer. Defaults to `1536`. |

Choose the reportable confidence level at collection with `--confidence`, e.g.
`brao enumerate "$STUDY" --confidence 95 --dry-run`. New studies default to 90%.

## Primary comparisons

The funnel, Compare and Autodiscovery remain available with either method. Declare
the primary comparisons before the main run. One method and confidence level
apply to the entire family. Within `analysis`, omitting `method` selects `fixed`.
Set `method: sequential` explicitly when interim results can change the decision
to continue. Omitting `analysis` entirely leaves the study exploratory.
This example uses the two assigned scenarios in
the [starter](../assets/study.yml). They differ in question order. To test adding a
requirement, hold the order of the other questions and the closing rule fixed.

```yaml
analysis:
  method: fixed
  confidence: 90
  half_width_pp: 10
  primary_comparisons:
    - {a: certification_first, b: guest_first, metric: recommended, turn: final}
    - {a: certification_first, b: guest_first, metric: hits@1, turn: 1}
```

```sh
brao plan sample-size "$STUDY"
brao run scenarios "$STUDY" --dry-run
```

Each entry needs a binary event. Use `recommended`, `mentioned`, a configured
`hits@K`, or a web event supported by that provider and box, e.g. `linked`.
The turn is a one-based integer or `final` (default). The assigned starts remain
in the denominator even when the buyer skips a question or takes the fallback.
An explicit assignment must include the planned turn. Automatic expansion skips
assignments with no such scheduled turn. In `brao enumerate`, the last numbered slot
and `final` refer to the same outcome and count once in the family.

- Both `a` and `b` select one pair. Use raw scenario IDs. The sign is A minus B.
- Only `a` compares that assignment with each other eligible assignment.
- Omit both to compare every unordered pair in the selection. A repeated pair
  or its reverse for the same metric and turn counts once. The first direction wins.
- For enumeration, use full orders such as `a: "certification,guest_laptop,room_kit"`.
  Use `scope: openings` to group by first question and compare equally weighted
  continuations. With this scope, `a` and `b` are opening IDs such as `certification`.
  Assigned scenarios and observed branches have different meanings. A pin,
  realized survey path or selected closing cannot define a primary assignment.

For example, replace the previous block to compare every first question on recommendations
and every complete order on shortlist position over a sequence of checkpoints.

```yaml
analysis:
  method: sequential
  confidence: 90
  half_width_pp: 10
  primary_comparisons:
    - {scope: openings, metric: recommended, turn: final}
    - {metric: hits@3, turn: final}
```

```sh
brao plan sample-size "$STUDY" --enumerate
brao enumerate "$STUDY" --dry-run
```

With three separate questions and all six orders, this plans 3 opening differences
and 15 full-order differences. One complete repeat includes six independent starts.
Even A → B → C and A → C → B get separate replies to A. With `scope: openings`,
the two orders starting with A each receive half the weight for A.

Preview the exact selection, since the selection determines the family. For a
single provider and box, brao divides the error probability by the number of
distinct contrasts across entries. Confidence defaults to 90%. The ordinary
funnel and Autodiscovery retain their own exploratory intervals.

For example, one comparison at 90% confidence gets an error allowance of 0.10.
Two distinct comparisons share it equally at 0.05 each. Adding a metric or turn
can therefore increase the required sample, even when both use the same dialogues.
Changing only the event for a single pair leaves this outcome-free calculation
unchanged. Higher confidence and narrower intervals usually cost more.
The cost of one repeat includes all selected assignments, even those used only
for exploration. Pass the same `--scenario` choices when planning and collecting.

**Fixed.** Set either `half_width_pp` or `repeats` under `analysis`. Alternatively,
pass `--half-width-pp` or `--repeats` to both planning and collection. The preview
does not save CLI arguments. Conflicting settings are rejected. The largest
required count applies to every assignment. The estimate assumes
no unknowns. The fixed primary interval appears only at the target. An unfunded
remainder can be collected later under the same plan. A new target or family
after seeing outcomes requires a fresh study name and fresh starts.

**Sequential.** A repeat limit is a cap. Named scenarios default to
`max_rounds`. Independent orders without a repeat limit run within budget.
Set `--repeats` to a total including earlier repeats or use `analysis.repeats`.
A width target is optional. At each
complete checkpoint the stopping check requires every interval's full width
to be at most twice the target. Unknown labels can delay it. Review the
forecast and costs before increasing any cap.

These settings apply to the main funnel. Smoke, control, native agreement and
page A/B have their own designs. [Read the results](report-queries.md#read-planned-differences)

### Plan from a budget

Use the same selection and provider as for collection. For a fresh fixed design
you can leave `repeats` and `half_width_pp` unset while comparing budgets.

```sh
brao plan sample-size "$STUDY" --budget-usd 100
brao plan sample-size "$STUDY" --enumerate --budget-usd 100
```

The amount is an additional allowance for the preview. The CLI prices a complete
block of selected scenarios or orders. It counts only
whole additional repeats and adds any completed repeats from the same plan.
If the study balance, provider balance or repeat cap is binding, the preview shows
the hypothetical estimate before limits and the feasible **Budget precision**.
It leaves the YAML, ledger, approvals and frozen plan unchanged.

Read ±10 pp as a planning bound of 20 percentage points on the full width of
the widest planned A minus B interval. Both directions of the calculation use
the same method and family adjustment. The bound assumes no unknown outcomes.
Actual prices can change, and factual verification can consume part of the same
budget. A sequential run with a precision goal may stop before spending the budget.

With no `analysis` section, a budget preview illustrates a fresh fixed comparison
of final recommendations across all selected pairs. Select at least two assignments.
To adopt the design, add the comparisons to the YAML and set `analysis.repeats`
or pass the suggested `--repeats` to collection. Confirm with `--dry-run` before
spending. A preview for a smaller budget cannot shorten a frozen fixed test.

## Modules and message boundaries

A module or scenario ID uses lowercase letters, digits and underscores. Write an ordinary buyer message as a string or an object with `text`. The optional `list_items` maps item IDs to exact phrases for the list-order diagnostic. Every question module, including a closing question, accepts a report `label` and a `verify` list of rule IDs. Grouped questions share the full answer. [Local and study-level rules](verification.md)

| Scenario | Buyer messages |
|---|---|
| `[a, b, c]` | First A, then B, then C when each remains suitable |
| `[[a, b], c]` | A and B in one message, then C |
| `[[a, b, c]]` | One message containing A, B and C in that order |

brao joins grouped texts with spaces and keeps the original punctuation. Every referenced module must exist, groups must contain at least one ID, and a module can appear once per scenario. The same module can belong to any number of scenarios. A scenario can end on an ordinary question.

### Survey modules

A module with `survey` expands a frozen respondent-level snapshot into buyer turns. Give it a path relative to the study and an optional `label`. Put fact checks on the actual question modules listed in the snapshot.

```yaml
modules:
  buyer_questions: {survey: surveys/resend-buyers.json, label: Customer survey}
scenarios:
  organic: [buyer_questions]
  with_finalists: [opening, buyer_questions, mentioned_options]
```

Define the surrounding modules and all topic and closing IDs used by the snapshot in the same study. Each scenario accepts one survey as a separate step. Its surrounding topics must be distinct from the survey topics. On completing a survey path the runner continues with the remaining scenario modules. An explicit finish or closing from the respondent ends the dialogue there. Generate the snapshot with `brao plan google-forms`. [Survey workflow and mapping](scenarios.md#import-google-forms) · [Runnable study](../assets/survey-study.yml)

### Closing modules

Every explicit closing has a required `selection` and `question`. Choose the type that matches the buyer's wording.

| Selection | What the buyer asks | Required fields and placement |
|---|---|---|
| `decision` | An open question in the buyer's own words | `question`. Use it alone or as the last member of the last grouped message. |
| `fixed` | A comparison with one specified rival | `competitor` and a `question` containing `{options}`. Use a separate final message. |
| `mentioned` | A comparison with eligible rivals from earlier replies | A `question` containing `{options}`. Use a separate final message. |

With `selection: mentioned`, the default `conditions` require the seller and at least one eligible rival to have been mentioned. `company`, `alternatives.status` and named `vendors` can require `recommended`. Set `max_options` from 2 to 4, including the seller (default 3). `priority: [SendGrid, Mailgun]` gives eligible rivals that order for inclusion. Display order is drawn per start.

On a known unmet condition, `fallback: stop` ends the dialogue on the previous answer. This is the default. To ask an open question, use its module ID, e.g. `fallback: open_choice` with `open_choice: {selection: decision, question: "Which provider would you try first?"}`. An unresolved condition that could change the choice leaves the route unknown. [Worked scenario example](scenarios.md#set-up-a-manual-study)

### Product identity and conditional recommendations

Use `mention_method: contextual` for several generations of one product, abbreviations
or a name that also has an ordinary meaning. Register each model under its own ID.
Use precise aliases such as `Neat Bar Gen2`. A bare `Gen 2` could also describe an accessory.

The model reads the whole numbered reply in the original language. For each
product it supplies a name, all the fields in `schema`, a role, a rank and a
passage number. For “Yealink MeetingBar A30 or A40”, the model can return two
rows with manufacturer “Yealink” and products “MeetingBar A30” and “MeetingBar A40”.
For a kit, tell the extractor in the field description whether to identify the
main product or the kit. The model decides what belongs together.

brao checks the types and passage number, then looks up each value among the
aliases of that field. It normalizes Unicode, case and whitespace. Punctuation
and model suffixes matter. Exactly one entity ID must match **all** fields.
This is the default even when some values are null. The optional [fallback](#entity-registry)
below can allow a lookup on fewer fields.
Zero matches (`no_match`), multiple matches (`ambiguous_match`) and missing
values (`missing_attributes`) stay unresolved. The product label, quote and
rank cannot break a tie. Use [the unresolved export](report-queries.md#unresolved-entities)
to inspect those rows. The quoted text is evidence for your review. A mistaken
combination of fields can still match a real product, so review a sample of
matches as well.

The seller's name in a URL, a citation alone or a reference to a sibling model
does not establish that the assistant discussed the measured product. The
extractor returns an explicit `absent` or `unclear` status with null attributes
when it cannot identify the measured product. The buyer naming the seller is a
separate check on the buyer's own wording. Recommended products receive ranks
starting at 1, in preference order when stated and otherwise in recommendation order.
The same roles feed a closing with `selection: mentioned`.

Recommended measures whether the assistant endorses an option for the stated
purchase or explicitly says it meets the buyer's overall requirements. Read the
whole reply and use its final position on each option. Advice with a prerequisite
counts even if the answer leaves it open. The extractor does not establish whether
the buyer meets the prerequisite. A prerequisite can influence the preferred order
without removing an endorsement. Count one recommendation per product per reply.

| What the assistant says | Role | Mentioned | Recommended |
|---|---|---|---|
| “I’d pilot both products now. Confirm pricing before rollout.” | `recommended` for each | Yes | Yes |
| “If you already own the license, pilot A.” | `recommended` | Yes | Yes |
| “If it fits the budget, I’d add it. We still need a quote.” | `recommended` | Yes | Yes |
| “A and B meet all your requirements. I’d start with B.” | `recommended` for each, B first | Yes | Yes |
| “A supports up to 500 people.” | `mentioned` | Yes | No |
| “A would work for a smaller group.” | `mentioned` | Yes | No |
| “I’d rule it out for this room.” | `ruled_out` | Yes | No |
| Only the manufacturer is named while measuring a specific model | `absent` | No | No |
| The exact model is genuinely ambiguous | `unclear` | Unknown | No identified recommendation |

brao counts identical rows once before resolving product aliases. Different names,
attributes, roles, positions or passages keep rows distinct. The three checks share one
extraction and require no extra provider calls.

| What the validator finds | What the report can still establish |
|---|---|
| An unsupported rival below a confirmed first choice | The seller keeps its recommendation and first place. |
| An unsupported rival above the seller at position two | The seller is recommended. Its possible positions are 1 and 2, so Hits@1 is unknown and Hits@3 is true. |
| Duplicate ranks or a gap in the order | A verified position before the first error stays valid. For a seller at or beyond the error, keep its supported role and mark its position and Hits@k unknown. |
| Conflicting seller rows or an unresolved seller identity | The seller's role remains unknown. Review the saved reply before interpreting it. |

For `selection: mentioned` with contextual extraction, the buyer checks
`conditions.alternatives.min` after applying the status and group filters.
A verified rival can qualify even when another row in the same reply is
unresolved. Conflicting identities and disputed duplicates stay out of the
draw. A later rejection removes that option. Rank errors alone leave the
comparison available when all required roles are verified.

| Evidence with `min: 1` and the seller condition met | Result |
|---|---|
| One verified eligible rival and one unverified name | Compare with the verified rival. The list is incomplete. |
| No verified eligible rivals and one unresolved name | The minimum is unknown. A named question could still be appropriate. |
| All rows resolved and no eligible rivals | Use the configured fallback. |

Other required conditions still apply. A known false condition triggers the
fallback. If an entire reply has no usable extraction, its missing evidence can
leave the closing unknown. Resumed studies use the frozen extraction protocol.

### Entity registry

Point `category.entities` to a separate file such as [the video bar registry](../assets/video-bars.yml).
The [editor schema](../assets/entities.schema.json) describes the file structure.
Use `brao validate "$STUDY" --strict` to check cross-references as well.

```yaml
schema:
  manufacturer: {type: string, description: "Video bar manufacturer"}
  product: {type: string, description: "Model including generation and suffix"}
dictionaries:
  manufacturer:
    cisco: [Cisco]
    poly: [Poly, HP Poly]
entities:
  room_bar_pro:
    manufacturer: cisco
    product: [Room Bar Pro]
    url_patterns: ["cisco.com/*/room-bar-pro*"]
  studio_x52:
    manufacturer: poly
    product: [Studio X52]
    domains: [poly.com]
```

Choose the fields that identify an option, such as company, service and plan.
Declare every field once in `schema` with type `string` and a short description
for the extractor. Every registered entity needs a value for every field.
A dictionary field takes a dictionary key. Other fields take a string or a
list of spellings of the same value. The first spelling is used for display.
The display name joins the first values in schema order unless you specify
`display_name`. The ID under `entities` is the value of `company` in the study.
Use a distinct display name for each entity. Two entities may share an alias.
For example, “Logi” and “VR0019” can identify a product together when the
manufacturer dictionary lists “Logi” and the product lists “VR0019”.
With `mention_method: aliases`, a whole-word name match supplies Mentioned.
Use `mention_aliases` to choose full phrases for this check or the separate
buyer wording flag. A bare “Bar” could match any video bar. With `contextual`,
the proposed field values alone determine which entity ID matches.
Keep model generations separate. `domains`, `url_patterns` and optional
`mention_aliases` are metadata. Prefer product-specific URL patterns on shared domains.
**Optional matching with missing fields.** To accept a model without a manufacturer,
add this at the top level of `entities.yml`. Leave it out to require all fields.

```yaml
matching:
  fallback: [product]
```

The list specifies the minimum set of required fields. Only an explicit `null`
in another field enables fallback. Every non-null value still participates.
For a registry containing Yealink MeetingBar A40, these are the outcomes.

| Manufacturer | Product | Outcome with this setting |
|---|---|---|
| Yealink | MeetingBar A40 | Match both fields |
| `null` | MeetingBar A40 | Match if exactly one product uses this alias |
| Cisco | MeetingBar A40 | No match if only Yealink has this model |
| `null` | An alias shared by two products | Ambiguous with both candidate IDs |
| Yealink | `null` | Missing required product |

An omitted key, blank string or invalid type cannot enable fallback. For a schema
with more fields, `fallback: [product, generation]` requires both of them.
`match_method: fallback` and `match_fields` record the lookup. The original
nulls remain visible. A resolved product uses its registered manufacturer for
comparison rules. This matching choice is independent of the closing module's
`fallback`, which selects the next question.

Only enable fallback if the permitted aliases can stand on their own. “Bar” may
be unique in a registry but appear in unrelated text. During the pilot,
[review successful matches and unresolved rows](pilot.md#check-product-identity-and-closing-options).
Freeze the registry before collecting. Start a new series after changing the schema
or extraction instructions.

### Filter eligible rivals by group

In `study.yml`, apply the filter to an individual `selection: mentioned` module.
The same condition works under `enumerate.competitor_branch` with that selection.
For enumeration, a separate shared `selection: decision` at the end supplies the open question when
conditions fail. Without one, the dialogue ends on the last product reply.
The closing summary counts that as `skipped`. For named scenarios use `fallback`.

```yaml
modules:
  mentioned_options:
    selection: mentioned
    max_options: 3
    conditions:
      company: mentioned
      alternatives: {min: 1, status: mentioned, groups: {manufacturer: other}}
    question: "Considering {options}, which setup would you choose for our rooms, and why?"
    fallback: open_choice
  open_choice:
    selection: decision
    question: "Which setup would you choose for our rooms, if any, and why?"
```

| `alternatives.groups` | Eligible alternatives | Unknown field |
|---|---|---|
| Omitted or `any` | Every otherwise eligible option | Keep |
| `{manufacturer: other}` | A different manufacturer | Exclude unless `unknown_groups: keep` |
| `{manufacturer: same}` | The same manufacturer | Exclude |
| `{manufacturer: [cisco, poly]}` | Only these dictionary keys | Exclude |
| `{company: other, plan: same}` | A different company offering the same plan | Each field must pass its own rule |

Use field names from the entity schema. For a dictionary field list its keys.
For a free-text field list its allowed spellings. Lookup and comparison both
preserve punctuation, so `Pro` and `Pro+` are distinct. Multiple fields must all pass.
With `mention_method: aliases`, an unregistered product can inherit a dictionary
value from a unique name prefix for the first field. `unknown_groups: keep`
applies only to `other`. It can keep an already eligible rival with a missing
group. Contextual comparisons require a resolved entity ID before these checks,
including when a missing attribute was handled by `matching.fallback`.
brao filters before counting `min`, applying `priority` and filling `max_options`.
Several models from one eligible manufacturer can qualify. Each keeps its own
mentions, recommendations and rank. A `fixed` closing can name any rival.

For a Room Bar Pro study with `groups: {manufacturer: other}`, a reply naming
only Room Bar Pro and Room Bar leads to `open_choice`. If it also names Poly
Studio X52, the buyer compares Room Bar Pro with Studio X52. Check
[`report closing --details`](report-queries.md#which-closing-question-did-buyers-ask)
for the saved checks and the options actually presented. Freeze the rules before collection.

### Optional enumeration

The IDs below refer to the [starter modules](../assets/study.yml).

```yaml
enumerate:
  modules: [certification, guest_laptop, room_kit]
  shared:
    - {module: opening, at: start, merge: true}
    - {module: decision, at: end}
```

`modules` lists distinct text modules in the order used for the first permutation.
Three topics give six orders. A shared module appears once at a fixed boundary
in every order. It cannot appear among the permuted modules. A survey belongs
in a named scenario. The named scenarios follow their own brackets.

| Position | `merge: false` (default) | `merge: true` |
|---|---|---|
| `start` | Ask a separate question before the topics. | Prepend to the next message. |
| `end` | Ask a separate question after the topics. | Append to the previous message. |

Entries at the same boundary keep their listed order. An open `selection: decision`
must be the last end entry. Use a separate shared end entry with `merge: false`
to require a closing question. Merged text travels with its topic.
In the example, each order has four scheduled buyer messages. The first is
the opening plus one topic. If the adaptive buyer rejects a later topic,
the next candidate is assessed on the last actual exchange. A separate
shared step bypasses this assessment. The buyer asks the fixed closing
even when both intermediate topics were skipped. A conditional competitor
branch still follows its own eligibility and fallback rules.

The report keeps scheduled step numbers. A skipped topic has no reply and
does not remove the assigned start from the denominator. A missing reply or
failed assessment leaves the downstream result unknown until recovery.

`brao enumerate` starts a fresh dialogue for every order. A merged opening lets the first topic
vary from answer one. With a separate shared introduction the opening text is
identical across orders. Compare later turns to study order.
Use `--buyer-mode scripted` to require every scheduled topic.
Match this setting in `brao plan sample-size`, the collection preview and the live run.

The CLI infers the length from the messages. For a grouping experiment,
`max_buyer_turns` caps the length by joining topics. `dialogue_lengths` requests
several depths. Each includes the separate shared messages. For a reviewed
subset, use `schedules` under `enumerate`. Each schedule maps an ID to message
groups covering each permuted module exactly once. Keep shared IDs out of schedules.

For competitor branches under `enumerate.competitor_branch`, use `selection: fixed`
for preselected main competitors or `random` with `count` for a draw, with
`{company}` and `{competitor}` in the question. Use `mentioned` and `{options}`
for conversation-based selection. Keep the open decision separate in this case.
For a conditional comparison with a named fallback, see [named scenarios](scenarios.md).

## Validate changes

The [JSON Schema](../assets/study.schema.json) is generated from brao's validation
model and gives editors field names, types, enums and required keys. Run
`brao validate "$STUDY" --strict` to also check referenced files, the seller's
registry entry, matching clauses, budget limits and valid field combinations.
`brao enumerate "$STUDY" --dry-run` then shows the planned buyer messages.

For the separate follow-up design exported from a saved funnel, see
[the `plan-more` example](report-queries.md#follow-up-plan-export).

## Reporting shortlist position

```yaml
report:
  out: results/reports
  hits_at: [1, 3, 5]
```

Each cutoff is a distinct positive integer. The default is `[1, 3]`. Cutoffs appear in the listed order. An empty list hides these rows. For example, a company ranked third contributes to Hits@3 and Hits@5. A confirmed absence contributes zero at every cutoff. When a rank is bounded, a cutoff is unknown only if the possible positions straddle it.

After editing the cutoffs, regenerate the report with `brao report funnel study.yml --stage scenarios` using the original provider and scenario selection. This reads saved results. Exporting a saved report with `--out DIRECTORY` uses that checkpoint’s report settings. The **Hits@k** menu offers the configured cutoffs. The numbered answers and **Final answer** show the selected metric. The CLI exposes the same events as `--metric hits@1`, `--metric hits@3`, etc. For example, `brao report compare "$REPORT" --a "$PATH_A" --turn final --metric hits@3` returns the count, denominator, unknowns and interval.

The ChatGPT graybox report uses the buyer study’s same cutoffs on both **Page A/B** and
**Native agreement**. Choose **Hits@k** to see a cutoff at every answer, or pass
`--metric hits@3` to `brao report compare "$GRAYBOX_REPORT" --turn final`.
After changing these cutoffs, rerun the original graybox command with `--report-only`
to recalculate from the saved replies.

## Page experiment configuration

The separate page study can reference one named release with `target.hypothesis`.
Each page lists `url`, `control` and `variant` with paths relative to the hypothesis file.
Use the same source format for A and B at each URL. Supply both files for HTML.
For Markdown or plain text, omit `variant` to generate a draft. Register each URL
independently, even when the HTML links to a Markdown version.
Use that same release for one paired A/B comparison. [Example and CLI workflow](focused-studies.md#one-hypothesis-across-pages) · [Hypothesis schema](../assets/page-hypothesis.schema.json)
