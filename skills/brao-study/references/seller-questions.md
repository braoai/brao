# Seller questions in Codex and Claude Code

**Contents**

- [Set up the seller's working files](#set-up-the-sellers-working-files)
- [Prepare the buyer study](#prepare-the-buyer-study)
- [Product facts](#product-facts)

Use these interactions to turn a buyer brief or scenario questions into a study. Use the seller's company, competitor
names and budget. Only ask for decisions that are still open.

| Host | How to present a question |
|---|---|
| Codex | Use the session's native user-input tool. Some sessions expose `request_user_input_async`. Others expose `request_user_input` in Plan mode. Follow the tool's current schema. If the result arrives asynchronously, wait for the seller's submitted answer before applying that choice. |
| Claude Code | Use `AskUserQuestion` for each dependent choice. The native text entry accepts names, numbers or a correction. Multiple selection works for a set of rivals when the host offers it. |

When the native picker is unavailable, ask the same question in chat. Preserve the
seller's answer where it affects the saved study.

## Set up the seller's working files

Start from the [complete buyer YAML](../assets/study.yml) and its [field reference](study-yaml.md).
The [Smartsheet example](../../../examples/smartsheet/study.yml) keeps the study, provider
settings and entity registry together. Copy them into the seller's folder and set
`budget.pricing` to your pricing file. For a standard vendor shortlist omit
`answer.extractor_prompt`. The example's custom prompt separates product names
from plan and view names. Resolve each relative path from its declaring YAML file.
The packaged skill includes the referenced inputs. Leave the packaged files unchanged.
For a portable funnel, begin directly with `brao report overview ./report`.

Find the seller in the registry, or add an ID under `entities`
with their confirmed attributes, alternative spellings and domains. Copy the ID to `company`. For a
name collision, confirm which product and domain the seller means. Set `name`,
`storage.url`, `storage.blobs` and `report.out` for the new study. Ask which assistants the
seller wants to study. Give each a `models` entry in `study.yml` with its exact
`assistant` ID and `reasoning` level. Assign a `buyer` to judge follow-ups and
an `extractor` from a different provider to read recommendations and contextual
mentions. Assign a `verifier` for factual checks. Show the seller the expected
spend for the roles used in this run. Check each API key variable named in the file
referenced by `provider_config` for those roles and any search adapter in use.
Keep key values in the local environment.

Here is a brief fragment for a buyer who actually supplied this wording.

```yaml
modules:
  opening: {text: We send app emails.}
  logs: We need delivery logs.
  decision: {selection: decision, question: "Which tools would you consider?"}
scenarios:
  full_brief: [[opening, logs, decision]]
  delivery_logs_first: [[opening, logs], decision]
control: full_brief
```

Keep the buyer's exact wording for obligations and preferences. Set `STUDY`
to the seller's YAML and run `brao validate "$STUDY"`. Preview the assigned journeys with `brao run scenarios "$STUDY" --dry-run` and review the opening, follow-ups and closing. For independent question orders use `brao enumerate "$STUDY" --dry-run`. For spontaneous discovery, apply the following conversation-based rule
to the new brief before collection.

## Prepare the buyer study

When the seller supplies a brief, keep the original in the study folder in its supplied format.
For a pasted brief, save its exact wording as `brief.txt`. Propose a module for each reusable
clause and group them in source order when the seller wants a one-message control.

When starting from a conversation, use the questions the seller already gave. Fill gaps with
prompts such as “What would your buyer type first?”, “Which requirement would they bring up
next?” and “How would they ask for a decision?” Offer concrete wording when the seller is
unsure. Show the resulting buyer messages in order, including any conditional final question.
The approved wording goes straight into `modules` and the journeys into `scenarios` in
`study.yml`. If the seller has a buyer survey, import its respondent-level paths. [Scenario choices](scenarios.md)

- **Research question.** If the seller asks “Does asking about cost first change
  how often we make the final shortlist?”, propose two orders with the same
  requirements and closing. Compare `recommended` at `final` if the seller means
  any recommendation, or `hits@3` if they mean the top three. Record the agreed
  comparison in [`analysis.primary_comparisons`](study-yaml.md#primary-comparisons)
  before the main run. Preview the sample and cost. Adding primary metrics or
  turns can increase the required sample. Keep other questions exploratory.
- **Company and competitors.** Resolve a seller-supplied name against the registry. For
  an organic buyer dialogue, ask “When may the buyer compare your company with a rival?”
  Offer **After a mention** first (recommended), **After a recommendation**, and
  **Open question only**. For named scenarios, the first two choices generate a module under `modules` with
  `selection: mentioned`, `conditions.company` set to the chosen status, and
  `conditions.alternatives: {min: 1, status: mentioned}`. Use `max_options: 3` for the
  seller plus up to two eligible rivals and record the reviewed question with `{options}`.
  Put that part last in the chosen scenario. A known unmet condition ends the dialogue.
  Offer `fallback: decision` if the seller wants the buyer to ask an open question in that case.
  The open-only choice ends the scenario with `decision`. Save any priority names the seller supplies in
  their preferred order. For a prespecified comparison in a named scenario,
  use `selection: fixed` with the requested `competitor`. For Enumerate, mark up to
  three buyer-selected rivals as `main_competitor`.
- **Study settings.** When needed, collect provider choices, dialogue depth and budget
  with the same picker. A free-text amount supports an exact USD ceiling. Keep the stage
  and amount visible when asking for spending approval. Use previously granted approval
  for the same scope. An unanswered or auto-closed question grants no new budget.
- **Company or product names that contain common words.** Check whether the full
  name or any registered alias also occurs in everyday language. For a product
  called “Example”, **Match names and aliases** can count “for example” as a
  product mention because it matches whole words regardless of case. Show the
  seller a similar phrase in the buyer's language and recommend **Check the
  context** so the extractor can distinguish a product reference from ordinary
  usage. Apply the chosen method to the whole study before the first control or smoke.
- **Already answered.** If the seller pasted their provider choices or rivals
  along with the brief, save them directly. Show any ambiguous clauses for correction.
  After intake, validate `study.yml` through the existing CLI and preview the study.

For the **After a mention** choice in a named scenario, put this block under the study's `modules`.
The cap includes the seller. With three options the buyer can name up to two rivals.

```yaml
modules:
  mentioned_rivals:
    selection: mentioned
    fallback: stop
    max_options: 3
    conditions:
      company: mentioned
      alternatives: {min: 1, status: mentioned}
    question: "Considering {options}, which would you try first for our workflow, if any, and why?"
```

With **After a recommendation**, change `conditions.company` to `recommended`.
A seller can supply `priority: [SendGrid, Mailgun]` inside the comparison part.
The seller and a rival can appear on different turns. brao accumulates purchase options
across earlier assistant replies in that conversation. A rival that the assistant rules
out becomes ineligible until a later reply puts it back into consideration. Priority
orders the eligible names. brao fills the remaining places by seeded draw.
The presentation order of the selected names is sampled separately for each start.

For a prespecified scenario comparison, set `selection: fixed`, `competitor` and a neutral question with `{options}` in its final part. For brief-wide enumeration, put the chosen names in the study's `competitors`
list with `main_competitor: true`, then use `selection: fixed` with a question
containing `{company}` and `{competitor}`. Up to three marked rivals produce
separate comparison paths for enumeration. The scenario dry-run prints the comparison template and its fallback when applicable.
Keep a rival discovered in the control distinct from one chosen by the seller. If
the seller wants to test a newly discovered rival, set up the new path before
freezing the main collection and measure it on fresh conversations.

Codex documents interactive planning and Claude Code documents its question picker.
[Codex interactive planning](https://developers.openai.com/blog/run-long-horizon-tasks-with-codex)
and [Claude Code question behaviour](https://code.claude.com/docs/en/tools-reference#askuserquestion-tool-behavior).

## Product facts

Use Codex's available user-input picker or Claude Code's `AskUserQuestion` in the seller's
language. When they supply YAML, accept that file. For the questionnaire, allow free text
and ask for as many facts as the seller wants to record. Use these prompts one at a time.

- “What should buyers know about the product, including details beyond this brief?”
  Accept a list in the text field. Capabilities, integrations, onboarding, pricing,
  limitations and deployment details can all suggest a page edit.
- “Which plans, regions or versions do these statements apply to?” Ask about ambiguous
  claims only. Preserve the seller's actual qualifications and exclusions.
- “Is there a document or URL for any of these statements?” Save the seller's own
  attribution. Record their statement as the source when they have no external citation.
- Show the resulting statements for editing. Offer **Add another fact**, **Edit a fact**
  or **Finish intake**. Save the agreed answers as a private `seller.yml` with a `facts`
  list. A plain string is enough, or use `statement`, `id`, `evidence_url` and `scope`.
  Run `brao check facts init STUDY --intake seller.yml --out draft.yml`.
- Separately offer **Use seller facts** or **Research more sources**. Only on the second
  choice ask for source files/URLs, model, whether to search the web, and the budget.
  Explain that the model reads the supplied documents. Preview `brao check facts discover
  STUDY --draft draft.yml --source FILE_OR_URL --model MODEL --dry-run --out enriched.yml`.
  Repeat `--source` as needed. Web discovery uses a search engine configured under
  `search_engines` in the provider file. If several are configured, select one with
  `--engine brave` or `--engine google_serp`. Check the price, credentials and rights
  to store search results before enabling web discovery.
  For supplied sources only, add `--no-web` and omit `--engine`. A supplied
  URL still needs to be fetched. Local files work as sources. Replace `--dry-run` with
  `--approve-usd "$FACT_USD"` for the live discovery and review `enriched.yml`.
- Show each claim, scope, provenance and any conflicting or unread sources. Obtain the
  reviewer's explicit choice and name before `brao check facts confirm STUDY DRAFT --by NAME
  --out confirmed.yml`. Read the IDs from the reviewed draft or enriched file.
  Repeat `--accept ID` for a subset. Use a fresh filename for each
  output. Put the confirmed path in `facts.sheet` of the page check when planning a test.
