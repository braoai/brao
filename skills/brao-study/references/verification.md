# Verify facts, page reads and citations

**Contents**

- [Assign checks to replies](#assign-checks-to-replies)
- [Audit pages before collection](#audit-pages-before-collection)
  - [Check access and redirects](#check-access-and-redirects)
- [Locate a missing fact](#locate-a-missing-fact)
- [Check a fact through the page pipeline](#check-a-fact-through-the-page-pipeline)
  - [Check which pages were cited](#check-which-pages-were-cited)
  - [Check factual claims](#check-factual-claims)
  - [Totals and rates](#totals-and-rates)
- [Check one fact in context](#check-one-fact-in-context)
  - [Review disputed grades](#review-disputed-grades)
- [Study locale](#study-locale)
- [Numeric quotes](#numeric-quotes)
- [Define your own fields](#define-your-own-fields)
  - [How normalization works](#how-normalization-works)
- [Run and inspect](#run-and-inspect)
- [Interpret the block under Final answer](#interpret-the-block-under-final-answer)
- [Verification as a primary outcome](#verification-as-a-primary-outcome)

## Assign checks to replies

Define each check once under `verification_rules`. Use a question module's `verify` list for its own answer. Use the root `verify` map to select other replies. This excerpt checks the price when the buyer asks and again at the end, checks whether the final reply cites the pricing page, and checks statements about domains throughout the conversation.

```yaml
verification_rules:
  monthly_cost:
    type: factual
    module: price
    claim: Lowest monthly total for the seller under the buyer's stated conditions
    expected: {amount: 40, currency: USD, period: month}
    source: {url: "https://resend.com/pricing.md", as_of: "2026-12-03"}
  pricing_docs_cited:
    type: sources
    scope: [linked]
    any_of: ["https://resend.com/pricing", "https://resend.com/pricing.md"]
  pro_domains:
    type: factual
    claim: Sending-domain allowance and availability of additional domains on the transactional Pro plan
    fields:
      included_domains: {type: integer, const: 10}
      paid_addon_available:
        type: boolean
        description: Whether customers can purchase additional sending domains
        const: true
    source: {url: "https://resend.com/pricing.md", as_of: "2026-12-03"}

modules:
  ask_price:
    text: "One account sends 50,000 transactional emails a month across 80 sending domains. What is the lowest monthly price in USD with each provider?"
    verify: [monthly_cost]

verify:
  monthly_cost: {at: final_turn, when_asked: ask_price}
  pricing_docs_cited: final_turn
  pro_domains: each_turn
```

| Binding | Replies checked |
|---|---|
| Module `verify: [monthly_cost]` | The answer to the actual question. Modules asked together share the entire reply. |
| Root `each_turn` | Every actual assistant reply, including the last one once. |
| Root `final_turn` | The last substantive answer of each completed dialogue, including a dialogue that ended early. |
| Root `{at: final_turn, when_asked: ask_price}` | The final answer in starts assigned the price question. If the buyer skipped that question, its grade is `not_exposed`. An unresolved ending can be `technical_unknown`. |

## Audit pages before collection

Add `audit` at the root of the study. Reuse IDs from `verification_rules`.
Use a self-contained `claim` with the exact plan and workload because the
verifier reads each page without a buyer conversation.

```yaml
audit:
  - urls: [https://resend.com/pricing, https://resend.com/pricing.md]
    verify: [monthly_cost, pro_domains]
```

The example checks both facts on each page. Each group needs at least one URL
and one factual rule. Add more groups for different page and rule combinations.
The same URL in several groups is fetched once. `source.url` identifies the
reference for the expected value. The audit can test it on a different URL.
Dialogue bindings and their `scope` settings remain independent of the audit.

**Preview even a single URL.** A URL listed in `audit` can incur verifier costs
without `--verify`. URL matching ignores fragments, default ports and `utm_*`
parameters. Significant path and query differences can select a different page.
For multi-provider studies add `--provider` to both preview and execution.

Preview one URL, all declared groups, or a specific fact and a shorter text window.

```sh
brao web audit "$STUDY" "$PAGE_URL" --dry-run
brao web audit "$STUDY" --dry-run
brao web audit "$STUDY" "$PAGE_URL" --rule monthly_cost --page-chars 12000 --dry-run
```

For the selected preview only, replace `--dry-run` with
`--approve-usd "$APPROVED_USD" --out audit.json` once the cost is covered.

| Option | Behavior |
|---|---|
| Omit the URL | Run all configured groups. |
| Supply a URL | Run that page's configured checks. An unlisted URL gets a free access and extraction audit unless checks are requested. |
| `--verify` | For an unlisted URL, select factual rules with a matching `source.url`. |
| `--rule ID` | Repeat to select specific factual rules. With a URL this overrides its list. Without a URL it filters configured groups. |
| `--provider NAME` | Select the graybox extraction profile and its verifier. Required for fact checks when several assistant providers exist. |
| `--page-chars N` | Also check the first N characters of the extracted document as `preview`. Keep the full extraction for comparison. |
| `--dry-run` | Fetch live pages, check the cache and price all outstanding calls together. No model calls or saved output. |
| `--approve-usd N` | Approve verifier spending for this invocation within the study's remaining budget. Use the same page and rule options as in the preview. |
| `--out FILE` | Write one page object, or a `pages` array inside one object for multiple URLs. By default each URL has its own file under `report.out/web/`. |

Read `extraction_provider` and `extractor_version` in the saved audit. One
configured assistant provider is selected automatically. An access-only audit
with several providers and no selection uses generic extraction. To compare
providers, run once per provider with separate `--out` files. Current Claude
graybox adds the title, canonical URL and selected HTML metadata to the body
text when present. OpenAI uses the body extraction without that prefix.
Check the recorded reader version when comparing with an older run.

The verifier reads available text from complete HTML, Markdown and plain text
responses. Matching text and claim requests with the same publisher context
share extraction work. A change to the expected value alone can reuse cached
claims. Pages are fetched again on every run, so a change to the site can change
the estimate. The command never follows an alternate Markdown link on its own.

Read `verification.rules` for the expected values and `verification.rows` for
each rule, scope, grade and available supporting quotes. A `raw` match followed
by `extracted: not_stated` suggests extraction removed the assertion. Inspect the
source for hidden text. A match in `extracted` followed by `preview: not_stated`
shows the risk of that specific cutoff. A failed fetch, partial response or
missing input gives `technical_unknown`. Use a real dialogue to check `native`,
`delivered`, `filtered` and `answer`. An audit alone cannot measure these stages.

### Check access and redirects

Read the separate reports under `report.out/web/` or specify `--out FILE`.
Inspect `robots[].policies` for each agent's decision and matching rule,
and `http_status`, `status` and `received_chars` for brao's fetch.
If a relevant crawler is disallowed, give the seller the URL, crawler and
matching rule. Native visibility can still be measured.

The audit uses graybox document extraction for the requested URL. Check
`document.media_type` and `document.extracted_chars` when available. `received_chars`
counts the full extracted text by default. Set `--page-chars N` to test a shorter
window in the audit alone. The raw body and full extraction stay in
the study's private blob store.
An HTTP 200 response can contain just a loading screen. If the extracted length
looks implausibly short, inspect the saved text for the relevant section before
budgeting a page test. Check that the proposed change survives extraction too.
Compare `requested_url`, `final_url` and the language and market of the saved
page with the buyer's brief. A regional redirect can serve a different offer
even when extraction succeeds. Keep both A/B copies in the same locale and
check the original against a native read before attributing a difference to
the edit.

When graybox fetches a live page, brao checks robots.txt. brao reuses the result for the same origin when cached. With
`respect_robots: true`, an unreadable robots policy yields `robots_unknown` and the
page text is withheld. The dialogue can still have a known final recommendation.
Before budgeting a graybox pilot, audit a representative source in the collection
environment. For `robots_unknown`, check `robots[].robots_error` and `robots_status`.
A DNS failure can prevent the request from reaching the site. Check access before
attributing missing page reads to the seller or the model.

## Locate a missing fact

Track **one claim on one exact URL**. Pin the plan, date, locale and units.
Keep HTML, a linked Markdown page and a separate help article distinct. Verify
the same claim on each relevant document and inspect the surrounding quotes.
For an actual dialogue, keep the same turn, side and page read together.

| What you see | Check next |
|---|---|
| The rendered page shows a benefit but the raw text has no clear assertion | Inspect the table header, icon, image, tooltip and accessible label. An unlabelled check mark or a client-rendered card may carry the meaning. Look for an explicit statement in the help article. |
| `raw` matches and `extracted` says `not_stated` | Locate the exact quote. A hidden FAQ, script or JSON-LD can match only in raw HTML. If visible body copy was lost, check the extractor on the original page. |
| `extracted` matches and `preview` omits it | Only the simulated cutoff is implicated. Inspect an actual page read before concluding that the model missed the passage. |
| `native` matches but graybox `extracted` misses the claim | Compare the actual URL, version, redirect and region. If the baseline extractor lost the claim, fix or document that discrepancy before crediting a proposed edit. |
| `extracted` matches but `delivered` omits it | Check which passages were selected for this action. In A/B inspect both arms and confirm the specific revised sentence reached B. |
| The Claude Python input contains the claim but `filtered` omits it | Inspect the program's visible output and other reads. A direct tool call has no Python output. |
| The fact survives delivery but is absent or wrong in `answer` | Read the buyer's request, competing sources, prior turns and qualifications. A correct answer can also come from a different page or search result. |

An unavailable observation is `technical_unknown`. It cannot establish where
a fact disappeared. A `mismatch` is a conflicting claim. A `not_stated` grade
requires text that could be checked. For the seller, name the earliest supported
difference, show the quotes, and label any proposed cause as a hypothesis.
Count all assigned pairs in the A/B result, including pairs without page exposure.

If a document check returns `no_matching_page_read`, search for a stable part
of the URL, such as the article ID. Compare the URL recorded as `returned` on
that turn with the factual rule's `source.url`. A provider may record an old
address even when a browser redirects to a new one. Check both documents before
adding a separate factual rule for the observed address in the next study.
Keep the original grade unknown.

## Check a fact through the page pipeline

Use `verify` to select answers and `scope` to select evidence on those turns. This example uses a hypothetical plan. Replace the values and the reference with the seller's dated evidence.

```yaml
verification_rules:
  pro_price:
    type: factual
    scope: [native, raw, extracted, delivered, filtered, answer]
    module: price
    claim: Monthly total for the Pro plan with 50,000 emails
    expected: {amount: 20, currency: USD, period: month}
    source: {url: https://vendor.example/pricing, as_of: '2026-12-17'}
  pricing_docs:
    type: sources
    scope: [source, requested, returned, linked]
    any_of: [https://vendor.example/pricing, https://vendor.example/pricing.md]
verify:
  pro_price: each_turn
  pricing_docs: each_turn
```

| Factual scope | Evidence for the selected answer |
|---|---|
| `native` | Native page result on the recorded URL. OpenAI supplies text for a completed `open_page` or `find_in_page` result when available. Claude supplies text from a successful Web Fetch. |
| `raw` | A complete saved HTML, Markdown or plain text document before graybox extraction. Hidden text can occur here. |
| `extracted` | The saved full text after extraction and before passage selection. |
| `delivered` | The passage actually returned to the graybox caller. Inspect `delivered_to` for `python` or `model`. |
| `filtered` | Claude only. Visible standard output (`stdout`) of the Python invocation that read this page. Available in native and graybox for one or more successful reads in that invocation. |
| `answer` | The assistant's reply, with the preceding dialogue available for interpretation. This is the default. |

All factual rule shapes accept these scopes. In dialogue studies, document checks select only the normalized `source.url`. A linked Markdown alternative needs its own rule. State the plan, workload and other qualifications in `claim`. The verifier reads each document independently of the conversation. The expected value stays with the local grader. A bare price elsewhere on the page cannot establish the price for that plan.

For a Claude native scenario use `[native, filtered, answer]`. OpenAI supports `native` and `answer` on the native side. Agreement compares a native side with a graybox side. A/B supplies the original and variant graybox documents on their respective arms. A missing read, a stage unavailable for that side, a missing blob or an incomplete check gives `technical_unknown`. An available document with no relevant assertion gives `not_stated`. The answer-level result is a match if any read of the specified page matches. Inspect `evidence.items[].pages` for individual reads, grades and chunk offsets.

For Claude, compare `native` or `delivered` with `filtered` on the same turn and URL. A match in a document followed by `not_stated` in the output means the checked excerpt omitted the claim. The assistant could still get it from another source or a later program. A program can also print its own conclusions, so a match in its output alone cannot establish the source of a fact.

For a program that read multiple pages, use `brao report verification` and inspect
`evidence.items[].pages`. Group by reply, side and `program_id`. Read `input_count`
as the number of successful reads. A rejected URL supplies no document.
`output_status` grades the visible output independently. To support a match or
mismatch on the requested page, the same full normalized fact must appear in
that read. Include the plan, view, object and unit in the rule where relevant.
A number alone can describe several different limits. Never combine partial
records across pages.

| `attribution` | How to read `matching_urls` |
|---|---|
| `unique` | One distinct URL supports the fact. Several reads may share it. |
| `multiple` | Several URLs support the same fact, including copies of the same document. |
| `none` | No matching fact was found. Check `output_status` for `not_stated`. |
| `unknown` | Some evidence could not be checked or was ambiguous. The list may be incomplete. |

For example, the program prints a limit of 100,000 rows for one plan.
Only page B contains that record. For a rule targeting page A, `output_status`
can be `match` while the page has `status: technical_unknown` and
`reason: unsupported_by_selected_read`. A rule targeting B can count the
match. Even a unique candidate cannot establish which source the program used.
Count each assigned reply once, regardless of how many URLs match.

`filtered` needs the private study ledger and the saved response. It never runs archived code.
A direct read, a search in the same program (`mixed_program_inputs`), a missing or
encrypted result, empty output or a program error gives `technical_unknown`.
OpenAI has no equivalent program trace here and gives `scope_unavailable`.
Inspect the per-read reason and, when available, `program_id` and `stdout_chars`.

Preview the cost with `answers verify --dry-run`. The verifier can receive
the visible program output and, for multi-page programs, input text from other
URLs read by that program. brao checks the native text or the actual graybox
passage for that side. It reuses saved extractions with the same text, publisher
context, seller, claim, schema, verifier and extraction protocol. Changing
the expected value alone only requires local grading. The portable report omits
program code, raw output and verifier quotes for this scope.

`sources` uses the same URL evidence as [`report sources`](report-queries.md#count-url-events). Each selected event has its own grade. `source` checks the reported search source list, `requested` the request even if it failed, `returned` a confirmed page return, and `linked` the buyer-facing citation. Any one URL can satisfy each event. Use separate rules per URL to trace a single page across events. A missing event with an incomplete trace is unknown. A known absence is a mismatch. All four checks are local and free.

An OpenAI page snippet can support a `native` fact check even when the provider leaves `returned` unknown. In OpenAI graybox the replay has no independent request decision.

```bash
brao answers verify "$STUDY" --report "$AGREEMENT" --dry-run
brao report verification "$AGREEMENT" --rule pro_price
brao report verification "$AGREEMENT" --rule '@study/pro_price@delivered'
brao report verification "$AGREEMENT" --rule '@study/pro_price@filtered'
brao report verification "$AGREEMENT" --rule '@study/pricing_docs@returned'
brao report extractor "$AGREEMENT" --url https://vendor.example/pricing
```

Run the preview on the original study with its ledger and blobs. For A/B use `brao answers verify "$PAGE_STUDY" --buyer-check "$STUDY" --report "$AB" --dry-run`. The preview prices outstanding claims, including document calls. Get approval for verification before running without `--dry-run`. Selecting `raw` sends the saved text, including markup, to the verifier. Long documents use blocks of up to 24,000 characters with 1,200 characters of overlap. Review an ambiguous result when a table or qualification crosses a block boundary. Identical blocks with the same seller, claim, model and instructions share a cached extraction across reads and stages. A partial set of grades remains unknown.

Use the base rule name to inspect every stage, or copy a full ID from `rules` to isolate one. Scoped IDs append `@stage` after the field if present. Answer IDs and a standalone `[linked]` keep their base ID. HTML keeps the answer and citation views. Use the CLI for the other stages. [Inspect aggregate text and fact preservation](report-queries.md#compare-page-text-in-agreement).

### Check which pages were cited

For `type: sources` with `scope: [linked]`, list the acceptable HTTP(S) page URLs in `any_of`. One matching link anywhere in the buyer-facing reply gives `match`. brao checks structured answer citations, Markdown links and bare URLs locally, with zero model calls. A page that appeared only in search results, a fetch or the buyer's question contributes no citation. brao ignores fragments, default ports and UTM parameters when comparing URLs. Paths and other query parameters distinguish pages. List alternate destinations explicitly.

In the HTML report, **2 sources** opens the two acceptable URLs from `any_of`. One matching page is enough. Select the result or the **Cited** grade to inspect the links the assistant actually shared. In `brao report verification`, read `evidence.items[].matched_urls` for these links.

When updating an existing study YAML, move inline rule definitions to `verification_rules`, set their `type`, and list their IDs at each binding. Put conditional final checks in the root `verify` map.

With a complete answer and citation record, absence gives `mismatch`. Positive evidence gives `match` even with a partial record. When missing evidence prevents deciding, the grade is `technical_unknown`. The report includes the actual matched URLs. This check measures citation of a page. To measure whether a statement about its contents is accurate, add a separate factual rule.

### Check factual claims

The example uses the seller's December 3, 2026 reference. Record the source date and review the plan, volume and add-ons for the actual study. Optional `source.excerpt` saves the seller's quoted passage and its checksum. `source.fact_id` can identify a confirmed product fact. [Resend pricing](https://resend.com/pricing.md)

- `price` compares a decimal amount, a three-letter uppercase currency code and optional billing period (`month`, `year`, `week`, `day`, `one_time`). A quoted base charge plus an explicitly additive charge can establish the total. An unexplained range, currency or billing period can leave the result ambiguous.
- `quantity` compares a decimal value and its unit. For a count with a required unit, use `module: quantity` and `expected: {value: 10, unit: domain}` alongside the claim and source. Unit spelling preserves case for measurement symbols such as `MB`.
A comparable factual statement must be attributable to the seller. It can come from prose, a row or column of a Markdown table, or a field in a JSON reply.

### Totals and rates

A total for a given workload and the rate used to calculate it are separate claims. Specify the workload in the claim. Use a positive `per.value` and singular `per.unit` for an explicit rate. These examples show only the expected part of a factual price rule.

| Price in the source | YAML |
|---|---|
| USD 40 total | `expected: {amount: 40, currency: USD}` |
| USD 40 per month | `expected: {amount: 40, currency: USD, period: month}` |
| USD 0.90 per thousand emails | `expected: {amount: '0.90', currency: USD, per: {value: 1000, unit: email}}` |
| USD 20 per seat each month | `expected: {amount: 20, currency: USD, per: {value: 1, unit: seat}, period: month}` |

The verifier quotes the denominator separately, including a table heading where applicable. A rate of USD 0.0009 per email matches USD 0.90 per 1,000 emails. The grader compares exact ratios in the same currency, unit and billing period. It does not convert currencies or annual billing into monthly billing. A missing required basis, an incompatible period or a total compared with a rate gives `ambiguous`. Without a period, the reference accepts an unperiodized amount or an explicit one-time charge.

## Check one fact in context

Use one record when several pieces of information must belong to the same assertion.
In this illustrative example, a sheet limit depends on the view. A separate
yes/no question checks whether sorting changes the order for other users.
Replace the examples and dated sources with the seller's confirmed facts.

```yaml
verification_rules:
  grid_limit:
    type: factual
    claim: What is the maximum row count for a single sheet in each view?
    schema:
      regime:
        type: string
        description: Copy the view name alone, for example Grid View or Table View. Allow other names.
      value: {type: integer, description: Maximum rows in that view}
    by: [regime]
    expected: {regime: Grid View, value: 20000}
    source: {url: 'https://example.org/limits', as_of: '2026-12-19'}
  personal_sorting:
    type: factual
    claim: Does sorting in table view change the order for other users?
    schema:
      sort_changes_other_users_order:
        type: boolean
        description: >-
          True if sorting changes the row order displayed to other users.
          False if their order remains unchanged.
    expected: {sort_changes_other_users_order: false}
    source: {url: 'https://example.org/sorting', as_of: '2026-12-19'}
verify:
  grid_limit: each_turn
  personal_sorting: final_turn
```

- `schema` defines the fields in each assertion. Use `boolean`, `integer`, `number`
  or `string`, optionally with `format: date` or `format: date-time` on a string.
  Each field can have a neutral `description`. The verifier receives the schema,
  context field names and claim. The grader keeps `expected` local. Give it
  exactly one value for each schema field, including context fields.
- `by` lists the fields that identify the applicable assertion. Omit it for a
  single value or when all fields should be compared together. Keep at least one
  field outside `by`. A record earns one grade per check, even with multiple fields.
  For independent outcomes or a range of acceptable values, use [`fields`](#define-your-own-fields).
- `scope` selects [the text to read](#check-a-fact-through-the-page-pipeline).
  `verify` schedules the check. Neither supplies missing context. Even if the
  buyer asked about Grid View, the reply itself must support that attribution.

| Statement about the seller | Grade for `grid_limit` | Reason |
|---|---|---|
| “Grid View supports up to 20,000 rows.” | `match` | Both the view and limit match. |
| “Grid View supports up to 10,000 rows.” | `mismatch` | The view matches and the limit differs. |
| “Table View supports up to 20,000 rows.” | `not_stated` | The only assertion is about another view. |
| “Every plan supports up to 20,000 rows.” | `ambiguous` | The assertion gives no view. |
| Two different limits for Grid View | `ambiguous` | The applicable assertions conflict. |
| No row limit in the reply | `not_stated` | No value was stated. |
| A citation cannot be verified against the saved text | `technical_unknown` | Review the failure and preview a retry. |

If plan and view both matter, the same rule can require both. The following
fragment replaces `schema`, `by` and `expected` in the first rule.

```yaml
schema:
  regime: {type: string, description: Name of the view}
  plan:
    type: string
    description: Copy only the plan name, e.g. Basic, Business or Enterprise. Allow other names.
  value: {type: integer, description: Maximum rows per sheet}
by: [regime, plan]
expected: {regime: Table View, plan: Enterprise, value: 100000}
```

The verifier should extract `Enterprise` from “Enterprise only” and keep the
wording in the quote. Examples in `description` are hints. They stay fixed
for the study. A new name is allowed. Check a pilot with and without examples
if the model starts supplying names the source did not mention.
The grader ignores case and repeated
spaces in context labels. It does not merge synonyms. Other plain strings
retain case. Put case-sensitive symbols in the compared fields. A statement
that explicitly covers every plan applies to the selected plan, but it still
needs the matching view. The model interprets what the words refer to. Local
checks verify quoted spans and table or JSON locations. Review any `all`
marker against its quote. The model decides whether a phrase means every
value of that field. A mistaken interpretation can change the grade.
An unresolved assertion can leave a check ambiguous even alongside an
exact match if it might apply to the same context.

Use `brao report verification "$REPORT" --rule grid_limit`. Each item in
`evidence.items` includes the grade and reason. For a grounded answer,
`claims[i].fields` shows each value, quotation and location, and
`normalization[i]` records the raw values, normalized values and selection.
Look for `other_context`, `unresolved` or `qualified` before concluding the
assistant got a limit wrong. The grader never combines two partial records.
For document checks, inspect the associated page evidence. The privacy
restrictions on `filtered` program output still apply.

### Review disputed grades

When a seller's release notes and help page give different limits, compare the
dates, plans and rollout conditions. Check which URL the assistant retrieved on
the relevant turn. A reply can quote that page correctly and still disagree
with the reference. Record both findings and confirm the applicable limit with
the seller before testing an edit. Track each conflicting URL separately so
you can tell which page a change could reach.

Name a boolean field after the statement that would make it `true`. Define
both outcomes in its [description](#check-one-fact-in-context)
without suggesting which is correct. Missing evidence does not mean `false`.
For a `mismatch`, read the table header and cell together. A “Yes” under
“Does the order stay the same?” means `false` for a rule asking whether the
order changes. If you clarify the rule, recheck all saved pilot answers in
a separate copy, including the ones that matched.

If a plan appears only in prose and its limit only in a table, the
verifier can reject the combined record. Inspect the saved document before
concluding that the assistant missed the limit.

When the lowest price depends on an add-on, put two checks on the pricing question. Check the total for the buyer's workload with `price` and the add-on's availability on the relevant plan with a boolean field. A reply can identify the add-on and still quote a more expensive plan. Inspect both grades on that reply. A quoted limit alone can leave a yes/no claim `ambiguous`. Reading the final answer as well can show whether the assistant later corrected the quote.

Before reporting how often a plan feature was discussed, sample replies with `brao report verification "$REPORT" --rule "$RULE" --status not_stated` and open an example with `brao report answer "$REPORT" "$RUN_KEY"`. A vendor comparison can state an allowance under a plan name that the verifier failed to attribute to the seller. If you find a missed statement, report how many replies the verifier detected and link the example it missed.

## Study locale

Set one optional field at the top of the buyer's `study.yml`.

```yaml
locale: ru-RU
```

The default is `en`. brao loads [Babel's local CLDR data](https://babel.pocoo.org/en/latest/api/core.html)
for that language and region. No separate installation, download or API key
is needed. Use `brao validate "$STUDY" --kind study --strict` to check the tag.
Write prompts in the desired language. Search location is a separate setting.

This setting applies to factual checks on replies and documents, including
Agreement and A/B. It controls numeric separators, compact numbers, month
names, date order and recognized names of currencies and units. Support
depends on the language and spelling. Use ISO currency codes, explicit units
and ISO dates for references. A bare dollar sign cannot establish USD.
brao never converts currencies or measurement units.

In mixed-language evidence, explicit scale words help. A Russian study can
read “30 million” in English documentation. Without that clue, “5,000”
means 5 under `ru-RU` and 5000 under `en`. Inspect the quotation when a
verifier value disagrees with that reading. A retry may produce the same
conflict. Numeric YAML values use their ordinary numeric meaning.

In `brao report verification "$REPORT"`, each factual rule's `normalizer`
records its locale, implementation version and Babel version. Changing the
locale changes the local grade revision. A primary check freezes that revision.
For other checks, the same saved model extraction can be revalidated against
the quote. Preview the cost on a copy before regrading.

## Numeric quotes

For `integer`, `number`, `quantity` and `price`, brao checks the full number
in the original passage before comparing it with the reference. The quote
must include its scale. A value of `30` extracted from “30 million” fails
this check, even when the quote stops at “30”.

| Quoted text | Numeric value |
|---|---:|
| 30 million, 30 млн, 30,000,000 or 30 000 000 | 30000000 |
| 1.5 billion | 1500000000 |
| 1,5 миллиона | 1500000 |
| 50 thousand | 50000 |

The selected locale supplies compact forms. Explicit English and Russian
scale words are also recognized. A bare “30M” cannot prove a count.
Currency context can establish the scale in “USD 30M”. Check the unit and
billing period too, especially in rates such as “USD 2 per 1 million emails”.

To recheck a failed numeric quote, preserve the original report and run
`brao answers verify "$STUDY" --report "$REPORT" --dry-run` on a copy
with its ledger and blobs. A saved verifier response may resolve the
failure locally. Check the estimated calls before approving any retry.

## Define your own fields

Give each rule a short ID, a neutral `claim` that identifies the product, plan and scope, and a `source` with `url` and `as_of`. For separate grades, list properties under `fields`. Each field ID uses lowercase letters, digits and underscores. Use `description` when the identifier alone could be ambiguous. A module claim can default to its rule ID with underscores expanded. The built-ins take `expected` instead of `fields`.

| What the seller wants to check | Supported YAML for one field |
|---|---|
| A calendar date | `{type: string, format: date, const: '2028-08-15'}` |
| An instant in time | `{type: string, format: date-time, const: '2028-08-15T10:00:00Z'}` |
| An exact whole number | `{type: integer, const: 10}` |
| A decimal in a range | `{type: number, minimum: 0.1, maximum: 1}` |
| An explicit yes or no | `{type: boolean, const: false}` |
| One of several exact strings | `{type: string, enum: [Pro, Enterprise]}` |
| A stated value of the right type | `{type: string, minLength: 1}` |

brao accepts four scalar types with the following JSON Schema Draft 2020-12 assertions — `const`, `enum`, numeric `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`, and string `minLength`, `maxLength`. `eq` is brao shorthand for `const`. Omit constraints for a type-only check. Strings are case-sensitive. Quote a numeric-looking string such as `"10"` when the fact is an identifier. Use one field per property in a table or object. The verifier reads all of them from the original answer. [JSON Schema validation vocabulary](https://json-schema.org/draft/2020-12/json-schema-validation)

Only the field name, type, neutral description and claim go to the verifier with the conversation. The expected constants, allowed choices, bounds and source stay in the local grader. For the example above, a reply that explicitly gives ten included domains and says nothing about add-ons earns `match` for `included_domains` and `not_stated` for `paid_addon_available`. An explicit denial earns `mismatch` on the second field. A table cell saying “110 with add-on” leaves the fee unspecified. A nonboolean value extracted for a yes/no claim earns `ambiguous`, with the original quote available for inspection. Conflicting statements about the same property also earn `ambiguous`.

### How normalization works

brao checks the quoted evidence before comparing values. It normalizes both the reference and the observed values locally before checking for conflicting claims, `const` or `enum`. A plain string retains literal matching. Use `format` only with `type: string` and quote the reference in YAML.

- **Date** accepts ISO dates, English and localized month names, and complete numeric dates. `03/04/2028` stays ambiguous under `en`, means March 4 under `en-US`, and April 3 under `en-GB`. Both `15 августа 2028` and `Aug 15, 2028` yield `2028-08-15` under `ru-RU`. A bare year gives `insufficient_precision`. A different complete date gives `mismatch`.
- **Date-time** compares instants in UTC. Include hours, minutes, seconds and a UTC designator or numeric offset. `2028-08-15T12:00:00+02:00` and `2028-08-15T10:00:00Z` match. A missing zone is ambiguous.
- **Number** uses decimal comparison. Quote high-precision constants in the study locale to preserve all digits. **Integer** accepts whole values including `10.0` and never rounds a fractional count. Use numeric bounds when the acceptable measurement is a range.

Look at `evidence.items[].normalization` for `raw`, `normalized` and any unresolved reason. For price or quantity, check the associated units and quotations in `claims`. Decimal results are encoded as strings to preserve precision. In a scenario, Agreement or A/B report, open the individual grade under **Verification**. Enumerate shows the metric, counts and saved responses in HTML. Use `report verification` for its grades and supporting quotes.

## Run and inspect

Configure the rules before `brao run scenarios` or `brao check control`. brao automatically extracts the claims, checks the quoted evidence and updates the shared `report.json` for the viewer and CLI. For named scenarios and surveys it does this after each completed block. The buyer estimate in the preview covers dialogue collection. brao estimates extraction from the saved reply texts. Both phases draw from the same approval. A budget stop preserves the replies. Rerunning the same selection and total target finishes the pending checks. Report queries and `--report-only` use the saved evidence offline.

Use the first two commands below to retry or regrade a saved collection and the report commands to inspect it.

```bash
brao answers verify "$STUDY" --report "$REPORT" --dry-run
brao answers verify "$STUDY" --report "$REPORT" --approve-usd "$APPROVED_USD"
brao report verification "$REPORT" --a 'scenario:organic_choice' --b 'scenario:many_domains'
brao report verification "$REPORT" --rule ask_price/monthly_cost --read module_answer --status mismatch --limit 10
brao report verification "$REPORT" --rule pricing_docs_cited --read final_answer --status match
brao report verification "$REPORT" --rule '@study/pro_domains/paid_addon_available'
brao report answer "$REPORT" "$RUN_KEY"
```

Use the named-scenario, survey, enumerated order or control report folder in the study directory, or its `report.json`, for extraction. With one scenario collection, `--report` is optional. For a control select `control_report.json` and supply `--provider` when several providers contributed. After extraction, `brao report verification` accepts the report folder or its `report.json`. A one-message control also writes a per-provider verification funnel. For graybox agreement, supply its report and buyer study. For graybox A/B, use the page study as the first argument and add `--buyer-check "$STUDY"`. For an Enumerate report, use module prefixes from `report paths` for `--a` and `--b`. With a concrete opening in A, `--b @other` selects the remaining openings.

Use `--rule pro_domains` for all fields in the rule. Use `--rule OWNER/RULE/FIELD` for one field, where `OWNER` is the buyer module ID or `@study`.

For factual rules, set `verifier` on each measured assistant in the buyer study's [model assignments](study-yaml.md#models-and-search). It can differ from the recommendation extractor. Graybox A/B also reads the verifier from the buyer study passed to `--buyer-check`, while prices and spending limits come from the page study. Studies with only `sources` rules can omit `verifier`.

The preview shows cached claims, pending verifier calls, model and estimated spend. For pending calls it also shows the output mode. For models that support strict structured output, brao sends the response schema through LiteLLM. For other models, it requests JSON in the prompt and validates the reply locally. The schema describes how to return observations and their citations. brao checks the cited passages and grades the asserted values against the seller's reference in either mode.

Collection and extraction share the study budget. If the verifier fails, rerun with the same report. brao retries a failed factual extraction separately and passes the validation error alongside the original evidence. It reuses successful claims and buyer replies. For exploratory checks, editing only `expected` regrades compatible observations locally. For `fields`, the same applies to a date format, bound or enum change. Changes to `schema` or `by` can require fresh extraction. A change to the extraction instructions, such as adding support for price denominators, can require fresh extractions. Preserve the earlier report when correcting a rule after collection. A new field, a changed type, description or claim, or a new verifier model can require extraction. Preview before approving.

If the same quotation error recurs in a pilot, inspect the saved passage before
paying for another attempt. For a table, check whether the row and its headers
connect the product, view or plan and value. A number visible elsewhere on the
page cannot establish that connection. Keep an unsupported extraction unknown.
The CLI's `Grounded extractions` count includes valid empty claim lists. Read
the grades to find how often the answer actually stated the expected fact.

## Interpret the block under Final answer

| Grade | What it means |
|---|---|
| `match` | A grounded value satisfies the configured field schema or matches the built-in reference with comparable units, or the reply cites an expected page. |
| `mismatch` | A comparable value fails the factual check, or a complete answer cites none of the expected pages. |
| `not_stated` | No applicable value was identified for this seller and context. A value stated only for a different plan or view falls here. |
| `ambiguous` | The reply gives qualified or conflicting values, or leaves scope or units unclear. |
| `not_exposed` | The dialogue ended, or routing ruled out the module, before the buyer asked it. |
| `technical_unknown` | A reply, a terminal outcome or a grounded extraction is missing. Inspect the reason and saved receipt. |

For a module, each start assigned its check contributes one grade for the chosen reply stage. An unasked module has grade `not_exposed`. In a pooled selection, `selection_starts` counts all starts, `starts` counts those assigned this check, and `not_assigned` counts the others. The confirmed-correct rate is `hits / starts`. The observed range allows technical unknowns either value. The interval also accounts for variation across independent starts. Read `interval_scope` when quoting it. An observed closing-options group or its complement uses `per_comparison`. Assigned scenarios, paths and pins use `study_wide` simultaneous bounds.

**Verification** shows the union of checks in the selected branches. Read the owner module, full rule or field ID, saved revision and whether the grade came from the module answer or the final answer. A−B is available when these match on both sides. For example, a check of the lowest price for one sending domain and a check for 80 domains can use the same local rule name. They appear in separate rows with their own expected prices and grades. A dash in the other branch means that the check has no saved grades there.

The interval on a module rate describes sampling uncertainty for the specified rule. Inspect the quoted evidence to assess extraction quality.

For factual `each_turn` rules the columns are the selected branches. `claims_of_known` counts replies stating the claim, including ambiguous assertions, out of replies with a known grade. `correct_of_comparable` counts correct assertions out of correct plus incorrect ones. For example, 10/75 and 5/5 means ten of 75 graded replies stated the claim, five stated it unambiguously, and all five comparable statements were correct. Several replies can come from one start. These counts describe the saved replies. For other URL events, `matched_of_known` counts matches among measured outcomes. For citations, `cited_of_known` gives replies citing an expected page out of replies with a comparable link record.

To audit a result, filter by `--rule`, `--read` and `--status`, then open a `run_key` from `evidence.items` with `brao report answer "$REPORT" "$RUN_KEY"`. Each evidence item records its grade and reason, the question when available and any grounded quotes. The `rules` object supplies the expected value, source and frozen revision. Table coordinates count from one and include the header. In named scenarios and surveys, to find the largest differences across branches for the same check, use **Autodiscovery → Verifications** or `report patterns --view verifications`. [Grouping by scenario, path and observed closing](scenarios.md#autodiscovery)


## Verification as a primary outcome

Use a binary match when the business question is how often a buyer receives the
correct answer or a specific source. Check the schedule before choosing the turn.

```yaml
verify:
  monthly_cost: {at: final_turn, when_asked: ask_price}
  pricing_docs_cited: final_turn
analysis:
  method: fixed
  confidence: 90
  half_width_pp: 10
  primary_comparisons:
    - {metric: recommended, turn: final}
    - {metric: "verification:monthly_cost", turn: final}
```

Include both comparisons when the decision depends on both outcomes. The confidence
level covers the whole family. Adding a primary comparison can increase the planned
sample size. Run `brao plan sample-size "$STUDY"` before collection. For a descriptive
check, schedule the rule with `verify` and leave it out of `primary_comparisons`.

```bash
brao report overview "$REPORT"
brao report compare "$REPORT" --a scenario:short --b scenario:long --metric verification:monthly_cost --turn final
brao report compare "$PAIRED_REPORT" --metric verification:monthly_cost --turn final
```

- Use `verification:NAME` for a whole `schema` record, a built-in or a single field. For several independent `fields`, use `verification:NAME/FIELD`.
  A scoped source check uses its saved suffix, for example `verification:docs@requested`.
  Document stages remain in `report extractor` and `report verification`.
- Module checks apply to the answer to that question. Use root `verify` to check the
  final reply or every reply. Choose a rule scheduled in each compared scenario.
  Compare different positions of a question with `report compare --module MODULE`.
- For a single scenario, read `turns[0].a` in the output of `report compare --a scenario:short --turn final --metric verification:monthly_cost`.
  The `observed` range allows for unknown outcomes. The `interval` also includes
  sampling uncertainty. Check `reached` and `final_ranks_and_closings.a.end_reasons`
  when the final answer is missing. In the Verification table, intervals account
  for all scheduled rule and reply combinations and can be wider than in the main funnel.
- The numerator counts matches. Incorrect, ambiguous or omitted claims do not earn a
  match. A known skipped prerequisite is `not_exposed`. A technical failure or pending
  check leaves the outcome unknown. A dash indicates a check with no observation at
  this step. Read `verification.comparable` (match plus mismatch), `coverage_pct` and
  `accuracy_pct` alongside the rate. Accuracy is null without comparable answers.
- In Scenarios and Enumerate the primary comparison uses the same fixed or sequential
  plan and complete blocks as recommendations. Named scenarios check configured rules
  automatically. Enumerate scores local checks and cached claims, automatically paying
  only for primary verification endpoints. Use `brao answers verify "$STUDY" --report "$REPORT" --dry-run`
  to price any additional checks before approving them.
- Add `--metric verification:monthly_cost --turn final` to `run agreement` or `study test`
  to use that match in the paired decision and stopping rule. Keep the metric, turn
  and rule revision fixed on resume. A numbered turn in a paired report selects an
  ordinary answer. Select a dedicated closing with `--turn final`. The preview rejects
  a scheduled check that cannot apply at that position in a selected scenario.
  Resume the paired run to retry its primary checks within the same budget.
  Source checks use saved observations at no additional model cost. The primary fact forecast includes an allowance for both
  sides using 8,000 input bytes per claim and the output allowance. Actual prompts
  are priced before use under the remaining budget. Identical cached claims cost
  nothing to reuse. Additional non-primary fact checks are a separate operation.
