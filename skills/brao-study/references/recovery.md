# Check progress and recover a study

**Contents**

- [Check completion](#check-completion)
- [Check the budget](#check-the-budget)
- [Resume Agreement or A/B](#resume-agreement-or-ab)
  - [Recover an unasked comparison](#recover-an-unasked-comparison)
- [Recover scenario and control replies](#recover-scenario-and-control-replies)
- [Recover standalone orders](#recover-standalone-orders)
- [Regrade saved replies](#regrade-saved-replies)
- [Review unknown product metrics](#review-unknown-product-metrics)

Use the report from the exact collection and buyer mode. Keep the study YAML,
its SQLite ledger and blobs together for recovery. A portable report supports
inspection on its own. [Find the right report](report-queries.md#locate-the-stage-files)

## Check completion

Check the saved funnel after **every collection pass**, including one that exited with code 0.
A process can save a checkpoint and exit successfully with work still outstanding.

```sh
brao report overview "$REPORT"
```

Match the model, study type, buyer mode and selected assignments to the intended
run. While a collector is active, the last published report can lag behind it.
Do not start a second writer to catch up.

| Collection | What to check in the saved overview |
|---|---|
| Scenarios and survey paths | Compare `admitted`, `recorded`, `pending` and `complete_balanced_starts` with the requested repeats by assignment. `unknown_final` refers to final Recommended. |
| Enumerate | Compare `orders[].starts` with the target for each order. Check `complete_starts` and `excluded_partial_starts`. An incomplete round can have saved replies outside the published checkpoint. |
| Agreement and A/B | Read `status` and `stop_reason`. Compare `pairs` (assigned), `completed_pairs` (finished) and `planned_pairs` (target when set). Inspect `allocation` for imbalances. A sequential run can reach a stopping rule before its cap. |

For a planned scenario or order comparison, read `brao report primary "$REPORT"`.
For pairs, read `metric`, `turn`, `decision`, `known` and `unknown` inside `primary_result`.
For an Agreement pool, inspect `primary_result.by_scenario`. In a pooled page
test, use `brao report compare "$REPORT" --scenario "$SCENARIO" --metric "$METRIC" --turn "$TURN"`
for each assignment. Inspect `brao report errors "$REPORT"` for affected pairs
and steps. An empty error list alone cannot establish that all grades are known.

**Keep unfinished pairs and unknown outcomes separate.** A completed pair can
still lack a reliable grade. An unfinished pair may already have the requested
earlier answer. Read unknowns for the actual primary event and turn. Subtracting
`completed_pairs` from `pairs` measures unfinished assignments only.

Choose the next step from the evidence you have.

| What you found | Next step |
|---|---|
| A reply is missing or the buyer never asked the closing question | Check eligibility for [paired recovery](#resume-agreement-or-ab), [Scenarios](#recover-scenario-and-control-replies) or [Enumerate](#recover-standalone-orders). A reviewer cannot supply a missing answer. |
| The reply is saved and its extraction failed | Preview recovery for that collection. After any retry, check the republished report for remaining unknowns. |
| The reply is saved but Mentioned, Recommended or Hits@k is still unknown | [Export a manual review queue](#review-unknown-product-metrics). This works offline with the published report alone. |
| The extractor gave a definite grade that looks wrong | Inspect the passage and [consider regrading](#regrade-saved-replies). Manual review only accepts unknown labels. |

For example, with 30 assigned, 24 completed and 100 planned, report **24 of
100 pairs complete**, 6 assigned but unfinished and 70 still to assign.
Include the primary unknown count separately. A fixed decision remains pending
until the planned sample is ready. Report progress and the next action while
it is pending.

## Check the budget

1. Read `spent_usd` and `budget_usd` where present. Their difference estimates
   the stage balance at that checkpoint. Check costs outside this stage, including
   separate verification and other study folders covered by the same approval.
2. Once collection has stopped, preview the **original command** with `--dry-run`.
   Check the study balance, stage cap, earlier charges, pending reservations,
   eligible retries and the cost estimate. For Agreement or A/B, read **Study
   balance** and **Paired study spent**. Subtract the latter from the original
   `--budget-usd` and compare the remainder with the study balance. A preview
   can price the full sample, so check which work is already saved.
3. Bound the next invocation by the remaining authorization and applicable caps.
   A resumed `--budget-usd` includes previous stage charges. A fresh `--approve-usd`
   covers this invocation. Reserve funds for outstanding fact checks. If only
   the exported report is available, label the current balance unverified.

For Claude native search, brao waits for the complete streamed message. A broken
stream leaves that answer unknown. Check the ledger before recovery because the
provider may have billed a lost response. A reservation for an unknown charge is
part of the available budget calculation.

## Resume Agreement or A/B

In `brao report overview "$REPORT"`, record `design.method`,
`design.brao_version` and `design.protocol_hash`. Older reports can have a
null collection version. `report_brao_version` records which release built
the report. A packaging update can leave the protocol unchanged. The CLI
keeps the original run keys when resuming a compatible archive. Leave the
saved method and hash untouched.
If the CLI reports an unsupported protocol, inspect the published report with
`brao report` commands. Use a new study name and ledger for fresh collection.
Keep the same native input if the question is how the replay changed.

A report with `derived_from.study_type: ab` is a retrospective Agreement.
For pending facts, [verify the existing report](#recover-pending-facts-in-retrospective-agreement).
If the underlying replies changed,
[rebuild it](focused-studies.md#build-agreement-from-a-completed-ab-test)
from the completed A/B report in a new directory. Resume collection only
through the original study.

Check for a running collector before retrying. Keep the original native report,
scenario selection, models, metric, turn, method, page documents and target.
If the preview shows work within the approved budget, resume the same command.
An unchanged `--pairs` target includes the existing assignments. A resume can
also collect the remaining planned pairs.

- For `Incomplete` or an interrupted native dialogue, inspect the failing step
  and available saved prefix. Retry after addressing the cause.
- For `Complete with unknown outcomes`, inspect the unknowns and preview eligible
  repairs. For saved replies with unresolved product grades, follow
  [manual review](#review-unknown-product-metrics) before considering more pairs.
- If the stopping rule was met, report the decision and remaining uncertainty.
  Keep a completed fixed sample frozen even when the interval includes zero.

For Claude, a network failure during model lookup can occur before any
Messages request. If the last attempt has no charge, no saved answer and
exhausted its attempts at that lookup, the preview lists eligible Graybox
replies. Resuming permits one more attempt per affected reply under the
same budget. A lost message stream may have incurred charges and is outside
this exception.

### Recover pending facts in retrospective Agreement

`brao report agreement` works offline. A completed sample can still have
`awaiting_extraction` on one side. The original A/B may have checked A and B
while the corresponding Native replies have no saved factual grades.

Use the page study that collected A/B, the original buyer study and the
derived Agreement folder. Save a copy first if you need the earlier grades.

```sh
brao answers verify "$PAGE_STUDY" --buyer-check "$STUDY" --report "$OUT" --dry-run
brao answers verify "$PAGE_STUDY" --buyer-check "$STUDY" --report "$OUT" --approve-usd "$VERIFY_USD"
brao report verification "$OUT" --rule "$RULE" --read final_answer
brao report overview "$OUT"
```

Check the estimate against the remaining approved fact budget before the second
command. Matching claim extractions and saved page reads can come from either
ledger. Only the verifier can make new model calls. Costs go to the A/B study.
The selected Agreement updates in place, preserving reviewed answer labels.
Check both boxes for pending grades, rejected quotes and unavailable page text.
An unsupported quote stays unknown. A fact omitted from a reply is `not_stated`.

### Recover an unasked comparison

A missing competitor list can block a conditional closing even if the seller's
own recommendation is known. In the original paired `--dry-run`, look for
**Native comparisons eligible for recovery** and the listed pair IDs.
This applies to extra native starts collected
inside Agreement or A/B for named scenarios with the original buyer plan available.
The imported source report stays unchanged. For standalone orders use
[Enumerate recovery](#recover-standalone-orders).

A retry needs an `unknown_closing` with the earlier replies saved, no closing
question asked, no final outcome yet and extraction attempts left. The collector
reuses the recorded route and survey draws. If the restored evidence meets the
rule, the buyer asks the comparison. A known unmet condition uses the configured
fallback or ends the dialogue. Exhausted or ambiguous cases can remain unknown.
Repairs use the same slots. Rebuilding the report alone makes no calls.

## Recover scenario and control replies

Start with the command for the collection that produced the unknown. Add the report's
`--provider` if needed. Match the recorded `--buyer-mode` on `brao answers recover`,
`brao answers reextract` and `brao report funnel` when a study has multiple runs.
For example, `brao answers recover "$STUDY" --stage enumerate --buyer-mode scripted --json`
inspects only the independent scripted starts. These previews read saved data at zero API cost.

| What produced the result | Preview |
|---|---|
| Named scenarios or survey paths | `brao answers recover "$STUDY" --stage scenarios --json` |
| Independent orders from `brao enumerate` | `brao answers recover "$STUDY" --stage enumerate --json` |
| Control with a failed extraction in a saved reply | `brao check control "$STUDY" --retry-extraction --dry-run` |

For named scenarios and surveys, read `dialogues` for the start ID, saved reply count, missing labels and eligible network retries. Select a start with `--dialogue ID`. Add `--apply --approve-usd AMOUNT` to continue only already assigned starts. Recovery uses the frozen scenario selection or survey snapshot in the ledger. The cost shown is an estimate at the price of full starts. Successful steps are reused.

Review the saved passage if the seller's name also has an ordinary meaning.
Check the extractor model and recorded reason. An ambiguous reference, a rejected source passage and a truncated response
call for different fixes. Check the forecast and remaining budget.

## Recover standalone orders

If a conditional question was blocked, inspect its recorded conditions. A missing
competitor list can block a closing even when the seller's recommendation is known.
For Enumerate, preview `brao answers recover` and look for `competitor_retry: true`.
Check the estimated cost before applying. If the repair conflicts with the original
seller role or ranking, the closing stays unresolved. Report it separately.

For enumeration, `unfinished_dialogues` lists started dialogues and their saved progress.
Use `--dialogue ID` to recover one. To continue the planned collection, rerun its original
command with the same selection and repeat target. After a network interruption,
check intermediate replies even if every final outcome is known. For example,
`brao report replies "$REPORT" --turn 2 --metric recommended --outcome unknown`
can reveal saved replies with missing labels. In Enumerate studies, preview
`brao answers reextract "$STUDY" --stage enumerate --run-key KEY --dry-run`
for those replies. Keep the resulting revision separate from the original funnel.
[Passage review, recovery costs and source evidence](report-queries.md#investigate-an-unknown-recommendation)

## Regrade saved replies

Changing an extractor can invalidate the frozen collection plan. Keep the original
configuration for recovery. Resuming a study keeps its original product matching
and evidence rules. To compare extractors, use `brao answers reextract`
with `--include-successful --dry-run` to price a separate revision of all saved
answers. Apply the same extractor to both groups before comparing recommendation rates.
Count both resolved and newly unknown replies by turn and metric. For a `partial`
extraction, read the seller's `mentioned` and `recommended` fields directly.
Inspect `rank_issue` for uncertain positions and `competitor_issue` for an
incomplete rival list. Check the original passage before changing aliases.

When reviewing a change in Recommended, read the full reply before comparing
labels. Distinguish an endorsement with a prerequisite from a proposal to change
the buyer's requirements. Check for an explicit rejection later in the reply.
Include some replies where both versions agree. Keep borderline calls and
their quotes separate from the frozen result.
Agreement on a sample selected for disagreements cannot estimate overall accuracy.

Recheck the correct report after any recovery or regrading. Give the seller the
new completion counts, remaining unknowns, spend, and any unresolved blocker.

## Review unknown product metrics

### 1. Export one frozen report

Use this offline workflow for Scenarios, Enumerate, Agreement and A/B. It
makes no provider calls. For a live study, wait for the final report or save
a private copy of `report.json` and set `REPORT` to that file for both commands.
If the report changes after export, generate a fresh queue from the new version.

Before showing any results, agree on what counts as an endorsement and a
first choice, including fallback options and ties. Apply the same rules across
both sides and all scenarios. Prefer an independent reviewer who has not seen
the results. If review was added after inspecting the estimates, disclose
that change and present the revision as a sensitivity analysis.

```bash
brao answers review export "$REPORT" --out review.json
```

Read `replies` and the per-metric counts in `unknown`. One reply can have
several unknown labels. The queue covers every turn, so its size can exceed
the number of unknown final decisions. If `replies` is zero, skip `apply`.

### 2. Review the saved text

Give the reviewer only `review.json`. It contains the measured product and
shuffled questions and answers. It omits arm, box, assignment, pair and run
IDs. The text itself can still contain identifying or private information.
Each saved reply appears once, including a reply reused at the final decision.
The queue includes only unknown product metrics at configured cutoffs.
Use `brao report unresolved "$REPORT"` for the underlying entity and competitor issues.

Keep all items, IDs and texts. Fill only the available `labels` with JSON
`true`, `false` or `null`. Leave an uncertain grade null. Include a short,
verbatim `quote` from the reply for every resolved item. Use `note` for
reasoning. For example, suppose the seller is Cedar and the reply names
Maple as the first choice. If only two cutoffs are unknown, edit these
fields within the existing item and keep its other fields intact.

```json
{
  "labels": {"hits@1": false, "hits@3": null},
  "quote": "Maple is my first choice for the pilot.",
  "note": "The reply does not establish whether Cedar is in the top three."
}
```

A positive hit implies wider hits, Recommended and Mentioned. A negative
Mentioned implies negative Recommended and hits. A negative Hits@1 alone
leaves the wider cutoffs and Recommended unchanged.
brao rejects conflicting labels and changes to known grades. The reviewer
is responsible for assessing whether the quotation supports the judgment.

### 3. Apply and compare

If every label is still null, keep the original report and explain what
remains uncertain. Otherwise set `REVIEWER` to the name or identifier of
whoever actually reviewed the replies.

```bash
brao answers review apply "$REPORT" --input review.json --reviewer "$REVIEWER" --out reviewed
brao report overview "$REPORT"
brao report overview reviewed
brao report open reviewed
```

Compare the same assignment, metric and turn in both reports. For planned
Scenarios or Enumerate comparisons, run `brao report primary` on each report.
For Agreement and A/B, compare `primary_result`, including each scenario
in a pooled Agreement. Report the unknown counts, effect and interval before
and after review. Check that the assigned sample size stayed the same.

Use a new queue file and a new output directory. Apply checks the exact
source snapshot and writes `report.json` and `funnel.html` separately. The
revision recalculates rates, intervals and primary comparisons for the same
assignments. A pending fixed study stays pending. The collection ledger,
original report, buyer paths, stopping history, factual grades, sources and
frozen Native vs Native benchmark stay unchanged. A manual grade cannot
retroactively trigger a buyer question. Never resume collection from a revision.

Check `answer_reviews` in the revision overview for the reviewer, coverage
and source hash. The full audit in `report.json` records the original primary
result when available and each item's run key, answer hash, explicit labels,
quote, note and before/after metrics. Use `brao report answer` on the revision
to inspect one reply. Its `answer_reviews` history includes the reviewer's
explicit labels and quote. `reviewed_metrics` also includes the outcomes
implied by those labels. A cutoff can be resolved while exact rank is unknown.
For another pass, export from the reviewed directory and apply to that same
snapshot with a fresh output directory. Only unresolved labels remain in
the new queue. The earlier judgments stay in the report history.
