# Can a help article change which tool Claude picks first?

A US retail team has outgrown its spreadsheet. Twelve coordinators need to edit **40,000 work orders** in one table. One person sorts by due date while a colleague sorts by store. Both need their own order.

**What changed?** The edit explained how a team could update the tracker by hand in a browser. It kept the restrictions on automation and mobile access.

**What did we learn?** First place increased by **22.9 percentage points** in the simulation (90% CI +13.3 to +31.9). The simulation ranked Smartsheet first more often than native Claude on the original pages, and the study could not establish agreement within ±10 points. The next test is to measure the change in native search after publication.

## Read the saved reports

Run these commands from the repository root with `brao` installed. Each opens a local viewer. Stop it with Ctrl+C before starting another in the same terminal. No keys or paid calls are required. The reports are included in the repository download.

```sh
brao report open examples/smartsheet/reports/funnel
brao report open examples/smartsheet/reports/agreement
brao report open examples/smartsheet/reports/ab
```

Funnel contains 280 native conversations, 140 per scenario. Agreement and A/B use only the original **independent sorting** scenario. Select it in Funnel, then choose **Hits@1** and **Final answer** in each report to follow those 140 conversations. **Recommended** also counts a positive recommendation when a different tool ranks first.

| Final answer | Native search | Graybox A · original | Graybox B · edited |
|---|---:|---:|---:|
| Hits@1 · primary | 46/140 (32.9%) | 59/140 (42.1%) | 91/140 (65.0%) |
| Recommended · secondary | 121/140 (86.4%) | 109/140 (77.9%) | 123/140 (87.9%) |

## 1. Funnel

In [the native study](reports/funnel/), a scripted buyer asked Claude Sonnet 5.5 with high reasoning effort for a shortlist, described how the team edits work orders, then asked which plans and views could hold all 40,000 rows. The final question asked Claude to choose one tool that lets colleagues sort independently.

The two scripts differ at the second question. Both describe manual editing in a browser. The **desktop only** buyer adds two sentences.

> We work entirely in desktop browsers. We don’t need the mobile app or automated workflows.

In all 280 dialogues, Claude mentioned Smartsheet and at least one other provider before the final question. The [closing rule](study.yml) selected Smartsheet and up to two of those competitors, giving priority to Airtable, monday.com and Microsoft Lists. The buyer never needed the open fallback.

Open **Compare scenarios**. Choose **desktop only** as A and **independent sorting** as B. Select **Hits@1** to see how often Claude put Smartsheet first, then switch to **Recommended** to count all endorsements.

| Buyer question and metric | Desktop only | Independent sorting | Gap in percentage points | 90% simultaneous interval |
|---|---:|---:|---:|---:|
| Can one table hold 40,000 rows? · Hits@1 | 119/140 confirmed, 1 unknown | 38/140 | +57.9 to +58.6 | +11.5 to +87.3 |
| Which tool would you choose? · Hits@1 | 101/140 (72.1%) | 46/140 (32.9%) | +39.3 | −9.4 to +76.2 |
| Which tool would you choose? · Recommended | 126/140 (90.0%) | 121/140 (86.4%) | +3.6 | −27.9 to +34.1 |

In **Autodiscovery**, compare **Answer 3** with **Final answer**. The largest first-place gap appeared when the buyer asked about capacity. The range in the first row comes from dialogue **209**. Claude wrote “I'd still lead with Smartsheet table view” but the extractor returned `invalid_product_rank`. The table leaves that rank unknown. Both scenarios have complete final rankings. By the final choice, the two scenarios differed by 55 first-place finishes and just five recommendations.

The intervals above come from **Compare scenarios** and account for comparisons across the study. Both final intervals include zero. We collected the desktop-only dialogues later, after reading the original replies. This exploratory comparison suggests a hypothesis to test, but it cannot isolate the effect of the buyer’s wording.

Compare dialogues **43** and **141**. Both end with the same choice between Smartsheet, Airtable and monday.com. In 43, Claude chose Airtable and cited Smartsheet’s missing automations as a drawback. In 141, Claude chose Smartsheet and explained why that limit mattered little to this team. Could the help article make that distinction clear even when the buyer leaves it implicit? The A/B test below addresses that question.

In **Verification**, inspect `sheet_capacity` at turn 3 and again at the final decision. The dated reference associates 100,000 rows with Enterprise and Table View. A different rule checks 20,000 rows in Grid View. A correct number without the required context can remain ambiguous. The 40,000 rows are the buyer’s workload.

```sh
REPORTS=examples/smartsheet/reports
brao report compare "$REPORTS/funnel" --a scenario:desktop_40k --b scenario:tracker_40k \
  --metric hits@1 --turn final --confidence 90
brao report answer "$REPORTS/funnel" --dialogue 209 --turn 3
brao report answer "$REPORTS/funnel" --dialogue 43 --turn final
brao report answer "$REPORTS/funnel" --dialogue 141 --turn final
brao report sources "$REPORTS/funnel" --scenario tracker_40k --search 2483463 --turn 3
brao report verification "$REPORTS/funnel" --a scenario:tracker_40k --rule sheet_capacity --read final_answer --limit 2
```

## 2. Agreement

[Agreement](reports/agreement/) pairs each native dialogue with A from the page test. Both use the same buyer questions. Claude can search independently in each. In graybox, brao supplies the documents returned by page reads. The comparison reuses A, so the two reports share one control.

| Graybox A minus native | Difference | 90% interval |
|---|---:|---:|
| Hits@1 | +9.3 pp | −0.3 to +18.6 pp |
| Recommended | −8.6 pp | −16.3 to −0.8 pp |

Equivalence requires the whole interval to fit inside the ±10 percentage point margin. Neither interval did. On first place, the two sides agreed in **73 of 140** pairs. Repeated native conversations also varied. Among 138 dialogues with an identical buyer transcript elsewhere, 924 of 1,681 combinations agreed. These comparisons reuse dialogues. They do not increase the sample size.

```sh
brao report compare "$REPORTS/agreement" --metric hits@1 --turn final
brao report answer "$REPORTS/agreement" --pair 2 --box blackbox --turn final
brao report answer "$REPORTS/agreement" --pair 2 --box graybox --turn final
```

## 3. A/B

The [hypothesis](ab/hypothesis.yml) was that Claude might give too much weight to features this buyer did not need. The same addition went into both URL aliases of one help article immediately before the section on large-scale report limits.

> **When to use large-scale sheets**
>
> If your team updates a shared tracker by hand in a browser, consider a large-scale sheet in table view on Enterprise. Editors can update rows directly and see each other’s changes in real time. Table view saves edits automatically. Large-scale sheets don’t support automated workflows or the mobile app.

In [pair 2](reports/ab/) Claude picked Airtable Business with A and Smartsheet Enterprise with B. Read both explanations. One pair illustrates a possible mechanism. The estimated effect uses all 140 pairs, including the 24 with no changed text recorded.

```sh
brao report answer "$REPORTS/ab" --pair 2 --turn final --arm a
brao report answer "$REPORTS/ab" --pair 2 --turn final --arm b
brao report compare "$REPORTS/ab" --metric hits@1 --turn final
brao report compare "$REPORTS/ab" --metric recommended --turn final
```

Smartsheet gained first place in 51 pairs and lost it in 19. The net gain was 32/140, or **+22.9 pp**. Recommended rose **10.0 pp** (90% CI +2.9 to +17.0). The fixed design targeted a 90% interval with a half-width of 10 points for Hits@1. The secondary interval is exploratory. [Statistical methods](../../docs/REFERENCES.md)

**What should a seller do?** Check that the paragraph accurately describes the plan, publish a reviewed version, and repeat the native study with the same questions. Record changes in search results, model version and other documentation. The observed lift applies to this simulated page test. A before-and-after measurement in native search can also reflect changes outside the page.

## How to reproduce the workflow

The [buyer configuration](study.yml), [entity registry](entities.yml) and [provider settings](providers.yml) define fresh runs. Claude answers the buyer. GPT-6 Luna extracts recommendations and checks claims. Live collection requires `ANTHROPIC_API_KEY` and `OPENAI_API_KEY`. The two model roles have separate costs.

```sh
STUDY=examples/smartsheet/study.yml
PAGE_STUDY=examples/smartsheet/ab/ab.yml
NATIVE=examples/smartsheet/reports/funnel
brao validate "$STUDY" --strict
brao validate "$PAGE_STUDY" --strict
brao run scenarios "$STUDY" --scenario tracker_40k --scenario desktop_40k \
  --buyer-mode scripted --repeats 2 --dry-run
brao run agreement "$STUDY" --box graybox --native-report "$NATIVE" \
  --scenario tracker_40k --pairs 4 --method fixed --metric hits@1 --turn final \
  --margin-pp 10 --confidence 90 --dry-run
brao check propose "$PAGE_STUDY" --review-model openai/gpt-6-luna --dry-run
```

These previews use pilot sizes. Review the current [facts](ab/confirmed.yml), pricing, cost estimates and budget before replacing `--dry-run` with `--approve-usd AMOUNT`. The study maintainer reviewed the historical facts independently of Smartsheet. Recheck them against the product documentation before any new test.

The [original](ab/scale-a.html) and [edited](ab/scale-b.html) HTML files are short teaching examples. They preserve the inserted wording. The measured experiment used the complete article. If you have the original HTML snapshot, `python examples/smartsheet/ab/restore.py ORIGINAL.html runs/restored` reconstructs both full documents and checks their SHA-256 digests against the study. Point both entries in a copy of the hypothesis at those files before proposing the edit. A different source document creates a new experiment.

After a live proposal review accepts both URLs, preview a small A/B run. Then plan a fresh sample from your own pilot. New runs write under `runs/smartsheet/`.

```sh
brao study test "$PAGE_STUDY" --buyer-check "$STUDY" --scenario tracker_40k \
  --graybox "$NATIVE" --method fixed --metric hits@1 --turn final \
  --goal precision --half-width-pp 10 --confidence 90 --pairs 4 --budget-usd 30 --dry-run
brao plan sample-size examples/smartsheet/reports/ab \
  --metric hits@1 --turn final --confidence 90 --half-width-pp 10
```

## Reading the evidence

Each native scenario includes its first 10 dialogues and 130 additional starts. Only the original 140 buyer transcripts were replayed in the paired simulations. After collection, an AI-assisted review resolved nine native and four A/B replies with incomplete labels. The saved reports record those decisions. All primary final outcomes are known.

Funnel and Agreement share the same native verification grades for the 140 original dialogues. During recovery, ten previously unresolved factual checks on A received grades in Agreement. The earlier A/B snapshot retains their original unknown status. The affected checks are independent of first-place and recommendation labels. The native document scope is available only on the native side. The public reports preserve replies, recorded web events and grades. Standalone page bodies and temporary signing parameters are omitted.
