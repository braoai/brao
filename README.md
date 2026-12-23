# Trace how AI evaluates your company or product, turn by turn to the final decision, in realistic buyer research scenarios.

![#brao — Buyer Research Agent Optimisation](https://raw.githubusercontent.com/braoai/brao/main/docs/assets/brao-banner.png)

<p align="center">
  <a href="https://github.com/braoai/brao/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/braoai/brao/ci.yml?branch=main&amp;label=CI&amp;style=flat-square"></a>
  <a href="https://pypi.org/project/brao/"><img alt="PyPI version" src="https://img.shields.io/pypi/v/brao.svg?style=flat-square&amp;label=PyPI"></a>
  <a href="https://github.com/braoai/brao/blob/main/pyproject.toml"><img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square"></a>
  <a href="https://github.com/braoai/brao/blob/main/LICENSE"><img alt="Apache License 2.0" src="https://img.shields.io/github/license/braoai/brao?label=License&amp;style=flat-square"></a>
</p>

**brao (Buyer Research Agent Optimisation) is an open-source research CLI for running repeatable scenario-based buyer research experiments.**

Build scenarios from a buyer brief or survey. The simulated buyer follows the scenario and asks follow-up questions that fit the conversation so far. You can have the buyer close by asking for an open recommendation, comparing your product with a specific competitor, or comparing it with competitors the assistant has already mentioned or recommended. For that last option, you set the conditions for asking the question.

At each turn and at the final decision, measure how often the assistant mentions your product, recommends it, or ranks it in the top *k* recommendations (hits@k). Inspect search activity and sources alongside each turn.

Compare scenarios to see where metrics change. Test whether edits to your pages influence the final decision in a simulation of native search.

**Can a help article change which tool an AI assistant picks first?** A retail team needs one editable tracker for 40,000 work orders. In 140 paired simulations, Claude ranked Smartsheet first 59 times with the original article and 91 times with the edit. [Explore the native conversations, check how closely the simulation reproduced them, then inspect the A/B test.](https://github.com/braoai/brao/blob/main/examples/smartsheet/README.md)

## Installation

Install brao in a Python 3.11+ virtual environment.

```sh
pip install brao
brao --version
```

## Run a study with Codex or Claude Code (recommended)

Tell the agent what you sell, what you want to learn about your buyers, and how much you want to spend. Using the `brao-study` skill, it guides you through the study from start to finish. It turns your brief or survey into buyer scenarios, shows you the plan and estimated cost, runs the study after you approve it, and analyzes the results with you. [brao study skill](https://github.com/braoai/brao/blob/main/skills/brao-study/SKILL.md)

After installation, open a terminal in the folder where you want to keep your study. Run the setup command for your agent once, then open that same folder in the agent.

| Agent | Run in your terminal | Start your message with |
|---|---|---|
| Codex | `brao skill install --agent codex` | `$brao-study` |
| Claude Code | `brao skill install --agent claude-code` | `/brao-study` |

Give the agent a buyer brief, survey responses, or a few questions your buyers ask.

> We sell work management software. A retail team needs to keep 40,000 work orders in one editable table. A dozen coordinators update it in their browsers. Can each person sort the table without changing the order for colleagues?
>
> When the buyer asks the assistant to pick one of the products already mentioned, how often do we come first? Find the replies where we drop out and check which product limits the assistant cited.
>
> My pilot budget is $25. Show me the scenarios and estimated cost before running the study.

You can also open **Compare scenarios** to explore the results yourself. The remaining sections are a CLI reference for running each step manually.

## Explore the Smartsheet study

The [worked example](https://github.com/braoai/brao/blob/main/examples/smartsheet/README.md) includes three saved reports. Download the repository and run each command from its root. The reports open locally without API keys. Press Ctrl+C in the terminal to stop a viewer.

| Report | What to look for |
|---|---|
| [Funnel](https://github.com/braoai/brao/tree/main/examples/smartsheet/reports/funnel) | Claude ranked Smartsheet first in 46/140 final answers in the original scenario and 101/140 when the buyer explicitly ruled out mobile work and automation. Compare the two scenarios to see where their rankings diverged. |
| [Agreement](https://github.com/braoai/brao/tree/main/examples/smartsheet/reports/agreement) | With the original article, the simulation put Smartsheet first in 59 replies. The 90% interval for the gap from native search extended beyond the ±10 percentage point margin. |
| [A/B](https://github.com/braoai/brao/tree/main/examples/smartsheet/reports/ab) | A paragraph about manual editing lifted first place by 22.9 percentage points in the simulation. The effect on live search remains untested. |

```sh
brao report open examples/smartsheet/reports/funnel
brao report open examples/smartsheet/reports/agreement
brao report open examples/smartsheet/reports/ab
```

Select **independent sorting** in Funnel to follow the 140 conversations used in Agreement and A/B. Choose **Hits@1** and **Final answer** in each report. In A/B, inspect pair 2 to see how Claude justified choosing Airtable with the original article and Smartsheet with the edit.

## Preview a new experiment

```sh
STUDY=examples/smartsheet/study.yml
brao validate "$STUDY" --strict
brao run scenarios "$STUDY" --scenario tracker_40k --repeats 2 --dry-run
```

This previews the questions, conditional closing, model roles and estimated collection cost. The [entity registry](https://github.com/braoai/brao/blob/main/examples/smartsheet/entities.yml) groups products by provider. The buyer names up to three previously mentioned products when the list includes Smartsheet and another provider. Otherwise the buyer asks an open question.

To collect new replies, set `ANTHROPIC_API_KEY` and `OPENAI_API_KEY` and replace `--dry-run` with `--approve-usd AMOUNT` after reviewing the estimate. Allow for retries and factual checks. Open the new report with `brao report open scenarios "$STUDY" --buyer-mode scripted`. New runs go under `runs/smartsheet/`, separate from the saved example. [Report locations and snapshots](https://github.com/braoai/brao/blob/main/skills/brao-study/references/report-queries.md#locate-the-stage-files)

## Run a buyer study

**Buyer study YAML** · [Configuration fields](https://github.com/braoai/brao/blob/main/skills/brao-study/references/study-yaml.md) · [Complete example](https://github.com/braoai/brao/blob/main/skills/brao-study/assets/study.yml) · [Editor schema](https://github.com/braoai/brao/blob/main/skills/brao-study/assets/study.schema.json)

In [study.yml](https://github.com/braoai/brao/blob/main/examples/smartsheet/study.yml), each `models` entry names the `assistant` under study. The `buyer` selects follow-up questions, the `extractor` identifies recommendations and the `verifier` extracts factual claims. brao compares those claims with the expected values. [providers.yml](https://github.com/braoai/brao/blob/main/examples/smartsheet/providers.yml) holds search settings and the names of the API key variables.

Preview access to the product page and relevant documentation with
`brao web audit "$STUDY" "$PAGE_URL" --dry-run`. This checks robots.txt and HTTP access.
If the URL belongs to an [audit group](https://github.com/braoai/brao/blob/main/skills/brao-study/references/verification.md#audit-pages-before-collection),
a live audit also runs its factual checks and can incur verifier costs.
Preview all groups with `brao web audit "$STUDY" --dry-run`.
Set `control` to a named scenario in `study.yml`. The [starter study](https://github.com/braoai/brao/blob/main/skills/brao-study/assets/study.yml) groups all its modules in one message for the native baseline. Preview it and then price a trial dialogue with smoke.

```sh
brao check control skills/brao-study/assets/study.yml --dry-run
brao check smoke skills/brao-study/assets/study.yml --dry-run
```

Use `brao run scenarios` for both seller-defined journeys and journeys drawn from a buyer survey. Each independent start follows one path. **Scenario funnel** shows the shares of actual continuations and the replies at each step. Select a branch to filter the funnel. **Compare scenarios** uses the same measures for two selections. **Autodiscovery** lists differences across the collected paths.

Use `brao enumerate` to start a fresh dialogue for each question order in every repeat. Preview this with `brao enumerate skills/brao-study/assets/study.yml --repeats 1 --buyer-mode scripted --dry-run`. Both `run scenarios` and `enumerate` accept `--buyer-mode scripted` to ask every scheduled question or `--buyer-mode adaptive` to let the buyer skip unsuitable follow-ups. The flag overrides the optional `buyer_mode` in `study.yml`. The default is `adaptive`. Both modes respect closing conditions and share the study budget. [Scenario configuration and queries](https://github.com/braoai/brao/blob/main/skills/brao-study/references/scenarios.md)

Define reusable `verification_rules` in the study YAML. A `factual` rule checks a price or product claim against a dated reference. The Smartsheet example checks the row limit together with the plan and the view. A limit for Grid View may be wrong for Table View. Price rules can check both totals and rates per unit. When a limit depends on a plan or view, [check the name and limit together](https://github.com/braoai/brao/blob/main/skills/brao-study/references/verification.md#check-one-fact-in-context). A reply that gives the correct number but omits the required context stays ambiguous.

A `sources` rule checks whether the assistant found, requested, received or cited a page, with zero model calls. Use `scope: [linked]` to check citations. In graybox Agreement, [`brao report extractor`](https://github.com/braoai/brao/blob/main/skills/brao-study/references/report-queries.md#compare-page-text-in-agreement) shows how much of the native page text survived extraction and delivery. Use `verify` to check a particular question, every turn, or the final answer. A final check can depend on whether the buyer actually asked a question.

`brao run scenarios` and `brao check control` evaluate the saved replies automatically. Open **Verification** below **Final answer** or run `brao report verification "$REPORT"` to see the grades, supporting quotations and matched URLs.
[Verification configuration and CLI](https://github.com/braoai/brao/blob/main/skills/brao-study/references/verification.md)

## Survey-based scenarios

Ask buyers how they would investigate the **same buying situation** in a chat. In Google Forms, create one single-choice question per turn. For example, ask “What would you ask first?” and “After that, what would you ask next?” Offer the same topics in buyer language, such as Teams certification, guest laptop access and equipment per room. Ask respondents to choose each topic at most once.

You can also offer “Ask for a recommendation” and “Finish the conversation here”. Let respondents leave later turns blank after choosing either action. If you omit the finish option, brao continues along the observed questions until the survey runs out. Filling every question hands control to the next module in the scenario. An unfinished submission is counted separately.

Download the individual responses from **Responses → More → Download responses (.csv)**. Map each answer label to a study module or ending in a small YAML file. These commands import the included synthetic responses, display the frequency of each complete path and preview two scenarios in one run. [Google Forms export](https://support.google.com/docs/answer/139706) · [Example mapping](https://github.com/braoai/brao/blob/main/skills/brao-study/assets/google-forms-mapping.yml)

```sh
ASSETS=skills/brao-study/assets
brao plan google-forms "$ASSETS/survey-study.yml" "$ASSETS/google-forms-responses.csv" \
  --step "First question" --step "Second question" --step "Third question" --step "Fourth question" \
  --mapping "$ASSETS/google-forms-mapping.yml" --out "$ASSETS/surveys/video-bar-buyers.json"
brao run scenarios "$ASSETS/survey-study.yml" --scenario fixed_order --scenario customer_led --repeats 2 --dry-run
```

The example study uses the snapshot as a module. Each repeat starts one dialogue for each selected scenario.

```yaml
modules:
  buyer_questions: {survey: surveys/video-bar-buyers.json, label: Buyer survey}
scenarios:
  fixed_order: [opening, certification, guest_laptop, room_kit, decision]
  customer_led: [opening, buyer_questions, decision]
```

In `customer_led`, the buyer asks `opening` first. Subsequent choices use responses from people who chose the same sequence within the survey. An explicit finish ends the dialogue immediately, and a request for a recommendation asks its closing question once. To collect after reviewing the forecast, replace `--dry-run` with `--approve-usd AMOUNT`. The two assigned scenarios appear together in the funnel. [Complete study YAML](https://github.com/braoai/brao/blob/main/skills/brao-study/assets/survey-study.yml) · [Direct Google Forms and Drive import, sampling and reporting](https://github.com/braoai/brao/blob/main/skills/brao-study/references/scenarios.md#import-google-forms)

## Check agreement with native search

How closely does the simulation reproduce the provider’s native recommendation rate in each buyer scenario? Agreement tests the original pages with its own budget and report. Start with a few pairs. Compare the answers and search evidence turn by turn, especially whether the assistant read the page you plan to edit.

**Graybox** gives brao control over the page text available to the assistant. Each provider handles search differently.

| Provider | Native search | Graybox |
|---|---|---|
| OpenAI (ChatGPT) | OpenAI web search | Replays each turn’s recorded web actions in order. Search snippets stay fixed. Only page reads with matching URLs and text can show an edit. |
| Anthropic (Claude) | Claude web search, with web fetch when enabled | Claude chooses when to search and which pages to read. brao returns the original page text or, in an A/B test, the reviewed version. |

Use a native report from `brao run scenarios` or `brao enumerate`. Repeat `--scenario` to select several IDs or full orders. Agreement checks each scenario separately. **All scenarios** shows how far graybox differs from native in each one. You can also compare how often native repeats agree with each other and how often the paired graybox replay agrees. For page A/B, choose `--weighting equal` (default) or `--weighting repeats` to weight the overall effect by assigned pairs. [Agreement setup and report guide](https://github.com/braoai/brao/blob/main/skills/brao-study/references/focused-studies.md#check-graybox-agreement)

```sh
brao run agreement "$BUYER_STUDY" --box graybox --native-report "$NATIVE_REPORT" \
  --scenario "$SCENARIO" --metric hits@1 --turn final --margin-pp 10 --pairs 4 --dry-run
```

## Hypothesis testing

Bring your own hypothesis or ask Codex or Claude Code to propose one from the funnel and write its YAML. In the [Smartsheet hypothesis](https://github.com/braoai/brao/blob/main/examples/smartsheet/ab/hypothesis.yml), the seller explains when a large sheet works for manual editing and retains the limitations on mobile access and automation. Two URLs lead to the same article, so both get the same edit.

First, confirm which product claims the edit can make. Your agent can draft the fact sheet. Check the evidence and confirm the claims under your name. [Example fact sheet](https://github.com/braoai/brao/blob/main/examples/smartsheet/ab/confirmed.yml) · [Page study configuration](https://github.com/braoai/brao/blob/main/examples/smartsheet/ab/ab.yml)

In the page study configuration, set `target.hypothesis` to the hypothesis file and `facts.sheet` to the confirmed fact sheet. You or your agent can supply the edited text as `variant` for each URL. To have brao draft an edit, omit that page's `variant` and pass an authoring model with `--model`. In either case, `brao check propose` uses the reviewer you select to check the edits against the confirmed facts.

```sh
brao check facts confirm "$PAGE_STUDY" facts.draft.yml --by "$REVIEWER_NAME" --out facts.confirmed.yml
brao check propose "$PAGE_STUDY" --review-model "$REVIEW_MODEL" --dry-run
```

After checking the estimate, replace `--dry-run` with `--approve-usd AMOUNT` to run the review. In `proposals.json`, an edit set appears under `accepted` when every page passes. A `rejected` set includes the reason for each failed page. A page marked `outcome: unavailable` means the authoring or review step could not finish after retries.

Check agreement on the original pages before spending the A/B budget. Set `NATIVE_REPORT` to the native scenario report folder. Preview a paired graybox test with the same provider and scenario. A uses the originals and B uses the reviewed edits. In this example, the primary outcome is the share of final answers that put Smartsheet first. The report shows the change in percentage points, its confidence interval and how often the model received an edited page. [Page study setup and A/B commands](https://github.com/braoai/brao/blob/main/skills/brao-study/references/focused-studies.md#one-hypothesis-across-pages)

```sh
brao study test "$PAGE_STUDY" --buyer-check "$BUYER_STUDY" --scenario "$SCENARIO" \
  --graybox "$NATIVE_REPORT" \
  --metric hits@1 --turn final --goal precision --method fixed --pairs 4 \
  --half-width-pp 10 --confidence 90 --budget-usd 30 --dry-run
```

## Documentation

- [Smartsheet study and saved reports](https://github.com/braoai/brao/blob/main/examples/smartsheet/README.md)
- [How brao calculates its metrics](https://github.com/braoai/brao/blob/main/docs/REFERENCES.md)
- [How to design a B2B buyer study using evidence from surveys and AI conversations](https://github.com/braoai/brao/blob/main/docs/buyer-research/README.md)

## Citations

If you use brao in your research, cite the version you ran. Choose **Cite this repository** on GitHub to copy the citation in APA or BibTeX, or use [CITATION.cff](https://github.com/braoai/brao/blob/main/CITATION.cff).

For reproducibility, include the study YAML, model names, collection dates and a link to the report.

## License

[Apache-2.0](https://github.com/braoai/brao/blob/main/LICENSE)
