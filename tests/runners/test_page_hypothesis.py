"""A named release is one paired intervention even when several pages are read."""

import json
from functools import partial

import pytest
from ruamel.yaml import YAML

from brao.calibration import proposals
from brao.calibration.company_check import load_check
from brao.errors import BudgetCapReached, ConfigError
from brao.llm.fake import FakeLLM
from brao.runners.whitebox import measure as wb
from brao.runners.whitebox.model import Turn
from brao.web.fetch import FetchResult
from tests.runners.research_cases import whitebox_pairs, whitebox_screen
from tests.runners.test_bundle_study import three
from tests.runners.test_buyer_modes import buyer  # noqa: F401
from tests.runners.test_company import WebExperiment, check_path, cli, with_fakes  # noqa: F401
from tests.runners.test_whitebox_agent import call
from tests.runners.test_whitebox_measure import wb_study  # noqa: F401

PRICING = "https://splunk.com/pricing"
SUPPORT = "https://splunk.com/support"


def configure(path, urls=(PRICING, SUPPORT), *, generate=()):
    config = YAML().load(path)
    del config["target"]["url"]
    config["target"]["hypothesis"] = "drafts/hypothesis.yml"
    YAML().dump(config, path)
    root = path.parent / "drafts"
    root.mkdir()
    pages = []
    for i, url in enumerate(urls):
        page = {"url": url, "control": f"original-{i}.txt"}
        (root / page["control"]).write_text(f"Original page {i}.")
        if url not in generate:
            page["variant"] = f"variant-{i}.txt"
            (root / page["variant"]).write_text(f"Page {i} supports Entra ID.")
        pages.append(page)
    manifest = root / "hypothesis.yml"
    YAML().dump(
        {"id": "identity_access", "proposal": "Explain identity access.", "pages": pages}, manifest
    )
    return manifest


def reviewer(check, monkeypatch, *, reject=False):
    author = check.study.cal.provider("openai").model
    calls = []

    def fake(model_id, env, *, fallbacks):
        def answer(prompt):
            calls.append((model_id, prompt))
            if model_id == author:
                return json.dumps(
                    {"hypothesis": "Clarify identity support", "blocks": ["Supports Entra ID."]}
                )
            supported = not (reject and "Original page 1." in prompt)
            return json.dumps(
                {
                    "distinct_hypothesis": True,
                    "permitted_edits": True,
                    "judgments": [
                        {
                            "block": 1,
                            "entailed": supported,
                            "no_claim": False,
                            "fact_ids": ["f_entra"],
                            "quotes": [{"fact_id": "f_entra", "quote": "Entra ID"}],
                            "unsupported": None,
                        }
                    ],
                }
            )

        return FakeLLM(answer)

    monkeypatch.setattr(proposals, "make_llm", fake)
    return author, calls


@pytest.mark.parametrize("urls", [(SUPPORT,), (PRICING, SUPPORT)])
def test_review_freezes_one_arm_for_the_whole_hypothesis(check_path, monkeypatch, urls):  # noqa: F811
    manifest = configure(check_path, urls, generate=(SUPPORT,))
    check = load_check(check_path)
    author, calls = reviewer(check, monkeypatch)
    args = ["check", "propose", check_path, "--model", author]
    assert f"{len(urls) + 1} calls remaining" in cli(*args, "--dry-run")
    assert not calls
    cli(*args)
    frozen = check.saved("proposals")
    assert frozen["requested"] == 1
    assert len(frozen["accepted"]) == 1
    assert set(frozen["accepted"][0]["pages"]) == set(urls)
    assert frozen["accepted"][0]["hypothesis"] == "Explain identity access."
    assert all("Explain identity access." in prompt for _, prompt in calls)
    assert len(calls) == len(urls) + 1
    cli(*args)
    assert len(calls) == len(urls) + 1
    assert SUPPORT in whitebox_screen(check_path, dry_run=True)
    (manifest.parent / "original-0.txt").write_text("A different release")
    with pytest.raises(ConfigError, match="frozen"):
        whitebox_screen(check_path, dry_run=True)


def test_failed_page_rejects_complete_variant(check_path, monkeypatch):  # noqa: F811
    configure(check_path)
    check = load_check(check_path)
    author, _ = reviewer(check, monkeypatch, reject=True)
    cli("check", "propose", check_path, "--model", author)
    report = check.saved("proposals")
    assert report["accepted"] == []
    assert report["rejected"][0]["rejected_pages"][0]["url"] == SUPPORT
    with pytest.raises(ConfigError, match="no variants passed review"):
        whitebox_screen(check_path, dry_run=True)


def test_supplied_variants_use_only_the_pinned_reviewer(check_path, monkeypatch):  # noqa: F811
    configure(check_path)
    check = load_check(check_path)
    model = check.study.cal.provider("anthropic").model
    _, calls = reviewer(check, monkeypatch)
    args = ["check", "propose", check_path]
    with pytest.raises(ConfigError, match="provide --review-model"):
        cli(*args, "--dry-run")
    preview = cli(*args, "--review-model", model, "--dry-run")
    assert model in preview
    assert "2 calls remaining" in preview
    assert not calls
    cli(*args, "--review-model", model)
    frozen = check.saved("proposals")
    assert frozen["model"] is None
    assert frozen["judge"] == model
    for page in frozen["accepted"][0]["pages"].values():
        assert page["author"] == "supplied"
        assert page["judge"] == model.split("/", 1)[1]
    assert "Frozen family" in cli(*args)
    with pytest.raises(ConfigError, match="frozen"):
        cli(*args, "--review-model", check.study.cal.provider("openai").model)
    assert [m for m, _ in calls] == [model, model]


def test_explicit_reviewer_for_generated_page(check_path, monkeypatch):  # noqa: F811
    configure(check_path, generate=(SUPPORT,))
    check = load_check(check_path)
    author, calls = reviewer(check, monkeypatch)
    model = check.study.cal.provider("anthropic").model
    args = ["check", "propose", check_path]
    with pytest.raises(ConfigError, match="--model is required"):
        cli(*args, "--review-model", model, "--dry-run")
    with pytest.raises(ConfigError, match="different provider"):
        cli(*args, "--model", author, "--review-model", "openai/another-model", "--dry-run")
    with pytest.raises(ConfigError, match="no price"):
        cli(*args, "--model", author, "--review-model", "anthropic/unknown", "--dry-run")
    assert not calls
    cli(*args, "--model", author, "--review-model", model)
    assert [m for m, _ in calls].count(model) == 2
    assert [m for m, _ in calls].count(author) == 1


def test_gemini_drafts_use_a_separate_reviewer_without_a_google_buyer(check_path):  # noqa: F811
    configure(check_path, generate=(SUPPORT,))
    author = "gemini/gemini-3.8-flash"
    reviewer_id = load_check(check_path).study.cal.provider("openai").model
    args = ["check", "propose", check_path, "--model", author, "--dry-run"]
    with pytest.raises(ConfigError, match="--review-model"):
        cli(*args)
    assert reviewer_id in cli(*args, "--review-model", reviewer_id)


def test_reviewer_credentials_are_independent_of_buyer_selection(check_path):  # noqa: F811
    cal = load_check(check_path).study.cal
    configured = cal.provider("openai").model_copy(update={"api_key_env": "CUSTOM_KEY"})
    profiles = {
        **cal.profiles,
        "google": cal.profiles["google"].model_copy(update={"api_key_env": "SUPPORT_KEY"}),
    }
    cal = cal.model_copy(update={"providers": [configured], "profiles": profiles})
    for model, name, key in [
        ("openai/other-model", "openai", "CUSTOM_KEY"),
        ("anthropic/reviewer", "anthropic", "ANTHROPIC_API_KEY"),
        ("gemini/reviewer", "google", "SUPPORT_KEY"),
    ]:
        selected = proposals.proposal_model(cal, model, option="--review-model")
        assert (selected.name, selected.model, selected.api_key_env) == (name, model, key)
    for invalid in ("unknown/reviewer", "openai/", "unqualified"):
        with pytest.raises(ConfigError, match="provider/model"):
            proposals.proposal_model(cal, invalid, option="--review-model")


def test_native_page_review_uses_boolean_contract_and_frozen_output_limit(check_path, monkeypatch):  # noqa: F811
    configure(check_path)
    check = load_check(check_path)
    model = check.study.cal.provider("anthropic").model
    _, calls = reviewer(check, monkeypatch)
    monkeypatch.setattr(proposals, "supports_strict_schema", lambda name: name == model)
    limits = []

    async def extract(client, prompt, schema, max_tokens):
        assert schema["properties"]["distinct_hypothesis"]["type"] == "boolean"
        assert schema["additionalProperties"] is False
        limits.append(max_tokens)
        fake = proposals.make_llm(model, client.provider.api_key_env, fallbacks=False)
        return await fake.complete(prompt, model=model, max_tokens=max_tokens)

    monkeypatch.setattr(proposals.VerifierClient, "extract", extract)
    args = ["check", "propose", check_path, "--review-model", model]
    cli(*args, "--review-max-tokens", 1400)
    assert limits == [1400, 1400]
    assert len(calls) == 2
    frozen = check.saved("proposals")
    assert frozen["review_format"] == "native_schema"
    assert frozen["accepted"]
    assert "Frozen family" in cli(*args)
    with pytest.raises(ConfigError, match="frozen"):
        cli(*args, "--review-max-tokens", 1300)


@pytest.mark.parametrize("case", ["at_limit", "long_match", "invented_tail"])
def test_evidence_is_verified_in_full_before_display_is_bounded(check_path, case):  # noqa: F811
    check = load_check(check_path)
    limit = check.governance.untrusted_content.max_quote_chars
    prefix = "A confirmed fact. "
    excerpt = "a" * limit + ("" if case == "at_limit" else "b" * 22)
    facts = {"f_entra": prefix + excerpt}
    quote = excerpt if case != "invented_tail" else excerpt[:-1] + "x"
    review = proposals.Review(
        distinct_hypothesis=True,
        permitted_edits=True,
        judgments=[
            proposals.Judgment(
                block=1,
                entailed=True,
                no_claim=False,
                fact_ids=["f_entra"],
                quotes=[proposals.Support(fact_id="f_entra", quote=quote)],
                unsupported=None,
            ),
        ],
    )
    candidate = proposals.Candidate(hypothesis="Clarify access", blocks=["Supports Entra ID."])
    reason = proposals.rejection_reason(review, candidate, facts, check)
    if case == "invented_tail":
        assert "evidence quote failed verification" in reason
        return
    assert not reason
    support = review.report(facts, limit)["judgments"][0]["quotes"][0]
    assert support["quote"] == excerpt[:limit]
    assert review.judgments[0].quotes[0].quote == excerpt
    if case == "at_limit":
        assert "matched_span" not in support
    else:
        start, end = support["matched_span"]
        assert facts[support["fact_id"]][start:end] == excerpt


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        ("A\nB", "A\nNew\nB", "New"),
        ("A\nB", "New\nA\nB", "New"),
        ("A\nB", "A\nB\nNew", "New"),
        ("A\nB\n", "A\nNew\nB\n", "New"),
        ("A\nB", "A\n\nB", None),
        ("A\nB", "A changed\nNew\nB", None),
        ("A\nB\nC", "A\nNew\nB\nAgain\nC", None),
    ],
)
def test_single_supplied_insertion_requires_an_intact_original(before, after, expected):
    assert proposals.single_insert(before, after) == expected


@pytest.mark.parametrize("change", ["insert", "add_link", "replace_existing"])
def test_supplied_copy_reviews_only_a_visible_insertion_in_context(
    check_path,  # noqa: F811
    monkeypatch,
    change,
):
    manifest = configure(check_path, (SUPPORT,))
    original = "FAQ\nSee https://splunk.com/docs\nSupport"
    new = "Supports Entra ID." if change != "add_link" else "See https://splunk.com/new"
    proposed = original.replace("Support", new + "\nSupport")
    if change == "replace_existing":
        proposed = proposed.replace("FAQ", "Access guide")
    (manifest.parent / "original-0.txt").write_text(original)
    (manifest.parent / "variant-0.txt").write_text(proposed)
    check = load_check(check_path)
    author, calls = reviewer(check, monkeypatch)
    cli("check", "propose", check_path, "--model", author)
    saved = check.saved("proposals")
    if change == "insert":
        (page,) = saved["accepted"][0]["pages"].values()
        assert page["text"] == proposed
        assert page["reviewed_insertion"] == new
        assert len(calls) == 1
        prompt = calls[0][1]
        assert '"proposed_page":' in prompt
        assert json.dumps(proposed) in prompt
        assert '"blocks":[[1,"Supports Entra ID."]]' in prompt
    else:
        assert not calls
        (page,) = saved["rejected"][0]["rejected_pages"]
        assert page["reason"] == "violates visible-text governance"


def test_panel_keeps_the_same_two_pages_and_one_contrast(check_path, monkeypatch):  # noqa: F811
    configure(check_path)
    check = load_check(check_path)
    author, _ = reviewer(check, monkeypatch)
    cli("check", "propose", check_path, "--model", author)
    web = WebExperiment()
    with_fakes(monkeypatch, web)
    whitebox_screen(check_path)
    entry = check.out.parents[1] / "ab" / check.hypothesis.id
    result = json.loads((entry / "report.json").read_text())
    assert (entry / "funnel.html").is_file()
    assert result["requested"] == 1
    assert len(result["variants"]) == 1
    assert set(result["design"]["pages"]) == {PRICING, SUPPORT}
    for arm, coverage in result["variants"][0]["providers"][0]["page_coverage"].items():
        assert arm in ("original", "variant")
        assert coverage["any"] > 0
        assert coverage["any"] == coverage["by_url"][PRICING]["read"]
        assert coverage["by_url"][SUPPORT] == {"read": 0, "unknown": 0}
    assert SUPPORT in whitebox_screen(check_path, report_only=True)


@pytest.mark.parametrize("bad_url", [PRICING + "#details", "https://elastic.co/pricing"])
def test_cli_validates_unique_vendor_urls(check_path, bad_url):  # noqa: F811
    configure(check_path, (PRICING, bad_url))
    with pytest.raises(ConfigError, match=r"distinct fetch URL|target vendor"):
        load_check(check_path)


@pytest.mark.parametrize("reads", ["neither", "second_only", "batched", "later", "only_b_follows"])
def test_live_path_uses_its_own_page_versions(buyer, check_path, monkeypatch, reads):  # noqa: F811
    path, _, _ = buyer
    three(path)
    configure(check_path)
    check = load_check(check_path)
    author, _ = reviewer(check, monkeypatch)
    cli("check", "propose", check_path, "--model", author)
    transcripts = []
    fetched = []
    paused = []

    class Fetcher:
        def __init__(self, *_):
            pass

        async def fetch(self, url, page_chars):
            fetched.append(url)
            return FetchResult(url, url, "ok", 200, text="Published page.")

        async def close(self):
            pass

    def model(provider):
        class Agent:
            async def turn(self, messages, tools):
                turn = sum(m["role"] == "user" for m in messages)
                reply = {"role": "assistant", "content": "Elastic"}
                if messages[-1]["role"] == "user":
                    urls = []
                    if turn == 2:
                        urls = {
                            "batched": [SUPPORT, PRICING],
                            "later": [SUPPORT],
                            "second_only": [SUPPORT],
                            "only_b_follows": [SUPPORT],
                        }.get(reads, [])
                    elif turn == 3 and reads in ("later", "batched"):
                        urls = [PRICING, SUPPORT]
                    elif (
                        turn == 3
                        and reads == "only_b_follows"
                        and any(m.get("content") == "Splunk" for m in messages)
                    ):
                        urls = [PRICING]
                    if urls:
                        reply = {
                            "role": "assistant",
                            "tool_calls": [
                                call("fetch", "url", url, str(i)) for i, url in enumerate(urls)
                            ],
                        }
                    elif any(m.get("content") == "Splunk" for m in messages):
                        reply["content"] = "Splunk"
                else:
                    bodies = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
                    transcripts.append((turn, {b["url"]: b["text"] for b in bodies}))
                    if reads == "batched" and not paused:
                        paused.append(True)
                        raise BudgetCapReached("pause after the first two reads")
                    reply["content"] = (
                        "Splunk" if bodies[-1]["text"].startswith("Page ") else "Elastic"
                    )
                return Turn(reply, provider.model, (), "stop", reply)

        return Agent()

    monkeypatch.setattr(
        wb,
        "run_whitebox",
        partial(
            wb.run_whitebox,
            model_factory=model,
            fetch_factory=Fetcher,
            llm_factory=WebExperiment.extractor,
        ),
    )
    run = partial(whitebox_pairs, path, page=check_path, scenarios=["one/order_1"])
    if reads == "batched":
        with pytest.raises(BudgetCapReached):
            run(pairs=1, budget_usd=6, approve_usd=6)
        assert fetched == [SUPPORT, PRICING]
        run(approve_usd=6)
    else:
        run(pairs=1, budget_usd=6, approve_usd=6)
    (file,) = check.out.glob("scenario-page-*.json")
    result = json.loads(file.read_text())
    contrast = result["contrasts"]["original vs variant"]
    assert contrast["complete_pairs"] == 1
    assert contrast["shared_pairs"] == int(reads == "neither")
    assert contrast["change_pp"] == (0 if reads == "neither" else 100)
    coverage = result["page_coverage"]
    if reads == "only_b_follows":
        assert coverage["original"]["all"] == 0
        assert coverage["original"]["by_url"][PRICING]["read"] == 0
    else:
        assert coverage["original"] == coverage["variant"]
    assert coverage["variant"]["by_url"][SUPPORT]["read"] == (reads != "neither")
    assert coverage["variant"]["by_url"][PRICING]["read"] == (
        reads in ("batched", "later", "only_b_follows")
    )
    assert coverage["variant"]["none"] == (reads == "neither")
    assert coverage["variant"]["any"] == (reads != "neither")
    assert coverage["variant"]["all"] == (reads in ("batched", "later", "only_b_follows"))
    assert coverage["variant"]["unknown"] == 0
    assert (
        json.loads(cli("report", "overview", check.out.parents[1] / "ab" / check.hypothesis.id))[
            "page_test"
        ]["coverage"]
        == coverage
    )
    for _, page_texts in transcripts:
        original = all(text.startswith("Original") for text in page_texts.values())
        for url, text in page_texts.items():
            idx = [PRICING, SUPPORT].index(url)
            assert text == (
                f"Original page {idx}." if original else f"Page {idx} supports Entra ID."
            )
    if reads == "neither":
        assert not fetched
        assert result["receipts"][1]["cost_usd"] == 0
    elif reads in ("later", "batched"):
        assert len(fetched) == (5 if reads == "later" else 6)
    count = len(transcripts)
    run(report_only=True)
    assert count == len(transcripts)
