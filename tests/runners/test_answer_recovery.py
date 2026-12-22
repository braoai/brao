# ruff: noqa: F811  (shared pytest fixture)
"""Public branch collection under interruptions, out-of-order completion and bounded spend."""

import json
from functools import partial

import pytest
from ruamel.yaml import YAML

from brao.calibration import branch_collection, buyer_tree
from brao.calibration.brief_study import load_briefs
from brao.errors import ConfigError
from brao.llm.base import LLMError
from brao.llm.fake import FakeLLM
from brao.runners.blackbox import measure as bb
from brao.runners.blackbox.fake import FakeBlackBox
from brao.storage.blobs import BlobStore
from tests.runners.saved_dialogues import saved, store_dialogues
from tests.runners.test_buyer_modes import buyer  # noqa: F401
from tests.runners.test_company import cli


@pytest.mark.parametrize(
    ("stage", "original"), [("scenarios", False), ("enumerate", False), ("scenarios", True)]
)
def test_recover_preserves_disputed_attempts_in_buyer_reports(buyer, monkeypatch, stage, original):
    path, out, calls = buyer
    settings = YAML().load(path)
    settings["mention_method"] = "contextual"
    settings["scenarios"]["named"] = [["opening", "r1"], "r2", "decision"]
    if stage == "enumerate":
        settings["enumerate"]["competitor_branch"] = {
            "selection": "mentioned",
            "question": "Compare {options}?",
        }
    YAML().dump(settings, path)
    collect = (
        ["enumerate", path]
        if stage == "enumerate"
        else ["run", "scenarios", path, "--scenario", "named"]
    )
    complete = FakeLLM.complete
    repair = False

    async def classify(self, prompt, **kwargs):
        if '"products"' not in prompt:
            return await complete(self, prompt, **kwargs)
        if not repair and not original:
            raise LLMError("APIConnectionError: connection reset", cost_unknown=True)
        row = {
            "attributes": {"product": "Splunk"},
            "name": "Splunk",
            "rank": 1,
            "role": "recommended",
            "source": 1,
        }
        conflicting = {
            **row,
            "attributes": {"product": None},
            "role": "absent",
            "rank": 0,
            "source": 0,
        }
        content = json.dumps({"products": [row] if original and repair else [row, conflicting]})
        return await complete(FakeLLM(lambda _: content), prompt, **kwargs)

    monkeypatch.setattr(FakeLLM, "complete", classify)
    monkeypatch.setattr(branch_collection, "make_llm", lambda *_: FakeLLM(lambda _: ""))
    cli(*collect, "--buyer-mode", "scripted", "--repeats", 1, "--approve-usd", 5)
    n = len(calls["bb"])
    repair = True
    cli("answers", "recover", path, "--stage", stage, "--apply", "--approve-usd", 5)
    folder = out.parents[1] / stage / "scripted"
    audit = json.loads(cli("report", "unresolved", folder))["retry_issues"]
    assert audit["by_reason"] == {"duplicate_product": 2 * n}
    item = audit["items"][0]
    assert item["origin"] == ("original" if original else "retry")
    if original:
        assert json.loads(cli("report", "unresolved", folder))["total"] == 0
    answer = json.loads(cli("report", "answer", folder, item["run_key"]))
    assert item["quote"] == answer["text"]
    assert item["attempt"] == 1
    assert len(calls["bb"]) == n


@pytest.mark.parametrize("network", [True, False])
@pytest.mark.parametrize("collection", ["fixture", "enumerated scenarios"])
def test_answers_recover_resumes_early_extraction_and_only_the_missing_closing(
    buyer, monkeypatch, network, collection
):
    path, out, _ = buyer
    yaml = YAML()
    cfg = yaml.load(path)
    cfg["enumerate"]["competitor_branch"] = {
        "selection": "mentioned",
        "question": "Compare {options}?",
    }
    cfg["buyer_mode"] = "scripted"
    with path.open("w") as f:
        yaml.dump(cfg, f)

    buyer_calls, extraction_calls = [], []
    fail = True

    def agent(provider):
        def answer(prompt):
            buyer_calls.append(prompt)
            if prompt == "Recommend one?":
                return "Try Splunk."
            return (
                "Opening reply. Splunk."
                if prompt.startswith("Which analytics tool?")
                else "Later reply."
            )

        return FakeBlackBox("openai", answer, model=provider.model, item=provider.model)

    def extractor(*args):
        def classify(prompt):
            extraction_calls.append(prompt)
            if fail and "Opening reply." in prompt:
                if network:
                    raise LLMError("APIConnectionError: connection reset", cost_unknown=True)
                return "invalid extraction"
            if '"vendors"' in prompt:
                if "Try Splunk." in prompt:
                    return '{"vendors":[{"name":"Splunk","outcome":"recommended"}]}'
                return '{"vendors":[]}'
            return '{"shortlist":["Splunk"]}'

        return FakeLLM(classify)

    monkeypatch.setattr(
        bb, "run_blackbox", partial(bb.run_blackbox, runner_factory=agent, llm_factory=extractor)
    )
    monkeypatch.setattr(branch_collection, "make_llm", extractor)
    if collection == "enumerated scenarios":
        cli(
            "enumerate",
            path,
            "--repeats",
            "1",
            "--jobs",
            "1",
            "--approve-usd",
            "5",
        )
    else:
        store_dialogues(path)

    def report():
        return (
            json.loads(next(out.glob("orders-*_report.json")).read_text())
            if collection == "enumerated scenarios"
            else saved(out)
        )

    original = report()
    assert [r["outcome"] for r in original["receipts"]] == ["unknown", "unknown"]
    assert len(buyer_calls) == 4
    frozen = list(extraction_calls)
    cmd = ("answers", "recover", path, "--provider", "openai", "--json")
    preview = json.loads(cli(*cmd))
    assert preview["original_unknowns"] == 2
    assert preview["eligible"] == (2 if network else 0)
    assert preview["forecast"]["remaining_provider_turns"] == (2 if network else 0)
    assert extraction_calls == frozen
    for item in preview["dialogues"]:
        assert item["saved_reply_turns"] == [1, 2]
        (step,) = item["steps"]
        assert (step["turn"], step["step"]) == (1, "extraction")
        assert step["cause"] == ("network" if network else "technical_failure")
    assert preview["dialogues"][0]["status"] == ("retryable" if network else "needs_review")
    if network:
        missing = original["receipts"][0]["turns"][1]["answer_blob"]
        read = BlobStore.available_text
        with monkeypatch.context() as damaged:
            damaged.setattr(
                BlobStore,
                "available_text",
                lambda self, key: None if key == missing else read(self, key),
            )
            blocked = json.loads(cli(*cmd, "--dialogue", "0", "--apply", "--approve-usd", "2"))
        assert blocked["eligible"] == blocked["invocation_spent_usd"] == 0
        assert any(s["cause"] == "missing_saved_reply" for s in blocked["dialogues"][0]["steps"])
        assert len(buyer_calls) == 4
        assert extraction_calls == frozen
    fail = False
    result = json.loads(cli(*cmd, "--apply", "--dialogue", "0", "--approve-usd", "2"))
    assert result["recovered"] == int(network)
    assert len(buyer_calls) == 4 + int(network)
    if network:
        assert buyer_calls[-1] == "Recommend one?"
        assert result["dialogues"][0]["outcome"] == "recommended"
        assert result["invocation_spent_usd"] > 0
    assert report()["receipts"] == original["receipts"]
    assert report()["design"]["orders"] == original["design"]["orders"]
    paid = len(extraction_calls)
    repeat = json.loads(cli(*cmd, "--apply", "--dialogue", "0", "--approve-usd", "2"))
    assert repeat["invocation_spent_usd"] == 0
    assert (len(extraction_calls), len(buyer_calls)) == (paid, 4 + int(network))


@pytest.mark.parametrize("conflict", [False, True])
def test_recover_an_incomplete_competitor_pool_without_changing_the_seller(
    buyer, monkeypatch, conflict
):
    path, out, _ = buyer
    yaml = YAML()
    cfg = yaml.load(path)
    cfg["buyer_mode"] = "scripted"
    cfg["mention_method"] = "contextual"
    cfg["enumerate"]["competitor_branch"] = {
        "selection": "mentioned",
        "question": "Compare {options}?",
        "conditions": {"company": "mentioned", "alternatives": {"min": 1, "status": "mentioned"}},
    }
    yaml.dump(cfg, path)
    prompts, calls = [], []

    def black(provider):
        def answer(prompt):
            prompts.append(prompt)
            return (
                "Try Splunk and Elastic." if prompt.startswith("Which analytics") else "Try Splunk."
            )

        return FakeBlackBox("openai", answer, model=provider.model, item=provider.model)

    def classifier(*args):
        def read(prompt):
            calls.append(prompt)
            products = [
                {
                    "attributes": {"product": "Splunk"},
                    "name": "Splunk",
                    "role": "recommended",
                    "rank": 1,
                    "source": 1,
                }
            ]
            if "Try Splunk and Elastic." in prompt:
                products.append(
                    {
                        "attributes": {"product": "Elastic" if repair else "Missing"},
                        "name": "Elastic" if repair else "Missing",
                        "role": "recommended",
                        "rank": 2,
                        "source": 1,
                    }
                )
                if repair and conflict:
                    products[0]["rank"], products[1]["rank"] = 2, 1
            return json.dumps({"products": products})

        return FakeLLM(read)

    repair = False
    monkeypatch.setattr(
        bb, "run_blackbox", partial(bb.run_blackbox, runner_factory=black, llm_factory=classifier)
    )
    monkeypatch.setattr(branch_collection, "make_llm", classifier)
    store_dialogues(path)
    original = saved(out)
    assert len(prompts) == len(calls) == 4
    for receipt in original["receipts"]:
        assert receipt["outcome"] == "unknown"
        assert receipt["turns"][0]["recommended"] is True
        assert receipt["turns"][0]["rank"] == 1
        assert receipt["ending"]["kind"] == "unknown"
    cmd = ("answers", "recover", path, "--provider", "openai", "--json")
    preview = json.loads(cli(*cmd))
    assert preview["eligible"] == 2
    assert preview["forecast"]["saved_answers_to_reextract"] == 2
    assert len(prompts) == len(calls) == 4
    repair = True
    result = json.loads(cli(*cmd, "--apply", "--approve-usd", "5"))
    assert result["eligible"] == 0
    if conflict:
        again = json.loads(cli(*cmd))
        assert again["eligible"] == 0
        assert len(again["dialogues"]) == 2
        for item in again["dialogues"]:
            assert item["status"] == "unresolved"
            assert item["steps"][0]["cause"] == "conflicting_competitor_repair"
        assert (len(prompts), len(calls)) == (4, 6)
        assert saved(out)["receipts"] == original["receipts"]
        return
    assert len(prompts) == 6
    assert len(calls) == 8
    for prompt in prompts[4:]:
        assert "Compare " in prompt
        assert "Elastic" in prompt
        assert "Missing" not in prompt
    assert saved(out)["receipts"] == original["receipts"]


def select_closing(reason, recorded=None):
    def choose(prompt):
        payload = json.loads(prompt.split("\n", 1)[1])
        if recorded is not None:
            recorded.append(payload)
        decisions = []
        for key, text in payload["candidates"].items():
            closing = "Recommend one?" in text or "Choose " in text
            row = {"id": key, "suitable": not closing, "reason": "Reviewed dialogue"}
            if key in payload.get("general_decision_ids", ()) and reason is not None:
                row["answered_in_last_reply"] = reason
            decisions.append(row)
        return json.dumps({"decisions": decisions})

    return choose


@pytest.mark.parametrize("mode", ["scripted", "adaptive"])
@pytest.mark.parametrize("collection", ["fixture", "enumerated scenarios"])
def test_reviewed_mentions_resume_only_the_missing_question(
    buyer, monkeypatch, tmp_path, mode, collection
):
    path, out, _ = buyer
    yaml = YAML()
    cfg = yaml.load(path)
    cfg["buyer_mode"] = mode
    cfg["mention_method"] = "contextual"
    cfg["enumerate"]["competitor_branch"] = {
        "selection": "mentioned",
        "question": "Compare {options}?",
        "conditions": {"company": "mentioned", "alternatives": {"min": 1, "status": "mentioned"}},
    }
    with path.open("w") as stream:
        yaml.dump(cfg, stream)
    calls = []

    def black(provider):
        def answer(prompt):
            calls.append(prompt)
            return "Try Elastic."

        return FakeBlackBox("openai", answer, model=provider.model, item=provider.model)

    def extract(*args):
        return FakeLLM(
            lambda _: json.dumps(
                {
                    "products": [
                        {
                            "attributes": {"product": "Elastic"},
                            "name": "Elastic",
                            "role": "recommended",
                            "source": 1,
                            "rank": 1,
                        },
                        {
                            "attributes": {"product": None},
                            "name": "Splunk",
                            "role": "unclear",
                            "source": 0,
                            "rank": 0,
                        },
                    ]
                }
            )
        )

    monkeypatch.setattr(
        bb, "run_blackbox", partial(bb.run_blackbox, runner_factory=black, llm_factory=extract)
    )
    monkeypatch.setattr(buyer_tree, "make_llm", lambda *a, **kw: FakeLLM(select_closing(True)))
    if collection == "enumerated scenarios":
        cli(
            "enumerate",
            path,
            "--repeats",
            "1",
            "--jobs",
            "1",
            "--approve-usd",
            "5",
        )
    else:
        store_dialogues(path)

    def report():
        return (
            json.loads(next(out.glob("orders-*_report.json")).read_text())
            if collection == "enumerated scenarios"
            else saved(out)
        )

    original = report()
    assert len(calls) == 4
    items = [
        {
            "run_key": t["run_key"],
            "answer_blob": t["answer_blob"],
            "role": "absent",
            "quote": "Try Elastic.",
        }
        for r in original["receipts"]
        for t in r["turns"]
    ]
    review = {
        "study": cfg["name"],
        "stage": original["stage"],
        "company": cfg["company"],
        "reviewer": "test",
        "labels": items,
    }
    file = tmp_path / "review.json"
    file.write_text(json.dumps(review))
    cmd = ["answers", "recover", path, "--provider", "openai", "--json"]
    assert json.loads(cli(*cmd))["eligible"] == 0
    assert json.loads(cli(*cmd, "--mention-review", file))["eligible"] == 2
    assert json.loads(cli(*cmd))["eligible"] == 0
    wrong = {**review, "labels": [{**items[0], "answer_blob": "wrong"}]}
    file.write_text(json.dumps(wrong))
    with pytest.raises(ConfigError, match="hash"):
        cli(*cmd, "--apply", "--mention-review", file)
    file.write_text(json.dumps(review))
    first = json.loads(
        cli(*cmd, "--mention-review", file, "--dialogue", "0", "--apply", "--approve-usd", "2")
    )
    assert first["recovered"] == 1
    expected_questions = [] if mode == "adaptive" else ["Recommend one?"]
    assert calls[4:] == expected_questions
    resume = json.loads(cli(*cmd, "--apply", "--approve-usd", "2", "--budget-usd", "8"))
    assert resume["recovered"] == 2
    assert resume["eligible"] == 0
    assert calls[4:] == expected_questions * 2
    result = report()
    assert result["receipts"] == original["receipts"]
    assert result["recovery"]["mention_review"][items[0]["run_key"]]["reviewer"] == "test"
    for obs in result["recovery"]["receipts"]:
        for turn in obs["turns"][:2]:
            evidence = turn["mention_evidence"]
            assert evidence["role"] == "absent"
            assert evidence["entities"][0]["id"] == "elastic_security"
            seller = evidence["entities"][1]
            assert seller["role"] == "unclear"
            assert seller["reviewed_issue"] == "ambiguous_referent"
            assert "issue" not in seller
    if mode == "adaptive":
        for obs in result["recovery"]["receipts"]:
            previous = obs["turns"][-1]
            assert obs["final_question_skipped"] is True
            assert obs["outcome"] == "not_recommended"
            assert obs["outcome_source"] == "previous_reply"
            assert obs["outcome_turn"] == previous["turn"] == 2
            assert obs["outcome_run_key"] == previous["run_key"]
            assert previous["mention"] is False
            assert previous["rank"] is None
        for row in result["recovery"]["funnel"]:
            assert row["not_recommended"] == row["starts"] == row["from_previous_reply"] == 1
            assert row["turns"][-1]["answered"] == row["unknown"] == 0
    assert json.loads(cli(*cmd, "--apply", "--mention-review", file))["invocation_spent_usd"] == 0


def test_mode_comparison_counts_earlier_decisions_with_a_real_rank_and_zero_explicit_finals(
    buyer, monkeypatch
):
    path, out, _ = buyer
    # Exercise an adaptive close inferred from the control. A shared
    # decision in an explicit permutation plan is always asked when reached.
    cfg = YAML().load(path)
    del cfg["enumerate"]
    cfg["scenarios"]["one"] = [["r1", "r2", "decision"]]
    YAML().dump(cfg, path)
    monkeypatch.setattr(buyer_tree, "make_llm", lambda *a, **kw: FakeLLM(select_closing(True)))
    cli("check", "compare-modes", path, "--provider", "openai", "--harness", "bb")
    point = json.loads((out / "compare-modes-openai-bb_report.json").read_text())["providers"][
        "openai"
    ]["last_complete"]
    groups = [g for g in point["final_outcomes"] if g["harness"] == "adaptive"]
    assert groups
    assert all(g["recommended"] == g["started"] == g["from_previous_reply"] for g in groups)
    assert all(g["reached_valid"] == 0 and g["unknown"] == 0 for g in groups)
    assert all(
        row["final_rank"] == 1 and row["outcome_turn"] == 2
        for g in groups
        for row in g["dialogues"]
    )
    assert all(c["hits"]["adaptive"] == c["rounds_per_arm"] for c in point["company_cases"])


def test_enumerated_competitor_uses_its_own_closing(buyer):
    path, _, _ = buyer
    cfg = YAML().load(path)
    cfg["enumerate"]["competitor_branch"] = {"question": "Choose {company} or {competitor}?"}
    YAML().dump(cfg, path)
    _, study = load_briefs(path)
    named = [turn for turn in study.buyer_turns.values() if turn.final and turn.competitor]
    assert named
    assert not any(turn.general_closing for turn in named)
    assert any(turn.general_closing for turn in study.buyer_turns.values())
