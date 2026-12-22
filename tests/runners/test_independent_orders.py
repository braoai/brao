# ruff: noqa: F811  (shared pytest fixture)
"""Shared and independent starts through the public scenarios CLI."""

import json
import shutil
import subprocess
from functools import partial
from pathlib import Path

import pytest
from ruamel.yaml import YAML

from brao.calibration import buyer_modes, buyer_tree, independent_orders
from brao.category import buyer_selector
from brao.errors import BudgetCapReached, CheckpointRequired, ConfigError, ProvidersUnavailable
from brao.llm.base import ProviderUnavailable
from brao.llm.fake import FakeLLM
from brao.runners.blackbox import measure as bb
from brao.runners.blackbox.fake import FakeBlackBox
from brao.runners.blackbox.openai import OpenAIBlackBox
from tests.runners import test_blackbox_openai as sdk
from tests.runners.module_studies import set_topics
from tests.runners.test_buyer_modes import buyer  # noqa: F401
from tests.runners.test_company import cli


def report(out):
    return next(out.glob("orders-*_report.json"))


@pytest.mark.parametrize(
    ("kind", "search"), [("routes", True), ("orders", True), ("routes", False)]
)
def test_openai_web_results_in_saved_answers(buyer, monkeypatch, kind, search):
    path, out, calls = buyer
    snippet = "Provider passage for this action only."
    block = {**sdk.SEARCH, "id": "ws_private", "results": [{"snippet": snippet}]}
    client = sdk.StandIn(sdk.response([block, sdk.MESSAGE] if search else [sdk.MESSAGE]))

    def provider(config):
        return OpenAIBlackBox(model=config.model, effort="medium", client=client)

    monkeypatch.setattr(bb, "run_blackbox", partial(bb.run_blackbox, runner_factory=provider))
    if kind == "routes":
        cfg = YAML().load(path)
        cfg["scenarios"]["one"] = [["opening", "r1"], "r2", "decision"]
        YAML().dump(cfg, path)
        args = ("run", "scenarios", path)
    else:
        args = ("enumerate", path)
    cli(*args, "--repeats", "1", "--approve-usd", "10")
    snapshot = next(out.glob(f"{kind}-*/report.json"))
    assert "ws_private" not in snapshot.read_text()
    assert snippet not in json.dumps(calls["selector"])
    assert len(client.calls) >= 2
    assert all(snippet not in json.dumps(req["input"]) for req in client.calls)
    reply = json.loads(cli("report", "answer", snapshot, "--dialogue", "0", "--turn", "1"))
    saved = json.loads(cli("report", "answer", snapshot, reply["run_key"]))
    evidence = saved["web"] if kind == "routes" else saved["web_evidence"]
    if search:
        assert evidence["web_search_calls"][0]["results"] == [
            {"snippet": snippet, "snippet_chars": len(snippet)}
        ]
    else:
        # The saved include list distinguishes no tool call from a missing trace.
        assert evidence["web_search_calls"] == []


def three_requirements(path):
    yaml = YAML()
    data = yaml.load(path)
    set_topics(
        data,
        "Which analytics tool?",
        {"region": "EU only.", "identity": "Need Okta.", "logs": "Export logs."},
        "Recommend one?",
        max_buyer_turns=4,
    )
    with path.open("w") as stream:
        yaml.dump(data, stream)


@pytest.mark.parametrize("mode", ["adaptive", "scripted"])
def test_buyer_can_change_topic_after_a_clarification(buyer, monkeypatch, mode):
    path, _, calls = buyer
    price = "What does the hardware cost?"
    setup = "Which devices are certified?"
    clarification = "How many people will install it?"
    doc = YAML().load(path)
    set_topics(doc, "We need a device.", {"setup": setup, "price": price}, "Which one?")
    YAML().dump(doc, path)

    def provider(config):
        def reply(question):
            calls["bb"].append(question)
            return clarification

        return FakeBlackBox("openai", reply, model=config.model, item=config.model)

    monkeypatch.setattr(bb, "run_blackbox", partial(bb.run_blackbox, runner_factory=provider))
    messages = []

    def choose(prompt):
        rule, context = prompt.split("\n", 1)
        payload = json.loads(context)
        messages.append((rule, payload))
        return json.dumps(
            {
                "decisions": [
                    {"id": key, "suitable": True, "reason": "Independent of installation."}
                    for key in payload["candidates"]
                ]
            }
        )

    monkeypatch.setattr(buyer_tree, "make_llm", lambda *a, **kw: FakeLLM(choose))
    args = ("enumerate", path, "--buyer-mode", mode, "--repeats", "1")
    cli(*args, "--approve-usd", "5")
    assert calls["bb"].count(price) == 1
    assert calls["bb"].count("Which one?") == 2
    if mode == "adaptive":
        rule, payload = next((r, p) for r, p in messages if price in p["candidates"].values())
        assert "change topics" in rule
        assert "only the visible history" in rule
        assert "only if the assistant needs that information" in rule
        assert price in payload["brief"]
        assert payload["history"] == [
            {"role": "user", "content": "We need a device. " + setup},
            {"role": "assistant", "content": clarification},
        ]
    else:
        assert not messages

    monkeypatch.setattr(buyer_selector, "RUBRIC", "Different buyer instructions.")
    if mode == "adaptive":
        with pytest.raises(ConfigError, match="frozen"):
            cli(*args, "--dry-run")
    else:
        cli(*args, "--dry-run")


def test_six_orders_start_six_independent_histories_and_resume(buyer, monkeypatch):
    path, out, calls = buyer
    three_requirements(path)

    def all_suitable(prompt):
        body = json.loads(prompt.split("\n", 1)[1])
        calls["selector"].append(body)
        return json.dumps(
            {
                "decisions": [
                    {"id": k, "suitable": True, "reason": "The buyer can ask this."}
                    for k in body["candidates"]
                ]
            }
        )

    monkeypatch.setattr(buyer_tree, "make_llm", lambda *a, **kw: FakeLLM(all_suitable))
    args = (
        "enumerate",
        path,
        "--provider",
        "openai",
        "--buyer-mode",
        "adaptive",
    )
    assert "6 orders" in cli(*args, "--dry-run")
    assert not out.exists()
    assert not calls["bb"]
    cli(*args, "--repeats", "2", "--approve-usd", "15")
    filename = report(out)
    result = json.loads(filename.read_text())
    assert result["design"]["method"] == "balanced-independent-orders-v1"
    assert result["design"]["buyer_mode"] == "adaptive"
    assert result["complete_starts"] == result["admitted_starts"] == 12
    for rows in [result["receipts"][:6], result["receipts"][6:]]:
        assert sorted(row["order"] for row in rows) == list(range(6))
    assert len({r["turns"][0]["run_key"] for r in result["receipts"]}) == 12
    assert any(len(s["candidates"]) >= 2 for s in calls["selector"])
    assert {r["starts"] for r in result["funnel"]} == {2}
    html = next(out.glob("orders-*/funnel.html"))
    snapshot = next(out.glob("orders-*/report.json"))
    pair = cli("report", "compare", filename, "--a", "region", "--b", "logs")
    key = result["receipts"][0]["turns"][0]["run_key"]
    for source in (filename, html, snapshot):
        overview = json.loads(cli("report", "overview", source))
        assert overview["kind"] == "order_funnel"
        assert len(overview["groups"]) == 7
        assert cli("report", "compare", source, "--a", "region", "--b", "logs") == pair
        assert json.loads(cli("report", "patterns", source))["total"] == 15
        assert json.loads(cli("report", "answer", source, key))["text"].startswith("Splunk.")
        routing = json.loads(cli("report", "transitions", source, key))
        assert routing["total"] == 1
        first = routing["items"][0]
        assert first["parent_reply"] == key
        assert first["dialogue_id"] == 0
        assert set(first["reasons"].values()) == {"The buyer can ask this."}
        assert all(first["questions"].values())
        children = json.loads(cli("report", "paths", source, "--group", "0"))["items"]
        child = next(n for n in children if n["parent"])
        edge = json.loads(cli("report", "transitions", source, child["id"], "--group", "0"))
        assert edge["recorded"]
        assert edge["items"][0]["admission"] == "admitted"
    assert "Compare buyer paths" in html.read_text()
    before = len(calls["bb"]), len(calls["selector"])
    cli(*args)
    cli("report", "funnel", path, "--stage", "enumerate")
    assert "0 originally unknown" in cli("answers", "recover", path)
    assert json.loads(cli("answers", "recover", path, "--json"))["unfinished_starts"] == 0
    assert "saved" in cli("answers", "reextract", path, "--stage", "enumerate", "--dry-run").lower()
    assert (len(calls["bb"]), len(calls["selector"])) == before
    with pytest.raises(ConfigError, match="frozen"):
        cli(*args, "--repeats", "3")


def test_enumerated_buyer_alias_is_cumulative_across_all_report_formats(buyer, tmp_path):
    path, out, _ = buyer
    yaml = YAML()
    config = yaml.load(path)
    config["modules"]["r2"]["text"] = "We already use Splunk ES."
    with path.open("w") as stream:
        yaml.dump(config, stream)

    cli(
        "enumerate",
        path,
        "--buyer-mode",
        "scripted",
        "--repeats",
        "1",
        "--approve-usd",
        "10",
    )
    saved = report(out)
    standalone = tmp_path / "standalone_report.json"
    standalone.write_bytes(saved.read_bytes())
    for source in (
        standalone,
        next(out.glob("orders-*/report.json")),
        next(out.glob("orders-*/funnel.html")),
    ):
        replies = json.loads(cli("report", "replies", source, "--turn", "1"))["items"]
        assert {
            tuple(r["order"]): (r["first_mention"], r["company_named_by_buyer"]) for r in replies
        } == {
            ("r1", "r2"): (True, False),
            ("r2", "r1"): (True, True),
        }
        finals = json.loads(cli("report", "replies", source, "--turn", "final"))["items"]
        assert len(finals) == 2
        assert all(
            r["first_mention"] is False and r["company_named_by_buyer"] is True for r in finals
        )


def test_partial_block_keeps_paid_turns_and_separate_starts(buyer, monkeypatch):
    path, out, calls = buyer
    args = (
        "enumerate",
        path,
        "--buyer-mode",
        "scripted",
        "--jobs",
        "1",
        "--repeats",
        "1",
    )
    original = independent_orders.observe

    async def interrupted(*args, **kwargs):
        receipt = await original(*args, **kwargs)
        if args[3] == 1:
            raise CheckpointRequired("interrupted after the first paid replies were saved")
        return receipt

    with monkeypatch.context() as patched:
        patched.setattr(independent_orders, "observe", interrupted)
        with pytest.raises(CheckpointRequired, match="interrupted"):
            cli(*args, "--approve-usd", "5")
    first = json.loads(report(out).read_text())
    assert first["complete_starts"] == 0
    assert len(first["receipts"]) == 1
    assert json.loads(cli("answers", "recover", path, "--json"))["unfinished_starts"] == 1
    calls_before = len(calls["bb"])
    cli(*args, "--approve-usd", "5")
    final = json.loads(report(out).read_text())
    assert final["complete_starts"] == final["admitted_starts"] == 2
    assert final["receipts"][0] == first["receipts"][0]
    assert len(calls["bb"]) == calls_before


def test_insufficient_budget_buys_no_part_of_the_first_block(buyer):
    path, out, calls = buyer
    with pytest.raises(BudgetCapReached, match="complete block"):
        cli("enumerate", path, "--approve-usd", "0")
    assert not calls["bb"]
    assert not calls["selector"]
    assert json.loads(report(out).read_text())["admitted_starts"] == 0


def test_recover_after_provider_funding_resumes_one_adaptive_start(buyer, monkeypatch):
    path, out, calls = buyer
    order_cmd = (
        "enumerate",
        path,
        "--repeats",
        "1",
        "--jobs",
        "1",
        "--buyer-mode",
        "adaptive",
        "--approve-usd",
        "5",
    )
    recover_cmd = ("answers", "recover", path, "--json")

    def no_credits(prompt):
        raise ProviderUnavailable("You have no credits remaining", provider="openai")

    with monkeypatch.context() as offline:
        offline.setattr(buyer_tree, "make_llm", lambda *a, **kw: FakeLLM(no_credits))
        with pytest.raises(ProvidersUnavailable, match="no credits"):
            cli(*order_cmd)
    assert len(calls["bb"]) == 1
    preview = json.loads(cli(*recover_cmd))
    assert preview["complete_starts"] == 0
    assert preview["original_unknowns"] == 0
    assert preview["unfinished_starts"] == 2
    first, other = preview["unfinished_dialogues"]
    assert first["status"] == "provider_action_required"
    assert first["steps"][0]["cause"] == "provider_credits"
    assert first["steps"][0]["turn"] == 2
    saved_reply = first["saved_replies"][0]["run_key"]
    assert other["status"] == "not_started"
    assert preview["forecast"]["remaining_provider_turns"] == 2
    assert len(calls["bb"]) == 1

    result = json.loads(cli(*recover_cmd, "--apply", "--approve-usd", "5"))
    assert result["resumed_starts"] == 1
    assert result["unfinished_starts"] == 1
    assert result["complete_starts"] == 0
    assert result["unfinished_dialogues"][0]["status"] == "not_started"
    checkpoint = json.loads(report(out).read_text())
    assert checkpoint["receipts"][0]["turns"][0]["run_key"] == saved_reply
    assert checkpoint["recovery"]["receipts"] == []
    assert sum("Which analytics tool?" in message for message in calls["bb"]) == 1
    again = json.loads(cli(*recover_cmd, "--apply", "--approve-usd", "5"))
    assert again["invocation_spent_usd"] == 0
    cli(*order_cmd)
    assert json.loads(report(out).read_text())["complete_starts"] == 2


@pytest.mark.parametrize("mode", ["scripted", "adaptive"])
def test_enumerated_buyers_get_independent_openings_and_only_run_their_assigned_order(
    buyer, monkeypatch, mode
):
    path, out, calls = buyer
    three_requirements(path)
    histories = []
    original = FakeBlackBox.run

    async def record(self, prompt, *, location, history=None):
        histories.append((prompt, tuple(m["content"] for m in (history or []))))
        return await original(self, prompt, location=location, history=history)

    monkeypatch.setattr(FakeBlackBox, "run", record)
    cli(
        "enumerate",
        path,
        "--buyer-mode",
        mode,
        "--repeats",
        "1",
        "--approve-usd",
        "15",
    )
    result = json.loads(report(out).read_text())
    assert result["design"]["method"] == "balanced-independent-orders-v1"
    assert result["complete_starts"] == 6
    assert len({r["turns"][0]["run_key"] for r in result["receipts"]}) == 6
    roots = [prompt for prompt, history in histories if not history]
    assert len(roots) == 6
    assert len(set(roots)) == 3
    second = [history for _, history in histories if len(history) == 2]
    assert len(second) == len({h[1] for h in second}) == 6
    closings = [h for prompt, h in histories if prompt == "Recommend one?"]
    assert len(closings) == 6
    if mode == "scripted":
        assert not calls["selector"]
        assert len(histories) == 24
    else:
        assert calls["selector"]
        assert sorted(len(h) for h in closings) == [2, 2, 2, 2, 6, 6]


def test_resume_preserves_private_model_steps_but_only_replies_reach_buyer(buyer, monkeypatch):
    path, out, calls = buyer
    cfg = YAML().load(path)
    cfg["scenarios"]["one"] = [["opening", "r1"], "r2", "decision"]
    YAML().dump(cfg, path)
    args = ("run", "scenarios", path, "--repeats", "1")
    original = FakeBlackBox.run
    requests = []

    async def record(self, prompt, *, location, history=None):
        requests.append(history or [])
        result = await original(self, prompt, location=location, history=history)
        result.turn_messages = [
            {"role": "user", "content": prompt},
            {"type": "web_search_call", "id": f"private-step-{len(requests)}"},
            {"type": "message", "role": "assistant", "content": result.text},
        ]
        return result

    async def interrupted(*args, **kwargs):
        raise ConfigError("stop after the first answer")

    monkeypatch.setattr(FakeBlackBox, "run", record)
    with monkeypatch.context() as patch:
        patch.setattr(buyer_modes.buyer_selector, "evaluate", interrupted)
        with pytest.raises(ConfigError, match="stop after the first"):
            cli(*args)
    assert requests == [[]]
    cli(*args)
    assert [len(r) for r in requests] == [0, 3, 6]
    assert requests[1] == requests[2][:3]
    assert requests[2][1]["id"] == "private-step-1"
    assert requests[2][4]["id"] == "private-step-2"
    assert calls["selector"]
    assert "private-step-" not in json.dumps(calls["selector"])
    assert "private-step-" not in next(out.glob("routes-*/report.json")).read_text()


def test_enumerate_local_verification_is_a_primary_metric(buyer):
    path, out, _ = buyer
    cfg = YAML().load(path)
    cfg["verification_rules"] = {"docs": {"type": "citations", "any_of": ["https://example.org"]}}
    cfg["verify"] = {"docs": "final_turn"}
    cfg["analysis"] = {
        "method": "fixed",
        "repeats": 1,
        "primary_comparisons": [{"metric": "verification:docs"}],
    }
    YAML().dump(cfg, path)
    assert "Primary verification" in cli("enumerate", path, "--dry-run")
    cli("enumerate", path, "--approve-usd", "10")
    directory = next(out.glob("orders-*/report.json")).parent
    sample = json.loads(
        cli(
            "report",
            "compare",
            directory,
            "--a",
            "*",
            "--b",
            "*",
            "--turn",
            "final",
            "--metric",
            "verification:docs",
        )
    )
    assert sample["turns"][0]["shared"]["verification"]["assigned"] >= 2
    if node := shutil.which("node"):
        browser = Path(__file__).parents[1] / "calibration/scenario_funnel_browser.cjs"
        view = json.loads(
            subprocess.check_output(
                [node, browser, directory, "verification-metric", "verification:docs"], text=True
            )
        )
        assert view["active"] == "true"
        assert "comparable" not in view["rows"]
        assert "comparable" in view["detail"]
    assert "0 extraction calls" in cli(
        "answers", "verify", path, "--report", directory, "--dry-run"
    )
