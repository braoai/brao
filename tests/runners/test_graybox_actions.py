"""Public CLI and wire checks for per-action OpenAI replay. All providers are local fakes."""

import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from brao.calibration.graybox_actions import action_plan
from brao.calibration.graybox_cost import ReplayPrice, forecast_settings
from brao.calibration.graybox_sources import NativeDialogue, native_turn
from brao.errors import ConfigError
from brao.runners.graybox import question_input
from tests.runners.test_buyer_modes import buyer  # noqa: F401
from tests.runners.test_company import check_path, cli  # noqa: F401
from tests.runners.test_graybox import RIVAL, baseline_command, experiment, trace  # noqa: F401
from tests.runners.test_page_hypothesis import PRICING, SUPPORT
from tests.runners.test_whitebox_measure import wb_study  # noqa: F401

SAVED = "Observed snippet, unchanged in both arms."
READ = "Recorded original. " * 50
POLICY = {"page_chars": None, "turn_chars": None}


def search():
    return {
        "status": "completed",
        "action": {
            "type": "search",
            "queries": ["pricing", "support"],
            "sources": [{"url": SUPPORT}, {"url": PRICING}],
        },
        "results": [
            {"type": "text_result", "url": PRICING, "title": "Pricing", "snippet": SAVED},
            {"type": "text_result", "url": PRICING, "snippet": "Second snippet."},
        ],
    }


def read(url=PRICING, text=READ, pattern=None):
    action = {"type": "open_page", "url": url}
    if pattern:
        action.update(type="find_in_page", pattern=pattern)
    return {
        "status": "completed",
        "action": action,
        "results": [{"type": "text_result", "url": url, "snippet": text}],
    }


def prepare(source, calls):
    data = json.loads(source.read_text())
    first = trace([SUPPORT, PRICING])
    first["web_search_calls"] = [search()]
    second = trace([SUPPORT, PRICING])
    second["web_search_calls"] = [search(), *calls]
    second["actions"] = [{"kind": c["action"]["type"], "url": c["action"]["url"]} for c in calls]
    data["web"]["native-1-1"] = first
    data["web"]["native-1-2"] = second
    data["web"]["native-1-3"]["web_search_calls"] = []
    source.write_text(json.dumps(data))
    return data


def outputs(call):
    return [
        json.loads(v["output"]) for v in call["input"] if v.get("type") == "function_call_output"
    ]


def test_repeated_url_results_are_frozen_by_action_and_replayed_in_order(experiment):  # noqa: F811
    args, source, check, requests, fetched = experiment
    native = prepare(
        source, [read(), read(SUPPORT, pattern="identity"), read(text="Repeated read")]
    )
    preview = cli(*args, "--pairs", 1, "--dry-run")
    assert "eligible target page results in 1/1" in preview
    assert "2 (1 dialogues)" in preview
    cli(*args, "--pairs", 1, "--approve-usd", 5)
    assert not fetched
    assert len(requests) == 5
    assert outputs(requests[0]) == [search()]
    for arm, request in enumerate(requests[1:3]):
        first, second, opened, found, repeated = outputs(request)
        assert first == second == search()
        assert opened["action"] == read()["action"]
        assert found["action"] == read(SUPPORT, pattern="identity")["action"]
        assert ("Entra ID" in json.dumps([opened, found])) == bool(arm)
        assert "Recorded original" not in json.dumps(request)
        assert len(repeated["results"][0]["snippet"]) <= len("Repeated read")
        assert outputs(requests[3 + arm]) == outputs(request)
        assert all(item.get("type") != "web_search" for item in request["tools"])
    folder = next(check.out.glob("graybox-ab-openai-*"))
    overview = json.loads(cli("report", "overview", folder))
    assert overview["design"]["method"] == "openai-graybox"
    diagnostics = next(iter(overview["edit_exposure"]["by_scenario"].values()))
    assert diagnostics["changed_pairs"] == 1
    for target in diagnostics["urls"]:
        assert target["changed"] == target["model"] == target["new_wording"] == 1
        assert target["unknown"] == 0
        assert target["python"] == 0
    assert overview["source_coverage"]["actions_by_type"] == {
        "search": 2,
        "open_page": 2,
        "find_in_page": 1,
    }
    key = json.loads(cli("report", "answer", folder, "--pair", 1, "--turn", 2, "--arm", "b"))[
        "run_key"
    ]

    def saved():
        return json.loads(cli("report", "answer", folder, key))["web_evidence"]

    ev = saved()
    assert ev["replay_mode"] == "native_results"
    assert len(ev["replayed_actions"]) == 4
    assert [r["action_index"] for r in ev["sources"]] == [1, 1, 2, 3, 4]
    assert [r["result_index"] for r in ev["sources"]] == [1, 2, 1, 1, 1]
    assert ev["sources"][0]["original_fragment"] == SAVED
    assert ev["sources"][1]["original_fragment"] == "Second snippet."
    assert "variant_fragment" not in ev["sources"][0]
    assert ev["sources"][2]["native_chars"] == len(READ)
    hits = json.loads(cli("report", "sources", folder, "--url", PRICING))["urls"][0]
    for side in ("a", "b"):
        assert hits[side]["total"]["source"] == 2
        assert hits[side]["total"]["returned"] == 1
        assert hits[side]["turns"]["1"]["returned"] == 0
    if node := shutil.which("node"):
        viewer = Path(__file__).parents[1] / "calibration/scenario_funnel_browser.cjs"
        view = json.loads(subprocess.check_output([node, viewer, folder, "graybox"], text=True))
        assert "Sources and passages · 2" in view["passages"]
        assert "Original passage" in view["passages"]
        assert "Edited passage" in view["passages"]
        assert "Web actions" not in view["passages"]
        assert "Source snapshots" in view["method"]
    cli(*args, "--report-only")
    assert saved() == ev
    native["web"]["native-1-2"]["web_search_calls"][1]["results"][0]["snippet"] = "different"
    source.write_text(json.dumps(native))
    with pytest.raises(ConfigError, match="frozen"):
        cli(*args, "--pairs", 1, "--dry-run")
    assert len(requests) == 5


def test_no_page_text_cannot_trigger_variant_or_download(experiment):  # noqa: F811
    args, source, check, requests, fetched = experiment
    missing, null, empty, blank, redirect = [read() for _ in range(5)]
    del missing["results"]
    null["results"] = None
    empty["results"] = []
    blank["results"] = [{"url": PRICING}]
    redirect["results"][0]["url"] = SUPPORT
    calls = [missing, null, empty, blank, redirect]
    prepare(source, calls)
    preview = cli(*args, "--pairs", 1, "--dry-run")
    assert "eligible target page results in 0/1" in preview
    assert "WARNING · no saved pair" in preview
    assert "different text 0 · new wording 0" in preview
    assert "up to 3 replies" in preview
    cli(*args, "--pairs", 1, "--approve-usd", 5)
    assert not fetched
    assert len(requests) == 3
    assert outputs(requests[1]) == [search(), search(), *calls]
    folder = next(check.out.glob("graybox-ab-openai-*"))
    assert not json.loads(cli("report", "errors", folder))["errors"]
    report = json.loads((folder / "report.json").read_text())
    turn = report["dialogues"][0]["turns"][1]
    assert turn["shared"]
    assert turn["changed_urls"] == []
    assert [a["results_state"] for a in turn["replayed_actions"]] == [
        "present",
        "missing",
        "null",
        "empty",
        "present",
        "present",
    ]


@pytest.mark.parametrize("supply", [True, False])
def test_agreement_replaces_only_the_read_and_preserves_the_native_trace(experiment, supply):  # noqa: F811
    args, source, _, requests, fetched = experiment
    prepare(source, [read(), read(SUPPORT, pattern="terms")])
    command, directory = baseline_command(args, source)
    control = source.parent / "control.txt"
    control.write_text("Reviewed control text.")
    if supply:
        command.extend(["--original-page", f"{PRICING}={control}"])
    cli(*command, "--pairs", 1, "--approve-usd", 5)
    assert not fetched
    assert len(requests) == 3
    first, second, page, other = outputs(requests[1])
    assert first == second == search()
    assert page["results"][0]["snippet"] == (control.read_text() if supply else READ)
    assert other == read(SUPPORT, pattern="terms")
    folder = next(directory.glob("graybox-agreement-openai-*"))
    key = json.loads(
        cli("report", "answer", folder, "--pair", 1, "--turn", 2, "--box", "blackbox")
    )["run_key"]
    evidence = json.loads(cli("report", "answer", folder, key))["web_evidence"]
    assert evidence["web_search_calls"][1]["results"][0]["snippet"] == READ


def test_native_length_and_forecast_use_each_result_and_the_whole_history():
    web = trace([PRICING, SUPPORT])
    web["web_search_calls"] = [search(), read(text="x" * 40_000), read(text="y" * 10_000)]
    turn = native_turn({"run_key": "k", "turn": 1, "question": "Cost?"}, {"k": web}, {})
    plan = action_plan(turn, POLICY)
    assert [item.limit for item in plan.results] == [len(SAVED), 15, 40_000, 10_000]
    limited = action_plan(turn, {"turn_chars": 50, "page_chars": 30_000})
    assert sum(item.limit for item in limited.results) == 50
    assert [item.limit for item in limited.results] == [0, 0, 37, 13]
    assert question_input("?", {"web_search_calls": []}, 1) == [{"role": "user", "content": "?"}]
    row = NativeDialogue(1, (turn, turn), 2)
    provider = SimpleNamespace(name="openai", model="openai/test")
    design = {"page_chars": 12_000, "turn_chars": 32_000, "documents": {}, "action_replay": POLICY}
    cfg = forecast_settings(provider, design, [row])
    price = ReplayPrice(SimpleNamespace(), provider, design, cfg, 0.0)
    assert cfg["fresh_turn_chars"] == plan.forecast_chars() > 50_000
    assert (
        price.input_tokens(row, 2)
        == cfg["base_input_tokens"] + (2 * plan.forecast_chars() + 3) // 4
    )
    assert price.input_tokens(None, 2) == price.input_tokens(row, 2)
    assert action_plan(turn, None) is None


def test_strict_read_identity_and_source_only_inventory():
    from brao.calibration.source_events import native_events, paired_events

    web = trace([PRICING, SUPPORT])
    source_call = search()
    source_call["results"][0]["url"] = PRICING + "?utm_source=x#product"
    source_call["results"][1]["url"] = RIVAL
    invalid, missing, blank, failure = [read() for _ in range(4)]
    invalid["results"][0]["url"] = "javascript:void(0)"
    del missing["results"][0]["url"]
    blank["results"][0]["snippet"] = " "
    failure["status"] = "failed"
    web["web_search_calls"] = [source_call, invalid, missing, blank, failure]
    turn = native_turn({"run_key": "k", "turn": 1, "question": "Cost?"}, {"k": web}, {})
    plan = action_plan(turn, POLICY)
    assert not plan.targets({PRICING, SUPPORT, RIVAL})
    assert plan.receipts()[0]["source_only_urls"] == [SUPPORT]
    assert plan.calls[0]["results"][0]["url"] == PRICING + "?utm_source=x#product"
    assert RIVAL in native_events(web).urls()
    events = paired_events(
        {"web": {}, "texts": {"s": "snippet"}},
        {
            "a": {"answer_blob": "reply"},
            "replay_mode": "native_results",
            "sources": [
                {"action": "search", "url": RIVAL, "status": "ok", "original_fragment_blob": "s"}
            ],
        },
        "a",
        replayed=True,
        link_cache={},
    )
    assert RIVAL in events.urls()
    assert RIVAL not in events.hits["returned"]


def test_url_only_archives_do_not_authorize_an_edit_on_new_runs(experiment):  # noqa: F811
    args, source, check, requests, fetched = experiment
    data = json.loads(source.read_text())
    data["web"]["native-1-2"] = trace([PRICING])
    source.write_text(json.dumps(data))
    preview = cli(*args, "--pairs", 1, "--dry-run")
    assert "URL-only fallback for 2 turns" in preview
    assert "No eligible target reads" in preview
    cli(*args, "--pairs", 1, "--approve-usd", 5)
    assert len(requests) == 3
    assert "Entra ID" not in json.dumps(requests)
    report = json.loads((next(check.out.glob("graybox-ab-openai-*")) / "report.json").read_text())
    assert report["graybox"]["exposure"] == {"unchanged": 1}
    assert fetched == [RIVAL, PRICING]


def test_missing_source_list_does_not_discard_recorded_actions(experiment):  # noqa: F811
    args, source, check, requests, fetched = experiment
    data = prepare(source, [read()])
    web = data["web"]["native-1-2"]
    web["complete"]["sources"] = False
    web["search_calls"][0]["source_indices"] = None
    del web["web_search_calls"][0]["action"]["sources"]
    source.write_text(json.dumps(data))
    assert "eligible target page results in 1/1" in cli(*args, "--pairs", 1, "--dry-run")
    cli(*args, "--pairs", 1, "--approve-usd", 5)
    assert len(requests) == 5
    assert not fetched
    report = json.loads((next(check.out.glob("graybox-ab-openai-*")) / "report.json").read_text())
    cell = report["dialogues"][0]["turns"][1]
    assert cell["source_complete"] is False
    assert cell["changed_urls"] == [PRICING]
    assert report["graybox"]["source_coverage"]["incomplete_native_turns"] == 1


@pytest.mark.parametrize(
    ("case", "step"),
    [("early_endpoint", 1), ("closing", 2), ("short", 2), ("pruned", "final"), ("late", "final")],
)
def test_edit_opportunity_stops_at_primary_and_distinguishes_normal_exit(experiment, case, step):  # noqa: F811
    args, source, check, _, _ = experiment
    seed = prepare(source, [read()])
    arm = seed["agreement"]["scenarios"]["region"]["pairs"][0]["bb"]
    turns = arm["turns"]
    if case == "closing":
        arm["turns"] = {"1": turns["1"], "final": {**turns["2"], "closing": True}}
    if case == "short":
        arm["turns"] = {"1": turns["1"], "final": turns["1"]}
    if case == "pruned":
        arm.update(turns={}, outcome="pruned")
    if case == "late":
        turns["final"] = turns["1"]
    source.write_text(json.dumps(seed))
    args = [*args, "--pairs", 1, "--turn", step]
    preview = cli(*args, "--dry-run")
    assert "eligible target page results in 0/1" in preview
    assert "Different selected A/B passages in 0/1" in preview
    assert "WARNING · no saved pair" in preview
    cli(*args, "--approve-usd", 5)
    folder = next(check.out.glob("graybox-ab-openai-*"))
    overview = json.loads(cli("report", "overview", folder))
    exposure = next(iter(overview["edit_exposure"]["by_scenario"].values()))
    assert exposure["unknown_pairs"] == exposure["changed_pairs"] == 0
    assert all(url["unknown"] == url["variant_returned"] == 0 for url in exposure["urls"])


def test_edit_preview_with_missing_history_preserves_known_hits():
    from brao.calibration.edit_exposure import preview_edits
    from brao.calibration.graybox_documents import SourceDocument
    from brao.config.calibration import Blackbox
    from brao.runners.blackbox.anthropic import CODE_EXECUTION

    def document(text):
        return SourceDocument("text/plain", text, text)

    prefix = "A baseline passage. " * 1200
    docs = {
        PRICING: {"original": document(prefix), "variant": document(prefix + "Test new wording")}
    }
    first = trace([PRICING])
    ref = {"turn": 1, "question": "What price?", "run_key": "one"}
    turn = native_turn(ref, {"one": first}, {})
    rows = [NativeDialogue(1, (), None), NativeDialogue(2, (turn,), None)]
    design = {
        "provider": "anthropic",
        "page_callers": ["direct", CODE_EXECUTION],
        "page_chars": 12000,
        "programmatic_page_chars": 80000,
    }

    def preview(policy=None):
        data = preview_edits(
            docs,
            rows,
            {"one": {"web": first}},
            design,
            ["region"],
            "final",
            lambda *_: None,
            policy,
        )
        return data["by_scenario"]["region"]["urls"][0]

    page = preview()
    assert page["source"] == {"observed": 1, "unknown": 1}
    assert page["requested"] == page["returned"] == {"observed": 0, "unknown": 2}
    assert page["if_read"]["model"] == {"passage_changed": False, "new_wording": False}
    assert page["if_read"]["python"] == {"passage_changed": True, "new_wording": True}
    for policy in (
        Blackbox(web_search="native", blocked_domains=["splunk.com"]),
        Blackbox(web_search="native", allowed_domains=["different.org"]),
    ):
        blocked = preview(policy)
        assert not blocked["allowed"]
        assert not blocked["if_read"]
