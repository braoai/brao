"""The ChatGPT page experiment replays each native turn, including those after exposure."""

import json
import shutil
import subprocess
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from ruamel.yaml import YAML

from brao.answer.mentions import alias_design
from brao.calibration import graybox
from brao.calibration.company_check import load_check
from brao.calibration.funnel_graph import GRAPH_SCHEMA
from brao.calibration.graybox_documents import prepare_documents
from brao.calibration.graybox_sources import native_turn
from brao.errors import ConfigError
from brao.llm.fake import FakeLLM
from brao.web.fetch import FetchResult
from tests.runners.module_studies import role_config
from tests.runners.test_buyer_modes import buyer  # noqa: F401
from tests.runners.test_company import check_path, cli  # noqa: F401
from tests.runners.test_page_hypothesis import PRICING, SUPPORT, configure, reviewer
from tests.runners.test_whitebox_measure import wb_study  # noqa: F401

RIVAL = "https://example.org/identity"
QUESTIONS = ["Which analytics tool?", "Does it support identity access?", "Which provider?"]


def trace(urls, *, complete=True):
    return {
        "signals": {"searched": bool(urls)},
        "complete": {"sources": complete},
        "sources": [{"url": url} for url in urls],
        "search_calls": [
            {
                "queries": ["identity"],
                "source_indices": list(range(len(urls))),
                "status": "completed",
            }
        ]
        if urls
        else [],
        "actions": [],
        "answer_links": [{"url": "https://example.org/citation-only"}],
    }


def native_report(path):
    report = {
        "schema": GRAPH_SCHEMA,
        "stage": "agreement",
        "company": "Splunk Enterprise Security",
        "groups": [],
        "texts": {},
        "web": {},
        "summary": [],
        "signals": {},
        "confidence": 90,
        **alias_design(4),
        "agreement": {"provider": "openai", "scenarios": {"region": {"pairs": []}}},
    }
    for pair, sources in enumerate(
        (
            [[RIVAL], [PRICING, RIVAL, SUPPORT], []],
            [[RIVAL], [], []],
        ),
        1,
    ):
        refs = {}
        for step, urls in enumerate(sources, 1):
            key = f"native-{pair}-{step}"
            refs[str(step)] = {
                "run_key": key,
                "turn": step,
                "question": QUESTIONS[step - 1],
                "answer_blob": key,
                "events": {"recommended": False, "mentioned": pair == 1},
            }
            report["web"][key] = trace(urls)
            if pair == 1 and step == 2:
                # The first turn still exercises the URL-only archive reader.
                # Search alone cannot expose an edit in action-based replay.
                evidence = report["web"][key]
                evidence["actions"] = [{"kind": "open_page", "url": url} for url in urls]
                evidence["web_search_calls"] = [
                    {
                        "status": "completed",
                        "action": {
                            "type": "search",
                            "query": "identity",
                            "sources": evidence["sources"],
                        },
                        "results": [],
                    },
                    *[
                        {
                            "status": "completed",
                            "action": {"type": "open_page", "url": url},
                            "results": [
                                {
                                    "type": "text_result",
                                    "url": url,
                                    "snippet": "Native documentation. " * 25,
                                }
                            ],
                        }
                        for url in urls
                    ],
                ]
            report["texts"][key] = f"NATIVE-REPLY-{pair}-{step}" + (
                "; ruled out Splunk." if pair == 1 else ""
            )
        refs["final"] = refs["3"]
        report["agreement"]["scenarios"]["region"]["pairs"].append(
            {"pair": pair, "bb": {"turns": refs}}
        )
    path.write_text(json.dumps(report))
    return report


def test_native_source_provenance_and_unknowns():
    ref = {"run_key": "k", "turn": 1, "question": "Buyer?"}
    evidence = trace([PRICING, SUPPORT, RIVAL])
    evidence["search_calls"][0]["source_indices"] = [2, 0, 2, 1]
    evidence["actions"] = [{"kind": "open_page", "url": "https://example.com/open"}]
    turn = native_turn(ref, {"k": evidence}, {})
    assert turn.urls == (RIVAL, PRICING, SUPPORT, "https://example.com/open")
    assert turn.complete
    assert native_turn(ref, {"k": trace([])}, {}).complete
    assert not native_turn(ref, {"k": trace([])}, {}).used_web
    assert not native_turn(ref, {}, {}).complete
    evidence["search_calls"][0]["source_indices"] = None
    assert not native_turn(ref, {"k": evidence}, {}).complete


@pytest.fixture
def experiment(check_path, buyer, monkeypatch, request):  # noqa: F811
    buyer_path = buyer[0]
    provider_name = getattr(request, "param", "openai")
    pages = configure
    if isinstance(provider_name, tuple):
        provider_name, pages = provider_name
    # Page review and both graybox providers must work with native-only settings.
    providers = check_path.parent / "providers.yml"
    settings = YAML().load(providers)
    for profile in settings["providers"]:
        profile.pop("whitebox", None)
    settings.pop("search_engines", None)
    YAML().dump(settings, providers)
    monkeypatch.delenv("BRAVE_API_KEY", raising=False)
    monkeypatch.delenv("SERPER_API_KEY", raising=False)
    for path in [check_path, buyer_path]:
        data = YAML().load(path)
        if path == check_path:
            data["experiment"]["providers"] = data["measurement"]["providers"] = [provider_name]
        else:
            data["models"] = [role_config(provider_name)]
        YAML().dump(data, path)
    pages(check_path)
    check = load_check(check_path)
    author, _ = reviewer(check, monkeypatch)
    cli("check", "propose", check_path, "--model", author)
    assert check.saved("proposals")["accepted"]
    source = check_path.parent / "native.json"
    native = native_report(source)
    native["agreement"]["provider"] = provider_name
    source.write_text(json.dumps(native))
    calls, fetched = [], []
    monkeypatch.setenv("OPENAI_API_KEY", "test")

    class Pages:
        def __init__(
            self,
            cfg,
            blobs,
            *,
            retain_document=False,
            source_documents=False,
            claude_metadata=False,
        ):
            self.blobs = blobs
            self.retain_document = retain_document

        async def fetch(self, url, *, page_chars):
            assert url in (PRICING, SUPPORT, RIVAL)
            fetched.append(url)
            text = "Rival page."
            document = (
                {
                    "origin": "http",
                    "raw_blob": self.blobs.put("<p>Rival page.</p>", "text/html").sha256,
                    "extracted_blob": self.blobs.put(text, "text/plain").sha256,
                    "extracted_chars": len(text),
                }
                if self.retain_document
                else None
            )
            return FetchResult(
                url,
                url,
                status="ok",
                text_blob=self.blobs.put(text[:page_chars], "text/plain").sha256,
                truncated=page_chars is not None and len(text) > page_chars,
                document=document,
            )

        async def close(self):
            pass

    monkeypatch.setattr(graybox, "Fetcher", Pages)

    @asynccontextmanager
    async def client(*args, **kwargs):
        yield SimpleNamespace(responses=SimpleNamespace(create=respond))

    async def respond(**kwargs):
        assert "max_output_tokens" not in kwargs
        assert "max_tool_calls" not in kwargs
        calls.append(kwargs)
        supported = "supports Entra ID" in json.dumps(kwargs["input"]) or any(
            item.get("role") == "assistant" and item["content"] == "Splunk"
            for item in kwargs["input"]
        )
        text = "Splunk" if supported else "Elastic"
        return SimpleNamespace(
            status="completed",
            model=kwargs["model"],
            usage=SimpleNamespace(input_tokens=50, output_tokens=10),
            output=[
                SimpleNamespace(
                    type="message", content=[SimpleNamespace(type="output_text", text=text)]
                )
            ],
            model_dump=lambda **_: {
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {
                                "type": "output_text",
                                "text": text,
                                "annotations": [
                                    {
                                        "type": "url_citation",
                                        "url": "https://example.org/replay-source",
                                    }
                                ],
                            }
                        ],
                    }
                ]
            },
        )

    monkeypatch.setattr(graybox, "openai_client", client)

    def grade(prompt):
        name = "Splunk" if "Splunk" in prompt.rsplit("<<<", 1)[-1] else "Elastic"
        # Selected discovery roles and ordinary shortlist extraction use the same test answer.
        if "Elastic" in prompt[-300:]:
            name = "Elastic"
        return json.dumps(
            {"shortlist": [name], "vendors": [{"name": name, "outcome": "recommended"}]}
        )

    monkeypatch.setattr(graybox, "make_llm", lambda *_: FakeLLM(grade))
    args = [
        "study",
        "test",
        check_path,
        "--graybox",
        source,
        "--buyer-check",
        buyer_path,
        "--scenario",
        "region",
    ]
    return args, source, check, calls, fetched


def baseline_command(args, source):
    from brao.calibration.brief_study import load_briefs

    path = args[args.index("--buyer-check") + 1]
    _, study = load_briefs(path, paired_scenarios=["region"])
    directory = study.calibration.resolve(study.cal.report.out)
    return [
        "run",
        "agreement",
        path,
        "--box",
        "graybox",
        "--native-report",
        source,
        "--scenario",
        "region",
    ], directory


def test_agreement_box_selects_baseline_replay(experiment):
    args, source, _, calls, fetched = experiment
    buyer_path = args[args.index("--buyer-check") + 1]
    command = ["run", "agreement", buyer_path, "--scenario", "region", "--dry-run"]
    assert "--box" in cli(*command, code=2)
    for box in ("bb", "whitebox"):
        assert "Invalid value for '--box'" in cli(
            *command, "--box", box, "--native-report", source, code=2
        )
    assert "--native-report" in cli(*command, "--box", "graybox", code=2)
    preview = cli(*command, "--box", "graybox", "--native-report", source, "--pairs", 2)
    assert "up to 6 replies" in preview
    assert not calls
    assert not fetched


def test_document_limits_and_receipts_survive_report_only(experiment):
    from brao.storage import storage_paths
    from brao.storage.blobs import BlobStore

    args, _, check, calls, fetched = experiment
    tools = args[2].parent / "providers.yml"
    settings = YAML().load(tools)
    profile = next(p for p in settings["providers"] if p["name"] == "openai")
    profile["graybox"] = {"page_chars": 8, "turn_chars": 12}
    YAML().dump(settings, tools)
    preview = cli(*args, "--pairs", 1, "--dry-run")
    assert "first 8 characters" in preview
    assert "share 12 characters" in preview
    assert "prior and current passages" in preview
    assert not calls
    assert not fetched
    cli(*args, "--pairs", 1, "--approve-usd", 5)
    folder = next(check.out.glob("graybox-ab-openai-*"))
    design = json.loads(cli("report", "overview", folder))["design"]
    assert design["page_chars"] == 8
    assert design["turn_chars"] == 12
    assert design["documents"]["extractor"].startswith("trafilatura-")
    assert design["input_forecast"]["chars_per_token"] == 4
    key = json.loads(cli("report", "answer", folder, "--pair", 1, "--turn", 2, "--arm", "a"))[
        "run_key"
    ]
    answer = json.loads(cli("report", "answer", folder, key))
    sources = answer["web_evidence"]["sources"]
    assert len(sources) == 3
    assert all(s["passage_limit_chars"] == 4 for s in sources)
    rival = next(s for s in sources if s["url"] == RIVAL)
    stored = rival["documents"]["original"]
    blobs = BlobStore.local(storage_paths(check.study.calibration).blobs)
    assert stored["origin"] == "native_result"
    assert stored["delivered_to"] == "model"
    assert stored["delivered_chars"] == 4
    assert blobs.available_text(stored["delivered_blob"]) == rival["original_fragment"]
    assert "Rival page." not in (folder / "report.json").read_text()
    first = json.loads((folder / "report.json").read_text())["dialogues"][0]["turns"][0]
    assert first["replay_mode"] == "url_fallback"
    snapshot = first["sources"][0]["documents"]["original"]
    assert blobs.available_text(snapshot["raw_blob"]) == "<p>Rival page.</p>"
    assert blobs.available_text(snapshot["extracted_blob"]) == "Rival page."
    assert snapshot["raw_blob"] not in json.dumps(calls)
    target = next(s for s in sources if s["url"] == PRICING)
    for version in ("original", "variant"):
        doc = target["documents"][version]
        assert doc["origin"] == "supplied"
        assert doc["media_type"] == "text/plain"
        assert doc["raw_blob"] == doc["extracted_blob"] == doc["provided_blob"]
        assert blobs.available_text(doc["provided_blob"])
    before = len(calls)
    profile["graybox"]["turn_chars"] = 20
    YAML().dump(settings, tools)
    with pytest.raises(ConfigError, match="frozen"):
        cli(*args, "--pairs", 1, "--approve-usd", 5)
    settings["web"]["fetcher"]["max_bytes"] = 1024
    YAML().dump(settings, tools)
    cli(*args, "--report-only")
    assert json.loads(cli("report", "overview", folder))["design"] == design
    assert not fetched[1:]
    assert len(calls) == before


@pytest.mark.parametrize(
    ("provider", "options"),
    [
        ("openai", {"turn_chars": 0}),
        ("openai", {"page_chars": True}),
        ("anthropic", {"page_chars": -1}),
        ("anthropic", {"turn_chars": 12000}),
        ("google", {"page_chars": 9000}),
    ],
)
def test_graybox_config_rejects_unsupported_limits(provider, options):
    from pydantic import ValidationError

    from brao.config.calibration import ProviderTools

    with pytest.raises(ValidationError):
        ProviderTools.model_validate(
            {
                "name": provider,
                "api_key_env": "MY_KEY",
                "graybox": options,
                "blackbox": {"web_search": "native"} if provider != "google" else None,
            }
        )


def test_native_topup_uses_buyer_extractor_and_requires_search_price():
    from brao.calibration.graybox_cost import native_reply_cost

    provider = SimpleNamespace(name="openai", model="openai/assistant")
    grader = SimpleNamespace(name="google", model="gemini/buyer-grader")
    rates = {"openai/assistant": 1.0, "openai_web_search": 0.1, "gemini/buyer-grader": 0.2}
    pricing = SimpleNamespace(cost=lambda item: rates.get(item.item))
    assert native_reply_cost(pricing, provider, grader) == pytest.approx(1.3)
    del rates["openai_web_search"]
    with pytest.raises(ConfigError, match="openai_web_search"):
        native_reply_cost(pricing, provider, grader)


def test_graybox_input_forecast_uses_history_and_receiver():
    from brao.calibration.graybox_cost import ReplayPrice, forecast_settings
    from brao.calibration.graybox_sources import NativeDialogue
    from brao.config.calibration import Provider

    def price(name, settings, execution="provider_default"):
        provider = Provider.model_validate(
            {
                "name": name,
                "model": name + "/example",
                "reasoning": "medium",
                "api_key_env": "MY_KEY",
                "graybox": settings,
                "blackbox": {
                    "web_search": "native",
                    "tool_execution": execution,
                },
            }
        )
        design = graybox._reader_design(provider)
        pricing = SimpleNamespace(cost=lambda usage: usage.input_tokens / 1000)
        return ReplayPrice(pricing, provider, design, forecast_settings(provider, design), 0.01)

    row = NativeDialogue(
        1,
        tuple(
            native_turn({"run_key": "k", "question": "Buyer?", "turn": i}, {"k": trace(urls)}, {})
            for i, urls in enumerate([[PRICING], [PRICING, SUPPORT, RIVAL], []], 1)
        ),
        3,
    )
    quote = price("openai", {"page_chars": 20000, "turn_chars": 30000})
    base = quote.settings["base_input_tokens"]
    assert quote.input_tokens(row, 1) == base + 5000
    assert quote.input_tokens(row, 2) == quote.input_tokens(row, 3) == base + 12500
    assert quote.input_tokens(None, 3) == base + 22500
    assert quote(row, 3) == pytest.approx((base + 12500) / 1000 + 0.01)
    full = price("openai", {})
    history = [{"type": "function_call_output", "output": "x" * 140_000}]
    assert full(row, 2, history=history, evidence={"text": "x" * 260_000}) > 130
    direct_full = price("anthropic", {}, "direct")
    assert direct_full.direct_page_price(528_000) > direct_full(row, 1)
    direct = price("anthropic", {"page_chars": 40000}, "direct")
    assert direct.input_tokens(None, 2) == direct.settings["base_input_tokens"] + 60000
    python = price("anthropic", {"page_chars": 40000})
    assert python.design["programmatic_page_chars"] == 40000
    assert "meta-description" in python.design["documents"]["html_metadata"]
    assert "html_metadata" not in full.design["documents"]
    assert python.design["method"] == direct.design["method"] == graybox.CLAUDE_METHOD
    assert python.design["page_result_format"] == direct.design["page_result_format"]
    assert full.design["method"] == graybox.ACTION_METHOD
    assert python.input_tokens(row, 2) == python.input_tokens(row, 1)
    assert python.input_tokens(row, 1) == 90_000


@pytest.mark.parametrize("experiment", ["openai", "anthropic"], indirect=True)
def test_retired_reader_cannot_resume_or_charge(experiment, monkeypatch):
    args, source, _, calls, fetched = experiment
    command, _ = baseline_command(args, source)
    previous = graybox.saved_check_plan

    def archived(study, stage):
        if stage.startswith("graybox-agreement-"):
            return {"method": "retired-reader", "documents": {"version": 2}}
        return previous(study, stage)

    monkeypatch.setattr(graybox, "saved_check_plan", archived)
    for mode in (["--dry-run"], ["--approve-usd", "5"]):
        with pytest.raises(ConfigError, match="Unsupported saved graybox protocol"):
            cli(*command, "--pairs", 1, *mode)
    assert not calls
    assert not fetched


def _read_turn(url, length):
    from tests.runners.test_graybox_actions import read

    evidence = trace([url])
    evidence["web_search_calls"] = [read(url, text="x" * length)]
    return native_turn({"run_key": "k", "turn": 1, "question": "Buyer?"}, {"k": evidence}, {})


def _plain_docs(before, after):
    return prepare_documents({PRICING: before}, {PRICING: after}, {PRICING: "text/plain"}, 200000)


def test_public_replay_resume_and_report(experiment):
    args, source, check, calls, fetched = experiment
    assert "up to 8 replies" in cli(*args, "--pairs", 2, "--dry-run")
    assert not calls
    assert not fetched
    cli(*args, "--method", "sequential", "--pairs", 1, "--approve-usd", 10, "--budget-usd", 10)
    assert len(calls) == 5
    assert fetched == [RIVAL]
    assert all("NATIVE-REPLY" not in json.dumps(call["input"]) for call in calls)
    assert all(call["tool_choice"] == "none" for call in calls[:3])
    assert all(tool["type"] == "function" for call in calls for tool in call.get("tools", []))
    assert PRICING not in json.dumps(calls[0])
    for offset, arm in enumerate(("a", "b")):
        current = [
            item["output"]
            for item in calls[1 + offset]["input"]
            if item.get("type") == "function_call_output"
            and item["call_id"].startswith("call_brao_sources_2_")
        ]
        search, *reads = [json.loads(payload) for payload in current]
        assert [p["url"] for p in search["action"]["sources"]] == [PRICING, RIVAL, SUPPORT]
        assert [p["action"]["url"] for p in reads] == [PRICING, RIVAL, SUPPORT]
        assert ("Entra ID" in "".join(current)) == (arm == "b")
        final = calls[3 + offset]["input"]
        assert final[-1] == {"role": "user", "content": QUESTIONS[-1]}
        assert final[-2]["content"][0]["text"] == ("Elastic" if arm == "a" else "Splunk")
        assert final[:-2] == calls[1 + offset]["input"]
        assert ("Entra ID" in json.dumps(final)) == (arm == "b")
        assert calls[3 + offset]["tool_choice"] == "none"
        assert calls[1 + offset]["input"][: len(calls[0]["input"])] == calls[0]["input"]
        assert [
            item["call_id"] for item in final if item.get("type") == "function_call_output"
        ] == ["call_brao_sources_1", *(f"call_brao_sources_2_{i}" for i in range(1, 5))]
    cli(*args, "--report-only")
    assert len(calls) == 5
    cli(*args, "--pairs", 2, "--approve-usd", 10)
    assert len(calls) == 8
    out = check.out.parents[1] / "ab" / check.hypothesis.id
    assert out.samefile(next(check.out.glob("graybox-ab-openai-*")))
    assert json.loads(cli("report", "errors", out))["errors"] == []
    if node := shutil.which("node"):
        viewer = Path(__file__).parents[1] / "calibration/scenario_funnel_browser.cjs"
        view = json.loads(subprocess.check_output([node, viewer, out, "graybox"], text=True))
        assert "graybox (simulated search on native sources)" in view["searchMode"]
        assert view["links"] == ""
        assert view["controls"] == "90% interval"
        assert view["metricOptions"] == ["recommended", "hits@1", "hits@3", "mentioned"]
        assert view["webHidden"]
        assert not view["rankHidden"]
        assert view["steps"] == ["Answer 1", "Answer 2", "Final answer"]
        assert "A · Original pages B · Edited pages B \N{MINUS SIGN} A" in view["headings"]
        assert view["nativeHeadings"] == view["headings"]
        assert "+50 pp" in view["final"]
        assert view["mention"] == view["abMention"]
        assert "2 of 2 pairs" in view["mentionFilters"]
        assert "Mention differs" in view["abMentionFilters"]
        assert "1 of 2 pairs" in view["abMentionFilters"]
        assert view["rankActive"] == "true"
        assert view["metricOnAb"] == "hits@3"
        assert view["backToRecommended"] == view["final"]
        assert "Recommendation differs" in view["filters"]
        assert "1 of 2 pairs" in view["filters"]
        assert QUESTIONS[1] in view["pairs"]
        assert "Entra ID" in view["passages"]
    assert fetched == [RIVAL]
    assert (out / "funnel.html").is_file()
    overview = json.loads(cli("report", "overview", out))
    assert overview["exposure"] == {"changed": 1, "unchanged": 1}
    assert overview["final_recommendation_conclusion"] == "Interval includes zero"
    rates = json.loads(cli("report", "compare", out, "--turn", "final"))
    assert rates["turns"]["final"]["variant_vs_original"]["gains"] == 1
    comparison = json.loads(cli("report", "compare", out, "--turn", "final", "--pair", 1))
    assert not {"turns", "pairs", "texts", "dialogues", "spent_usd", "boxes"}.intersection(
        comparison
    )
    assert comparison["first_changed_turn"] == 2
    assert comparison["turn"] == 3
    assert comparison["outcomes"] == {"a": False, "b": True}
    key = comparison["arms"]["b"]["run_key"]
    assert json.loads(cli("report", "answer", out, key))["text"] == "Splunk"
    select = ("report", "answer", out, "--pair", 1, "--turn", "final")
    for arm in ("a", "b"):
        reply = json.loads(cli(*select, "--arm", arm))
        saved = comparison["arms"][arm]
        assert reply["arm"] == arm
        assert "box" not in reply
        assert reply["turn"] == 3
        assert reply["final"]
        assert reply["pair"] == 1
        assert reply["question"] == QUESTIONS[-1]
        assert reply["text"] == saved["text"]
        assert reply["recommended"] == saved["recommended"]
    with pytest.raises(ConfigError, match="--arm"):
        cli(*select, "--box", "graybox")
    with pytest.raises(ConfigError, match="--arm"):
        cli(*select)
    with pytest.raises(ConfigError, match="recorded --pair"):
        cli("report", "answer", out, "--pair", 99, "--arm", "a")
    suite = native_report(source)
    suite["web"]["native-1-2"] = trace([RIVAL])
    source.write_text(json.dumps(suite))
    with pytest.raises(ConfigError, match="frozen"):
        cli(*args, "--dry-run")


@pytest.mark.parametrize("kind", ["ab", "agreement"])
def test_graybox_shows_module_labels_and_counts_actual_closings(experiment, kind):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is required for the interactive viewer")
    args, source, check, _, _ = experiment
    native = native_report(source)
    scenario = native["agreement"]["scenarios"]["region"]
    answers = []
    for pair in scenario["pairs"]:
        turns = pair["bb"]["turns"]
        turns["2"]["modules"] = ["r1", "r2"]
        for key in ("3", "final"):
            turns[key]["closing"] = True
            turns[key]["modules"] = ["decision"]
        answers.append({"run_key": turns["3"]["run_key"], "ending": {"kind": "open"}})
    native["groups"] = [
        {
            "provider": "openai",
            "box": "bb",
            "arm": "bb",
            "web_metrics": {},
            "nodes": [{"prompt": QUESTIONS[-1], "answers": answers}],
        }
    ]
    source.write_text(json.dumps(native))
    buyer_path = args[args.index("--buyer-check") + 1]
    config = YAML().load(buyer_path)
    config["modules"]["r1"]["label"] = "Region"
    config["modules"]["r2"]["label"] = "Identity access"
    YAML().dump(config, buyer_path)
    if kind == "agreement":
        args, directory = baseline_command(args, source)
        out = directory.parents[1] / "agreement" / "graybox"
    else:
        out = check.out.parents[1] / "ab" / check.hypothesis.id
    cli(*args, "--pairs", "2", "--approve-usd", "10")
    viewer = Path(__file__).parents[1] / "calibration/scenario_funnel_browser.cjs"
    routes = json.loads(
        subprocess.check_output([node, viewer, out, "graybox-questions"], text=True)
    )
    assert all(question in routes["brief"] for question in QUESTIONS)
    assert routes["summaries"] == [
        [["Region + Identity access", "2/2 · 100%"]],
        [["Open recommendation Closing question", "2/2 · 100%"]],
        [["Open recommendation", "2/2 · 100%"]],
    ]
    report = json.loads((out / "report.json").read_text())
    assert report["dialogues"][0]["turns"][1]["question"] == QUESTIONS[1]


def test_graybox_power_preview_prices_a_short_native_sample_without_collecting(experiment):
    args, _, check, calls, fetched = experiment
    options = ["--mde-pp", 20, "--discordance-pct", 55, "--power", 80]
    preview = cli(*args, *options, "--dry-run")
    assert "342 independent pairs" in preview
    assert "Native dialogues required beyond this report: 340" in preview
    assert "Projected replay cost" in preview
    assert not list(check.out.glob("graybox-ab-openai-*"))
    with pytest.raises(ConfigError, match="342 distinct native dialogues"):
        cli(*args, *options, "--approve-usd", 10)
    with pytest.raises(ConfigError, match="on their own"):
        cli(*args, *options, "--pairs", 1, "--dry-run")
    with pytest.raises(ConfigError, match="discordance"):
        cli(*args, "--power", 80, "--dry-run")
    assert "No such option" in cli(*args, *options, "--page-read-pct", 80, "--dry-run", code=2)
    assert not fetched
    assert not calls
    cli(*args, "--pairs", 1, "--approve-usd", 10)
    assert "Prospective estimate" in cli(*args, *options, "--dry-run")
    with pytest.raises(ConfigError, match="fresh study"):
        cli(*args, *options, "--approve-usd", 10)
    assert "power_plan" not in json.loads(
        cli("report", "overview", next(check.out.glob("graybox-ab-openai-*")))
    )


def test_graybox_freezes_power_plan_and_resumes_to_the_same_total(experiment):
    args, source, check, calls, _ = experiment
    data = native_report(source)
    pairs = data["agreement"]["scenarios"]["region"]["pairs"]
    for pair in range(3, 8):
        key = f"independent-{pair}"
        ref = {
            "run_key": key,
            "turn": 1,
            "question": QUESTIONS[0],
            "answer_blob": key,
            "events": {"recommended": False},
        }
        pairs.append({"pair": pair, "bb": {"turns": {"1": ref, "final": ref}}})
        data["texts"][key] = f"Native reply {pair}"
        data["web"][key] = trace([])
    source.write_text(json.dumps(data))
    options = ["--mde-pp", 100, "--discordance-pct", 100]
    cli(*args, *options, "--approve-usd", 10)
    count = len(calls)
    out = next(check.out.glob("graybox-ab-openai-*"))
    plan = json.loads(cli("report", "overview", out))["power_plan"]
    assert (plan["metric"], plan["turn"], plan["pairs"]) == ("recommended", "final", 7)
    cli(*args, "--report-only")
    cli(*args, *options, "--approve-usd", 10)
    assert len(calls) == count
    with pytest.raises(ConfigError, match="frozen"):
        cli(*args, "--pairs", 2, "--approve-usd", 10)


def test_missing_turn_blocks_its_own_dialogue(experiment):
    args, source, check, calls, fetched = experiment
    suite = native_report(source)
    suite["web"]["native-1-2"] = trace([PRICING], complete=False)
    source.write_text(json.dumps(suite))
    cli(*args, "--pairs", 2, "--approve-usd", 10)
    assert len(calls) == 3
    out = next(check.out.glob("graybox-ab-openai-*"))
    report = json.loads((out / "report.json").read_text())
    assert report["graybox"]["exposure"] == {"unknown": 1, "unchanged": 1}
    assert report["graybox"]["status"] == "Complete with unknown outcomes"
    assert report["graybox"]["primary_result"]["decision"] == "Inconclusive"
    cli(*args, "--pairs", 2, "--approve-usd", 0)
    assert len(calls) == 3
    assert "turn 2" in report["dialogues"][0]["issue"]
    blocked = json.loads(cli("report", "compare", out, "--pair", 1, "--turn", 2))
    assert blocked["arms"] == {"a": None, "b": None}
    assert blocked["native_urls"] == [PRICING]
    assert blocked["used_native_web"] is True
    assert blocked["source_complete"] is False
    assert blocked["changed_urls"] is None
    issues = json.loads(cli("report", "errors", out, "--scenario", "region"))
    assert issues["status"] == report["graybox"]["status"]
    assert issues["errors"][0]["pair"] == 1
    assert "turn 2" in issues["errors"][0]["issue"]
    with pytest.raises(ConfigError, match="saved graybox scenario"):
        cli("report", "errors", out, "--scenario", "other")
    assert report["graybox"]["turns"]["final"]["variant_vs_original"]["unknown"] == 1
    for metric in ("mentioned", "hits@3"):
        assert (
            report["graybox"]["metric_turns"][metric]["final"]["variant_vs_original"]["unknown"]
            == 1
        )
    assert fetched == [RIVAL]


def test_graybox_cutoffs_and_unknown_ranks_use_saved_evidence(experiment):
    args, source, _check, calls, _ = experiment
    native = native_report(source)
    for pair in native["agreement"]["scenarios"]["region"]["pairs"]:
        for ref in pair["bb"]["turns"].values():
            ref["events"]["recommended"] = True
            ref["events"]["mentioned"] = None
    # Native recorded top-three membership but did not publish an exact rank for pair 2.
    ref = native["agreement"]["scenarios"]["region"]["pairs"][1]["bb"]["turns"]["final"]
    ref["events"]["hits@3"] = True
    native["groups"] = [
        {
            "box": "bb",
            "arm": "bb",
            "provider": "openai",
            "web_metrics": {},
            "nodes": [
                {
                    "prompt": QUESTIONS[-1],
                    "answers": [
                        {"run_key": "native-1-3", "rank": 2},
                    ],
                }
            ],
        }
    ]
    source.write_text(json.dumps(native))
    baseline, directory = baseline_command(args, source)
    cli(*baseline, "--pairs", 2, "--approve-usd", 10)
    out = directory.parents[1] / "agreement" / "graybox"
    assert out.samefile(next(directory.glob("graybox-agreement-openai-*")))
    cfg = args[args.index("--buyer-check") + 1]
    yaml = YAML()
    data = yaml.load(cfg)
    data["report"]["hits_at"] = [3, 1, 5]
    yaml.dump(data, cfg)
    cli(*baseline, "--report-only")
    overview = json.loads(cli("report", "overview", out))
    assert overview["groups"] == [{"group": 0, "box": "blackbox"}, {"group": 1, "box": "graybox"}]
    assert overview["hits_at"] == [3, 1, 5]
    assert list(overview["metrics"]) == ["recommended", "mentioned", "hits@3", "hits@1", "hits@5"]
    select = ("report", "answer", out, "--pair", 2)
    native_reply = json.loads(cli(*select, "--box", "blackbox"))
    assert native_reply["box"] == "blackbox"
    assert "arm" not in native_reply
    assert native_reply["text"] == "NATIVE-REPLY-2-3"
    assert native_reply["rank"] is None
    assert native_reply["hits@3"] is True
    assert native_reply["hits@1"] is None
    assert native_reply["hits@5"] is True
    pair = json.loads(
        cli("report", "compare", out, "--pair", 2, "--turn", "final", "--metric", "hits@3")
    )
    assert pair["pair"] == 2
    assert pair["final"] is True
    assert pair["turn"] == 3
    assert pair["outcomes"]["blackbox"] is True
    assert set(pair["boxes"]) == {"blackbox", "graybox"}
    assert not ({"arms", "turns", "texts", "dialogues", "pairs", "design"} & pair.keys())
    for box, reply in pair["boxes"].items():
        answer = json.loads(cli(*select, "--box", box))
        assert reply["text"] == answer["text"]
        assert reply["sources"] == answer["sources"]
        assert reply["run_key"] == answer["run_key"]
    simulation = json.loads(cli(*select, "--box", "graybox", "--turn", 1))
    assert simulation["turn"] == 1
    assert not simulation["final"]
    assert simulation["box"] == "graybox"
    assert "arm" not in simulation
    assert "NATIVE-REPLY" not in simulation["text"]
    with pytest.raises(ConfigError, match="--box"):
        cli(*select, "--arm", "a")
    with pytest.raises(ConfigError, match="--box"):
        cli(*select, "--box", "graybox", "--arm", "a")
    with pytest.raises(ConfigError, match="no saved"):
        cli(*select, "--turn", 99, "--box", "blackbox")
    for metric, hits, known in [
        ("recommended", 2, 2),
        ("mentioned", 0, 0),
        ("hits@1", 0, 1),
        ("hits@3", 2, 2),
        ("hits@5", 2, 2),
    ]:
        result = json.loads(cli("report", "compare", out, "--turn", "final", "--metric", metric))
        value = result["turns"]["final"]["boxes"]["blackbox"]
        assert result["metric"] == metric
        assert (value[metric], value["known"], value["assigned"]) == (hits, known, 2)
        assert result["turns"]["final"]["original_vs_native"]["unknown"] == 2 - known
        assert value["interval_pct"] is not None
    if node := shutil.which("node"):
        viewer = Path(__file__).parents[1] / "calibration/scenario_funnel_browser.cjs"
        view = json.loads(subprocess.check_output([node, viewer, out, "graybox"], text=True))
        assert "0/2 · 0 to 50% 1 unknown" in view["hitFinal"]["hits@1"]
        assert "2/2 · 100%" in view["hitFinal"]["hits@3"]
    data["report"]["hits_at"] = []
    yaml.dump(data, cfg)
    cli(*baseline, "--report-only")
    assert list(json.loads(cli("report", "overview", out))["metrics"]) == [
        "recommended",
        "mentioned",
    ]
    with pytest.raises(ConfigError, match="unavailable graybox metric"):
        cli("report", "compare", out, "--metric", "hits@3")
    assert len(calls) == 6


def test_budget_pause_preserves_a_before_b_and_stage_cap(experiment, monkeypatch):
    args, _, check, calls, fetched = experiment
    assert "Insufficient budget" in cli(*args, "--pairs", 1, "--approve-usd", 5, "--budget-usd", 0)
    assert "Insufficient budget" in cli(*args, "--approve-usd", 5)
    assert not calls
    assert not fetched
    original = graybox.Replay.answer

    async def pause(self, row, turn, arm, history, evidence):
        if arm == "b":
            raise graybox.BudgetCapReached("paused at B")
        return await original(self, row, turn, arm, history, evidence)

    monkeypatch.setattr(graybox.Replay, "answer", pause)
    assert "paused at B" in cli(*args, "--approve-usd", 5, "--budget-usd", 5)
    assert len(calls) == 2
    cli(*args, "--report-only")
    out = next(check.out.glob("graybox-ab-openai-*"))
    row = json.loads((out / "report.json").read_text())["dialogues"][0]
    assert row["turns"][1]["a"]["answer_blob"]
    assert not row["turns"][1]["changed_urls"]
    assert "supports Entra ID" not in (out / "report.json").read_text()
    assert all("variant_fragment_blob" not in page for page in row["turns"][1]["sources"])
    assert row["issue"] == "paused at B"
    monkeypatch.setattr(graybox.Replay, "answer", original)
    cli(*args, "--approve-usd", 5)
    assert len(calls) == 5
    assert "supports Entra ID" in (out / "report.json").read_text()
    assert fetched == [RIVAL]
    monkeypatch.delenv("OPENAI_API_KEY")
    assert "Complete" in cli(*args)
    assert len(calls) == 5


def test_native_scenario_keeps_the_actual_ending_and_rejects_other_providers(tmp_path):
    from brao.calibration.graybox_sources import native_dialogues
    from tests.calibration.test_scenario_funnel import sample

    source = tmp_path / "report.json"
    data = sample()
    data["web"] = dict.fromkeys(data["web"], trace([]))
    source.write_text(json.dumps(data))
    _, rows, requested, scores = native_dialogues(source, "scenario:b", "seller")
    assert [r.number for r in rows] == [4, 5, 6]
    assert [r.final for r in rows] == [2, 2, None]
    assert rows[1].turns[-1].ending["kind"] == "named"
    score = scores[rows[1].turns[-1].run_key]
    assert (score["mentioned"], score["rank"]) == (True, 1)
    assert score["web"]["answer_links"] == trace([])["answer_links"]
    assert requested["model"] == "offline"
    data["design"]["provider"] = "google"
    source.write_text(json.dumps(data))
    with pytest.raises(ConfigError, match="OpenAI"):
        native_dialogues(source, "b", "seller")


@pytest.mark.asyncio
async def test_listed_target_can_deliver_identical_passages(tmp_path):
    from brao.calibration.graybox_context import PageSnapshots
    from brao.storage.blobs import BlobStore
    from brao.storage.db import open_engine

    prefix = "A" * 12_000
    engine = open_engine(tmp_path / "results.sqlite")
    try:
        blobs = BlobStore.local(tmp_path / "blobs")
        snapshots = PageSnapshots(
            engine,
            blobs,
            None,
            "test",
            "graybox",
            _plain_docs(prefix + "Old ending", prefix + "Edited ending"),
            page_chars=len(prefix),
            action_policy={"page_chars": len(prefix), "turn_chars": None},
        )
        context = await snapshots.context(_read_turn(PRICING, len(prefix)))
        assert not context.changed
        assert context.a == context.b
        assert context.sources[0]["target"]
        assert context.sources[0]["original_fragment"] == prefix
    finally:
        engine.dispose()


def test_public_graybox_fact_checks_share_extractions_and_keep_comparability(experiment):
    from tests.answer.test_verification import PRICE

    args, source, check, calls, _ = experiment
    buyer_path = args[args.index("--buyer-check") + 1]
    config = YAML().load(buyer_path)
    config["verification_rules"] = {
        "price": PRICE,
        "docs": {"type": "citations", "any_of": ["https://example.org/citation-only"]},
    }
    config["models"][0]["verifier"] = "anthropic/claude-sonnet-5-5"
    config["modules"]["r1"]["verify"] = ["price"]
    config["verify"] = {"price": {"at": "final_turn", "when_asked": "r1"}, "docs": "final_turn"}
    YAML().dump(config, buyer_path)
    data = native_report(source)
    for pair in data["agreement"]["scenarios"]["region"]["pairs"]:
        pair["bb"]["turns"]["1"]["topic"] = "r1"
    source.write_text(json.dumps(data))
    cli(*args, "--pairs", 2, "--approve-usd", 10)
    path = next(check.out.glob("graybox-ab-openai-*"))
    verify = ["answers", "verify", args[2], "--buyer-check", buyer_path, "--report", path]
    assert "extraction calls (anthropic/claude-sonnet-5-5)" in cli(*verify, "--dry-run")
    node = shutil.which("node")
    viewer = Path(__file__).parents[1] / "calibration/scenario_funnel_browser.cjs"
    if node:
        pending = json.loads(subprocess.check_output([node, viewer, path, "graybox"], text=True))
        assert "Awaiting verification" in pending["grades"]
        assert "Matched expected value" not in pending["grades"]
        assert "100 pp" not in pending["grades"]
    cli(*verify, "--approve-usd", 2)
    result = json.loads(
        cli("report", "verification", path, "--rule", "r1/price", "--read", "final_answer")
    )
    citations = json.loads(cli("report", "verification", path, "--rule", "docs"))
    for arm in ("a", "b"):
        assert citations["cases"][0]["arms"][arm]["grades"] == {"mismatch": 2}
    (case,) = result["cases"]
    assert case["arms"]["a"] == {
        "grades": {"not_stated": 2},
        "correct": 0,
        "comparable": 0,
        "assigned": 2,
    }
    assert case["variant_vs_original"]["difference_pp"] == 0
    assert {r["arm"] for r in result["evidence"]["items"]} == {"a", "b"}
    assert "0 extraction calls" in cli(*verify, "--dry-run")
    cli(*args, "--report-only")
    if node:
        view = json.loads(subprocess.check_output([node, viewer, path, "graybox"], text=True))
        assert "comparable" in view["grades"]
        assert "Matched expected value · 0/2" in view["grades"]
        assert "Not stated" in view["grades"]
        assert "https://" not in view["grades"]
        assert view["expectedSources"]["count"] == "1 source"
        assert view["expectedSources"]["urls"] == ["https://example.org/citation-only"]
        assert "Not cited" in view["gradeEvidence"]
    assert result == json.loads(
        cli("report", "verification", path, "--rule", "r1/price", "--read", "final_answer")
    )
    assert len(calls) == 8


def test_graybox_agreement_checks_native_and_replay_citations_separately(experiment):
    args, source, _, _, _ = experiment
    buyer_path = args[args.index("--buyer-check") + 1]
    config = YAML().load(buyer_path)
    native_link = "https://example.org/citation-only"
    replay_link = "https://example.org/replay-source"
    config["verification_rules"] = {
        name: {"type": "citations", "any_of": [url]}
        for name, url in (("native_docs", native_link), ("replay_docs", replay_link))
    }
    config["verify"] = dict.fromkeys(config["verification_rules"], "final_turn")
    YAML().dump(config, buyer_path)
    panel = json.loads(source.read_text())
    for web in panel["web"].values():
        web["complete"]["answer_links"] = True
    source.write_text(json.dumps(panel))
    command, directory = baseline_command(args, source)
    cli(*command, "--pairs", 2, "--approve-usd", 10)
    path = next(directory.glob("graybox-agreement-*"))
    for name, matched, missing, url in [
        ("native_docs", "blackbox", "graybox", native_link),
        ("replay_docs", "graybox", "blackbox", replay_link),
    ]:
        result = json.loads(cli("report", "verification", path, "--rule", name))
        assert result["cases"][0]["boxes"][matched]["grades"] == {"match": 2}
        assert result["cases"][0]["boxes"][missing]["grades"] == {"mismatch": 2}
        assert all(
            r["matched_urls"] == [url] for r in result["evidence"]["items"] if r["box"] == matched
        )
    assert "0 extraction calls" in cli(
        "answers", "verify", buyer_path, "--report", path, "--dry-run"
    )


def test_resume_repairs_an_ungraded_reply_without_rebuying_the_dialogue(experiment, monkeypatch):
    from brao.calibration import branch_collection

    args, _, check, calls, _ = experiment
    normal = graybox.make_llm
    monkeypatch.setattr(graybox, "make_llm", lambda *_: FakeLLM(lambda _: '{"invalid": true}'))
    cli(*args, "--pairs", 1, "--approve-usd", 5)
    assert len(calls) == 5
    folder = next(check.out.glob("graybox-ab-openai-*"))
    assert json.loads(cli("report", "compare", folder))["turns"]["final"]["arms"]["b"]["known"] == 0
    monkeypatch.setattr(branch_collection, "make_llm", normal)
    cli(*args, "--approve-usd", 5)
    result = json.loads(cli("report", "compare", folder, "--turn", "final", "--pair", 1))
    assert json.loads(cli("report", "compare", folder))["turns"]["final"]["arms"]["b"]["known"] == 1
    assert result["arms"]["b"]["recovered_extraction"]
    assert len(calls) == 5


@pytest.mark.parametrize("kind", ["agreement", "ab"])
def test_retry_disputes_survive_a_successful_repair(experiment, monkeypatch, kind):
    from dataclasses import replace

    from brao.calibration import branch_collection

    args, source, check, calls, _ = experiment
    directory = check.out
    if kind == "agreement":
        args, directory = baseline_command(args, source)
    normal = graybox.make_llm
    monkeypatch.setattr(graybox, "make_llm", lambda *_: FakeLLM(lambda _: '{"invalid": true}'))
    cli(*args, "--pairs", 1, "--approve-usd", 5)
    count = len(calls)
    folder = next(directory.glob(f"graybox-{kind}-openai-*"))
    monkeypatch.setattr(branch_collection, "make_llm", normal)
    extract = branch_collection.extract

    async def conflicting(answer, **kwargs):
        response = await extract(answer, **kwargs)
        row = {"issue": "duplicate_product", "attributes": {"product": "Splunk"}, "name": "Splunk"}
        return replace(
            response,
            names=None,
            method="failed",
            error="duplicate_product",
            response='{"private_payload": "retry"}',
            company_mention={
                "entities": [
                    dict(row, role="recommended", rank=1, quote=answer),
                    dict(row, role="absent", rank=0, quote=""),
                ]
            },
        )

    with monkeypatch.context() as patch:
        patch.setattr(branch_collection, "extract", conflicting)
        cli(*args, "--approve-usd", 5)
    query = ["report", "unresolved", folder]
    saved = json.loads(cli(*query))["retry_issues"]
    assert saved["by_reason"] == {"duplicate_product": 2 * count}
    first, second = saved["items"][:2]
    assert first["quote"]
    assert not second["quote"]
    assert first["run_key"] == second["run_key"] != second["retry_run_key"]
    assert first["attempt"] == 1
    assert first["pair"] == 1
    assert first["box"] == "graybox" if kind == "agreement" else first["arm"] == "a"
    assert json.loads(cli(*query, "--limit", 1))["retry_issues"]["next_offset"] == 1
    cli(*args, "--approve-usd", 5)
    cli(*args, "--report-only")
    audit = json.loads(cli(*query))
    assert audit["retry_issues"] == saved
    assert audit["total"] == 0
    assert "private_payload" not in (folder / "report.json").read_text()
    result = json.loads(cli("report", "compare", folder))["turns"]["final"]
    box = result["boxes"]["graybox"] if kind == "agreement" else result["arms"]["b"]
    assert box["known"] == 1
    assert len(calls) == count


def test_graybox_requires_the_frozen_facts_and_edited_pages(experiment):
    args, _, check, calls, _ = experiment
    sheet = check.confirmed_facts()[1]
    sheet.write_text(
        sheet.read_text().replace("Supports Entra ID.", "Supports identity management.")
    )
    with pytest.raises(ConfigError, match="frozen"):
        cli(*args, "--dry-run")
    assert not calls


@pytest.mark.parametrize("experiment", ["anthropic"], indirect=True)
@pytest.mark.parametrize("programmatic", [True, False])
def test_claude_page_reads_through_agreement_ab_and_saved_queries(
    experiment, monkeypatch, programmatic
):
    from tests.runners.test_blackbox_anthropic import (
        CALLER,
        CONTAINER,
        PROGRAM,
        SEARCH,
        USAGE,
        message,
        program_output,
    )

    args, source, check, openai_calls, external_fetches = experiment
    callers = [CALLER["type"] if programmatic else "direct"]
    if not programmatic:
        providers = source.parent / "providers.yml"
        settings = YAML().load(providers)
        for profile in settings["providers"]:
            if profile["name"] == "anthropic":
                profile["blackbox"]["tool_execution"] = "direct"
        YAML().dump(settings, providers)
    native = json.loads(source.read_text())
    native["web"] = dict.fromkeys(native["web"], trace([RIVAL]))
    source.write_text(json.dumps(native))
    requests = []
    supplied = []

    tool_name = "web_fetch"

    def page_text(raw):
        page = json.loads(raw)
        assert page["url"] == SUPPORT
        assert page["type"] == "web_fetch_result"
        assert page["retrieved_at"] is None
        doc = page["content"]
        assert doc["type"] == "document"
        assert doc["title"] is None
        assert doc["source"]["media_type"] == "text/plain"
        return doc["source"]["data"]

    async def respond(**kwargs):
        requests.append(kwargs)
        tools = ["web_search", tool_name]
        if programmatic:
            tools.append("code_execution")
        assert [x["name"] for x in kwargs["tools"]] == tools
        assert kwargs["tools"][1]["allowed_callers"] == callers
        last = kwargs["messages"][-1]["content"]
        if isinstance(last, list):
            assert last[0]["tool_use_id"] == "read-1"
            supplied.append(last[0]["content"])
            if programmatic:
                assert kwargs["container"] == CONTAINER["id"]
            return message(
                [
                    *([program_output()] if programmatic else []),
                    {"type": "text", "text": "Splunk."},
                ],
                usage={**USAGE, "server_tool_use": None},
            )
        if last == QUESTIONS[1]:
            caller = {"caller": CALLER} if programmatic else {}
            return message(
                [
                    *([PROGRAM] if programmatic else []),
                    {**SEARCH[0], **caller},
                    {**SEARCH[1], "content": [{**SEARCH[1]["content"][0], "url": SUPPORT}]},
                    {
                        "type": "tool_use",
                        "name": tool_name,
                        "id": "read-1",
                        "input": {"url": SUPPORT},
                        **caller,
                    },
                ],
                "tool_use",
                container=CONTAINER if programmatic else None,
                usage={
                    **USAGE,
                    "server_tool_use": {"web_search_requests": 1, "web_fetch_requests": 0},
                },
            )
        return message(
            [{"type": "text", "text": "Elastic."}], usage={**USAGE, "server_tool_use": None}
        )

    @asynccontextmanager
    async def client(*args, **kwargs):
        async def lookup(model):
            return SimpleNamespace(max_tokens=123456)

        yield SimpleNamespace(
            messages=SimpleNamespace(create=respond), models=SimpleNamespace(retrieve=lookup)
        )

    monkeypatch.setattr(graybox, "anthropic_client", client)
    command, directory = baseline_command(args, source)
    preview = cli(*command, "--provider", "anthropic", "--pairs", 1, "--dry-run")
    assert "Claude graybox" in preview
    route = "via Python" if programmatic else "direct"
    assert f"{route} · full extracted text" in preview
    assert "have no brao count limit" in preview
    assert not requests
    with pytest.raises(ConfigError, match="match the provider"):
        cli(*command, "--provider", "openai", "--pairs", 1, "--dry-run")
    fixture = source.parent / "claude-original.txt"
    document = "x" * 85_000 + "Original Claude baseline."
    fixture.write_text(document)
    cli(*command, "--pairs", 1, "--original-page", f"{SUPPORT}={fixture}", "--approve-usd", 5)
    assert [page_text(s) for s in supplied] == [document]
    agreement = next(directory.glob("graybox-agreement-anthropic-*/report.json"))
    report = json.loads(agreement.read_text())
    assert [g["provider"] for g in report["groups"]] == ["anthropic", "anthropic"]
    design = report["graybox"]["design"]
    assert design["method"] == "anthropic-graybox"
    assert design["page_callers"] == callers
    assert design["page_chars"] is None
    assert ("programmatic_page_chars" in design) == programmatic
    [receipt] = report["dialogues"][0]["turns"][1]["sources"]
    caller_key = callers[0]
    assert receipt["caller"] == caller_key
    assert receipt["page_limit_chars"] is None
    assert design["continuations"] == {
        "search_policy": "provider_default",
        "budget_policy": "reserve_before_each_request",
        **({"parallel_recovery": "completed_programs_first_v2"} if programmatic else {}),
    }
    assert receipt["box"] == "graybox"
    doc = receipt["documents"]["original"]
    assert doc["provided_chars"] == doc["delivered_chars"] == len(document)
    assert doc["delivered_to"] == ("python" if programmatic else "model")
    assert doc["delivered_blob"] == receipt["original_fragment_blob"]
    assert doc["raw_blob"] == doc["extracted_blob"] == doc["provided_blob"]
    coverage = json.loads(cli("report", "overview", agreement))["source_coverage"]
    assert coverage["reads_by_caller"][caller_key] == {"attempted": 1, "returned": 1}
    unused = "direct" if programmatic else CALLER["type"]
    assert unused not in coverage["reads_by_caller"]
    assert coverage["search_requests"]["charged"] == 1
    key = json.loads(
        cli("report", "answer", agreement, "--pair", 1, "--turn", 2, "--box", "graybox")
    )["run_key"]
    [item] = json.loads(cli("report", "answer", agreement, key))["web_evidence"]["sources"]
    assert item["original_fragment"] == page_text(supplied[0])
    assert not item["truncated"]
    if programmatic:
        assert item["return_code"] == 0
        assert item["stdout_chars"] is None
        assert item["search_in_same_program"]
        assert json.loads(cli("report", "errors", agreement))["errors"] == []
        receipt["return_code"] = 1
        report["dialogues"][0]["turns"][1]["sources"].append({**receipt, "url": PRICING})
        failed = agreement.parent / "program-error.json"
        failed.write_text(json.dumps(report))
        [issue] = json.loads(cli("report", "errors", failed))["errors"]
        assert issue["pages"] == []
        [program] = issue["program_errors"]
        assert program["box"] == "graybox"
        assert program["return_code"] == 1
        assert program["urls"] == [SUPPORT, PRICING]
    assert "up to 6 replies" in cli(*args, "--pairs", 1, "--dry-run")
    cli(*args, "--pairs", 1, "--approve-usd", 5)
    ab = next(check.out.glob("graybox-ab-anthropic-*/report.json"))
    report = json.loads(ab.read_text())
    row = report["dialogues"][0]
    assert row["first_changed_turn"] == 2
    assert row["turns"][0]["sources"] == []
    assert row["turns"][0]["a"]["run_key"] != row["turns"][0]["b"]["run_key"]
    second = row["turns"][1]
    assert second["changed_urls"] == [SUPPORT]
    assert [s["arm"] for s in second["sources"]] == ["a", "b"]
    assert second["native_urls"] == [RIVAL]
    assert second["a"]["search_sources"] == second["b"]["search_sources"] == [SUPPORT]
    evidence = json.loads(cli("report", "sources", agreement, "--url", SUPPORT))
    assert evidence["source_selection"] == "independent"
    [page] = evidence["urls"]
    assert page["native"]["total"]["source"] == 0
    assert page["graybox"]["total"]["source"] == 1
    assert page["graybox"]["total"]["requested"] == 1
    assert page["graybox"]["total"]["returned"] == 1
    for side in ("a", "b"):
        receipts = json.loads(cli("report", "sources", ab, "--url", SUPPORT, "--turn", 2))
        assert receipts["urls"][0][side]["total"]["requested"] == 1
    select = ("--pair", 1, "--turn", 2)
    for box, sources in (("blackbox", [RIVAL]), ("graybox", [SUPPORT])):
        reply = json.loads(cli("report", "answer", agreement, *select, "--box", box))
        assert reply["sources"] == sources
    # Each side can discover its own URLs even on the same recorded question.
    second["sources"].append({"url": PRICING, "arm": "b"})
    isolated = ab.parent / "isolated.json"
    isolated.write_text(json.dumps(report))
    for arm, sources in (("a", [SUPPORT]), ("b", [SUPPORT, PRICING])):
        reply = json.loads(cli("report", "answer", isolated, *select, "--arm", arm))
        assert reply["sources"] == sources
    second["sources"].pop()
    assert [page_text(s) for s in supplied[1:]] == [
        report["texts"][second["sources"][0]["original_fragment_blob"]],
        report["texts"][second["sources"][1]["variant_fragment_blob"]],
    ]
    assert supplied[1] != supplied[2]
    final_requests = [
        r["messages"] for r in requests if r["messages"][-1]["content"] == QUESTIONS[-1]
    ]
    assert len(final_requests) == 3  # agreement, then A and B
    for history, page in zip(final_requests, supplied, strict=True):
        results = [
            block["content"]
            for msg in history
            if msg["role"] == "user" and isinstance(msg["content"], list)
            for block in msg["content"]
            if block["type"] == "tool_result"
        ]
        assert results == [page]
        assert "encrypted_content" in json.dumps(history)
    assert not row["turns"][2]["sources"]
    if node := shutil.which("node"):
        viewer = Path(__file__).parents[1] / "calibration/scenario_funnel_browser.cjs"
        view = json.loads(subprocess.check_output([node, viewer, ab.parent, "graybox"], text=True))
        assert "Claude · graybox (native search with brao page reads)" in view["searchMode"]
        assert "Sources reported by native search" in view["passages"]
        assert "Page reads returning text" in view["method"]
        assert ("Python · 2/2" if programmatic else "Direct · 2/2") in view["method"]
        if programmatic:
            assert "Only Python can retrieve page text" in view["method"]
            assert "Direct · No requests" not in view["method"]
        if programmatic:
            assert "sent to Python for filtering" in view["passages"]
            assert "Program output unavailable" in view["passages"]
            assert "Python failed" not in view["passages"]
            broken = ab.parent / "broken"
            broken.mkdir()
            shutil.copyfile(ab.parent / "funnel.html", broken / "funnel.html")
            second["sources"][0]["return_code"] = 1
            second["sources"][1].update(
                program_result="code_execution_tool_result_error", return_code=None
            )
            (broken / "report.json").write_text(json.dumps(report))
            [issue] = json.loads(cli("report", "errors", broken))["errors"]
            assert [failure["arm"] for failure in issue["program_errors"]] == ["a", "b"]
            failed_view = json.loads(
                subprocess.check_output([node, viewer, broken, "graybox"], text=True)
            )
            assert "Python failed" in failed_view["passages"]
            assert "exit code 1" in failed_view["passages"]
        assert SUPPORT in view["passages"]
    comparison = json.loads(cli("report", "compare", ab, "--pair", 1))
    assert comparison["pair"] == 1
    assert [turn["turn"] for turn in comparison["turns"]] == [1, 2, 3]
    assert comparison["turns"][1]["changed_urls"] == [SUPPORT]
    assert "pairs" not in comparison
    count = len(requests)
    cli(*args, "--pairs", 1, "--report-only")
    cli(*args, "--pairs", 1, "--approve-usd", 5)
    assert len(requests) == count
    assert not external_fetches
    assert not openai_calls


def test_replayed_search_does_not_absorb_opened_urls_or_other_arm_links(experiment):
    args, source, check, _, _ = experiment
    doc = json.loads(source.read_text())
    url = "https://example.org/only-open"
    doc["web"]["native-1-2"].update(actions=[{"kind": "open_page", "url": RIVAL}])
    doc["web"]["native-1-2"]["sources"] = [{"url": PRICING}, {"url": SUPPORT}]
    doc["web"]["native-1-2"]["search_calls"][0]["source_indices"] = [0, 1]
    source.write_text(json.dumps(doc))
    cli(*args, "--pairs", 1, "--approve-usd", 10)
    path = next(check.out.glob("graybox-ab-*/report.json"))
    report = json.loads(path.read_text())
    turn = report["dialogues"][0]["turns"][1]
    page = next(s for s in turn["sources"] if s["url"] == PRICING)
    report["texts"][page["variant_fragment_blob"]] = f"See [external]({url}) and [self]({PRICING})"
    archived = path.parent / "archived.json"
    archived.write_text(json.dumps(report))

    def read():
        return {
            r["url"]: r for r in json.loads(cli("report", "sources", archived, "--turn", 2))["urls"]
        }

    results = read()
    assert results[url]["a"]["total"]["external_link"] == 0
    assert results[url]["b"]["total"]["external_link"] == 1
    assert results[PRICING]["b"]["total"]["external_link"] == 0
    assert results[RIVAL]["a"]["total"]["returned"] == 1
    assert results[RIVAL]["a"]["total"]["source"] == 0
    assert results[RIVAL]["a"]["total"]["requested"] is None
    assert results["https://example.org/replay-source"]["b"]["total"]["linked"] == 1
    # Missing saved text must not make a broken export look like a known
    # empty passage. Earlier exporters put "" at a non-empty blob's hash.
    blob = page["variant_fragment_blob"]
    for lost in (None, ""):
        if lost is None:
            del report["texts"][blob]
        else:
            report["texts"][blob] = lost
        archived.write_text(json.dumps(report))
        missing = read()
        assert missing[PRICING]["b"]["total"]["returned"] is None
        assert missing[PRICING]["a"]["total"]["returned"] == 1
        assert missing[RIVAL]["b"]["total"]["external_link"] is None
    del turn["replayed_search"]
    archived.write_text(json.dumps(report))
    assert read()[RIVAL]["a"]["total"]["source"] is None

    # The replay input URLs stay identical. Republishing must still preserve
    # which URL was directly opened rather than returned by search.
    doc["web"]["native-1-2"]["sources"].append({"url": RIVAL})
    doc["web"]["native-1-2"]["search_calls"][0]["source_indices"].append(2)
    source.write_text(json.dumps(doc))
    cli(*args, "--pairs", 1, "--report-only")
    archived.write_bytes(path.read_bytes())
    assert read()[RIVAL]["a"]["total"]["source"] == 0


@pytest.mark.asyncio
async def test_lookup_recovery_excludes_charged_attempts_and_stream_failures(tmp_path):
    from brao.storage.blobs import BlobStore
    from brao.storage.db import open_engine
    from brao.storage.ledger import Ledger
    from tests.storage.conftest import make_spec

    lookup = "LLMError: Anthropic model lookup failed (APITimeoutError)"
    stream = "LLMError: Anthropic API call failed (APITimeoutError)"
    eligible, billed, lost = [make_spec(repeat_idx=i, phase="graybox-ab") for i in range(3)]
    engine = open_engine(tmp_path / "study.db")
    try:
        async with Ledger(engine, BlobStore.local(tmp_path / "blobs")) as ledger:
            await ledger.register_experiment(
                eligible.experiment,
                kind="calibration",
                category="analytics",
                config_hash="c" * 64,
                snapshot={},
            )
            for spec in (eligible, billed, lost):
                for attempt in range(1, 4):
                    await ledger.plan([spec])
                    handle = await ledger.start(spec)
                    # A reservation on an earlier attempt does not bill the lookup.
                    if attempt == 1 or spec == billed:
                        await handle.reserve_cost(0.5, "assistant")
                    await handle.fail(stream if spec == lost else lookup)
        assert graybox._lookup_retries(engine, eligible.experiment, eligible.phase) == {
            eligible.run_key: 4
        }
    finally:
        engine.dispose()


@pytest.mark.parametrize("experiment", ["anthropic"], indirect=True)
def test_resume_after_unbilled_claude_model_lookup(experiment, monkeypatch):
    import anthropic
    import httpx2

    from tests.runners.test_blackbox_anthropic import ANSWER, StandIn, message

    args, source, _, _, _ = experiment
    command, directory = baseline_command(args, source)
    command += ["--pairs", 1]
    client = StandIn(*(message([ANSWER]) for _ in range(3)))
    attempts = []

    async def lookup(model):
        attempts.append(model)
        if len(attempts) <= 3:
            raise anthropic.APIConnectionError(request=httpx2.Request("GET", "https://example.com"))
        return SimpleNamespace(max_tokens=123456)

    @asynccontextmanager
    async def session(*args, **kwargs):
        yield client

    monkeypatch.setattr(client, "retrieve", lookup)
    monkeypatch.setattr(graybox, "anthropic_client", session)
    for _ in range(3):
        cli(*command, "--approve-usd", 5)
    assert not client.calls
    report = next(directory.glob("graybox-agreement-anthropic-*/report.json"))
    cli(*command, "--report-only")
    assert not json.loads(cli("report", "overview", report))["completed_pairs"]
    assert "unbilled model lookup failure: 1" in cli(*command, "--dry-run")
    assert len(attempts) == 3
    cli(*command, "--approve-usd", 5)
    assert json.loads(cli("report", "overview", report))["completed_pairs"] == 1
    assert len(client.calls) == 3
    cli(*command, "--approve-usd", 5)
    assert len(client.calls) == 3


@pytest.mark.parametrize("experiment", ["anthropic"], indirect=True)
def test_direct_claude_reprices_full_page_before_resuming(experiment, monkeypatch):
    from tests.runners.test_blackbox_anthropic import SEARCH, StandIn, message

    args, source, _, _, _ = experiment
    providers = source.parent / "providers.yml"
    settings = YAML().load(providers)
    for profile in settings["providers"]:
        if profile["name"] == "anthropic":
            profile["blackbox"]["tool_execution"] = "direct"
    YAML().dump(settings, providers)
    command, _ = baseline_command(args, source)
    page = source.parent / "long.txt"
    page.write_text("Test page. " * 48000)
    results = {**SEARCH[1], "content": [{**SEARCH[1]["content"][0], "url": SUPPORT}]}
    read = {"type": "tool_use", "name": "web_fetch", "id": "read-1", "input": {"url": SUPPORT}}
    client = StandIn(message([SEARCH[0], results, read], "tool_use"))

    @asynccontextmanager
    async def session(*args, **kwargs):
        yield client

    monkeypatch.setattr(graybox, "anthropic_client", session)
    output = cli(
        *command, "--pairs", 1, "--original-page", f"{SUPPORT}={page}", "--approve-usd", 0.24
    )
    assert "Claude continuation stopped by budget" in output
    assert len(client.calls) == 1


@pytest.mark.parametrize("experiment", ["anthropic"], indirect=True)
def test_claude_page_reads_budget_stop_settles_before_continuation(experiment, monkeypatch):
    from brao.errors import ReservationDenied
    from brao.storage.ledger import RunHandle
    from tests.runners.test_blackbox_anthropic import SEARCH, StandIn, message

    args, source, _, _, _ = experiment
    command, directory = baseline_command(args, source)
    command += ["--pairs", 1]
    client = StandIn(message(SEARCH, "pause_turn"))

    @asynccontextmanager
    async def session(*args, **kwargs):
        yield client

    reserve = RunHandle.reserve_cost
    charges = []
    cost = RunHandle.settle_cost

    async def track(self, reservation, usage):
        charges.extend(item.item for item in usage)
        return await cost(self, reservation, usage)

    async def deny_next(self, usd, item):
        if charges:
            raise ReservationDenied("test second call denied")
        return await reserve(self, usd, item)

    monkeypatch.setattr(graybox, "anthropic_client", session)
    monkeypatch.setattr(RunHandle, "reserve_cost", deny_next)
    monkeypatch.setattr(RunHandle, "settle_cost", track)
    assert "test second call denied" in cli(*command, "--approve-usd", 5)
    assert len(client.calls) == 1
    assert charges.count("anthropic_web_search") == 1
    assert len(charges) == 3
    report = next(directory.glob("graybox-agreement-anthropic-*/report.json"))
    cli(*command, "--report-only")
    [issue] = json.loads(cli("report", "errors", report))["errors"]
    [attempt] = issue["failed_attempts"]
    assert len(attempt["calls"]) == 1
    assert attempt["calls"][0]["response"]["stop_reason"] == "pause_turn"
    assert not json.loads(cli("report", "overview", report))["completed_pairs"]


@pytest.mark.parametrize("experiment", ["anthropic"], indirect=True)
@pytest.mark.parametrize("first_error", ["access", "sdk"])
def test_claude_page_reads_keep_first_failed_trace(experiment, monkeypatch, first_error):
    import anthropic
    import httpx2

    from tests.runners.test_blackbox_anthropic import StandIn

    args, source, _, _, _ = experiment
    command, directory = baseline_command(args, source)
    command += ["--pairs", 1]
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    client = StandIn(
        anthropic.PermissionDeniedError(
            "private-echo", response=httpx2.Response(403, request=request), body={}
        )
        if first_error == "access"
        else ValueError("private-echo")
    )

    @asynccontextmanager
    async def session(*args, **kwargs):
        yield client

    monkeypatch.setattr(graybox, "anthropic_client", session)
    cli(*command, "--approve-usd", 5)
    report = next(directory.glob("graybox-agreement-anthropic-*/report.json"))
    for rebuild in (False, True):
        if rebuild:
            cli(*command, "--report-only")
        reply = json.loads(
            cli("report", "answer", report, "--pair", 1, "--turn", 1, "--box", "graybox")
        )
        [attempt] = reply["tool_attempts"]
        assert not reply["text"]
        assert attempt["status"] == "error"
        assert attempt["calls"][0].get("http_status") == (403 if first_error == "access" else None)
        assert "private-echo" not in report.read_text()
        [issue] = json.loads(cli("report", "errors", report))["errors"]
        assert issue["failed_attempts"][0]["calls"] == attempt["calls"]
    assert len(client.calls) == 1


@pytest.mark.parametrize("experiment", ["anthropic"], indirect=True)
@pytest.mark.parametrize("prior_failure", [False, True])
def test_agreement_keeps_paid_page_read_when_grading_cannot_start(
    experiment, monkeypatch, prior_failure
):
    from brao.errors import ReservationDenied
    from brao.storage.ledger import RunHandle
    from tests.runners.test_blackbox_anthropic import (
        CONTAINER,
        NO_SEARCH,
        PROGRAM,
        READ,
        SEARCH,
        StandIn,
        message,
        program_output,
    )

    args, source, _, _, _ = experiment
    command, directory = baseline_command(args, source)
    original = source.parent / "original.txt"
    original.write_text("Saved support page.")
    command += ["--pairs", 1, "--original-page", f"{SUPPORT}={original}"]
    search = {**SEARCH[1], "content": [{**SEARCH[1]["content"][0], "url": SUPPORT}]}
    read = {**READ, "name": "web_fetch", "input": {"url": SUPPORT}}
    client = StandIn(
        *([message([], usage=NO_SEARCH)] if prior_failure else []),
        message([SEARCH[0], search, PROGRAM, read], "tool_use", container=CONTAINER),
        message([program_output(), {"type": "text", "text": "Saved reply."}], usage=NO_SEARCH),
    )

    @asynccontextmanager
    async def session(*args, **kwargs):
        yield client

    reserve = RunHandle.reserve_cost

    async def pause_before_extraction(self, usd, item):
        if not item.startswith("buyer:"):
            raise ReservationDenied("test allowance exhausted")
        return await reserve(self, usd, item)

    monkeypatch.setattr(graybox, "anthropic_client", session)
    monkeypatch.setattr(RunHandle, "reserve_cost", pause_before_extraction)
    if prior_failure:
        cli(*command, "--approve-usd", 5)
    assert "test allowance exhausted" in cli(*command, "--approve-usd", 5)
    report = next(directory.glob("graybox-agreement-anthropic-*/report.json"))
    for rebuild in (False, True):
        if rebuild:
            cli(*command, "--report-only")
        reply = json.loads(
            cli("report", "answer", report, "--pair", 1, "--turn", 1, "--box", "graybox")
        )
        assert reply["text"] == "Saved reply."
        assert reply["error"] is None
        assert reply["recommended"] is None
        assert reply["sources"] == [SUPPORT]
        overview = json.loads(cli("report", "overview", report))
        assert overview["source_coverage"]["reads_by_status"] == {"ok": 1}
        assert overview["completed_pairs"] == 0
        assert len(client.calls) == 2 + int(prior_failure)
        assert reply["page_reads"][0]["output_status"] == "output_unknown"
        assert reply["page_reads"][0]["returned"] is True
        traces = reply["tool_attempts"]
        assert len(traces) == 1 + int(prior_failure)
        assert traces[-1]["calls"][-1]["request"]["blocks"] == [
            {"type": "tool_result", "tool_use_id": "read-1"}
        ]
        assert "Saved support page" not in json.dumps(traces)
        assert "opaque" not in json.dumps(traces)
        if prior_failure:
            [issue] = json.loads(cli("report", "errors", report))["errors"]
            [attempt] = issue["failed_attempts"]
            assert attempt["attempt"] == 1
            assert attempt["box"] == "graybox"


@pytest.mark.asyncio
async def test_claude_retry_keeps_each_saved_reply_with_its_page_reads(monkeypatch):
    from copy import deepcopy

    from brao.calibration.graybox_sources import NativeDialogue

    snapshots = []
    monkeypatch.setattr(
        graybox, "save_progress", lambda *args: snapshots.append(deepcopy(args[-1]))
    )
    row = NativeDialogue(
        1, (native_turn({"run_key": "rk", "turn": 1, "question": "Q?"}, {}, {}),), 1
    )
    old = {
        "a": {"answer_blob": "old-a"},
        "b": {"answer_blob": "old-b"},
        "sources": [{"arm": "a", "url": RIVAL}, {"arm": "b", "url": SUPPORT, "changed": True}],
        "changed_urls": [SUPPORT],
    }
    record = {"turns": {"1": deepcopy(old)}}

    async def retry(row, turn, arm, *args, **kwargs):
        if arm == "b":
            raise TimeoutError
        return {"answer_blob": "new-a", "page_reads": [{"url": PRICING}]}, "new", None

    replay = SimpleNamespace(
        provider=SimpleNamespace(name="anthropic"),
        page_callers=("direct",),
        stage="ab",
        ledger=SimpleNamespace(engine=None),
        study=SimpleNamespace(cal=SimpleNamespace(experiment=SimpleNamespace(name="study"))),
        policy=None,
        survey_policies=None,
        answer=retry,
    )
    with pytest.raises(TimeoutError):
        await graybox.Replay.dialogue(
            replay, row, record, SimpleNamespace(read_page=lambda: None, programmatic=False)
        )
    assert snapshots
    for checkpoint in snapshots:
        saved = checkpoint["turns"]["1"]
        assert saved["b"] == old["b"]
        assert saved["changed_urls"] == [SUPPORT]
        expected = PRICING if saved["a"]["answer_blob"] == "new-a" else RIVAL
        assert sorted((p["arm"], p["url"]) for p in saved["sources"]) == [
            ("a", expected),
            ("b", SUPPORT),
        ]
    assert snapshots[-1]["turns"]["1"]["a"]["answer_blob"] == "new-a"


@pytest.mark.asyncio
async def test_claude_freezes_long_snapshot_across_both_arms(tmp_path):
    from brao.calibration.graybox_context import PageSnapshots
    from brao.storage.blobs import BlobStore
    from brao.storage.db import open_engine

    page = "x" * 85_000 + "late evidence"
    calls = []
    blobs = BlobStore.local(tmp_path / "blobs")

    async def fetch(url, *, page_chars):
        calls.append(page_chars)
        return FetchResult(
            url, url, status="ok", text_blob=blobs.put(page[:page_chars], "text/plain").sha256
        )

    engine = open_engine(tmp_path / "results.sqlite")
    try:

        def snapshots():
            return PageSnapshots(
                engine,
                blobs,
                SimpleNamespace(fetch=fetch),
                "test",
                "graybox",
                {},
            )

        short, first = await snapshots().read_page(PRICING, "a")
        full, second = await snapshots().read_page(PRICING, "b")
        assert calls == [None]
        assert first["text_blob"] == second["text_blob"]
        assert len(short) == first["returned_chars"] == len(page)
        assert not first["truncated"]
        assert full == page
        assert not second["truncated"]
        assert blobs.available_text(first["original_fragment_blob"]) == short
        assert blobs.available_text(second["original_fragment_blob"]) == full
    finally:
        engine.dispose()


@pytest.mark.asyncio
async def test_supplied_text_is_sanitized_before_slicing_for_both_providers(tmp_path, monkeypatch):
    from brao.calibration.graybox_context import PageSnapshots
    from brao.storage.blobs import BlobStore
    from brao.storage.db import open_engine

    secret = "should-never-reach-a-model"
    monkeypatch.setenv("BRAO_FAKE_API_KEY", secret)
    blobs = BlobStore.local(tmp_path / "blobs")
    engine = open_engine(tmp_path / "db")
    try:
        pages = PageSnapshots(
            engine,
            blobs,
            None,
            "test",
            "graybox",
            _plain_docs("A " + secret, "B " + secret),
            page_chars=14,
        )
        actions = PageSnapshots(
            engine,
            blobs,
            None,
            "test",
            "actions",
            _plain_docs("A " + secret, "B " + secret),
            action_policy={"page_chars": 14, "turn_chars": None},
        )
        context = await actions.context(_read_turn(PRICING, 40))
        for arm, side, payload in (("a", "original", context.a), ("b", "variant", context.b)):
            expected = arm.upper() + " [REDACTED]"
            assert payload["web_search_calls"][0]["results"][0]["snippet"] == expected
            supplied, receipt = await pages.read_page(PRICING, arm)
            doc = receipt["documents"][side]
            assert doc["provided_chars"] == len(expected)
            assert blobs.available_text(doc["provided_blob"]) == expected
            assert blobs.available_text(receipt[side + "_fragment_blob"]) == supplied == expected
    finally:
        engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [80000, 12000])
async def test_claude_compares_variants_at_same_limit(tmp_path, limit):
    from brao.calibration.graybox_context import PageSnapshots
    from brao.storage.blobs import BlobStore
    from brao.storage.db import open_engine

    prefix = "A" * 36_606
    original = prefix + "Old" + "B" * 50_000
    edited = prefix + "New" + "B" * 50_000
    engine = open_engine(tmp_path / "results.sqlite")
    try:
        blobs = BlobStore.local(tmp_path / "blobs")
        snapshots = PageSnapshots(
            engine,
            blobs,
            None,
            "test",
            "graybox",
            _plain_docs(original, edited),
            page_chars=limit,
        )
        a, receipt_a = await snapshots.read_page(PRICING, "a")
        b, receipt_b = await snapshots.read_page(PRICING, "b")
        assert a == original[:limit]
        assert b == edited[:limit]
        assert receipt_a["truncated"]
        assert receipt_b["truncated"]
        assert not receipt_a["changed"]
        assert receipt_b["changed"] == (limit > len(prefix))
        assert blobs.available_text(receipt_b["variant_fragment_blob"]) == b
    finally:
        engine.dispose()


def test_missing_or_denied_reads_are_not_snapshots_and_cannot_erase_success():
    from brao.calibration.graybox_report import _source_coverage

    pages = [
        {"url": SUPPORT, "status": "ok", "caller": "direct", "original_fragment_blob": "saved"},
        {"url": SUPPORT, "status": "limit", "caller": "direct"},
        {"url": PRICING, "status": "unobserved_url", "caller": "direct"},
        {"url": RIVAL, "status": "ok", "original_fragment_blob": "missing"},
    ]
    rows = [{"turns": [{"sources": pages}]}]
    totals = _source_coverage(rows, {"saved": "content"}, 0, replayed=False)
    assert totals["recorded_urls"] == 3
    assert totals["snapshotted_urls"] == 1
    assert totals["url_counts_by_status"] == {"ok": 1, "unobserved_url": 1, "text_unavailable": 1}
    assert totals["reads_by_status"]["limit"] == 1
    assert totals["reads_by_caller"]["direct"] == {"attempted": 3, "returned": 1}
    assert totals["reads_by_caller"]["unknown"]["returned"] == 0


@pytest.mark.parametrize("kind", ["agreement", "ab"])
def test_graybox_verification_drives_the_primary_outcome(experiment, kind):
    from tests.answer.test_verification import PRICE

    args, source, check, _, _ = experiment
    buyer_path = args[args.index("--buyer-check") + 1]
    config = YAML().load(buyer_path)
    config["models"][0]["verifier"] = "anthropic/claude-sonnet-5-5"
    rule = "native_docs" if kind == "agreement" else "cost"
    config["verification_rules"] = {
        rule: {"type": "citations", "any_of": ["https://example.org/citation-only"]}
        if kind == "agreement"
        else PRICE
    }
    config["verify"] = {rule: "final_turn"}
    if kind == "ab":
        # The module also binds this global claim. Its question must be present
        # in both the collector and the publication cache key.
        config["modules"]["r1"]["verify"] = [rule]
        seed = json.loads(source.read_text())
        for pair in seed["agreement"]["scenarios"]["region"]["pairs"]:
            pair["bb"]["turns"]["final"]["topic"] = "r1"
        source.write_text(json.dumps(seed))
    YAML().dump(config, buyer_path)
    if kind == "agreement":
        args, out = baseline_command(args, source)
    else:
        out = check.out
    metric = "verification:" + rule
    cmd = [*args, "--metric", metric, "--pairs", 2]
    assert "Verification · two sides" in cli(*cmd, "--dry-run")
    cli(*cmd, "--approve-usd", 10)
    directory = next(out.glob(f"graybox-{kind}-*/report.json")).parent
    result = json.loads(cli("report", "compare", directory, "--metric", metric, "--turn", "final"))
    primary = result["primary_result"]
    data = json.loads((directory / "report.json").read_text())
    assert data["graybox"]["design"]["primary"]["verification"]["rules"]
    if node := shutil.which("node"):
        browser = Path(__file__).parents[1] / "calibration/scenario_funnel_browser.cjs"
        view = json.loads(
            subprocess.check_output(
                [node, browser, directory, "verification-metric", metric], text=True
            )
        )
        assert view["active"] == "true"
        assert view["metric"] == metric
        assert view["reset"] == "false"
        assert "comparable" not in view["rows"]
        assert "comparable" in view["detail"]
    assert primary["metric"] == metric
    if kind == "agreement":
        assert result["turns"]["final"]["boxes"]["blackbox"][metric] == 2
        assert primary["losses"] == 2
    else:
        assert data["verification"]["cached_claims"] > 0
        assert result["turns"]["final"]["arms"]["a"]["known"] == 2
        assert primary["both_no"] == 2
    cli(*cmd, "--report-only")
    stored = json.loads((directory / "report.json").read_text())
    assert stored["graybox"]["primary_result"] == primary


@pytest.mark.parametrize(("at", "turn"), [("module", 2), ("each_turn", 999), ("each_turn", 3)])
def test_paired_verification_rejects_an_unavailable_step_before_spending(experiment, at, turn):
    args, source, _, calls, _ = experiment
    buyer_path = args[args.index("--buyer-check") + 1]
    config = YAML().load(buyer_path)
    config["verification_rules"] = {
        "docs": {"type": "citations", "any_of": ["https://example.org/replay-source"]}
    }
    if at == "module":
        config["modules"]["r1"]["verify"] = ["docs"]
    else:
        config["verify"] = {"docs": at}
    YAML().dump(config, buyer_path)
    seed = json.loads(source.read_text())
    for pair in seed["agreement"]["scenarios"]["region"]["pairs"]:
        turns = pair["bb"]["turns"]
        turns["1"]["topic"] = "r1"
        turns["2"]["topic"] = "r2"
        turns["3"]["closing"] = turns["final"]["closing"] = True
    source.write_text(json.dumps(seed))
    args = [*args, "--pairs", 2, "--metric", "verification:docs"]
    for flags in (["--dry-run"], ["--approve-usd", 5]):
        with pytest.raises(ConfigError, match="not scheduled"):
            cli(*args, "--turn", turn, *flags)
    assert not calls
    assert "Verification · two sides" in cli(*args, "--turn", 1, "--dry-run")


@pytest.mark.parametrize("experiment", ["anthropic"], indirect=True)
@pytest.mark.parametrize("interruption", ["snapshot", "cancel_page", "cancel_grading"])
def test_claude_page_reads_interrupted_before_pair_journal(experiment, monkeypatch, interruption):
    import asyncio

    from brao.errors import SnapshotUnavailable
    from brao.storage.ledger import RunHandle
    from tests.runners.test_blackbox_anthropic import (
        CONTAINER,
        PROGRAM,
        READ,
        SEARCH,
        StandIn,
        message,
    )

    args, source, _, _, _ = experiment
    command, directory = baseline_command(args, source)
    command += ["--pairs", 1]
    client = StandIn(
        message([{"type": "text", "text": "Saved buyer reply"}])
        if interruption == "cancel_grading"
        else message(
            [*SEARCH, PROGRAM, {**READ, "name": "web_fetch"}], "tool_use", container=CONTAINER
        )
    )

    @asynccontextmanager
    async def session(*args, **kwargs):
        yield client

    reserve = RunHandle.reserve_cost

    async def cancel_grading(self, usd, item):
        if not item.startswith("buyer:"):
            raise asyncio.CancelledError
        return await reserve(self, usd, item)

    async def stop_read(*args, **kwargs):
        if interruption == "snapshot":
            raise SnapshotUnavailable("Source fetch pending")
        raise asyncio.CancelledError

    monkeypatch.setattr(graybox, "anthropic_client", session)
    monkeypatch.setattr(RunHandle, "reserve_cost", cancel_grading)
    monkeypatch.setattr(graybox.PageSnapshots, "read_page", stop_read)
    if interruption == "snapshot":
        assert "Source fetch pending" in cli(*command, "--approve-usd", 5)
    else:
        with pytest.raises(asyncio.CancelledError):
            cli(*command, "--approve-usd", 5)
    cli(*command, "--report-only")
    report = next(directory.glob("graybox-agreement-anthropic-*/report.json"))
    reply = json.loads(
        cli("report", "answer", report, "--pair", 1, "--turn", 1, "--box", "graybox")
    )
    [attempt] = reply["tool_attempts"]
    if interruption == "cancel_grading":
        assert reply["text"] == "Saved buyer reply"
        assert attempt["status"] == "ok"
    else:
        assert not reply["text"]
        assert attempt["status"] == "error"
        if interruption == "snapshot":
            assert attempt["pages"][0]["status"] == "retry_pending"
    assert len(client.calls) == 1
    assert not json.loads(cli("report", "overview", report))["completed_pairs"]


@pytest.mark.parametrize("experiment", ["anthropic"], indirect=True)
def test_claude_page_reads_unpriced_final_preserves_text_and_stops_before_extractor(
    experiment, monkeypatch
):
    from brao.budget.pricing import Pricing
    from tests.runners.test_blackbox_anthropic import NO_SEARCH, StandIn, message

    args, source, _, _, _ = experiment
    command, directory = baseline_command(args, source)
    command += ["--pairs", 1]
    client = StandIn(
        message(
            [{"type": "text", "text": "Saved unpriced reply."}],
            usage={**NO_SEARCH, "cache_creation_input_tokens": 997},
        )
    )

    @asynccontextmanager
    async def session(*args, **kwargs):
        yield client

    cost = Pricing.cost

    def missing_price(self, usage):
        if usage.cache_write_tokens == 997:
            return None
        return cost(self, usage)

    monkeypatch.setattr(graybox, "anthropic_client", session)
    monkeypatch.setattr(Pricing, "cost", missing_price)
    assert "unpriced Claude usage" in cli(*command, "--approve-usd", 5)
    assert len(client.calls) == 1
    report = next(directory.glob("graybox-agreement-anthropic-*/report.json"))
    reply = json.loads(
        cli("report", "answer", report, "--pair", 1, "--turn", 1, "--box", "graybox")
    )
    assert reply["text"] == "Saved unpriced reply."
    assert reply["recommended"] is None


@pytest.fixture
def offline_ab(experiment, monkeypatch):
    from tests.runners.test_blackbox_anthropic import NO_SEARCH, StandIn, message

    if experiment[2].config.measurement.providers[0] == "anthropic":
        client = StandIn(
            *(message([{"type": "text", "text": "Elastic"}], usage=NO_SEARCH) for _ in range(12))
        )

        @asynccontextmanager
        async def session(*args, **kwargs):
            yield client

        monkeypatch.setattr(graybox, "anthropic_client", session)
        return (*experiment[:3], client.calls, experiment[-1])
    return experiment


@pytest.mark.parametrize("experiment", ["openai", "anthropic"], indirect=True)
def test_agreement_from_completed_ab_uses_only_original_replies(offline_ab, tmp_path):
    from brao import __version__
    from brao.calibration.graybox_protocol import protocol_hash

    args, native, check, calls, fetched = offline_ab
    cli(*args, "--pairs", 2, "--approve-usd", 10)
    ab = check.out.parents[1] / "ab" / check.hypothesis.id
    before = (ab / "report.json").read_bytes()
    saved = json.loads(before)
    design = saved["graybox"]["design"]
    assert design["method"] == design.get("provider", "openai") + "-graybox"
    assert design["brao_version"] == __version__
    assert design["protocol_hash"] == protocol_hash(design)
    count = len(calls), len(fetched)
    dest = tmp_path / "derived"
    command = ["report", "agreement", ab, "--native-report", native, "--out", dest]
    receipt = json.loads(cli(*command))
    assert receipt["model_calls"] == 0
    assert receipt["pairs"] == 2
    assert (dest / "funnel.html").exists()
    result = json.loads((dest / "report.json").read_text())
    panel = result["graybox"]
    assert panel["primary_result"]["goal"] == "equivalence"
    assert panel["derived_from"]["protocol_hash"] == design["protocol_hash"]
    assert set(panel["turns"]["final"]["boxes"]) == {"blackbox", "graybox"}
    assert "variant" not in json.dumps(panel["design"])
    for row, original in zip(result["dialogues"], saved["dialogues"], strict=True):
        assert row["pair"] == original["pair"]
        for turn, old in zip(row["turns"], original["turns"], strict=True):
            assert turn["boxes"]["graybox"]["run_key"] == old["a"]["run_key"]
            assert "b" not in turn
            assert "a" not in turn
            assert all("variant" not in json.dumps(s) for s in turn["sources"])
            assert "NATIVE-REPLY" in result["texts"][turn["boxes"]["blackbox"]["answer_blob"]]
    assert (ab / "report.json").read_bytes() == before
    assert "agreement" in cli("report", "overview", dest)
    with pytest.raises(ConfigError, match="new directory"):
        cli(*command)
    with pytest.raises(ConfigError, match="completed graybox A/B"):
        cli("report", "agreement", dest, "--native-report", native, "--out", tmp_path / "bad")
    other = json.loads(native.read_text())
    other["texts"]["native-1-1"] = "different"
    wrong = tmp_path / "other.json"
    wrong.write_text(json.dumps(other))
    with pytest.raises(ConfigError, match="original native"):
        cli("report", "agreement", ab, "--native-report", wrong, "--out", tmp_path / "bad")
    assert count == (len(calls), len(fetched))


@pytest.mark.parametrize("experiment", ["openai", "anthropic"], indirect=True)
def test_verify_exported_agreement_preserves_original_replies(offline_ab, monkeypatch, tmp_path):
    from tests.answer.test_verification import PRICE
    from tests.runners.module_studies import install_verifier

    args, native, check, calls, fetched = offline_ab
    buyer_path = args[args.index("--buyer-check") + 1]
    config = YAML().load(buyer_path)
    config["verification_rules"] = {"cost": PRICE}
    config["verify"] = {"cost": "final_turn"}
    YAML().dump(config, buyer_path)
    cli(*args, "--pairs", 2, "--approve-usd", 10)
    ab = check.out.parents[1] / "ab" / check.hypothesis.id
    baseline = (ab / "report.json").read_bytes()
    before = len(calls), len(fetched)
    out = tmp_path / "retrospective"
    verify = ["answers", "verify", args[2], "--buyer-check", buyer_path, "--report", out]
    seen = []

    def extract(prompt):
        seen.append(prompt)
        return json.dumps({"checks": {"c1": {"claims": []}}})

    install_verifier(monkeypatch, FakeLLM(extract))
    cli(
        "report",
        "agreement",
        ab,
        "--native-report",
        native,
        "--out",
        out,
        "--ab-study",
        args[2],
        "--buyer-check",
        buyer_path,
    )
    report = out / "report.json"
    initial = json.loads(report.read_text())
    assert "awaiting_extraction" in str(initial["verification"]["rows"])
    assert "claims cached" in cli(*verify, "--dry-run")
    assert not seen
    cli(*verify, "--approve-usd", 5)
    assert seen
    result = json.loads(report.read_text())
    assert {r["box"] for r in result["verification"]["rows"]} == {"blackbox", "graybox"}
    assert {r["status"] for r in result["verification"]["rows"]} == {"not_stated"}
    assert result["texts"] == initial["texts"]
    for row, original in zip(result["dialogues"], initial["dialogues"], strict=True):
        assert row["turns"] == original["turns"]
        for side in ("blackbox", "graybox"):
            assert row["outcomes"]["final"][side]["verification:cost"] is False
    assert result["graybox"]["primary_result"] == initial["graybox"]["primary_result"]
    assert "0 extraction calls" in cli(*verify, "--dry-run")
    assert before == (len(calls), len(fetched))
    assert (ab / "report.json").read_bytes() == baseline
    reply = result["dialogues"][0]["turns"][0]["boxes"]["graybox"]
    reply["run_key"] = "another run"
    report.write_text(json.dumps(result))
    with pytest.raises(ConfigError, match="does not match the ledger"):
        cli(*verify, "--dry-run")
    result["graybox"]["derived_from"]["protocol_hash"] = "a different study"
    report.write_text(json.dumps(result))
    with pytest.raises(ConfigError, match="derived from this A/B"):
        cli(*verify, "--dry-run")


@pytest.mark.parametrize("experiment", ["openai", "anthropic"], indirect=True)
def test_legacy_replay_keeps_its_identity_on_resume(offline_ab, monkeypatch):
    from brao.calibration import graybox_protocol as protocols
    from brao.config.hashing import canonical_json, sha256_hex

    args, _, check, calls, fetched = offline_ab
    aliases = {
        "openai-graybox": "openai-graybox-v2",
        "anthropic-graybox": "anthropic-native-search-client-fetch-v6",
    }

    def freeze_old(design, previous):
        design["method"] = aliases[design["method"]]
        return sha256_hex(canonical_json(design))

    with monkeypatch.context() as legacy:
        legacy.setattr(protocols, "freeze", freeze_old)
        cli(*args, "--pairs", 1, "--approve-usd", 10)
    ab = check.out.parents[1] / "ab" / check.hypothesis.id
    saved = json.loads((ab / "report.json").read_text())
    design = saved["graybox"]["design"]
    assert design["brao_version"] is None
    archived = check.saved(saved["stage"])
    assert archived["method"] == aliases[design["method"]]
    assert design["protocol_hash"] == sha256_hex(canonical_json(archived))
    before = len(calls), len(fetched)
    cli(*args, "--report-only")
    cli(*args, "--pairs", 1, "--approve-usd", 10)
    assert before == (len(calls), len(fetched))
    assert check.saved(saved["stage"]) == archived
    monkeypatch.setitem(protocols.COMPONENTS, design["method"], {"changed": 2})
    with pytest.raises(ConfigError, match="Unsupported saved graybox protocol"):
        cli(*args, "--pairs", 1, "--dry-run")


def test_package_release_is_not_a_protocol_change(monkeypatch):
    from brao.calibration import graybox_protocol as protocols

    recipe = {"method": protocols.OPENAI, "documents": {"version": 2}}
    saved = dict(recipe)
    key = protocols.freeze(saved, {})
    monkeypatch.setattr(protocols, "__version__", "999.0.0")
    assert protocols.freeze(dict(recipe), {}) == key
    resumed = dict(recipe)
    assert protocols.freeze(resumed, saved) == key
    assert resumed == saved
    monkeypatch.setitem(protocols.COMPONENTS, protocols.OPENAI, {"action_history": 2})
    assert not protocols.compatible(saved, protocols.OPENAI)
    assert protocols.freeze(dict(recipe), {}) != key
