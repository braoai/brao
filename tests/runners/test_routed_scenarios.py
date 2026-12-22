# ruff: noqa: F811  (shared pytest fixture)
"""One real CLI start follows one adaptive path, retaining the assigned population."""

import json
import shutil
import subprocess
from functools import partial
from pathlib import Path

import pytest
from ruamel.yaml import YAML

from brao import cli as commands
from brao.calibration import buyer_tree
from brao.category import forms_survey
from brao.category.scenario_policy import STOP, SurveyPaths
from brao.errors import ConfigError
from brao.llm.fake import FakeLLM
from tests.runners.research_cases import captured, whitebox_pairs
from tests.runners.test_buyer_modes import buyer  # noqa: F401
from tests.runners.test_company import cli
from tests.runners.test_independent_orders import three_requirements


def setup_paths(path):
    three_requirements(path)
    yaml = YAML()
    config = yaml.load(path)
    config["scenarios"].update(
        {
            "eu_first": ["region", "identity", "logs", "decision"],
            "okta_first": ["identity", "logs", "region", "decision"],
        }
    )
    with path.open("w") as stream:
        yaml.dump(config, stream)


def selector(monkeypatch, decide):
    seen = []

    def respond(prompt):
        payload = json.loads(prompt.split("\n", 1)[1])
        seen.append(payload)
        decisions = []
        for key, text in payload["candidates"].items():
            allowed = decide(payload, text)
            item = {
                "id": key,
                "suitable": allowed,
                "reason": "Allowed" if allowed else "Already covered",
            }
            if key in payload.get("general_decision_ids", []):
                item["answered_in_last_reply"] = False
            decisions.append(item)
        return json.dumps({"decisions": decisions})

    monkeypatch.setattr(buyer_tree, "make_llm", lambda *a, **kw: FakeLLM(respond))
    return seen


@pytest.mark.parametrize("box", ["bb", "wb"])
def test_one_study_keeps_both_collection_reports_and_buyer_modes(buyer, monkeypatch, box):
    path, archive, calls = buyer
    root = archive.parents[1]
    yaml = YAML()
    cfg = yaml.load(path)
    cfg["buyer_mode"] = "scripted"
    cfg["scenarios"]["named"] = [["opening", "r1"], "r2", "decision"]
    yaml.dump(cfg, path)
    decisions = selector(monkeypatch, lambda *_: True)
    initial = path.read_bytes()
    saved = {}
    for action, folder, stage in (
        (commands.enumerate_scenarios, "enumerate", "enumerate"),
        (commands.run_scenarios, "scenarios", "scenarios"),
    ):
        for mode in ("scripted", "adaptive"):
            # YAML supplies the default. Override it for the other run in the same journal.
            collect = partial(captured, action, path, provider="openai", box=box, repeats=1)
            if mode != "scripted":
                collect = partial(collect, buyer_mode=mode)
            previous = len(decisions)
            fresh = len(calls[box])
            log = collect(approve_usd=5)
            assert len(calls[box]) > fresh
            if mode == "scripted":
                assert len(decisions) == previous
            else:
                assert len(decisions) > previous
            report = root / folder / mode
            assert f"Report folder: {report}" in log
            assert (report / "funnel.html").is_file()
            assert json.loads(cli("report", "overview", report))["buyer_mode"] == mode
            before = len(calls[box])
            collect()
            captured(commands.report_funnel, path, box=box, stage=stage, buyer_mode=mode)
            diagnosis = json.loads(
                captured(
                    commands.answers_recover,
                    path,
                    box=box,
                    stage=stage,
                    buyer_mode=mode,
                    as_json=True,
                )
            )
            assert diagnosis["buyer_mode"] == mode
            assert diagnosis["stage"].endswith("-" + mode)
            captured(
                commands.answers_reextract,
                path,
                box=box,
                stage=[stage],
                buyer_mode=mode,
                include_successful=True,
                dry_run=True,
            )
            assert len(calls[box]) == before
            saved[report] = (report / "report.json").read_bytes()
        with pytest.raises(ConfigError, match="--buyer-mode"):
            captured(commands.answers_recover, path, box=box, stage=stage)
        with pytest.raises(ConfigError, match="--buyer-mode"):
            captured(
                commands.answers_reextract,
                path,
                box=box,
                stage=[stage],
                include_successful=True,
                dry_run=True,
            )
    assert path.read_bytes() == initial
    assert len({folder.resolve() for folder in saved}) == 4
    # The same wording in another stage must have fresh run keys in the ledger.
    replies = [set(json.loads(blob)["web"]) for blob in saved.values()]
    assert all(replies)
    assert len(set.union(*replies)) == sum(map(len, replies))
    assert not (root / "funnel").exists()
    before = len(calls[box])
    captured(commands.report_funnel, path, box=box, stage="enumerate", provider="openai")
    assert len(calls[box]) == before
    for folder, payload in saved.items():
        if folder != root / "enumerate" / "scripted":
            assert (folder / "report.json").read_bytes() == payload


@pytest.mark.parametrize(
    ("command", "folder", "owner"),
    [
        (("enumerate",), "enumerate", "order_catalog"),
        (("run", "scenarios"), "scenarios", "routed_scenarios"),
    ],
)
def test_frozen_run_without_a_mode_suffix_keeps_its_original_buyer(
    buyer, monkeypatch, command, folder, owner
):
    path, archive, calls = buyer
    selector(monkeypatch, lambda *_: True)
    args = (*command, path, "--repeats", "1")
    root = archive.parents[1] / folder
    # Create an old-style stage and its real receipts with the CLI.
    with monkeypatch.context() as legacy:
        legacy.setattr(
            f"brao.calibration.{owner}.collection_stage",
            lambda study, stage, mode, **kwargs: (stage, "adaptive"),
        )
        cli(*args, "--approve-usd", "5")
    before = len(calls["bb"])
    original = (root / "adaptive").resolve()
    assert not original.name.endswith("-adaptive")
    cli(*args, "--buyer-mode", "adaptive")
    assert len(calls["bb"]) == before
    cli(*args, "--buyer-mode", "scripted", "--approve-usd", "5")
    assert len(calls["bb"]) > before
    assert (root / "scripted").resolve() != original
    assert (root / "adaptive").resolve() == original
    assert json.loads(cli("report", "overview", original))["buyer_mode"] == "adaptive"


@pytest.mark.parametrize("box", ["bb", "wb"])
def test_priority_routes_actual_history_resume_and_export(buyer, monkeypatch, tmp_path, box):
    path, out, calls = buyer
    setup_paths(path)
    decisions = selector(
        monkeypatch,
        lambda p, text: not ("EU only." in p["history"][0]["content"] and text == "Need Okta."),
    )
    collect = partial(captured, commands.run_scenarios, path, provider="openai", box=box, jobs=1)
    assert "eu_first: region → identity → logs" in collect(dry_run=True)
    assert not calls[box]
    collect(repeats=1, approve_usd=9)
    saved = out.parents[1] / "scenarios" / "adaptive" / "report.json"
    assert saved.samefile(next(out.glob("routes-*/report.json")))
    report = json.loads(saved.read_text())
    rows = {r["scenario"]: r for r in report["rows"]}
    assert rows["eu_first"]["actual_path"] == ["region", "logs"]
    assert rows["okta_first"]["actual_path"] == ["identity", "logs", "region"]
    assert rows["eu_first"]["routing"][0]["excluded"] == ["identity"]
    assert rows["eu_first"]["routing"][0]["reasons"]["identity"] == "Already covered"
    assert rows["eu_first"]["ending"]["kind"] == "open"
    assert rows["eu_first"]["turns"][1]["prompt"] == "Export logs."
    assert all(r["end_reason"] == "closing_answer" for r in rows.values())
    assert all(
        "Need Okta." not in msg["candidates"].values()
        for msg in decisions
        if len(msg["history"]) > 2 and "EU only." in msg["history"][0]["content"]
    )
    assert any("Export logs." in h["content"] for p in decisions for h in p["history"])
    old_calls = len(calls[box])
    yaml = YAML()
    config = yaml.load(path)
    config["scenario_labels"] = {"okta_first": "Signing in through Okta"}
    config["report"]["hits_at"] = [5, 1]
    with path.open("w") as stream:
        yaml.dump(config, stream)
    assert "Signing in through Okta (okta_first)" in collect(dry_run=True)
    collect(repeats=1, approve_usd=9)
    captured(commands.report_funnel, path, box=box)
    assert len(calls[box]) == old_calls
    dest = tmp_path / "export"
    cli("report", "funnel", saved, "--out", dest)
    for source in (saved, dest):
        overview = json.loads(cli("report", "overview", source))
        assert overview["admitted"] == 2
        assert overview["hits_at"] == [5, 1]
        labels = {item["id"]: item["label"] for item in overview["paths"]}
        assert labels["scenario:okta_first"] == "Signing in through Okta"
        assert labels["scenario:eu_first"] == "eu first"
        assert set(overview["web_metrics"]) == set(overview["metrics"]) - {
            "recommended",
            "mentioned",
            "hits@1",
            "hits@5",
        }
        all_openings = json.loads(cli("report", "compare", source, "--a", "*", "--turn", "1"))
        opener = all_openings["openings_a"]["region"]["branches"][0]["id"]
        assert all(not choice["branches"] for choice in all_openings["turns"][0]["next_a"].values())
        opened = json.loads(cli("report", "compare", source, "--a", opener, "--turn", "1"))
        assert opened["openings_a"]["region"]["branches"][0]["unpin_to"] == "*"
        assert opened["turns"][0]["next_a"]["logs"]["branches"][0]["id"] == opener + "/logs"
        receipts = json.loads(
            cli(
                "report",
                "replies",
                source,
                "--path",
                "scenario:eu_first",
                "--turn",
                "1",
                "--next",
                "logs",
            )
        )
        assert receipts["total"] == opened["turns"][0]["next_a"]["logs"]["starts"]
        receipt = receipts["items"][0]
        assert receipt["reply"] == rows["eu_first"]["turns"][0]
        assert receipt["observed_next"] == "logs"
        top = json.loads(cli("report", "paths", source, "--top", "1"))
        assert top["items"][0]["id"].startswith("path:")
        assert top["observed_paths"] == top["study_starts"] == 2
        assert top["other_or_unresolved"] == {"starts": 1, "survey_count": None}
        comparison = json.loads(
            cli(
                "report",
                "compare",
                source,
                "--a",
                "scenario:eu_first",
                "--b",
                "scenario:okta_first",
            )
        )
        assert comparison["turns"][-1]["a"]["hits"] == 1
        assert json.loads(cli("report", "patterns", source))["total"] == 1
        key = rows["eu_first"]["turns"][0]["run_key"]
        assert json.loads(cli("report", "answer", source, key))["text"].startswith("Splunk.")
    collect(repeats=2, approve_usd=9)
    grown = json.loads(saved.read_text())
    assert grown["admitted"] == 4
    assert grown["rows"][:2] == report["rows"]
    assert len(calls[box]) == 2 * old_calls


def test_survey_conditional_counts_filtering_and_stops(buyer, monkeypatch, tmp_path):
    path, out, _ = buyer
    setup_paths(path)
    csv = tmp_path / "answers.csv"
    csv.write_text(
        "First,Second,Third\n"
        + "region,identity,logs\n" * 6
        + "region,logs,@stop\n" * 3
        + "region,@stop,\nregion,,\n"
    )
    snapshot = tmp_path / "survey.json"
    cli(
        "plan",
        "google-forms",
        path,
        csv,
        "--step",
        "First",
        "--step",
        "Second",
        "--step",
        "Third",
        "--out",
        snapshot,
    )
    survey = SurveyPaths.load(snapshot)
    monkeypatch.chdir(path.parent)
    default_snapshot = tmp_path / "default-survey.json"
    cli(
        "plan",
        "google-forms",
        csv,
        "--step",
        "First",
        "--step",
        "Second",
        "--step",
        "Third",
        "--out",
        default_snapshot,
    )
    assert SurveyPaths.load(default_snapshot).paths == survey.paths
    assert survey.incomplete_responses == 1
    assert survey.continuations(["region"]) == {"identity": 6, "logs": 3, STOP: 1}
    assert survey.continuations(["region", "logs"]) == {STOP: 3}
    seen = selector(monkeypatch, lambda payload, text: text != "Need Okta.")
    args = ["run", "scenarios", path, "--survey", snapshot, "--jobs", "1", "--repeats", "4"]
    cli(*args, "--approve-usd", "12")
    saved = json.loads(next(out.glob("routes-*/report.json")).read_text())
    assert saved["admitted"] == 4
    for row in saved["rows"]:
        assert row["end_reason"] == "survey_stop"
        turn = row["routing"][0]
        assert turn["source_counts"] == {"identity": 6, "logs": 3, STOP: 1}
        assert set(turn["eligible"]) == {"logs", STOP}
        assert turn["excluded"] == ["identity"]
        assert row["ending"] is None
    assert seen
    choices = len(seen)
    cli(*args, "--buyer-mode", "scripted", "--approve-usd", "12")
    scripted = json.loads(next(out.glob("routes-*-scripted/report.json")).read_text())
    assert len(seen) == choices
    for row in scripted["rows"]:
        turn = row["routing"][0]
        assert turn["source_counts"] == {"identity": 6, "logs": 3, STOP: 1}
        assert set(turn["eligible"]) == {"identity", "logs", STOP}
        assert not turn["excluded"]
        assert turn["selector"] is None
    data = json.loads(snapshot.read_text())
    data["paths"][0]["count"] += 1
    snapshot.write_text(json.dumps(data))
    with pytest.raises(ConfigError, match="frozen"):
        cli(*args, "--dry-run")


def test_survey_keeps_conditional_paths_when_step_totals_match(buyer, tmp_path):
    path, _, _ = buyer
    setup_paths(path)
    alternatives = [
        ("region,logs,@stop\nidentity,decision,\nlogs,identity,@stop\n", "logs"),
        ("region,identity,@stop\nidentity,logs,@stop\nlogs,decision,\n", "identity"),
    ]
    for rows, next_after_region in alternatives:
        source = tmp_path / "responses.csv"
        snapshot = tmp_path / "paths.json"
        source.write_text("First,Second,Third\n" + rows)
        cli(
            "plan",
            "google-forms",
            path,
            source,
            "--step",
            "First",
            "--step",
            "Second",
            "--step",
            "Third",
            "--out",
            snapshot,
        )
        survey = SurveyPaths.load(snapshot)
        assert survey.continuations([]) == {"region": 1, "identity": 1, "logs": 1}
        assert survey.continuations(["region"]) == {next_after_region: 1}
        assert survey.continuations(["region", next_after_region]) == {STOP: 1}


def test_forms_folder_and_individual_answers_across_pages(monkeypatch):
    def fetch(url, params):
        if url.endswith("/files"):
            return {
                "files": [{"id": "formA", "name": "Buyer paths"}, {"id": "formB", "name": "Second"}]
            }
        if url.endswith("/responses"):
            if params.get("pageToken"):
                return {
                    "responses": [
                        {"answers": {"q2": {"textAnswers": {"answers": [{"value": "C"}]}}}}
                    ]
                }
            return {
                "nextPageToken": "more",
                "responses": [
                    {
                        "answers": {
                            "q1": {"textAnswers": {"answers": [{"value": "A"}]}},
                            "q2": {"textAnswers": {"answers": [{"value": "B"}]}},
                        }
                    }
                ],
            }
        assert url.endswith("/formA")
        return {
            "items": [
                {
                    "title": "Rank",
                    "questionGroupItem": {
                        "grid": {"columns": {"options": [{"value": "A"}, {"value": "Finish now"}]}},
                        "questions": [
                            {"questionId": "q1", "rowQuestion": {"title": "First"}},
                            {"questionId": "q2", "rowQuestion": {"title": "Second"}},
                        ],
                    },
                }
            ]
        }

    monkeypatch.setattr(forms_survey, "_google", fetch)
    folder = "https://drive.google.com/drive/folders/folder1"
    with pytest.raises(ConfigError, match="formA"):
        forms_survey.google_rows(folder, ["First", "Second"], None)
    offered = set()
    assert forms_survey.google_rows(folder, ["Rank [First]", "q2"], "formA", offered) == [
        ["A", "B"],
        ["", "C"],
    ]
    assert offered == {"A", "Finish now"}
    url = "https://docs.google.com/forms/d/formA/edit"
    assert forms_survey.google_rows(url, ["First", "Second"], None)[0] == ["A", "B"]


def test_recover_routed_start_from_paid_opening_without_new_assignments(buyer, monkeypatch):
    from brao.errors import ProvidersUnavailable
    from brao.llm.base import ProviderUnavailable

    path, out, calls = buyer
    setup_paths(path)
    selector(monkeypatch, lambda p, text: True)

    def offline(prompt):
        raise ProviderUnavailable("connection reset by peer", provider="openai")

    selection = ("run", "scenarios", path, "--scenario", "one/eu_first", "--jobs", "1")
    with monkeypatch.context() as broken:
        broken.setattr(buyer_tree, "make_llm", lambda *a, **kw: FakeLLM(offline))
        with pytest.raises(ProvidersUnavailable):
            cli(*selection, "--repeats", "3", "--approve-usd", "9")
    filename = next(out.glob("routes-*/report.json"))
    interrupted = json.loads(filename.read_text())
    assert interrupted["admitted"] == len(calls["bb"]) == 1
    assert interrupted["rows"][0]["end_reason"] == "pending"
    opening = interrupted["rows"][0]["turns"][0]
    recover = ("answers", "recover", path, "--stage", "scenarios", "--json")
    preview = json.loads(cli(*recover))
    assert preview["eligible"] == 1
    assert preview["dialogues"][0]["saved_replies"] == 1
    assert len(calls["bb"]) == 1
    with pytest.raises(ConfigError, match="admitted start"):
        cli(*recover, "--dialogue", "1")
    receipt = json.loads(cli(*recover, "--dialogue", "0", "--apply", "--approve-usd", "9"))
    assert receipt["remaining"] == []
    finished = json.loads(filename.read_text())
    assert finished["admitted"] == finished["complete"] == 1
    assert finished["rows"][0]["turns"][0] == opening
    assert len(calls["bb"]) == 4
    before = len(calls["bb"]), len(calls["selector"])
    assert json.loads(cli(*recover, "--apply", "--approve-usd", "9"))["eligible"] == 0
    assert (
        "saved"
        in cli(
            "answers",
            "reextract",
            path,
            "--stage",
            "scenarios",
            "--include-successful",
            "--dry-run",
        ).lower()
    )
    assert before == (len(calls["bb"]), len(calls["selector"]))


def test_unsuitable_topics_end_a_topic_only_route_and_an_explicit_closing_is_asked(
    buyer, monkeypatch
):
    path, out, _ = buyer
    setup_paths(path)
    config = YAML().load(path)
    config["scenarios"]["eu_first"].remove("decision")
    YAML().dump(config, path)

    def respond(prompt):
        body = json.loads(prompt.split("\n", 1)[1])
        eu_first = "EU only." in body["history"][0]["content"]
        decisions = []
        for k in body["candidates"]:
            is_closing = k in body.get("general_decision_ids", [])
            decision = {
                "id": k,
                "suitable": not eu_first and not is_closing,
                "reason": "History reviewed",
            }
            if is_closing:
                decision["answered_in_last_reply"] = True
            decisions.append(decision)
        return json.dumps({"decisions": decisions})

    monkeypatch.setattr(buyer_tree, "make_llm", lambda *a, **kw: FakeLLM(respond))
    cli("run", "scenarios", path, "--jobs", "1", "--repeats", "1", "--approve-usd", "8")
    source = next(out.glob("routes-*/report.json"))
    rows = {r["scenario"]: r for r in json.loads(source.read_text())["rows"]}
    assert rows["eu_first"]["end_reason"] == "scenario_stop"
    assert rows["eu_first"]["outcome_turn"] == 1
    assert rows["okta_first"]["end_reason"] == "closing_answer"
    assert rows["okta_first"]["outcome_turn"] == 4
    comparison = json.loads(
        cli(
            "report",
            "compare",
            source,
            "--a",
            "scenario:eu_first",
            "--b",
            "scenario:okta_first",
            "--turn",
            "final",
            "--metric",
            "hits@1",
        )
    )
    assert comparison["turns"][0]["a"]["hits"] == 1
    assert comparison["turns"][0]["b"]["hits"] == 1
    assert comparison["final_ranks_and_closings"]["hits_at"]["hits@3"]["b"]["hits"] == 1
    assert comparison["turns"][0]["next_a"][STOP]["label"] == "No next question"
    assert comparison["turns"][0]["next_b"]["@decision"]["starts"] == 1
    assert comparison["final_ranks_and_closings"]["b"]["end_reasons"] == {"closing_answer": 1}


@pytest.mark.parametrize(("first", "expected_calls"), [("@stop", 0), ("@decision", 2)])
def test_survey_first_action_is_an_explicit_stop_or_closing(
    buyer, monkeypatch, tmp_path, first, expected_calls
):
    path, out, calls = buyer
    setup_paths(path)
    config = YAML().load(path)
    config["enumerate"]["competitor_branch"] = {
        "selection": "mentioned",
        "conditions": {"company": "mentioned"},
        "question": "Considering {options}, which do you recommend?",
    }
    with path.open("w") as stream:
        YAML().dump(config, stream)
    selector(monkeypatch, lambda p, t: True)
    source = tmp_path / "buyers.csv"
    source.write_text(f"First,Second\n{first},\n,\n")
    survey = tmp_path / "paths.json"
    cli(
        "plan", "google-forms", path, source, "--step", "First", "--step", "Second", "--out", survey
    )
    frozen = SurveyPaths.load(survey)
    assert frozen.incomplete_responses == 1
    assert frozen.continuations([]) == {first: 1}
    args = (
        "run",
        "scenarios",
        path,
        "--survey",
        survey,
        "--repeats",
        "2",
        "--approve-usd",
        "0" if first == "@stop" else "5",
    )
    cli(*args)
    assert len(calls["bb"]) == expected_calls
    report = next(out.glob("routes-*/report.json"))
    result = json.loads(report.read_text())
    assert result["admitted"] == result["complete"] == 2
    groups = json.loads(cli("report", "paths", report))["items"]
    assert {row["id"]: row["starts"] for row in groups}["path:" + first] == 2
    openings = json.loads(cli("report", "replies", report, "--turn", "opening", "--next", first))
    assert openings["total"] == 2
    assert all((r["reply"] is None) == (first == STOP) for r in openings["items"])
    top = json.loads(cli("report", "paths", report, "--top", "3"))
    assert top["study_starts"] == 2
    assert top["survey_total"] == 1
    # An explicit open or stop action is recorded exactly as drawn.
    intended_in_top = 1
    assert top["items"][0]["survey_count"] == intended_in_top
    assert top["other_or_unresolved"] == {"starts": 0, "survey_count": 1 - intended_in_top}
    if first == STOP:
        selected = json.loads(cli("report", "compare", report, "--a", "node:scenario:survey/@stop"))
        assert selected["stop_after_a"] == 0
        assert [row["turn"] for row in selected["turns"]] == ["final"]
    for row in result["rows"]:
        assert not row["actual_path"]
        if first == "@decision":
            assert row["turns"][0]["prompt"] == "Recommend one?"
            assert row["ending"]["kind"] == "open"
        else:
            assert row["end_reason"] == "survey_stop"
            assert row["turns"] == []


@pytest.mark.parametrize(
    ("criterion", "fallback", "kind", "group_filter"),
    [
        ("mentioned", None, "named", "any"),
        ("recommended", None, "stop", "any"),
        ("recommended", "decision", "open", "any"),
        ("mentioned", "decision", "open", "other"),
    ],
)
def test_conditional_closing_uses_only_actual_replies_and_required_seller_evidence(
    buyer, monkeypatch, criterion, fallback, kind, group_filter
):
    from functools import partial

    from brao.runners.blackbox import measure
    from brao.runners.blackbox.fake import FakeBlackBox

    path, out, _ = buyer
    setup_paths(path)
    config = YAML().load(path)
    config["modules"].update(
        {
            "organic": {
                "selection": "mentioned",
                "conditions": {
                    "company": criterion,
                    "alternatives": {"min": 1, "status": "mentioned", "groups": group_filter},
                },
                "priority": ["Elastic", "Microsoft Sentinel"],
                "question": "Considering {options}, which do you recommend?",
            }
        }
    )
    config["scenarios"]["eu_first"][-1] = "organic"
    if fallback:
        config["modules"]["organic"]["fallback"] = fallback
    if group_filter == "other":
        registry = path.parent.parent / "panel" / "entities.yml"
        data = YAML().load(registry)
        data["schema"].insert(0, "family", {"type": "string", "description": "publisher"})
        data["dictionaries"] = {"family": {"test_group": ["Our group"], "other": ["Other"]}}
        for name, entity in data["entities"].items():
            entity["family"] = (
                "test_group" if name in {"splunk_es", "elastic_security"} else "other"
            )
            entity["display_name"] = entity["product"][0]
            entity["mention_aliases"] = entity["product"]
        YAML().dump(data, registry)
    with path.open("w") as stream:
        YAML().dump(config, stream)

    preview = cli("run", "scenarios", path, "--scenario", "eu_first", "--dry-run")
    assert "Priority among eligible rivals: Elastic → Microsoft Sentinel" in preview

    def provider(p):
        return FakeBlackBox(
            p.name,
            lambda _: "Splunk and Elastic are under discussion.",
            model=p.model,
            item=p.model,
        )

    def extractor(model, env):
        def classify(prompt):
            if '"vendors"' in prompt:
                return json.dumps(
                    {
                        "vendors": [
                            {"name": "Splunk", "outcome": "mentioned"},
                            {"name": "Elastic", "outcome": "mentioned"},
                        ]
                    }
                )
            return '{"shortlist":[]}'

        return FakeLLM(classify)

    monkeypatch.setattr(
        measure,
        "run_blackbox",
        partial(measure.run_blackbox.func, runner_factory=provider, llm_factory=extractor),
    )
    decisions = selector(monkeypatch, lambda p, text: text != "Need Okta.")
    cli("run", "scenarios", path, "--scenario", "eu_first", "--repeats", "1", "--approve-usd", "7")
    source = next(out.glob("routes-*/report.json"))
    row = json.loads(source.read_text())["rows"][0]
    assert row["actual_path"] == ["region", "logs"]
    assert row["ending"]["kind"] == kind
    # Scripted keeps the Okta question but still has to qualify for the closing.
    previous = len(decisions)
    cli(
        "run",
        "scenarios",
        path,
        "--scenario",
        "eu_first",
        "--buyer-mode",
        "scripted",
        "--repeats",
        "1",
        "--approve-usd",
        "7",
    )
    direct = json.loads(next(out.glob("routes-*-scripted/report.json")).read_text())["rows"][0]
    assert len(decisions) == previous
    assert direct["actual_path"] == ["region", "identity", "logs"]
    assert direct["ending"]["kind"] == kind
    if group_filter == "other":
        assert '"groups": "other"' in preview
        receipt = json.loads(cli("report", "closing", source, "--details"))["items"][0]
        check = receipt["ending"]["conditions"][-1]
        assert check["observed"] == []
        assert check["excluded"] == [
            {"name": "Elastic", "group": "test_group", "reason": "same_group"}
        ]
        if node := shutil.which("node"):
            browser = Path(__file__).parents[1] / "calibration/scenario_funnel_browser.cjs"
            view = subprocess.check_output([node, browser, source, "closing-groups"], text=True)
            assert "Exclude the seller's group" in view
            assert "Elastic · Excluded · same group as the seller (test_group)" in view
    (route,) = json.loads(cli("report", "closing", source))["summary"]
    assert route["assigned_module"] == "organic"
    assert route["asked_module"] == {"named": "organic", "open": "decision", "stop": None}[kind]
    assert route["assigned_selection"] == "mentioned"
    assert (
        route["asked_selection"] == {"named": "mentioned", "open": "decision", "stop": None}[kind]
    )
    assert row["turns"][0]["first_mention"]
    assert not row["turns"][0]["company_named_by_buyer"]
    assert row["turns"][-1]["company_named_by_buyer"] == (kind == "named")
    assert ("Elastic" in row["turns"][-1]["prompt"]) == (kind == "named")
    assert row["ending"]["part"] == "organic"
    assert row["outcome_turn"] == len(row["turns"]) == (2 if kind == "stop" else 3)
    if kind == "stop":
        assert row["end_reason"] == "comparison_conditions_unmet"
        assert row["ending"]["question"] is None
        assert row["turns"][-1]["topic"] == "logs"
        assert not all(check["met"] for check in row["ending"]["conditions"])
        stopped = json.loads(cli("report", "closing", source, "--kind", "@stop"))
        assert stopped["items"][0]["source_turn"] == 2
        assert stopped["closing_parts"]["organic"]["rule"]["fallback"] == "stop"
    else:
        assert row["turns"][-1]["topic"] == "@decision"
    turns = json.loads(cli("report", "compare", source, "--a", "scenario:eu_first"))["turns"]
    action = {"stop": STOP, "open": "@decision", "named": "@comparison:organic"}[kind]
    assert turns[1]["next_a"][action]["branches"] == []
    first_pin = turns[0]["next_a"]["logs"]["branches"][0]["id"]
    pinned_turns = json.loads(cli("report", "compare", source, "--a", first_pin))["turns"]
    assert pinned_turns[0]["next_a"]["logs"]["branches"][0]["unpin_to"] == "scenario:eu_first"
    pin = pinned_turns[1]["next_a"][action]["branches"][0]
    assert pin["starts"] == 1
    assert (
        json.loads(cli("report", "compare", source, "--a", pin["id"]))["turns"][-1]["a"]
        == turns[-1]["a"]
    )
    assert turns[row["outcome_turn"] - 1]["a"] == turns[-1]["a"]
    assert set(turns[-1]["next_a"]) == {action}
    transitions = json.loads(cli("report", "transitions", source, "--turn", "2"))["items"]
    assert transitions[0]["choice"] == "@organic"
    assert transitions[0]["observed_next"] == action
    paths = json.loads(cli("report", "paths", source))["items"]
    observed = next(p for p in paths if p["id"].startswith("path:"))
    assert observed["id"] == "path:region,logs," + action
    if kind == "named":
        assert observed["label"].endswith(" and mentioned competitors")
        replies = json.loads(cli("report", "replies", source, "--question", action))["items"]
        assert replies[0]["actual_path"][-1] == action
    if kind == "stop":
        assert [turn["turn"] for turn in turns] == ["1", "2", "final"]
        assert turns[-1]["a"]["reached"] == 1
        next_turn = json.loads(
            cli("report", "compare", source, "--a", "scenario:eu_first", "--turn", "3")
        )["turns"][0]
        assert next_turn["a"]["reached"] == 0
    assert all(
        text in {"Need Okta.", "Export logs."}
        for req in decisions
        for text in req["candidates"].values()
    )
    assert row["routing"][-1]["selector"] is None


@pytest.mark.parametrize("fallback", [True, False])
def test_only_same_group_models_end_enumeration_on_the_last_reply(
    buyer, video_kit, monkeypatch, fallback
):
    from functools import partial

    from brao.runners.blackbox import measure
    from brao.runners.blackbox.fake import FakeBlackBox

    path = video_kit / "study.yml"
    folder = "enumerate"
    report = video_kit / "results/reports" / folder / "adaptive"
    monkeypatch.setenv("OPENAI_API_KEY", "fake-extractor-key")
    cfg = YAML().load(path)
    if fallback:
        registry = path.parent / "entities.yml"
        entities = YAML().load(registry)
        entities["matching"] = {"fallback": ["product"]}
        YAML().dump(entities, registry)
    rule = cfg["modules"]["mentioned_options"]
    cfg["analysis"].pop("half_width_pp")
    # Exercise the stop policy by omitting the example's shared open fallback.
    cfg["enumerate"]["shared"].pop()
    cfg["enumerate"]["competitor_branch"] = {
        key: rule[key] for key in ("selection", "question", "conditions")
    }
    YAML().dump(cfg, path)
    calls = []

    def provider(p):
        def respond(text):
            calls.append(text)
            return "Neat Bar Gen 2 and Bar Pro." if fallback else "Neat Bar Gen 2 and Neat Bar Pro."

        return FakeBlackBox(p.name, respond, model=p.model, item=p.model)

    def extract(*args):
        result = {
            "products": [
                {
                    "attributes": {"manufacturer": "Neat", "product": "Bar Gen 2"},
                    "name": "Neat Bar Gen 2",
                    "role": "recommended",
                    "rank": 1,
                    "source": 1,
                },
                {
                    "attributes": {
                        "manufacturer": None if fallback else "Neat",
                        "product": "Bar Pro",
                    },
                    "name": "Bar Pro" if fallback else "Neat Bar Pro",
                    "role": "recommended",
                    "rank": 2,
                    "source": 1,
                },
            ]
        }
        return FakeLLM(lambda _: json.dumps(result))

    selector(monkeypatch, lambda *_: True)
    monkeypatch.setattr(
        measure,
        "run_blackbox",
        partial(measure.run_blackbox.func, runner_factory=provider, llm_factory=extract),
    )
    args = ("enumerate", path, "--repeats", 1)
    assert "other" in cli(*args, "--dry-run")
    cli(*args, "--approve-usd", 5)
    assert len(calls) == 4
    audit = json.loads(cli("report", "unresolved", report))
    assert audit["fallback_matches"] == (4 if fallback else 0)
    assert audit["total"] == 0
    for extra in [(), ("--preview", "mentioned")]:
        data = json.loads(cli("report", "closing", report, *extra))
        assert data["counts"]["skipped"] == 2
        assert data["saved_policy"]["fallback"] == "stop"
        for item in data["dialogues"]["items"]:
            assert item["asked_question"] is None
            checks = item["saved_checks"]
            assert checks[-1]["excluded"][0]["name"] == "Neat Bar Pro"


def test_scenario_specific_final_parts_validation_survey_and_branch_counts(
    buyer, monkeypatch, tmp_path
):
    from pydantic import ValidationError

    from brao.config.briefs import BriefStudy

    path, out, calls = buyer
    setup_paths(path)
    config = YAML().load(path)
    brief = config
    brief["modules"].update(
        {
            "vs_elastic": {
                "selection": "fixed",
                "competitor": "Elastic",
                "question": "Considering {options}, which fits?",
            }
        }
    )
    for bad in (
        ["vs_elastic", "logs"],
        ["region", "vs_elastic", "stop"],
        ["region", "stop", "logs"],
    ):
        brief["scenarios"] = {"one": brief["scenarios"]["one"], "bad": bad}
        with pytest.raises(ValidationError, match=r"must be the last|unknown module"):
            BriefStudy.model_validate(config)
    brief["scenarios"] = {
        "one": brief["scenarios"]["one"],
        "direct": ["region", "vs_elastic"],
        "ask_only": ["region"],
        "open": ["region", "decision"],
    }
    with path.open("w") as stream:
        YAML().dump(config, stream)
    seen = selector(monkeypatch, lambda p, text: True)
    args = ("run", "scenarios", path, "--repeats", "1", "--jobs", "1")
    assert "Elastic" in cli(*args, "--dry-run")
    assert not calls["bb"]
    cli(*args, "--approve-usd", "9")
    source = next(out.glob("routes-*/report.json"))
    rows = {r["scenario"]: r for r in json.loads(source.read_text())["rows"]}
    assert [r["topic"] for r in rows["direct"]["turns"]] == ["region", "@decision"]
    assert "Elastic" in rows["direct"]["ending"]["question"]
    assert rows["ask_only"]["end_reason"] == "scenario_stop"
    assert rows["ask_only"]["outcome_turn"] == len(rows["ask_only"]["turns"]) == 1
    assert rows["open"]["ending"]["kind"] == "open"
    assert not seen

    children = json.loads(cli("report", "paths", source, "--path", "scenario:direct"))["items"]
    assert [(v["step"], v["starts"], v["parent_starts"]) for v in children] == [("region", 1, 1)]
    last = json.loads(cli("report", "paths", source, "--path", children[0]["id"]))["items"][0]
    assert last["step"] == "@comparison:vs_elastic"
    assert last["label"].endswith(" vs Elastic")
    inventory = json.loads(cli("report", "paths", source))["items"]
    assert {p["label"] for p in inventory if p["id"].startswith("scenario:")} == {
        "direct",
        "ask only",
        "open",
    }
    observed = {p["id"]: p["starts"] for p in inventory if p["id"].startswith("path:")}
    assert observed == {
        "path:region,@comparison:vs_elastic": 1,
        "path:region,@stop": 1,
        "path:region,@decision": 1,
    }
    discovery = json.loads(cli("report", "patterns", source, "--scope", "pairs"))
    assert discovery["total"] == 3
    assert any(
        last["label"] in item[side]
        for item in discovery["items"]
        for side in ("label_a", "label_b")
    )
    final = json.loads(cli("report", "compare", source, "--a", "*", "--turn", "2"))["turns"][0]
    assert {k: v["starts"] for k, v in final["next_a"].items()} == {STOP: 2, "@not_reached": 1}
    for action, count in final["next_a"].items():
        receipts = json.loads(cli("report", "replies", source, "--turn", "2", "--next", action))
        assert receipts["total"] == count["starts"]
        assert all((r["reply"] is None) == (action == "@not_reached") for r in receipts["items"])
    early = "node:scenario:ask_only/region/@stop"
    trimmed = json.loads(cli("report", "compare", source, "--a", early))
    assert trimmed["stop_after_a"] == 1
    assert [r["turn"] for r in trimmed["turns"]] == ["1", "final"]
    assert trimmed["turns"][0]["a"] == trimmed["turns"][-1]["a"]
    after_reply = json.loads(cli("report", "paths", source, "--path", last["id"]))["items"][0]
    assert after_reply["id"] == last["id"] + "/@stop"
    compared = json.loads(cli("report", "compare", source, "--a", early, "--b", after_reply["id"]))
    assert (compared["stop_after_a"], compared["stop_after_b"]) == (1, 2)
    assert [r["turn"] for r in compared["turns"]] == ["1", "final"]
    assert compared["turns"][-1]["a"] == trimmed["turns"][-1]["a"]
    chronological = json.loads(
        cli("report", "compare", source, "--a", early, "--b", after_reply["id"], "--turn", "2")
    )["turns"][0]
    assert chronological["a"]["reached"] == 0
    assert chronological["display_b"] == {"visible": False, "closing_replies": 1}
    assert chronological["b"] == compared["turns"][-1]["b"]
    held = chronological["next_b"][STOP]["branches"][0]
    assert held["unpin_to"] == last["id"]
    summary = json.loads(cli("report", "compare", source, "--a", last["id"], "--turn", "final"))
    assert summary["turns"][0]["a"]["reached"] == 1
    cli(*args, "--approve-usd", "9")
    assert not seen

    answers = tmp_path / "answers.csv"
    snapshot = tmp_path / "paths.json"
    args = (
        "plan",
        "google-forms",
        path,
        answers,
        "--step",
        "First",
        "--step",
        "Next",
        "--out",
        snapshot,
    )
    answers.write_text("First,Next\nvs_elastic,region\n")
    with pytest.raises(ConfigError, match="after its closing"):
        cli(*args)
    answers.write_text("First,Next\nregion,vs_elastic\n")
    cli(*args)
    assert SurveyPaths.load(snapshot).paths[0].ending == "vs_elastic"
    cli("run", "scenarios", path, "--survey", snapshot, "--repeats", "1", "--approve-usd", "4")
    survey_report = next(r for r in out.glob("routes-*/report.json") if r != source)
    row = json.loads(survey_report.read_text())["rows"][0]
    assert row["ending"]["part"] == "vs_elastic"
    inventory = json.loads(cli("report", "paths", survey_report))["items"]
    path = next(p for p in inventory if p["id"].startswith("path:"))
    assert path["id"] == "path:region,@comparison:vs_elastic"
    assert path["starts"] == path["survey_count"] == path["survey_total"] == 1
    assert not seen


@pytest.mark.parametrize("box", ["bb", "wb"])
def test_fixed_comparison_samples_name_order_and_replays_same_question(buyer, box):
    from pydantic import ValidationError

    from brao.config.briefs import FixedComparisonModule

    path, out, calls = buyer
    setup_paths(path)
    config = YAML().load(path)
    rule = {
        "selection": "fixed",
        "competitor": "Elastic",
        "question": "Considering {options}, which fits?",
    }
    with pytest.raises(ValidationError, match="options"):
        FixedComparisonModule.model_validate(
            {**rule, "question": "Compare {company} and {competitor}"}
        )
    with pytest.raises(ValidationError, match="fallback"):
        FixedComparisonModule.model_validate({**rule, "fallback": "decision"})
    brief = config
    brief["modules"].update({"rival": rule})
    brief["scenarios"] = {"one": brief["scenarios"]["one"], "direct": ["region", "rival"]}
    with path.open("w") as stream:
        YAML().dump(config, stream)
    collect = partial(
        captured, commands.run_scenarios, path, box=box, repeats=8, jobs=1, approve_usd=30
    )
    collect()
    saved = next(out.glob("routes-*/report.json"))
    rows = json.loads(saved.read_text())["rows"]
    assert len(rows) == 8
    assert len({tuple(row["ending"]["options"]) for row in rows}) == 2
    sent = (
        calls[box]
        if box == "bb"
        else [
            next(m["content"] for m in reversed(messages) if m["role"] == "user")
            for messages in calls["wb"]
        ]
    )
    for row in rows:
        question = "Considering " + ", ".join(row["ending"]["options"]) + ", which fits?"
        assert row["turns"][-1]["prompt"] == row["ending"]["question"] == question
        assert question in sent
    paths = json.loads(cli("report", "paths", saved))["items"]
    assert [r["starts"] for r in paths if r["id"] == "path:region,@comparison:rival"] == [8]
    before = len(calls[box])
    collect()
    assert len(calls[box]) == before
    assert json.loads(saved.read_text())["rows"] == rows


@pytest.mark.parametrize("box", ["bb", "wb"])
def test_partial_rivals_reach_the_closing_and_remain_visible_on_resume(buyer, monkeypatch, box):
    from functools import partial

    from brao.budget.pricing import Usage
    from brao.runners.blackbox import measure as bb
    from brao.runners.blackbox.fake import FakeBlackBox
    from brao.runners.whitebox import measure as wb
    from brao.runners.whitebox.model import Turn

    path, out, _ = buyer
    setup_paths(path)
    config = YAML().load(path)
    config["modules"]["rivals"] = {
        "selection": "mentioned",
        "question": "Considering {options}, which do you recommend?",
        "fallback": "decision",
    }
    config["scenarios"]["direct"] = ["region", "rivals"]
    config["mention_method"] = "contextual"
    YAML().dump(config, path)
    calls = []

    def respond(prompt):
        calls.append(prompt)
        return "Try Splunk and Elastic Security."

    def black(p):
        return FakeBlackBox(p.name, respond, model=p.model, item=p.model)

    class White:
        def __init__(self, p):
            self.p = p

        async def turn(self, messages, tools):
            answer = {"role": "assistant", "content": respond(messages[-1]["content"])}
            usage = Usage("llm", "openai", self.p.model, 100, 10)
            return Turn(answer, self.p.model, (usage,), "stop", answer)

    def extractor(model, env):
        return FakeLLM(
            lambda _: json.dumps(
                {
                    "products": [
                        {
                            "attributes": {"product": "Splunk"},
                            "name": "Splunk",
                            "role": "recommended",
                            "rank": 1,
                            "source": 1,
                        },
                        {
                            "attributes": {"product": "Elastic Security"},
                            "name": "Elastic Security",
                            "role": "recommended",
                            "rank": 2,
                            "source": 1,
                        },
                        {
                            "attributes": {"product": "Unsupported"},
                            "name": "Unsupported",
                            "role": "mentioned",
                            "rank": 0,
                            "source": 1,
                        },
                    ]
                }
            )
        )

    monkeypatch.setattr(
        bb,
        "run_blackbox",
        partial(bb.run_blackbox.func, runner_factory=black, llm_factory=extractor),
    )
    monkeypatch.setattr(
        wb,
        "run_whitebox",
        partial(wb.run_whitebox.func, model_factory=White, llm_factory=extractor),
    )
    collect = partial(
        captured, commands.run_scenarios, path, scenario=["direct"], box=box, repeats=1
    )
    collect(approve_usd=5)
    collect()
    assert len(calls) == 2
    assert "Elastic Security" in calls[-1]
    assert "Unsupported" not in calls[-1]
    source = next(out.glob("routes-*/report.json"))
    closing = json.loads(cli("report", "closing", source, "--details"))["items"][0]
    assert closing["asked_module"] == "rivals"
    condition = closing["ending"]["conditions"][-1]
    assert condition["met"] is True
    assert condition["pool_complete"] is False
    assert condition["incomplete_turns"] == [1]
    assert condition["observed"] == ["Elastic Security"]
    assert "Incomplete rival list" in source.with_name("funnel.html").read_text()


def test_missing_competitor_evidence_keeps_final_unknown_without_a_selector(buyer, monkeypatch):
    from brao.category import buyer_selector

    path, out, calls = buyer
    setup_paths(path)
    config = YAML().load(path)
    brief = config
    brief["modules"].update(
        {
            "rivals": {
                "selection": "mentioned",
                "question": "Considering {options}, which do you recommend?",
            }
        }
    )
    brief["scenarios"] = {"one": brief["scenarios"]["one"], "direct": ["region", "rivals"]}
    with path.open("w") as stream:
        YAML().dump(config, stream)

    def unexpected(*args, **kwargs):
        pytest.fail("one product question and a rule-based ending need no adaptive buyer")

    monkeypatch.setattr(buyer_selector, "runtime", unexpected)
    monkeypatch.setattr(buyer_tree, "make_llm", unexpected)
    # The fixture extractor supplies recommendations but no vendor-role evidence.
    cli("run", "scenarios", path, "--repeats", "1", "--approve-usd", "5")
    source = next(out.glob("routes-*/report.json"))
    row = json.loads(source.read_text())["rows"][0]
    assert len(calls["bb"]) == 1
    assert row["end_reason"] == "unknown_closing"
    assert row["outcome_turn"] is None
    assert row["ending"]["kind"] == "unknown"
    summary = json.loads(cli("report", "compare", source, "--a", "scenario:direct"))
    assert summary["turns"][0]["a"]["reached"] == 1
    final = summary["turns"][-1]["a"]
    assert final["unknown"] == 1
    assert final["reached"] == 0
    assert final["observed"] == final["interval"] == [0, 100]
    assert list(summary["turns"][0]["next_a"]) == ["@unknown"]
    assert list(summary["turns"][-1]["next_a"]) == ["@unknown"]
    unresolved = json.loads(
        cli("report", "replies", source, "--turn", "final", "--next", "@unknown")
    )
    assert unresolved["total"] == 1
    assert unresolved["items"][0]["end_reason"] == "unknown_closing"
    assert unresolved["items"][0]["reply"] is None
    top = json.loads(cli("report", "paths", source, "--top", "3"))
    assert top["items"] == []
    assert top["other_or_unresolved"]["starts"] == top["study_starts"] == 1


def test_fixed_is_the_only_yaml_spelling_for_a_prespecified_competitor():
    from pydantic import ValidationError

    from brao.config.briefs import CompetitorBranch, FixedComparisonModule

    for model, config in (
        (
            FixedComparisonModule,
            {"competitor": "Postmark", "question": "Faut-il choisir {options} ?"},
        ),
        (CompetitorBranch, {"question": "Should we choose {company} or {competitor}?"}),
    ):
        if model is FixedComparisonModule:
            with pytest.raises(ValidationError, match="selection"):
                model.model_validate(config)
        else:
            assert model.model_validate(config).selection == "fixed"
        assert model.model_validate({**config, "selection": "fixed"}).selection == "fixed"
        with pytest.raises(ValidationError, match="selection"):
            model.model_validate({**config, "selection": "selected"})


@pytest.mark.parametrize(
    ("response", "expected_topics", "ending"),
    [
        ("identity,logs", ["region", "identity", "logs", "support"], "decision"),
        ("identity,@continue", ["region", "identity", "support"], "decision"),
        ("identity,@stop", ["region", "identity"], None),
        ("identity,@decision", ["region", "identity"], "decision"),
    ],
)
def test_named_survey_composes_with_manual_scenarios(
    buyer, monkeypatch, tmp_path, response, expected_topics, ending
):
    path, out, calls = buyer
    setup_paths(path)
    config = YAML().load(path)
    config["modules"].update(
        {
            "follow_buyers": {"survey": "surveys/buyers.json", "label": "Buyer survey"},
            "support": "What support is available?",
        }
    )
    config["scenarios"]["research"] = ["region", "follow_buyers", "support", "decision"]
    with path.open("w") as stream:
        YAML().dump(config, stream)
    folder = tmp_path / "responses"
    folder.mkdir()
    (folder / "responses.csv").write_text(
        "First,Second\n" + response + "\n" + response + "\nidentity,\n"
    )
    snapshot = path.parent / "surveys/buyers.json"
    imported = cli(
        "plan",
        "google-forms",
        path,
        folder,
        "--step",
        "First",
        "--step",
        "Second",
        "--out",
        snapshot,
    )
    assert "2 complete responses · 1 incomplete" in imported
    assert "2/2 · 100.0%" in imported
    selector(monkeypatch, lambda p, t: t == "Need Okta.")
    args = [
        "run",
        "scenarios",
        path,
        "--scenario",
        "research",
        "--scenario",
        "eu_first",
        "--repeats",
        "1",
    ]
    assert "2 complete responses" in cli(*args, "--dry-run")
    cli(*args, "--approve-usd", "8")
    report = next(out.glob("routes-*/report.json"))
    data = json.loads(report.read_text())
    assert {row["scenario"] for row in data["rows"]} == {"eu_first", "research"}
    row = next(r for r in data["rows"] if r["scenario"] == "research")
    assert row["actual_path"] == expected_topics
    assert (row["ending"] or {}).get("part") == ending
    if response == "identity,logs":
        assert any(
            r.get("survey_prefix") == ["identity"] and r.get("required_continuation")
            for r in row["routing"]
        )
    if response.endswith("@stop"):
        assert row["end_reason"] == "survey_stop"
    overview = json.loads(cli("report", "overview", report))
    assert overview["source"] == "mixed"
    dist = overview["surveys_by_scenario"]["research"]
    assert dist["complete"] == 2
    assert dist["incomplete"] == 1
    assert list(dist["paths"].values()) == [2]
    assert overview["autodiscovery"]["default_scope"] == "branches"
    compared = json.loads(
        cli("report", "compare", report, "--a", "scenario:research", "--b", "scenario:eu_first")
    )
    assert compared["turns"][-1]["turn"] == "final"
    assert json.loads(cli("report", "closing", report, "--path", "scenario:research"))["total"] == 1
    requests = len(calls["bb"])
    cli(*args, "--approve-usd", "8")
    assert len(calls["bb"]) == requests
    content = json.loads(snapshot.read_text())
    content["paths"][0]["count"] += 1
    snapshot.write_text(json.dumps(content))
    with pytest.raises(ConfigError, match="frozen"):
        cli(*args, "--dry-run")
    snapshot.unlink()
    diagnosis = json.loads(cli("answers", "recover", path, "--stage", "scenarios", "--json"))
    assert diagnosis["admitted"] == 2
    (folder / "other.csv").touch()
    with pytest.raises(ConfigError, match="found 2"):
        cli("plan", "google-forms", path, folder, "--step", "First", "--out", snapshot)


def test_unselected_stop_option_allows_simulator_exit_without_adding_survey_votes(
    buyer, monkeypatch, tmp_path
):
    path, out, _ = buyer
    setup_paths(path)
    config = YAML().load(path)
    config["modules"]["questions"] = {"survey": "survey.json"}
    config["scenarios"]["research"] = ["questions", "decision"]
    YAML().dump(config, path)
    source = tmp_path / "responses.csv"
    source.write_text("First,Second\nregion,identity\n")
    mapping = tmp_path / "mapping.yml"
    mapping.write_text('Finish now: "@stop"\n')
    snapshot = path.parent / "survey.json"
    preview = json.loads(
        cli(
            "plan",
            "google-forms",
            path,
            source,
            "--step",
            "First",
            "--step",
            "Second",
            "--mapping",
            mapping,
            "--out",
            snapshot,
            "--json",
        )
    )
    assert preview["stop_offered"]
    assert preview["paths"][0]["scenario"] == ["region", "identity"]
    assert preview["paths"][0]["share_pct"] == 100
    survey = SurveyPaths.load(snapshot)
    assert survey.stop_offered
    assert survey.continuations(["region"]) == {"identity": 1}
    selector(monkeypatch, lambda p, t: False)
    cli("run", "scenarios", path, "--scenario", "research", "--repeats", "1", "--approve-usd", "5")
    report = next(out.glob("routes-*/report.json"))
    [row] = json.loads(report.read_text())["rows"]
    assert row["actual_path"] == ["region"]
    assert row["end_reason"] == "no_suitable_continuation"
    assert row["ending"] is None


def test_survey_as_control_and_whitebox_agreement(buyer, monkeypatch, tmp_path):
    path, out, _ = buyer
    setup_paths(path)
    config = YAML().load(path)
    config["modules"]["questions"] = {"survey": "survey.json"}
    config["scenarios"]["research"] = ["questions"]
    config["control"] = "research"
    YAML().dump(config, path)
    source = tmp_path / "responses.csv"
    source.write_text("First,Second\nregion,identity\n")
    cli(
        "plan",
        "google-forms",
        path,
        source,
        "--step",
        "First",
        "--step",
        "Second",
        "--out",
        path.parent / "survey.json",
    )
    selector(monkeypatch, lambda p, t: True)
    cli("check", "control", path, "--dry-run")
    cli("run", "scenarios", path, "--scenario", "research", "--repeats", "1", "--approve-usd", "5")
    report = next(out.glob("routes-*/report.json"))
    top = json.loads(cli("report", "paths", report, "--top", "1"))
    assert top["items"][0]["survey_count"] == top["items"][0]["starts"] == 1
    run = partial(whitebox_pairs, path, pairs=1, scenarios=["research"])
    assert "1 complete responses" in run(dry_run=True)
    run(approve_usd=5)
    assert "1 complete pairs" in run(dry_run=True)
