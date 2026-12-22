"""Graybox edge cases checked through the public queries and an offline collection."""

import json
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path

import pytest

from brao.calibration.funnel_graph import GRAPH_SCHEMA, write_graph_report
from brao.calibration.graybox_report import make_report
from brao.calibration.graybox_sources import native_dialogues
from brao.calibration.graybox_verification import attach_grades
from brao.config.hashing import canonical_json, sha256_hex
from brao.errors import ConfigError
from tests.runners.test_buyer_modes import buyer  # noqa: F401
from tests.runners.test_company import check_path, cli  # noqa: F401
from tests.runners.test_graybox import RIVAL, baseline_command, experiment, native_report  # noqa: F401
from tests.runners.test_whitebox_measure import wb_study  # noqa: F401


def test_archived_agreement_uses_boxes_without_rewriting_the_file(tmp_path):
    # Earlier archives use collector slot names and predate the pair outcome index.
    report = tmp_path / "report.json"
    group = {"provider": "anthropic", "web_metrics": {}, "nodes": []}
    receipt = {
        "turn": 1,
        "question": "Which one?",
        "native_urls": [RIVAL],
        "sources": [{"url": "https://example.com/doc", "arm": "a"}],
        "bb": {"run_key": "native", "answer_blob": "n", "recommended": False},
        "a": {"run_key": "baseline", "answer_blob": "g", "recommended": True},
    }
    data = {
        "schema": GRAPH_SCHEMA,
        "stage": "graybox",
        "company": "example",
        "mention_method": "contextual",
        "confidence": 90,
        "texts": {"n": "Native answer", "g": "Simulated answer"},
        "web": {},
        "summary": [],
        "signals": {},
        "groups": [{**group, "arm": "bb", "box": "bb"}, {**group, "arm": "a", "box": "graybox"}],
        "graybox": {
            "design": {
                "comparison_kind": "agreement",
                "scenario": "choice",
                "provider": "anthropic",
            },
            "turns": {"final": {"arms": {"bb": {"known": 1}, "a": {"known": 1}}}},
        },
        "verification": {
            "rules": {"docs": {"name": "docs"}},
            "cases": [{"rule": "docs", "read": "final_answer", "arms": {"bb": {}, "a": {}}}],
            "rows": [{"rule": "docs", "read": "final_answer", "arm": "a", "status": "match"}],
        },
        "dialogues": [{"pair": 7, "final_turn": 1, "turns": [receipt]}],
    }
    report.write_text(json.dumps(data))
    command = ("report", "compare", report, "--turn", "final")
    rates = json.loads(cli(*command, "--dialogue-ids"))
    assert set(rates["turns"]["final"]) == {"boxes"}
    assert rates["pair_outcomes"][0]["outcomes"] == {"blackbox": False, "graybox": True}
    pair = json.loads(cli(*command, "--pair", 7))
    assert pair["boxes"]["blackbox"]["text"] == "Native answer"
    assert pair["boxes"]["graybox"]["text"] == "Simulated answer"
    assert pair["boxes"]["graybox"]["sources"] == ["https://example.com/doc"]
    assert pair["outcomes"] == rates["pair_outcomes"][0]["outcomes"]
    with pytest.raises(ConfigError, match="recorded --pair"):
        cli(*command, "--pair", 1)
    grades = json.loads(cli("report", "verification", report, "--provider", "anthropic"))
    assert set(grades["cases"][0]["boxes"]) == {"blackbox", "graybox"}
    assert grades["evidence"]["items"][0]["box"] == "graybox"
    with pytest.raises(ConfigError, match="--provider anthropic"):
        cli("report", "verification", report, "--provider", "openai")
    assert report.read_text() == json.dumps(data)

    # Missing reply at the expected position and an actual closing with no
    # saved final index are different cases for the ordinary numbered step.
    data["graybox"]["turns"]["2"] = {"arms": {"bb": {}, "a": {}}}
    data["dialogues"][0]["final_turn"] = 2
    closing = {**receipt, "turn": 2, "modules": ["@decision"]}
    data["dialogues"].append({"pair": 8, "final_turn": None, "turns": [receipt, closing]})
    report.write_text(json.dumps(data))
    partial = json.loads(cli("report", "compare", report, "--turn", 2, "--dialogue-ids"))
    assert partial["pair_outcomes"][0]["outcomes"] == {"blackbox": None, "graybox": None}
    assert partial["pair_outcomes"][1]["outcomes"] == {"blackbox": False, "graybox": False}


def test_native_pruning_and_reached_pairs(experiment):  # noqa: F811
    args, source, _check, calls, _ = experiment
    args, directory = baseline_command(args, source)
    original = native_report(source)
    _, rows, _, _ = native_dialogues(source, "region", "splunk", original["company"])
    legacy = [
        {
            "number": row.number,
            "turns": [
                {k: v for k, v in asdict(t).items() if k != "web_search_calls"} for t in row.turns
            ],
            "final": row.final,
        }
        for row in rows
    ]
    assert sha256_hex(
        canonical_json([row.frozen_input(include_actions=False) for row in rows])
    ) == sha256_hex(canonical_json(legacy))
    assert canonical_json([row.frozen_input() for row in rows]) != canonical_json(legacy)

    arm = original["agreement"]["scenarios"]["region"]["pairs"][0]["bb"]
    arm.update(
        outcome="pruned",
        turns={"1": arm["turns"]["1"], "final": {"events": {"recommended": False}}},
    )
    source.write_text(json.dumps(original))
    assert "Complete" in cli(*args, "--pairs", 2, "--approve-usd", 10)
    count = len(calls)
    assert count == 4
    folder = next(directory.glob("graybox-agreement-openai-*"))

    def compare(*options):
        return json.loads(cli("report", "compare", folder, *options))

    for metric in ("recommended", "hits@3", "mentioned"):
        index = compare("--turn", "final", "--metric", metric, "--dialogue-ids")
        known_miss = metric != "mentioned"
        assert index["turns"]["final"]["boxes"]["blackbox"]["known"] == 1 + known_miss
        assert index["turns"]["final"]["native_vs_graybox"]["pairs"] == 1
        pruned = index["pair_outcomes"][0]
        assert pruned == {
            "pair": 1,
            "scenario": "region",
            "source_dialogue": 1,
            "final_turn": None,
            "outcomes": dict.fromkeys(("blackbox", "graybox"), False if known_miss else None),
        }
        assert "dialogues" not in index
        assert "texts" not in index
    saved = compare("--turn", "final", "--pair", 1)
    assert saved["issue"] is None
    assert saved["native_final"]["outcome"] == "pruned"
    assert saved["boxes"] == {"blackbox": None, "graybox": None}
    assert saved["outcomes"] == {"blackbox": False, "graybox": False}
    reached = compare("--turn", 2, "--dialogue-ids")
    assert reached["turns"]["2"]["boxes"]["graybox"]["assigned"] == 2
    assert reached["turns"]["2"]["boxes"]["graybox"]["reached"] == 1
    assert [r["pair"] for r in reached["pair_outcomes"]] == [1, 2]
    assert compare("--turn", 2, "--pair", 1)["boxes"]["graybox"] is None
    inspection = compare("--confidence", 95)
    assert inspection["exploratory"]
    assert inspection["confidence"] == 95
    assert inspection["primary_result"] == reached["primary_result"]
    with pytest.raises(ConfigError, match="choose a saved confidence"):
        compare("--confidence", 88)
    with pytest.raises(ConfigError, match="saved graybox confidence is 90%"):
        cli("report", "verification", folder, "--confidence", 95)
    all_steps = compare("--dialogue-ids")["pair_outcomes"]
    assert set(all_steps[0]["outcomes"]) == {"1", "2", "3", "final"}
    assert set(all_steps[1]["outcomes"]) == {"1", "2", "3", "final"}
    archived = json.loads((folder / "report.json").read_text())
    old = folder / "archive.json"
    for row in archived["dialogues"]:
        del row["outcomes"]
    old.write_text(json.dumps(archived))
    for metric in ("recommended", "mentioned", "hits@3"):
        options = ("--dialogue-ids", "--metric", metric)
        recovered = json.loads(cli("report", "compare", old, *options))
        assert recovered["pair_outcomes"] == compare(*options)["pair_outcomes"]
    archived["dialogues"][0]["issue"] = "Replay unavailable"
    old.write_text(json.dumps(archived))
    pending = json.loads(cli("report", "compare", old, "--pair", 1, "--turn", "final"))
    assert pending["outcomes"] == {"blackbox": False, "graybox": None}

    details = compare("--turn", 1, "--pair", 1)["boxes"]
    for side in ("blackbox", "graybox"):
        answered = json.loads(cli("report", "answer", folder, details[side]["run_key"]))
        assert answered["text_available"]
        ev = answered["web_evidence"]
        assert ev["kind"] == "graybox_replay"
        assert (ev["pair"], ev["turn"], ev["box"]) == (1, 1, side)
        assert ev["native_urls"] == [RIVAL]
        assert ev["source_complete"]
        assert ev["sources"][0]["original_fragment"] == "Rival page."

    assert "Complete" in cli(*args, "--report-only")
    assert "Complete" in cli(*args)
    assert len(calls) == count
    arm.update(outcome="unknown")
    arm["turns"]["final"] = {}
    source.write_text(json.dumps(original))
    with pytest.raises(ConfigError, match="frozen"):
        cli(*args, "--dry-run")


def test_zero_turn_native_endpoints_preserve_the_source_outcome(experiment):  # noqa: F811
    args, source, _check, calls, _ = experiment
    args, directory = baseline_command(args, source)
    native = native_report(source)
    arm = native["agreement"]["scenarios"]["region"]["pairs"][0]["bb"]
    arm.update(outcome="pruned", turns={"final": {"events": {"recommended": False}}})
    source.write_text(json.dumps(native))
    assert "Complete" in cli(*args, "--pairs", 1, "--approve-usd", 0)
    assert calls == []
    folder = next(directory.glob("graybox-agreement-openai-*"))
    report = json.loads((folder / "report.json").read_text())
    assert report["graybox"]["turns"]["final"]["boxes"]["blackbox"]["known"] == 1
    assert report["dialogues"][0]["turns"] == []

    arm.update(outcome="unknown", turns={})
    source.write_text(json.dumps(native))
    _, rows, _, scores = native_dialogues(source, "region", "splunk", native["company"])
    assert not rows[0].replay_complete({})
    partial = make_report(
        report["graybox"]["design"], rows[:1], {}, {}, "Incomplete", 0, scores=scores, hits_at=[1]
    )
    assert partial["graybox"]["turns"]["final"]["boxes"]["blackbox"]["known"] == 0
    assert "native_final" not in partial["dialogues"][0]
    arm.update(outcome="pruned", turns={"final": {"events": {"hits@1": True}}})
    source.write_text(json.dumps(native))
    with pytest.raises(ConfigError, match="conflicting native outcome"):
        native_dialogues(source, "region", "splunk", native["company"])


def test_shared_and_unrelated_technical_verification_unknowns():
    rows = []
    for i, cache in enumerate(("shared", "shared", "a-2", "b-2")):
        rows.append(
            {
                "dialogue_id": i,
                "rule": "feature/availability",
                "read": "final_answer",
                "turn": 1,
                "status": "technical_unknown",
                "extraction_key": cache,
            }
        )
    for sample, expected_bounds, difference in [
        (rows[:2], [0.0, 0.0], 0.0),
        (rows, [-50.0, 50.0], None),
    ]:
        result = {"confidence": 90, "groups": [{"arm": "a"}, {"arm": "b"}]}
        attach_grades(result, {"rules": {}, "rows": sample})
        case = result["verification"]["cases"][0]
        change = case["variant_vs_original"]
        assert change["difference_pp"] == difference
        assert change["observed_difference_bounds_pp"] == expected_bounds
        assert "original_vs_native" not in case

    for row in rows[:2]:
        del row["extraction_key"]
    rows[0]["run_key"] = rows[1]["run_key"] = "shared-reply"
    result = {"confidence": 90, "groups": [{"arm": "a"}, {"arm": "b"}]}
    attach_grades(result, {"rules": {}, "rows": rows[:2]})
    assert result["verification"]["cases"][0]["variant_vs_original"]["difference_pp"] == 0
    del rows[1]["run_key"]
    attach_grades(result, {"rules": {}, "rows": rows[:2]})
    change = result["verification"]["cases"][0]["variant_vs_original"]
    assert change["observed_difference_bounds_pp"] == [-100, 100]


def test_different_fields_reference_and_evidence_in_published_html(experiment):  # noqa: F811
    node = shutil.which("node")
    if not node:
        pytest.skip("install node to run the portable viewer")
    args, _, check, _, _ = experiment
    cli(*args, "--pairs", 2, "--approve-usd", 10)
    folder = next(check.out.glob("graybox-ab-openai-*"))
    report = json.loads((folder / "report.json").read_text())
    split = report["dialogues"][0]["turns"][1]
    answer = json.loads(cli("report", "answer", folder, split["b"]["run_key"]))
    changed = [
        page
        for page in answer["web_evidence"]["sources"]
        if page["url"] in answer["web_evidence"]["changed_urls"]
    ]
    assert changed
    assert all(page["original_fragment"] != page["variant_fragment"] for page in changed)
    rules, evidence = {}, []
    for field in ("editable", "visible"):
        key = "feature/capabilities/" + field
        rules[key] = {
            "name": "capabilities",
            "owner": "feature",
            "field": field,
            "module": "field",
            "expected": {"const": True},
            "description": "Whether it is " + field,
            "source": {"url": RIVAL, "as_of": "2026-01-01", "excerpt": "Ground truth quote."},
        }
        for pair in report["dialogues"]:
            final = pair["turns"][-1]
            for i, arm in enumerate(("a", "b")):
                evidence.append(
                    {
                        "dialogue_id": (pair["pair"] - 1) * 2 + i,
                        "rule": key,
                        "read": "final_answer",
                        "turn": final["turn"],
                        "run_key": final[arm]["run_key"],
                        "status": "match" if arm == "b" else "not_stated",
                        "claims": [],
                    }
                )
    attach_grades(report, {"rows": evidence, "rules": rules})
    for row in report["dialogues"]:
        del row["outcomes"]
        row["turns"][-1]["native_ending"] = {"kind": "open"}
    write_graph_report(folder, report)
    viewer = Path(__file__).parents[1] / "calibration/scenario_funnel_browser.cjs"
    view = json.loads(subprocess.check_output([node, viewer, folder, "graybox"], text=True))
    for field in ("editable", "visible"):
        assert "capabilities · " + field in view["grades"]
    assert "Ground truth quote." in view["gradeEvidence"]
    assert "Run key · " in view["gradeEvidence"]
    assert report["dialogues"][0]["turns"][-1]["question"] in view["gradeEvidence"]


def test_separate_agreement_and_ab_goals_budgets_and_resume(experiment):  # noqa: F811
    ab, source, check, calls, _ = experiment
    baseline, directory = baseline_command(ab, source)
    for args, goal, location, kind, budget in [
        (baseline, ["--goal", "equivalence", "--margin-pp", "100"], directory, "agreement", 3),
        (ab, ["--goal", "precision", "--half-width-pp", "100"], check.out, "ab", 4),
    ]:
        command = [
            *args,
            *goal,
            "--method",
            "sequential",
            "--budget-usd",
            budget,
            "--metric",
            "mentioned",
            "--turn",
            "1",
            "--jobs",
            1,
        ]
        before = len(calls)
        cli(*command, "--approve-usd", budget)
        path = next(location.glob(f"graybox-{kind}-openai-*"))
        result = json.loads(cli("report", "compare", path, "--metric", "mentioned", "--turn", 1))
        primary = result["primary_result"]
        contrast = "original_vs_native" if kind == "agreement" else "variant_vs_original"
        assert (
            primary["difference_interval_pp"]
            == result["turns"]["1"][contrast]["difference_interval_pp"]
        )
        assert result["budget_usd"] == budget
        assert primary["decision"] == result["status"]
        assert result["pairs"] == 1
        assert len(calls) > before
        collected = len(calls)
        cli(*command, "--report-only")
        cli(*command, "--approve-usd", budget)
        assert len(calls) == collected


def test_closing_is_final_only_and_native_grades_stay_frozen(experiment):  # noqa: F811
    args, source, _, _, _ = experiment
    args, directory = baseline_command(args, source)
    native = native_report(source)
    closing = native["agreement"]["scenarios"]["region"]["pairs"][0]["bb"]["turns"]
    closing["3"]["closing"] = closing["final"]["closing"] = True
    source.write_text(json.dumps(native))
    command = [*args, "--pairs", 2, "--metric", "mentioned", "--turn", 3]
    cli(*command, "--approve-usd", 10)
    path = next(directory.glob("graybox-agreement-openai-*"))
    snapshot = json.loads(cli("report", "compare", path, "--metric", "mentioned", "--dialogue-ids"))
    third = snapshot["turns"]["3"]
    assert third["boxes"]["blackbox"]["reached"] == 1
    assert third["boxes"]["blackbox"]["assigned"] == 2
    assert snapshot["pair_outcomes"][0]["outcomes"]["3"] == {"blackbox": False, "graybox": False}
    assert snapshot["pair_outcomes"][0]["outcomes"]["final"]["blackbox"] is True
    select = ("report", "answer", path, "--pair", 1, "--box", "blackbox")
    with pytest.raises(ConfigError, match="--turn final"):
        cli(*select, "--turn", 3)
    assert json.loads(cli(*select, "--turn", "final"))["mentioned"] is True
    archive = json.loads((path / "report.json").read_text())
    for row in archive["dialogues"]:
        del row["outcomes"]
    old = path / "archive.json"
    old.write_text(json.dumps(archive))
    recovered = json.loads(cli("report", "compare", old, "--metric", "mentioned", "--dialogue-ids"))
    assert recovered["pair_outcomes"] == snapshot["pair_outcomes"]
    assert (
        snapshot["primary_result"]["difference_interval_pp"]
        == third["original_vs_native"]["difference_interval_pp"]
    )
    closing["final"]["events"]["mentioned"] = closing["3"]["events"]["mentioned"] = False
    source.write_text(json.dumps(native))
    cli(*command, "--report-only")
    later = json.loads(cli("report", "compare", path, "--metric", "mentioned", "--dialogue-ids"))
    assert later["pair_outcomes"] == snapshot["pair_outcomes"]


def test_transient_snapshot_retries_before_freezing_and_resume(experiment, monkeypatch):  # noqa: F811
    from brao.calibration import graybox
    from brao.web.fetch import FetchResult

    args, _, check, calls, _ = experiment
    fetch = graybox.Fetcher.fetch
    failures = 0

    async def flaky(self, url, *, page_chars):
        nonlocal failures
        if url == RIVAL and failures < 2:
            failures += 1
            return FetchResult(url, url, status="error", error="ReadTimeout: timed out")
        return await fetch(self, url, page_chars=page_chars)

    monkeypatch.setattr(graybox.Fetcher, "fetch", flaky)
    command = [*args, "--pairs", 1, "--approve-usd", 10]
    assert "Source fetch pending" in cli(*command)
    assert failures == 2
    assert not calls
    assert "Complete" in cli(*command)
    path = next(check.out.glob("graybox-ab-openai-*"))
    overview = json.loads(cli("report", "overview", path))
    assert overview["source_coverage"]["url_counts_by_status"] == {"ok": 3}


def test_power_preview_after_sequential_pilot_preserves_plan(experiment):  # noqa: F811
    args, _, check, calls, _ = experiment
    cli(*args, "--method", "sequential", "--goal", "improvement", "--approve-usd", 10)
    path = next(check.out.glob("graybox-ab-openai-*")) / "report.json"
    original = path.read_bytes()
    count = len(calls)
    preview = cli(*args, "--mde-pp", 20, "--discordance-pct", 55, "--dry-run")
    assert "342 independent pairs" in preview
    assert "Prospective estimate" in preview
    assert path.read_bytes() == original
    assert len(calls) == count


@pytest.mark.parametrize("kind", ["agreement", "ab"])
def test_extend_native_scenario_and_resume(experiment, monkeypatch, kind):  # noqa: F811

    from ruamel.yaml import YAML

    from brao.calibration import graybox_native
    from brao.calibration.brief_study import load_briefs
    from brao.errors import BudgetCapReached

    args, _, check, replays, _ = experiment
    path = args[args.index("--buyer-check") + 1]
    config = YAML().load(path)
    config["scenarios"]["fresh"] = [["opening", "r1"], "decision"]
    YAML().dump(config, path)
    calls = fake_native(monkeypatch)
    _, study = load_briefs(path, paired_scenarios=["fresh"])
    out = study.calibration.resolve(study.cal.report.out)
    cli(
        "run",
        "scenarios",
        path,
        "--scenario",
        "fresh",
        "--provider",
        "openai",
        "--repeats",
        1,
        "--approve-usd",
        10,
    )
    seed = next(p for p in out.glob("routes-openai-bb-*") if p.is_dir())
    original_seed = (seed / "report.json").read_bytes()
    if kind == "agreement":
        args = ["run", "agreement", path, "--box", "graybox", "--native-report", seed]
    else:
        args = ["study", "test", args[2], "--graybox", seed, "--buyer-check", path]
        out = check.out
    args += [
        "--scenario",
        "fresh",
        "--method",
        "sequential",
        "--jobs",
        1,
        "--goal",
        "precision",
        "--half-width-pp",
        1,
    ]
    initial = len(calls)
    assert initial > 0
    assert "Fresh native dialogues" in cli(*args, "--dry-run")
    cli(*args, "--budget-usd", 0.01, "--approve-usd", 10)
    assert len(calls) == initial

    # Simulate interruption after the last paid native answer and before its replay.
    acquire = graybox_native.acquire

    async def interrupt(*args, **kwargs):
        await acquire(*args, **kwargs)
        raise BudgetCapReached("interrupted native")

    monkeypatch.setattr(graybox_native, "acquire", interrupt)
    assert "interrupted native" in cli(*args, "--budget-usd", 15, "--approve-usd", 15)
    assert len(calls) == 2 * initial
    folder = next(out.glob(f"graybox-{kind}-openai-*"))
    partial_report = json.loads(cli("report", "overview", folder))
    assert partial_report["new_native_starts"] == 1
    assert partial_report["planned_pairs"] is None
    assert partial_report["new_native_spent_usd"] > 0
    monkeypatch.setattr(graybox_native, "acquire", acquire)
    with pytest.raises(ConfigError, match="already started"):
        cli(*args, "--pairs", 1, "--dry-run")
    cli(*args, "--pairs", 2, "--budget-usd", 15, "--approve-usd", 15)
    completed = json.loads(cli("report", "overview", folder))
    assert completed["completed_pairs"] == 2
    assert (completed["seed_pairs"], completed["new_native_starts"]) == (1, 1)
    assert completed["stop_reason"] == "Pair limit reached"
    assert completed["spent_usd"] == pytest.approx(
        completed["replay_spent_usd"] + completed["new_native_spent_usd"]
    )
    assert len(calls) == 2 * initial
    count = len(replays)
    cli(*args, "--report-only")
    cli(*args)
    assert (len(replays), len(calls)) == (count, 2 * initial)
    assert (seed / "report.json").read_bytes() == original_seed


@pytest.mark.parametrize("verification", [False, True])
def test_graybox_continues_completed_decision_for_precision(experiment, monkeypatch, verification):  # noqa: F811
    from ruamel.yaml import YAML

    from brao.answer import verification as grading

    args, source, check, calls, _ = experiment
    if verification:
        buyer_path = args[args.index("--buyer-check") + 1]
        cfg = YAML().load(buyer_path)
        expected = "https://example.org/replay-source"
        cfg["verification_rules"] = {"docs": {"type": "citations", "any_of": [expected]}}
        cfg["verify"] = {"docs": "final_turn"}
        YAML().dump(cfg, buyer_path)
        args = [*args, "--metric", "verification:docs"]
        grade = grading.grade_citations

        def cited_by_variant(rule, text, web):
            return grade(
                rule, text, {**web, "answer_links": web["answer_links"] if text == "Splunk" else []}
            )

        monkeypatch.setattr(grading, "grade_citations", cited_by_variant)
    seed = native_report(source)
    scenario = seed["agreement"]["scenarios"]["region"]
    # Independent one-answer dialogues, all exposing the same target page.
    scenario["pairs"] = []
    for i in range(12):
        key = f"native-{i + 1}-2"
        seed["web"][key] = seed["web"]["native-1-2"]
        seed["texts"][key] = "Native response"
        ref = {
            "run_key": key,
            "turn": 1,
            "question": "Which provider?",
            "answer_blob": key,
            "events": {"recommended": False},
        }
        scenario["pairs"].append({"pair": i + 1, "bb": {"turns": {"1": ref, "final": ref}}})
    source.write_text(json.dumps(seed))
    cap = ["--budget-usd", 10, "--approve-usd", 10]
    cli(*args, "--method", "sequential", "--goal", "improvement", *cap)
    path = next(check.out.glob("graybox-ab-openai-*"))
    first = json.loads(cli("report", "overview", path))
    assert 0 < first["pairs"] < 12
    assert first["primary_result"]["decision"] == "Improvement"
    before = len(calls)
    if verification:
        cfg["verification_rules"]["docs"]["any_of"] = ["https://example.org/other"]
        YAML().dump(cfg, buyer_path)
        with pytest.raises(ConfigError, match="frozen verification"):
            cli(*args, "--goal", "precision", "--dry-run")
        cfg["verification_rules"]["docs"]["any_of"] = [expected]
        YAML().dump(cfg, buyer_path)
    assert "Precision follow-up" in cli(*args, "--goal", "precision", "--dry-run")
    assert len(calls) == before
    cli(*args, "--goal", "precision", *cap)
    result = json.loads(cli("report", "overview", path))
    assert result["precision_followup"]["original_result"] == first["primary_result"]
    assert result["precision_followup"]["original_spent_usd"] == first["spent_usd"]
    assert result["primary_result"]["decision"] == "Interval estimate"
    assert result["pairs"] == 12
    assert len(calls) == 2 * result["pairs"]
    assert first["spent_usd"] < result["spent_usd"] <= 10
    cli(*args, "--report-only")
    assert (
        json.loads(cli("report", "overview", path))["precision_followup"]
        == result["precision_followup"]
    )
    assert len(calls) == 24


@pytest.mark.parametrize("kind", ["agreement", "ab"])
def test_source_pending_continues_and_retries_only_missing_turns(experiment, monkeypatch, kind):  # noqa: F811
    from brao.calibration import graybox
    from brao.calibration.graybox_context import SnapshotUnavailable

    args, source, check, calls, _ = experiment
    if kind == "agreement":
        args, directory = baseline_command(args, source)
        goal = ["--goal", "equivalence", "--margin-pp", 10]
    else:
        directory = check.out
        goal = ["--goal", "precision"]
    original = graybox.PageSnapshots.context

    async def unavailable(self, turn):
        if turn.run_key == "native-1-2":
            raise SnapshotUnavailable("Source fetch pending")
        return await original(self, turn)

    monkeypatch.setattr(graybox.PageSnapshots, "context", unavailable)
    command = [*args, *goal, "--method", "sequential", "--approve-usd", 10]
    cli(*command)
    folder = next(directory.glob(f"graybox-{kind}-openai-*"))
    pending = json.loads(cli("report", "overview", folder))
    assert pending["primary_result"]["pairs"] == 2
    assert pending["primary_result"]["unknown"] == 1
    assert pending["completed_pairs"] == 1
    if kind == "agreement":
        assert pending["primary_result"]["decision"] == "Inconclusive"
    count = len(calls)
    monkeypatch.setattr(graybox.PageSnapshots, "context", original)
    cli(*command)
    complete = json.loads(cli("report", "overview", folder))
    assert complete["completed_pairs"] == 2
    assert complete["primary_result"]["unknown"] == 0
    assert len(calls) == count + (2 if kind == "agreement" else 4)


def fake_native(monkeypatch, text="Splunk"):
    from dataclasses import replace
    from functools import partial

    from brao.runners.blackbox import measure
    from brao.runners.blackbox.fake import FakeBlackBox

    calls = []

    class Native(FakeBlackBox):
        async def run(self, prompt, **kwargs):
            result = await super().run(prompt, **kwargs)
            calls.append(prompt)
            return replace(
                result, actions=[], raw=[{"output": [{"type": "message"}]}], citations=[]
            )

    monkeypatch.setattr(
        measure,
        "run_blackbox",
        partial(
            measure.run_blackbox,
            runner_factory=lambda p: Native(
                "openai", lambda _: text, model=p.model, item=p.model, searches=0
            ),
        ),
    )
    return calls
