"""The offline scenario reader and the standalone HTML use the same starts and evidence."""

import json
import shutil
import subprocess
from itertools import product
from pathlib import Path

import pytest

from brao.calibration.scenario_funnel import SCHEMA, ScenarioFunnel, write_scenario_report
from brao.errors import ConfigError
from tests.runners.test_company import cli


def sample(survey=False, confidence=99.0):
    rows = []
    texts = {}
    web = {}
    for i, (assigned, closing, outcome) in enumerate(
        [
            ("a", "open", True),
            ("a", "stop", None),
            ("a", "stop", False),
            ("b", "open", None),
            ("b", "named", True),
            ("b", "unknown", None),
        ]
    ):
        turns = []
        topics = ["item", "@decision"] if closing in ("open", "named") else ["item"]
        for j, topic in enumerate(topics, 1):
            key = f"reply-{i}-{j}"
            hit = outcome if j == len(topics) else closing == "named"
            turns.append(
                {
                    "topic": topic,
                    "modules": ["rival" if closing == "named" else "decision"]
                    if topic == "@decision"
                    else [topic],
                    "prompt": topic,
                    "run_key": key,
                    "answer_blob": key,
                    "recommended": hit,
                    "mentioned": hit,
                    "rank": 1 if hit else None,
                    "first_mention": hit,
                    "company_named_by_buyer": closing == "named" and j == 2,
                }
            )
            texts[key] = "A saved reply."
            web[key] = {"signals": {"requested": None}}
        ending = (
            {"kind": closing, "part": "rival" if assigned == "b" else "decision"}
            if closing in ("open", "named")
            else None
        )
        rows.append(
            {
                "id": i,
                "scenario": "survey" if survey else assigned,
                "turns": turns,
                "routing": [],
                "actual_path": ["item"],
                "ending": ending,
                "outcome_turn": len(turns) if closing != "unknown" else None,
                "end_reason": {
                    "stop": "survey_stop" if survey else "no_suitable_continuation",
                    "unknown": "pending",
                }.get(closing, "closing_answer"),
            }
        )
    survey_input = {
        "version": 1,
        "study": "example",
        "paths": [
            {"topics": ["item"], "ending": ending, "count": 2}
            for ending in ("decision", "stop", "rival")
        ],
    }
    return {
        "schema": SCHEMA,
        "study": "example",
        "stage": "routes-example",
        "company": "Seller",
        "model": "offline",
        "spent_usd": 0,
        "complete": 4,
        "admitted": len(rows),
        "rows": rows,
        "texts": texts,
        "web": web,
        "design": {
            "provider": "openai",
            "harness": "bb",
            "buyer_mode": "adaptive",
            "confidence": confidence,
            "brief": "buyer",
            "buyer_brief": "Which option?",
            "decision": "Which option?",
            "opening": "I need a tool.",
            "labels": {},
            "questions": {"item": "Item?"},
            "survey": survey_input if survey else None,
            "scenario_ids": ["survey"] if survey else ["a", "b"],
            "priorities": {} if survey else {"a": ["item"], "b": ["item"]},
            "scenario_endings": {} if survey else {"a": "decision", "b": "rival"},
            "closing_parts": {
                "rival": {
                    "competitor": None,
                    "question": "Compare {options}.",
                    "fallback_module": "decision",
                    "rule": {
                        "conditions": {
                            "company": "mentioned",
                            "alternatives": {"min": 1, "status": "mentioned"},
                        },
                        "fallback": "decision",
                        "question": "Compare {options}.",
                    },
                }
            },
        },
    }


def query(command, source, *args):
    return json.loads(cli("report", command, source, *args))


def test_single_answer_uses_the_actual_scenario_reply_and_saved_cutoffs(tmp_path):
    data = sample()
    data["hits_at"] = [1, 2, 5]
    data["rows"][0]["turns"][1].update(rank=None, rank_bounds=[2, 3])
    data["web"]["reply-0-2"].update(
        sources=[{"url": "https://example.org/a"}],
        actions=[
            {"kind": "open_page", "url": "https://example.org/a"},
            {"kind": "find_in_page", "url": "https://example.org/b"},
        ],
    )
    (tmp_path / "report.json").write_text(json.dumps(data))
    result = query("answer", tmp_path, "--dialogue", 0)
    assert result["scenario"] == "a"
    assert result["dialogue"] == 0
    assert result["turn"] == 2
    assert result["final"]
    assert result["question"] == "@decision"
    assert result["modules"] == ["decision"]
    assert result["text"] == query("answer", tmp_path, result["run_key"])["text"]
    assert result["sources"] == ["https://example.org/a", "https://example.org/b"]
    assert result["rank"] is None
    assert result["rank_bounds"] == [2, 3]
    assert result["hits@1"] is False
    assert result["hits@2"] is None
    assert result["hits@5"] is True
    assert not {"hits@3", "arm", "box", "pair", "texts", "dialogues"}.intersection(result)
    first = query("answer", tmp_path, "--dialogue", 0, "--turn", 1)
    assert not first["final"]
    assert first["recommended"] is False
    stopped = query("answer", tmp_path, "--dialogue", 2, "--turn", "final")
    assert stopped["turn"] == 1
    assert stopped["final"]
    assert not query("answer", tmp_path, "--dialogue", 5, "--turn", 1)["final"]


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ([], "run key"),
        (["reply-0-2", "--turn", "final"], "run key alone"),
        (["--dialogue", 0, "--pair", 2], "run key"),
        (["--dialogue", 5], "no saved reply"),
        (["--dialogue", 2, "--turn", 2], "no saved reply"),
        (["--dialogue", 0, "--turn", 0], "positive"),
        (["--dialogue", 0, "--arm", "b"], "require --pair"),
        (["--dialogue", 0, "--box", "blackbox"], "require --pair"),
        (["--dialogue", 90], "recorded --dialogue"),
        (["--pair", 1, "--arm", "a"], "requires a graybox"),
    ],
)
def test_single_answer_rejects_missing_or_mixed_selections(tmp_path, args, message):
    source = tmp_path / "report.json"
    source.write_text(json.dumps(sample()))
    with pytest.raises(ConfigError, match=message):
        query("answer", source, *args)


def test_module_comparison_matches_actual_merged_questions_and_fallbacks(tmp_path):
    data = sample()
    for row in data["rows"]:
        item = row["turns"][0]
        if row["scenario"] == "a":
            item["modules"] = ["opening", "item"]
            item["prompt"] = "Start. Item?"
        else:
            row["turns"].insert(
                0, {**item, "topic": "opening", "modules": ["opening"], "prompt": "Start."}
            )
    data["design"]["priorities"]["b"] = ["opening", "item"]
    data["design"]["questions"]["opening"] = "Start."
    source = tmp_path / "scenarios.json"
    source.write_text(json.dumps(data))
    result = query("compare", source, "--module", "item", "--dialogue-ids")
    pair = result["turns"][0]
    assert result["status"] == "exploratory"
    assert (pair["a"]["turn"], pair["b"]["turn"]) == (1, 2)
    assert pair["a"]["buyer_questions"] == ["Start. Item?"]
    assert pair["b"]["starts"] == 3
    assert pair["a"]["dialogue_ids"] == [0, 1, 2]
    assert pair["b"]["dialogue_ids"] == [3, 4, 5]
    assert pair["difference_pp"]["interval"] is None
    fallback = query("compare", source, "--module", "decision", "--a", "scenario:b")
    assert fallback["turns"][0]["a"]["starts"] == 1
    assert fallback["turns"][0]["a"]["selected_starts"] == 3
    filtered = query(
        "replies",
        source,
        "--where",
        "turn=1,question=opening",
        "--where",
        "turn=2,question=item",
        "--turn",
        "final",
    )
    assert filtered["total"] == 3
    assert filtered["summary"]["unknown"] == 2
    assert query("replies", source, "--where", "question=decision")["total"] == 2
    assert query("replies", source, "--where", "turn=final,recommended=unknown")["total"] == 3
    assert (
        query("replies", source, "--where", "turn=3,question=item")["summary"]["rate_pct"] is None
    )
    with pytest.raises(ConfigError, match="unavailable metric"):
        query("replies", source, "--where", "turn=3,question=item", "--metric", "hits@2")


def test_where_failed_question_has_unknown_outcome(tmp_path):
    data = sample()
    row = data["rows"][-1]
    row["end_reason"] = "provider_failure"
    row["failed_turn"] = {"topic": "@decision", "modules": ["decision"], "prompt": "Decide?"}
    source = tmp_path / "scenario.json"
    source.write_text(json.dumps(data))
    result = query("replies", source, "--where", "turn=2,question=decision,recommended=unknown")
    assert {r["dialogue_id"] for r in result["items"]} == {3, 5}
    negatives = query("replies", source, "--where", "turn=2,recommended=false")
    assert negatives["total"] == 0


def test_repeated_verified_filters_match_the_same_reply_and_start_before_pagination(tmp_path):
    data = sample()
    starts = data["rows"]
    for i in (0, 3, 4):
        starts[i]["turns"][-1].update(recommended=False, rank=None)
    # Sharing a reply key between starts must not pool the grades of the two dialogues.
    starts[4]["turns"][-1]["run_key"] = starts[0]["turns"][-1]["run_key"]
    publish, delivery = "item/publish", "@study/delivery"
    records = []
    for i, turn, rule, read, status in (
        (0, 1, publish, "module_answer", "match"),
        (0, 2, publish, "final_answer", "not_stated"),
        (0, 2, delivery, "each_answer", "match"),
        (2, 1, publish, "module_answer", "match"),
        (2, 1, publish, "final_answer", "match"),
        (2, 1, delivery, "each_answer", "match"),
        (3, 2, publish, "final_answer", "match"),
        (3, 2, delivery, "each_answer", "match"),
        (4, 2, publish, "final_answer", "match"),
        (4, 2, delivery, "each_answer", "technical_unknown"),
        (5, None, publish, "final_answer", "technical_unknown"),
    ):
        records.append(
            {
                "dialogue_id": i,
                "rule": rule,
                "read": read,
                "status": status,
                "turn": turn,
                "run_key": starts[i]["turns"][turn - 1]["run_key"] if turn else None,
            }
        )
    data["verification"] = {
        "rules": {
            publish: {"name": "publish", "owner": "item"},
            delivery: {"name": "delivery", "owner": "@study"},
        },
        "rows": records,
    }
    source = tmp_path / "report.json"
    source.write_text(json.dumps(data))
    base = ["--outcome", "no", "--turn", "final"]
    both = ["--verified", "publish=match", "--verified", "@study/delivery=match"]
    original = query("replies", source, *base)
    assert original["total"] == 4
    assert "total_before_verified" not in original
    result = query("replies", source, *base, *both, "--limit", "1")
    assert (result["total"], result["total_before_verified"], result["next_offset"]) == (2, 4, 1)
    assert [r["dialogue_id"] for r in result["items"]] == [2]
    later = query("replies", source, *base, *both, "--limit", "1", "--offset", "1")
    assert later["items"][0]["reply"]["run_key"] == "reply-3-2"
    assert later["next_offset"] is None
    scoped = query(
        "replies",
        source,
        "--path",
        "scenario:b",
        "--question",
        "rival",
        *base,
        "--verified",
        "delivery=technical_unknown",
    )
    assert scoped["total"] == scoped["total_before_verified"] == 1
    assert scoped["items"][0]["dialogue_id"] == 4
    missing = query("replies", source, "--dialogue", "5", "--verified", "publish=technical_unknown")
    assert missing["total"] == 0
    assert missing["total_before_verified"] == 1
    numeric = query("replies", source, "--turn", "1", *both)
    assert [r["dialogue_id"] for r in numeric["items"]] == [2]


def test_verified_requires_report_checks_and_an_unambiguous_rule_and_grade(tmp_path):
    data = sample()
    source = tmp_path / "report.json"
    source.write_text(json.dumps(data))
    with pytest.raises(ConfigError, match="saved checks"):
        query("replies", source, "--verified", "quality=match")
    data["verification"] = {
        "rules": {
            "item/quality/editing": {"owner": "item", "name": "quality"},
            "item/quality/delivery": {"owner": "item", "name": "quality"},
        },
        "rows": [],
    }
    source.write_text(json.dumps(data))
    for value, error in [
        ("quality", "RULE=GRADE"),
        ("=match", "RULE=GRADE"),
        ("quality=typo", "unknown grade"),
        ("missing=match", "unknown verification rule"),
        ("item/quality=match", "ambiguous rule"),
    ]:
        with pytest.raises(ConfigError, match=error):
            query("replies", source, "--verified", value)
    assert query("replies", source, "--verified", "item/quality/editing=match")["total"] == 0


@pytest.mark.parametrize(("survey", "default"), [(False, "branches"), (True, "pairs")])
def test_scopes_filters_and_source_keys_follow_the_saved_starts(tmp_path, survey, default):
    source = tmp_path / "example_report.json"
    source.write_text(json.dumps(sample(survey=survey)))
    assert query("overview", source)["autodiscovery"]["default_scope"] == default
    screen = query("patterns", source, "--dialogue-ids", "--limit", "1")
    assert screen["scope"] == default
    assert screen["comparisons_screened"] == screen["total"] == (3 if survey else 1)
    for side in ("a", "b"):
        first = screen["items"][0]
        evidence = screen["evidence"][first["select_" + side]]
        assert first[side]["dialogue_ids"] == [r["dialogue_id"] for r in evidence]
        assert len(evidence) == first[side]["starts"]
        assert first[side]["hits"] == sum(r["outcome"] is True for r in evidence)
        assert first[side]["unknown"] == sum(r["outcome"] is None for r in evidence)
        for row in evidence:
            if row["run_key"] is not None:
                assert query("answer", source, row["run_key"])["dialogue_id"] == row["dialogue_id"]
    early = query("patterns", source, "--turn", "1", "--scope", "pairs", "--sort", "negative")
    assert early["group_formation"] == "after_complete_path"
    assert early["comparisons_screened"] == 3
    assert early["total"] < early["comparisons_screened"]
    filters = {
        "decision": [0, 3],
        "@stop" if survey else "@skipped": [1, 2],
        "rival": [4],
        "@unknown": [5],
    }
    for kind, ids in filters.items():
        closings = query("closing", source, "--kind", kind)
        replies = query("replies", source, "--turn", "final", "--question", kind)
        assert [r["dialogue_id"] for r in closings["items"]] == ids
        assert [r["dialogue_id"] for r in replies["items"]] == ids
    assert not query("replies", source, "--turn", "1", "--question", "named")["items"]


def test_closing_summary_uses_actual_modules_and_counts_all_assigned_starts(tmp_path):
    data = sample()
    # A recorded request is still a known closing when the provider never returned an answer.
    row = data["rows"][3]
    row["failed_turn"] = row["turns"].pop()
    row.update(end_reason="provider_failure", outcome_turn=None)
    source = tmp_path / "study_report.json"
    source.write_text(json.dumps(data))
    html = tmp_path / "study"
    write_scenario_report(html, data)
    args = ["--path", "scenario:b"]
    result = query("closing", source, *args)
    assert result == query("closing", html, *args)
    assert "items" not in result
    assert result["total"] == result["selection_starts"] == 3
    assert {
        (r["assigned_module"], r["asked_module"], r["status"], r["starts"], r["assigned_starts"])
        for r in result["summary"]
    } == {
        ("rival", "rival", "asked", 1, 3),
        ("rival", "decision", "asked", 1, 3),
        ("rival", None, "unknown", 1, 3),
    }
    subset = query("closing", source, *args, "--kind", "decision", "--limit", "1")
    assert subset["summary"][0]["share_pct"] == pytest.approx(100 / 3)
    assert subset["items"][0]["end_reason"] == "provider_failure"
    assert subset["items"][0]["asked_module"] == "decision"
    assert (
        query("closing", source, *args, "--details", "--offset", "1", "--limit", "1")["summary"]
        == result["summary"]
    )
    with pytest.raises(ConfigError, match="closing module or status"):
        query("closing", source, *args, "--kind", "made_up")


def test_shared_unknown_has_one_value_and_design_identity_is_separate():
    report = ScenarioFunnel(sample())
    keys = [
        "*",
        "scenario:a",
        "scenario:b",
        "path:item,@stop",
        "path:item,@decision",
        "node:*/item",
    ]
    values = {row["id"]: report.value(row, "final", "recommended") for row in report.rows}
    unknown = [key for key, value in values.items() if value is None]
    for a, b in product(keys, repeat=2):
        ids = [[row["id"] for row in report.select(key)] for key in (a, b)]
        possible = []
        for fill in product((False, True), repeat=len(unknown)):
            resolved = {**values, **dict(zip(unknown, fill, strict=True))}
            left, right = (sum(resolved[i] for i in side) / len(side) for side in ids)
            possible.append(100 * (left - right))
        compared = report.compare(a, b, "final", "recommended", 99)
        diff = compared["turns"][0]["difference_pp"]
        assert diff["observed"] == pytest.approx([min(possible), max(possible)])
        assert compared["overlap"]["shared_starts"] == len(set(ids[0]) & set(ids[1]))
        if a == b:
            assert diff["interval"] == [0, 0]
        elif set(ids[0]) == set(ids[1]):
            assert not compared["overlap"]["same_by_design"]
            assert diff["interval"][0] < 0 < diff["interval"][1]
    survey = ScenarioFunnel(sample(survey=True))
    for a, b in [
        ("*", "scenario:survey"),
        ("node:*/item", "node:scenario:survey/item"),
        ("path:item,@stop", "node:scenario:survey/item/@stop"),
    ]:
        compared = survey.compare(a, b, "final", "requested", 99)
        assert compared["overlap"]["same_by_design"]
        assert compared["turns"][0]["difference_pp"] == {"observed": [0, 0], "interval": [0, 0]}


def test_funnel_collapses_dedicated_closings_but_keeps_mixed_and_pending_product_turns():
    data = sample()
    report = ScenarioFunnel(data)
    a, b = "scenario:a", "scenario:b"
    initial = report.compare(a, b, "all", "recommended", 90)
    assert [r["turn"] for r in initial["turns"]] == ["1", "final"]
    # Chronological access still includes a closing reply, e.g. for Autodiscovery and receipts.
    explicit = report.compare(a, b, "2", "recommended", 90)["turns"][0]
    assert explicit["a"]["reached"] == explicit["display_a"]["closing_replies"] == 1
    data["design"]["priorities"]["b"].append("detail")
    data["design"]["questions"]["detail"] = "One more product question?"
    report = ScenarioFunnel(data)
    pending = report.compare(a, b, "all", "recommended", 90)["turns"][1]
    assert pending["turn"] == "2"
    assert pending["b"]["unknown"] >= 1
    assert pending["a"] is pending["difference_pp"] is None

    product = data["rows"][3]
    product["turns"][1]["topic"] = "detail"
    product["actual_path"].append("detail")
    product.update(ending=None, end_reason="scenario_stop")
    report = ScenarioFunnel(data)
    middle = report.compare(a, b, "all", "recommended", 90)["turns"][1]
    assert middle["display_a"] == {"visible": False, "closing_replies": 1}
    assert middle["display_b"] == {"visible": True, "closing_replies": 1}
    assert middle["b"]["reached"] == 2
    assert middle["next_a"] == {}
    assert middle["difference_pp"] is None


def test_exact_check_closing_options_threshold_receipts_and_browser_export(tmp_path):
    source = sample()
    a = source["rows"][0]
    other = {**a, "id": 6, "turns": []}
    for turn in a["turns"]:
        run_key = turn["run_key"].replace("reply-0-", "reply-6-")
        other["turns"].append({**turn, "run_key": run_key, "answer_blob": run_key})
        source["texts"][run_key] = source["texts"][turn["answer_blob"]]
    source["rows"].append(other)
    source["admitted"] += 1
    for row, options in [(a, ["Seller", "Other"]), (other, ["Other", "Seller"])]:
        row["ending"] = {"kind": "named", "part": "rival", "options": options}
        row["turns"][-1]["modules"] = ["rival"]
    key = "item/price"
    rule = {
        "module": "price",
        "owner": "item",
        "name": "price",
        "revision": "rev",
        "read": ["final_answer"],
        "expected": {"amount": "20", "currency": "USD", "period": "month"},
        "source": {"url": "https://example.test/price", "as_of": "2026-01-01"},
    }
    source["verification"] = {
        "rules": {key: rule},
        "rows": [
            {
                "dialogue_id": r["id"],
                "scenario": r["scenario"],
                "rule": key,
                "read": "final_answer",
                "status": "technical_unknown" if r["outcome_turn"] is None else "match",
                "turn": r["outcome_turn"],
                "run_key": r["turns"][-1]["run_key"],
            }
            for r in source["rows"]
        ],
    }
    file = tmp_path / "report"
    write_scenario_report(file, source)
    args = ["--view", "verifications", "--scope", "closings", "--rule", key, "--path", "scenario:a"]
    empty = query("patterns", file, *args)
    assert empty["total"] == 0
    assert empty["groups_below_minimum"] == 2
    assert empty["starts_below_minimum"] == 4
    result = query("patterns", file, *args, "--min-starts", "2", "--dialogue-ids")
    assert result["total"] == 1
    named = next(g for g in result["groups"] if g["options"])
    assert named["options"] == ["Other", "Seller"]
    assert named["hits"] == named["starts"] == 2
    assert [x["dialogue_id"] for x in result["evidence"][named["id"]]] == [0, 6]
    assert query("verification", file, "--a", named["id"])["evidence"]["total"] == 2
    pair = result["items"][0]
    selection = ["--a", pair["select_a"], "--b", pair["select_b"]]
    checked = query("verification", file, *selection)
    assert checked["interval_scope"] == "per_comparison"
    assert checked["checks"]["item/price/final_answer"]["difference_pp"] == pair["difference_pp"]
    assert query("compare", file, *selection)["interval_scope"] == "per_comparison"
    if node := shutil.which("node"):
        runner = Path(__file__).with_name("scenario_funnel_browser.cjs")
        query_string = "view=discovery&tab=verifications&scope=closings&assignment=scenario:a&rule=item/price&minimum=2"
        export = subprocess.check_output([node, runner, file, "export", query_string], text=True)
        assert json.loads(export) == result


@pytest.mark.parametrize(("survey", "level"), [(False, 99.0), (True, 94.123456789), (False, 1e-5)])
def test_standalone_render_drilldown_and_export_match_cli(tmp_path, survey, level):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node verifies the JavaScript embedded in the offline HTML")
    file = tmp_path / "report"
    write_scenario_report(file, sample(survey=survey, confidence=level))
    runner = Path(__file__).with_name("scenario_funnel_browser.cjs")
    browser = json.loads(subprocess.check_output([node, runner, file], text=True))
    assert browser["meta"].startswith("Scenarios · adaptive buyer")
    cli_screen = query("patterns", file, "--dialogue-ids")
    export = browser["export"]
    assert export["confidence"] == level
    for key in (
        "scope",
        "group_formation",
        "total",
        "comparisons_screened",
        "study_starts",
        "group_starts",
        "evidence",
    ):
        assert export[key] == cli_screen[key]
    assert export == cli_screen
    assert browser["early"]["group_formation"] == "after_complete_path"
    assert browser["unknown"] == "6 unknown"
    assert browser["partial"] == "2/6 · 33.3–83.3%"
    assert "Dialogue ID 0" in browser["confirmed"]
    assert "Dialogue ID 4" in browser["confirmed"]
    assert "reply-0-2" in browser["confirmed"]
    assert "Dialogue ID 1" not in browser["confirmed"]
    assert browser["unknown_dialogues"] == [1, 3, 5]
    a = "*" if survey else "scenario:a"
    b = "scenario:survey" if survey else "path:item,@stop"
    compared = query("compare", file, "--a", a, "--b", b, "--turn", "final")
    assert browser["overlap"] == compared["turns"][0]["difference_pp"]


def test_configured_hits_use_every_start_and_saved_rank_in_cli_and_html(tmp_path):
    saved = sample()
    saved["hits_at"] = [5, 1, 3]
    for row, rank in zip(saved["rows"], [3, None, 1, 5, 6, 1], strict=True):
        reply = row["turns"][-1]
        reply.update(recommended=row["id"] != 2, rank=rank)
    source = tmp_path / "routes-test_report.json"
    source.write_text(json.dumps(saved))
    html = tmp_path / "export"
    cli("report", "funnel", source, "--out", html)
    for artifact in (source, html):
        assert query("overview", artifact)["hits_at"] == [5, 1, 3]
        args = ["--a", "scenario:a", "--b", "scenario:b", "--turn", "final"]
        final = query("compare", artifact, *args)["final_ranks_and_closings"]["hits_at"]
        assert list(final) == ["hits@5", "hits@1", "hits@3"]
        for metric, first, second in [("hits@1", 0, 0), ("hits@3", 1, 0), ("hits@5", 1, 1)]:
            direct = query("compare", artifact, *args, "--metric", metric)["turns"][0]
            for side, hits in [("a", first), ("b", second)]:
                stats = final[metric][side]
                assert stats == direct[side]
                assert (stats["starts"], stats["hits"], stats["unknown"]) == (3, hits, 1)
                assert stats["observed"] == pytest.approx([100 * hits / 3, 100 * (hits + 1) / 3])
                assert stats["interval"][0] < stats["interval"][1]
            assert final[metric]["difference_pp"] == direct["difference_pp"]
        matches = query(
            "replies",
            artifact,
            "--path",
            "scenario:b",
            "--turn",
            "final",
            "--metric",
            "hits@5",
            "--outcome",
            "yes",
        )
        assert [r["reply"]["rank"] for r in matches["items"]] == [5]
        unknown = query(
            "replies",
            artifact,
            "--path",
            "scenario:a",
            "--turn",
            "final",
            "--metric",
            "hits@1",
            "--outcome",
            "unknown",
        )
        assert [r["dialogue_id"] for r in unknown["items"]] == [1]

    if node := shutil.which("node"):
        runner = Path(__file__).with_name("scenario_funnel_browser.cjs")
        view = json.loads(subprocess.check_output([node, runner, html, "ranks"], text=True))
        assert all(row["rankRows"] == 0 for row in view["views"])
        for comparing in (True, False):
            rows = {r["metric"]: r for r in view["views"] if r["comparing"] == comparing}
            assert set(rows) == {"recommended", "mentioned", "hits@1", "hits@3", "hits@5"}
            assert "1/3" in rows["hits@5"]["final"]
            assert "CI" in rows["hits@5"]["final"]
            assert rows["hits@1"]["final"] != rows["hits@5"]["final"]
            if not comparing:
                assert "Hits@5" in rows["hits@5"]["header"]
        assert view["outcomes"] == [[True, None, False], [False, None, False], [True, None, False]]

    saved["hits_at"] = []
    source.write_text(json.dumps(saved))
    cli("report", "funnel", source, "--out", html)
    assert query("overview", html)["hits_at"] == []
    assert (
        query("compare", html, "--a", "*", "--turn", "final")["final_ranks_and_closings"]["hits_at"]
        == {}
    )
    if node:
        hidden = json.loads(subprocess.check_output([node, runner, html, "ranks"], text=True))
        assert all(row["rankRows"] == 0 for row in hidden["views"])
        assert hidden["pickerHidden"] is True
