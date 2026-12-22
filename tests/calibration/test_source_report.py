"""URL events count replies rather than calls, citations or study weights."""

import json
from pathlib import Path

import pytest

from brao.errors import ConfigError
from tests.calibration.test_funnel_query import native_report
from tests.calibration.test_scenario_funnel import query, sample

DOC = "https://help.smartsheet.com/articles/2483463-large-scale-solutions-smartsheet"
DETAILS = "https://docs.example.org/page"
CONTACT = "https://vendor.example.com/contact"


def test_real_scenario_reply_counts_and_normalized_filters():
    root = Path("examples/smartsheet/reports/funnel")
    result = query("sources", root, "--url", DOC + "?utm_medium=test#x", "--by-scenario")
    assert result["type"] == result["collection"] == "scenarios"
    assert result["dialogues"] == 280
    groups = result["by_scenario"]
    assert {k: g["dialogues"] for k, g in groups.items()} == {
        "tracker_40k": 140,
        "desktop_40k": 140,
    }
    [row] = groups["tracker_40k"]["urls"]
    assert row["url"] == DOC
    assert (row["total"]["source"], row["total"]["requested"]) == (105, 58)
    assert row["total"]["external_link"] == 109
    assert [row["turns"][k]["requested"] for k in ("1", "2", "3", "4", "final")] == [0, 0, 58, 0, 0]
    assert [row["turns"][k]["source"] for k in ("1", "2", "3", "4", "final")] == [0, 0, 104, 1, 1]
    [combined] = result["urls"]
    [desktop] = groups["desktop_40k"]["urls"]
    for event in ("source", "requested", "external_link"):
        assert combined["total"][event] == row["total"][event] + desktop["total"][event]


def test_order_reply_counts_and_turn_filters(order_snapshot):
    path = "certification,kit_cost"
    result = query("sources", order_snapshot, "--by-scenario", "--url", DETAILS)
    assert result["collection"] == "enumerate"
    assert result["dialogues"] == 272
    [row] = result["urls"]
    assert row["total"]["external_link"] is None
    assert row["total"]["unknown"]["requested"] == 2
    for order, turn in [(path, "1"), ("kit_cost,certification", "2")]:
        group = result["by_scenario"][order]
        assert group["dialogues"] == 136
        item = group["urls"][0]["turns"][turn]
        assert item["returned"] == 136
        assert item["unknown"]["requested"] == 1
        assert "returned" not in item["unknown"]
    subset = query(
        "sources",
        order_snapshot / "report.json",
        "--path",
        path,
        "--url",
        DETAILS,
        "--turn",
        "final",
    )
    assert subset["dialogues"] == 136
    [page] = subset["urls"]
    assert page["turns"] == {"final": page["total"]}
    assert page["total"] == result["by_scenario"][path]["urls"][0]["turns"]["final"]


def test_reused_final_answer_not_another_request(tmp_path):
    data = native_report()
    data["receipts"][0]["skipped_turns"] = [1]
    data["web_evidence"]["rk"].update(
        actions=[
            {"kind": "find_in_page", "url": DETAILS + "#x"},
            {"kind": "open_page", "url": DETAILS + "?utm_source=x"},
        ],
        sources=[{"url": DETAILS}, {"url": DETAILS}],
        complete={"sources": True, "requested": True},
    )
    path = tmp_path / "order_report.json"
    path.write_text(json.dumps(data))
    [page] = query("sources", path, "--path", "a")["urls"]
    assert page["total"]["source"] == 1
    assert page["total"]["requested"] == 1
    assert page["turns"] == {"2": page["total"], "final": page["total"]}
    assert page["total"]["returned"] is None


def test_named_sources_preserve_partial_traces_and_final_projection(tmp_path):
    data = sample()
    data["web"]["reply-0-1"] = {
        "actions": [{"kind": "search", "query": "site:example.org support"}],
        "sources": [
            {"url": "https://DOCS.example.org:443/page?utm_campaign=x"},
            {"url": DETAILS + "#x"},
        ],
        "search_calls": [{"queries": ["site:EXAMPLE.ORG support"]}],
        "complete": {"sources": False, "query": True},
        "answer_links": [{"url": DETAILS}],
    }
    data["web"]["reply-0-2"] = {"complete": {"sources": True, "query": True, "answer_links": True}}
    data["web"]["reply-1-1"] = {
        "sources": [{"url": CONTACT}],
        "actions": [{"kind": "search", "query": "docs.example.org.evil.io and fakeexample.org"}],
        "complete": {"sources": True, "query": True},
    }
    data["web"]["reply-2-1"] = {"complete": {"sources": False}}
    data["web"]["reply-4-1"] = {"sources": [{"url": DETAILS}]}
    path = tmp_path / "report.json"
    path.write_text(json.dumps(data))
    full = query(
        "sources",
        path,
        "--scenario",
        "a",
        "--scenario",
        "b",
        "--scenario",
        "a",
        "--by-scenario",
        "--search",
        "DOCS.Example.org",
    )
    assert full["dialogues"] == 6
    assert full["urls"][0]["total"]["source"] == 2
    [page] = full["by_scenario"]["a"]["urls"]
    assert page["total"]["source"] == 1
    assert page["total"]["query"] == 1
    assert page["total"]["linked"] == 1
    assert page["total"]["unknown"]["source"] == 1
    assert page["turns"]["final"]["source"] == 0
    assert page["turns"]["final"]["unknown"]["source"] == 1
    assert page["total"]["requested"] is None
    assert query("sources", path, "--search", r"docs.*org")["urls"] == []
    filtered = query(
        "sources",
        path,
        "--path",
        "item,decision",
        "--scenario",
        "a",
        "--turn",
        "1",
        "--url",
        DETAILS,
    )
    assert filtered["dialogues"] == 1
    assert filtered["urls"][0]["total"]["source"] == 1
    with pytest.raises(ConfigError, match="--scenario"):
        query("sources", path, "--scenario", "missing")
    with pytest.raises(ConfigError, match="--url"):
        query("sources", path, "--url", "example.org")
    with pytest.raises(ConfigError, match="--turn"):
        query("sources", path, "--turn", "0")


def test_survey_keeps_its_assigned_id(tmp_path):
    data = sample(survey=True)
    data["web"]["reply-0-2"] = {
        "sources": [{"url": DETAILS}, {"url": CONTACT}],
        "complete": {"sources": True, "query": True},
        "search_calls": [{"queries": [DETAILS + "?utm_source=a"]}],
    }
    path = tmp_path / "report.json"
    path.write_text(json.dumps(data))
    result = query(
        "sources", path, "--scenario", "survey", "--by-scenario", "--path", "path:item,@decision"
    )
    assert result["scenarios"] == ["survey"]
    assert all(
        page["total"]["query"] == (1 if page["url"] == DETAILS else 0) for page in result["urls"]
    )
    assert len(result["urls"]) == 2


def test_domain_query_without_a_landing_page(tmp_path):
    data = sample()
    data["web"]["reply-0-1"] = {
        "actions": [{"kind": "search", "query": "site:example.org."}],
        "complete": {"query": True, "sources": True},
    }
    source = tmp_path / "report.json"
    source.write_text(json.dumps(data))
    args = ["sources", source, "--scenario", "a", "--path", "item,decision", "--turn", 1]
    assert query(*args)["urls"] == []
    [page] = query(*args, "--url", DETAILS)["urls"]
    assert page["total"]["query"] == 1
    assert page["total"]["source"] == 0
    assert query(*args, "--url", "https://badexample.org/page")["urls"] == []


def test_site_query_uses_the_same_url_inventory_across_orders_and_answers(tmp_path):
    data = sample()
    data["web"]["reply-0-1"] = {
        "actions": [{"kind": "search", "query": "site:example.org"}],
        "complete": {"query": True, "sources": True},
    }
    data["web"]["reply-4-2"] = {
        "sources": [{"url": DETAILS}],
        "complete": {"query": True, "sources": True},
    }
    path = tmp_path / "report.json"
    path.write_text(json.dumps(data))
    result = query("sources", path, "--by-scenario")
    [page] = result["urls"]
    assert page["total"]["query"] == 1
    assert [group["urls"][0]["total"]["query"] for group in result["by_scenario"].values()] == [
        1,
        0,
    ]
    for args in (["--turn", "1"], ["--scenario", "a"], ["--path", "item,decision", "--turn", "1"]):
        [row] = query("sources", path, *args)["urls"]
        assert row["url"] == DETAILS
        assert row["total"]["query"] == 1
        assert row["total"]["source"] == 0


def test_query_url_boundaries_and_host_qualifiers(tmp_path):
    data = sample()
    wiki = "https://en.wikipedia.org/wiki/Bar_(device)"
    international = "https://xn--d1acufc.xn--p1ai/a"
    port = "https://docs.example.org:8080/page"
    data["web"]["reply-0-1"] = {
        "actions": [
            {
                "kind": "search",
                "query": f"({wiki}). {international} site:www.example.org site:example.org:8080",
            }
        ],
        "sources": [{"url": DETAILS}, {"url": port}, {"url": "https://www.example.org/page"}],
        "complete": {"query": True},
    }
    path = tmp_path / "report.json"
    path.write_text(json.dumps(data))
    rows = query("sources", path, "--turn", "1")["urls"]
    assert {row["url"]: row["total"]["query"] for row in rows} == {
        wiki: 1,
        international: 1,
        DETAILS: 0,
        port: 1,
        "https://www.example.org/page": 1,
    }


def test_legacy_seller_hits_do_not_establish_complete_page_traces(tmp_path):
    data = sample()
    trace = data["web"]["reply-0-1"] = {
        "actions": [{"kind": "search", "query": CONTACT}, {"kind": "fetch", "url": CONTACT}],
        "sources": [{"url": DETAILS}, {}],
        "answer_links": [{}],
        "returned_pages": [{"url": CONTACT}],
        "signals": {"requested": True, "returned": True, "query": True},
        "complete": {"sources": True, "answer_links": True},
    }
    path = tmp_path / "report.json"

    def read():
        path.write_text(json.dumps(data))
        args = ["--path", "item,decision", "--scenario", "a", "--turn", "1"]
        return {r["url"]: r["total"] for r in query("sources", path, *args)["urls"]}

    result = read()
    assert result[DETAILS]["source"] == 1
    assert result[CONTACT]["source"] is None
    assert result[CONTACT]["linked"] is None
    for event in trace["signals"]:
        assert result[CONTACT][event] == 1
        assert result[DETAILS][event] is None
    trace["complete"].update(trace["signals"])
    assert read()[DETAILS]["returned"] == 0


def test_reject_incompatible_scenario_and_path(tmp_path, order_snapshot):
    path = tmp_path / "report.json"
    path.write_text(json.dumps(sample()))
    with pytest.raises(ConfigError, match="--path"):
        query("sources", path, "--scenario", "b", "--path", "scenario:a")
    with pytest.raises(ConfigError, match="--path"):
        query(
            "sources",
            order_snapshot,
            "--scenario",
            "certification,kit_cost",
            "--path",
            "kit_cost",
        )


def test_legacy_agreement_without_page_receipts_keeps_unknowns():
    from brao.calibration.graybox_format import normalize_paired_report
    from brao.calibration.source_events import paired_events

    turn = {"bb": {}, "a": {"answer_blob": "gray"}}
    report = {
        "groups": [{"arm": "bb"}, {"arm": "a"}],
        "graybox": {"design": {"comparison_kind": "agreement"}, "turns": {"final": {"arms": {}}}},
        "dialogues": [{"turns": [turn], "outcomes": {}}],
        "web": {},
        "texts": {"gray": "Reply"},
    }
    normalize_paired_report(report)
    for replayed in (True, False):
        events = paired_events(report, turn, "graybox", replayed=replayed, link_cache={})
        assert not events.complete.intersection({"requested", "returned", "external_link"})
    turn["sources"] = []
    events = paired_events(report, turn, "graybox", replayed=False, link_cache={})
    assert {"requested", "returned", "external_link"} <= events.complete


def test_claude_ab_does_not_share_page_reads_with_a_missing_arm():
    from brao.calibration.source_events import paired_events

    report = {"web": {}, "texts": {"page": CONTACT}}
    turn = {
        "a": {"answer_blob": "left"},
        "b": {"answer_blob": "right"},
        "sources": [{"url": DETAILS, "status": "ok", "original_fragment_blob": "page"}],
    }
    for side in ("a", "b"):
        events = paired_events(report, turn, side, replayed=False, link_cache={})
        assert not events.urls()
        assert not events.complete.intersection({"requested", "returned", "external_link"})
