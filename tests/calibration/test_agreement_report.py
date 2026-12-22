from __future__ import annotations

import pytest

from brao.answer.markdown import reply_links
from brao.calibration.agreement_report import agreement_query, agreement_snapshot
from brao.errors import ConfigError
from brao.web.urls import page_url


def test_url_identity_preserves_distinct_pages_and_params():
    assert reply_links(
        "See [pricing](https://a.test/p) or https://b.test/doc(v2). "
        "Example code: `https://api.test/code`."
    ) == ["https://a.test/p", "https://b.test/doc(v2)"]
    assert page_url("https://ACME.test:443?utm_source=a&x=&x=1#top") == "https://acme.test/?x=&x=1"
    assert page_url("https://acme.test") == "https://acme.test/"
    assert page_url("https://acme.test/A?q=a%20b") != page_url("https://acme.test/a?q=a+b")
    assert page_url("http://[::1]:8080/path") == "http://[::1]:8080/path"
    assert page_url("javascript:alert(1)") is None
    assert page_url("https://secret:pass@acme.test") is None


def test_overlap_and_paired_events_with_empty_unreported_partial_and_crossed_urls():
    pages = {
        "bb0": ["a", "a#frag", "a?utm_source=tracking", "b"],
        "wb0": ["b", "c"],
        "bb1": [],
        "wb1": [],
        "bb2": ["d"],
        "wb2": ["a"],
        "bb3": ["x"],
        "wb3": ["d"],
    }
    yes = {
        "bb0": True,
        "wb0": False,
        "bb1": None,
        "wb1": True,
        "bb2": False,
        "wb2": False,
        "bb3": False,
        "wb3": False,
    }
    scope = "brief/comparison"
    receipts, evidence = [], {}
    for key, urls in pages.items():
        rec = yes[key]
        arm, repeat = key[:2], int(key[2:])
        turn = {
            "run_key": key,
            "turn": 1,
            "answered": True,
            "mention": True,
            "rank": 2 if rec else None,
            "recommended": rec,
            "answer_blob": key,
            "prompt": "One?",
        }
        receipts.append(
            {
                "repeat": repeat,
                "arm": arm,
                "turns": [turn],
                "outcome_run_key": key,
                "outcome": {True: "recommended", False: "not_recommended", None: "unknown"}[rec],
                "outcome_source": "previous_reply",
            }
        )
        evidence[key] = {
            "answer_links": [{"url": "https://example.test/" + p} for p in urls],
            "complete": {"answer_links": key != "bb2"},
            "signals": {},
        }
    raw = {
        "design": {
            "scenarios": [scope, "brief/other"],
            "contrast_alpha": 0.1,
            "provider": "openai",
        },
        "assignments": [
            {"repeat": r, "scenario": scope if r < 5 else "brief/other"} for r in range(6)
        ],
        "hits_at": [1, 3],
        "receipts": receipts,
        "status": "incomplete",
        "contrasts": {"bb vs wb": {"complete_pairs": 4}},
    }
    # A recovered web error still belongs to the one actual reply behind turn 1 and final.
    evidence["wb0"]["actions"] = [
        {
            "kind": "fetch",
            "error": "robots.txt HTTP 403",
            "error_stage": "robots",
            "http_status": 403,
            "error_url": "https://example.test/robots.txt",
        }
    ]
    evidence["wb0"]["errors"] = {"robots.txt HTTP 403": 1}
    data = agreement_snapshot(raw, evidence, started=[4])
    panel = data["scenarios"][scope]
    assert (panel["planned"], panel["started"], panel["completed"], panel["paired_prefix"]) == (
        5,
        5,
        4,
        4,
    )
    assert panel["errors"][0]["occurrences"] == 1
    assert panel["errors"][0]["pairs"] == [1]
    result = agreement_query(
        data, "comparison", "final", "answer-links", pair=1, url="https://example.test/b"
    )
    outcome = result["turns"][0]
    assert (
        outcome["pairs_with_complete_lists"],
        outcome["both_empty"],
        outcome["pairs_with_overlap"],
    ) == (3, 1, 1)
    assert outcome["mean_jaccard_pct"] == pytest.approx((100 / 3) / 2)
    assert outcome["urls"] == [{"url": "https://example.test/b", "bb": 1, "wb": 1, "both": 1}]
    assert outcome["matching_pairs"] == [1]
    assert outcome["pair_diff"]["only_wb"] == ["https://example.test/c"]
    assert outcome["bb"]["unavailable"] == 1
    assert outcome["wb"]["mean_urls"] == 1
    unknown = agreement_query(data, scope, "final", "answer-links", pair=3)["turns"][0]["pair_diff"]
    assert unknown["only_wb"] is None
    assert unknown["observed"]["wb"] == ["https://example.test/a"]
    assert (
        agreement_query(data, scope, "final", "search-sources")["turns"][0]["mean_jaccard_pct"]
        is None
    )
    assert agreement_query(data, scope, "final", "hits@1")["turns"][0]["bb"]["yes"] == 0
    assert agreement_query(data, scope, "final", "hits@3")["turns"][0]["bb"]["yes"] == 1
    rec = agreement_query(data, scope, "final", "recommended", ids=True)["turns"][0]
    assert (rec["matched"], rec["paired_known"], rec["unknown_pairs"], rec["only_bb"]) == (
        2,
        3,
        1,
        1,
    )
    assert rec["difference_pp"] is None
    assert rec["replies"][0]["bb"]["run_key"] == "bb0"
    with pytest.raises(ConfigError, match="scenario"):
        agreement_query(data, None, "final", "recommended")
    with pytest.raises(ConfigError, match="pair ID"):
        agreement_query(data, scope, "final", "recommended", pair=42)
