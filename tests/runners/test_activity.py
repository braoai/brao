from __future__ import annotations

from typing import Any

import pytest

from brao.runners.blackbox.activity import parse_activity


def test_anthropic_batch_failure_keeps_results_errors_and_attempts_separate() -> None:
    blocks: list[dict[str, Any]] = [
        {"type": "server_tool_use", "name": "web_search", "input": {"query": f"analytics {i}"}}
        for i in range(7)
    ]
    blocks += [
        {"type": "web_search_tool_result", "content": [{"url": "https://vendor.test"}]},
        {
            "type": "code_execution_tool_result",
            "content": {"return_code": 1, "stderr": "limit exceeded"},
        },
        {"type": "web_search_tool_result", "content": {"error_code": "max_uses_exceeded"}},
        {"type": "web_search_tool_result", "content": {"error_code": "max_uses_exceeded"}},
        {"type": "server_tool_use", "name": "web_fetch", "input": {"url": "https://other.test"}},
        {"type": "web_fetch_tool_result", "content": {"error_code": "url_not_in_prior_context"}},
        {"type": "text", "text": "Research failed; here is an answer from memory."},
    ]
    a = parse_activity(
        "anthropic", [{"content": blocks, "usage": {"server_tool_use": {"web_search_requests": 5}}}]
    )
    assert a is not None
    assert a.searched
    assert (a.search_calls, a.search_queries, a.provider_search_units) == (7, 7, 5)
    assert (a.source_urls, a.answer_citations, a.fetch_calls) == (1, 0, 1)
    assert a.tool_errors == {
        "code_execution:nonzero_exit": 1,
        "web_search:max_uses_exceeded": 2,
        "web_fetch:url_not_in_prior_context": 1,
    }


def test_recovered_error_stays_visible_across_continuations_and_citations_deduplicate() -> None:
    raw = [
        {
            "content": [
                {"type": "code_execution_tool_result", "content": {"return_code": 1}},
                {"type": "server_tool_use", "name": "web_search", "input": {"query": "analytics"}},
            ],
            "usage": {"server_tool_use": {"web_search_requests": 1}},
        },
        {
            "content": [
                {"type": "code_execution_tool_result", "content": {"return_code": 0}},
                {"type": "text", "citations": [{"url": "https://vendor.test"}]},
                {"type": "text", "citations": [{"url": "https://vendor.test"}]},
            ],
            "usage": {"server_tool_use": {"web_search_requests": 0}},
        },
    ]
    a = parse_activity("anthropic", raw)
    assert a is not None
    assert a.tool_errors == {"code_execution:nonzero_exit": 1}
    assert (a.search_calls, a.provider_search_units, a.answer_citations) == (1, 1, 1)


def test_openai_calls_are_not_queries_or_usage_units() -> None:
    raw = [
        {
            "output": [
                {
                    "type": "web_search_call",
                    "status": "completed",
                    "action": {
                        "type": "search",
                        "queries": ["a", "b"],
                        "query": "a",
                        "sources": [{"url": "https://source.test"}],
                    },
                },
                {
                    "type": "web_search_call",
                    "status": "failed",
                    "action": {"type": "search", "query": "c"},
                },
                {
                    "type": "web_search_call",
                    "status": "incomplete",
                    "action": {"type": "open_page", "url": "https://source.test"},
                },
                {
                    "type": "message",
                    "content": [
                        {"annotations": [{"type": "url_citation", "url": "https://source.test"}]}
                    ],
                },
            ],
            "tool_usage": {"web_search": {"num_requests": 1}},
        }
    ]
    a = parse_activity("openai", raw)
    assert a is not None
    assert (a.search_calls, a.search_queries, a.provider_search_units, a.fetch_calls) == (
        2,
        3,
        1,
        1,
    )
    assert a.tool_errors == {"web_search:failed": 1, "web_open_page:incomplete": 1}
    assert (a.source_urls, a.answer_citations) == (1, 1)


def test_archived_google_queries_url_errors_and_answer_citations() -> None:
    # Historical responses remain readable without a live Google search adapter.
    raw = {
        "usage": {"grounding_tool_count": [{"type": "google_search", "count": 5}]},
        "steps": [
            {"type": "google_search_call", "arguments": {"queries": ["analytics", "analytics eu"]}},
            {"type": "url_context_call", "arguments": {"urls": ["https://a.org", "https://b.org"]}},
            {
                "type": "url_context_result",
                "result": [{"status": "success"}, {"status": "paywall"}],
            },
            {
                "type": "model_output",
                "content": [
                    {
                        "type": "text",
                        "annotations": [{"type": "url_citation", "url": "https://a.org"}],
                    }
                ],
            },
        ],
    }
    a = parse_activity("google", [raw])
    assert a is not None
    assert (a.search_calls, a.search_queries, a.fetch_calls, a.provider_search_units) == (
        1,
        2,
        2,
        5,
    )
    assert a.tool_errors == {"url_context:paywall": 1}
    assert (a.answer_citations, a.source_urls) == (1, 0)


@pytest.mark.parametrize("raw", [None, [], [{}], [{"content": None}], [{"content": [None]}]])
def test_missing_or_malformed_metadata_is_unknown(raw: Any) -> None:
    assert parse_activity("anthropic", raw) is None


def test_no_search_is_observed_without_inferring_calls_from_answer_text() -> None:
    a = parse_activity(
        "anthropic", [{"content": [{"type": "text", "text": "I searched the web."}]}]
    )
    assert a is not None
    assert not a.searched
    assert a.tool_errors == {}
    assert a.provider_search_units is None


def test_openai_missing_action_does_not_become_no_search() -> None:
    assert (
        parse_activity("openai", [{"output": [{"type": "web_search_call", "status": "failed"}]}])
        is None
    )


def test_error_codes_are_redacted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-diagnostic-secret-long-enough")
    a = parse_activity(
        "anthropic",
        [
            {
                "content": [
                    {
                        "type": "web_search_tool_result",
                        "content": {"error_code": "error sk-ant-diagnostic-secret-long-enough"},
                    }
                ]
            }
        ],
    )
    assert a is not None
    assert "sk-ant-diagnostic-secret-long-enough" not in str(a.tool_errors)
