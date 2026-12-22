"""Client-side text subset of the JSON string returned by Claude web_fetch in Python."""

from __future__ import annotations

import json
from typing import Any

DESCRIPTION = (
    "Retrieve the contents of an exact public URL from a user message or previous tool result. "
    'Pass {"url": url}. Returns a JSON string. After json.loads, a web_fetch_result contains '
    "url, retrieved_at and content with title and source.data (text). A "
    "web_fetch_tool_result_error contains error_code. This client tool provides text "
    "documents only."
)

# Keep the more specific brao status on the private receipt. No local exception,
# reader diagnostics or echoed rejected URL should become input to the program.
_ERRORS = {
    "invalid_request": "invalid_tool_input",
    "invalid_url": "url_not_allowed",
    "unobserved_url": "url_not_in_prior_context",
    "caller_not_allowed": "invalid_tool_input",
    "domain_blocked": "url_not_allowed",
    "robots_disallowed": "url_not_allowed",
    "unsupported_content": "unsupported_content_type",
}


def encode(url: str, text: str, receipt: dict[str, Any]) -> str:
    """Return the inner result. The outer web_fetch_tool_result belongs to the server."""
    if receipt["status"] != "ok":
        code = _ERRORS.get(receipt["status"], "url_not_accessible")
        return json.dumps({"type": "web_fetch_tool_result_error", "error_code": code})
    return json.dumps(
        {
            "type": "web_fetch_result",
            "url": receipt.get("final_url") or receipt.get("url") or url,
            "retrieved_at": receipt.get("fetched_at"),
            "content": {
                "type": "document",
                "source": {"type": "text", "media_type": "text/plain", "data": text},
                "title": receipt.get("title"),
            },
        },
        ensure_ascii=False,
    )


def page_body(page: dict[str, Any]) -> str | None:
    if page.get("type") != "web_fetch_result":
        return None
    content = page.get("content")
    source = content.get("source") if isinstance(content, dict) else None
    text = source.get("data") if isinstance(source, dict) and source.get("type") == "text" else None
    return text if isinstance(text, str) else None
