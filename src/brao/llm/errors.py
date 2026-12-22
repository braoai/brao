"""Normalize API failures without confusing transient throttling with lost account access.

Sources (checked 2026-11-11):
https://developers.openai.com/api/docs/guides/error-codes
https://platform.claude.com/docs/en/api/errors
https://aistudio.google.com/docs/api-errors
SDK retries happen before this classifier; it stops subsequent queued jobs, not SDK attempts.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from brao.budget.pricing import Usage
from brao.llm.base import LLMError, ProviderUnavailable

ACCESS_CODES = {
    "insufficient_quota",
    "credit_balance_exhausted",
    "billing_hard_limit_reached",
    "organization_spend_limit_exceeded",
    "project_spend_limit_exceeded",
    "organization_usage_limit_exceeded",
    "unsupported_country_region_territory",
    "billing_error",
    "payment_required",
    "authentication",
    "authentication_error",
    "invalid_api_key",
    "api_key_invalid",
    "api_key_expired",
}


def api_error(provider: str, exc: Any, *, usage: tuple[Usage, ...] = ()) -> LLMError:
    status = getattr(exc, "status_code", None)
    message = str(getattr(exc, "message", exc))
    body = getattr(exc, "body", None)
    if isinstance(body, str):
        try:
            body = json.loads(body)
        except ValueError:
            body = {}
    error = body.get("error", body) if isinstance(body, Mapping) else {}
    codes = {str(getattr(exc, "code", "")).lower(), str(getattr(exc, "type", "")).lower()}
    if isinstance(error, Mapping):
        codes |= {str(error.get(k, "")).lower() for k in ("code", "type", "status")}
    # 401/402/403 prevent this configured account/model from serving the queue. Ordinary
    # 400/429/5xx stay per-run failures unless an explicit billing/access signal is present.
    unavailable = status in (401, 402, 403) or bool(codes & ACCESS_CODES)
    if provider == "anthropic" and status in (400, 429):
        unavailable |= any(
            part in message.lower()
            for part in (
                "credit balance is too low",
                "spend limit",
                "spending limit",
                "monthly spend cap",
            )
        )
    if provider == "google" and status == 400:
        unavailable |= any(
            part in message.lower()
            for part in (
                "billing is disabled",
                "billing must be enabled",
                "billing account is disabled",
                "user location is not supported",
                "not available in your country",
            )
        )
    label = {"openai": "OpenAI", "anthropic": "Anthropic", "google": "Gemini"}[provider]
    text = f"{label} API error {status}: {message}"
    if unavailable:
        return ProviderUnavailable(text, provider=provider, usage=usage)
    return LLMError(text, usage=usage)
