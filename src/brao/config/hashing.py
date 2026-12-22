"""Stable hashes of configurations.

`harness_hash` identifies how an agent behaves for one provider and harness. It feeds `run_key`.

It covers exactly what changes agent behaviour: model, reasoning, harness parameters, the CONTENT of
the prompts involved (newlines and BOM normalised, so a Windows checkout hashes the same), the
frozen intents, how the web is reached (live or replay, user agent, timeout, robots.txt) and the
version of the harness code. It ignores budgets, concurrency, rate limits, storage and report paths,
and where the files live: raising a budget or moving the repository must not rerun completed work,
while editing a prompt must.

Bump HARNESS_VERSION whenever harness code changes what an agent sees or does (tool descriptions,
agent loop, answer parsing, fetch extraction).
"""

from __future__ import annotations

import hashlib
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Literal

from brao.config.calibration import (
    CLOUDFLARE_DNS_VERSION,
    CalibrationConfig,
    StudySettings,
    extractor_provider,
)
from brao.config.loader import LoadedConfig
from brao.prompts import template_path

Harness = Literal["bb", "wb", "replay"]

HARNESS_VERSION: dict[str, int] = {"bb": 4, "wb": 9, "replay": 8}
ANSWER_PROTOCOL = "freeform-extractor-v1"


def canonical_json(value: Any) -> str:
    """Deterministic JSON: sorted keys, no whitespace, UTF-8 kept as is."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def sha256_hex(data: str | bytes) -> str:
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()


def file_sha256(path: Path) -> str:
    return sha256_hex(path.read_bytes())


def text_sha256(path: Path) -> str:
    """Hash of a text file's content, independent of CRLF/LF checkouts and a UTF-8 BOM."""
    text = path.read_bytes().decode("utf-8-sig")
    return sha256_hex(text.replace("\r\n", "\n").replace("\r", "\n"))


def harness_hash(
    calibration: LoadedConfig,
    category: LoadedConfig,
    *,
    provider: str,
    harness: Harness,
    intents_hash: str,
) -> str:
    """Hash of everything that shapes one provider's runs in one harness."""
    cal = calibration.model
    cat = category.model
    if not isinstance(cal, CalibrationConfig) or not isinstance(cat, StudySettings):
        raise TypeError("harness_hash needs a resolved runtime and study settings")
    spec = cal.provider(provider)
    if spec is None:
        raise KeyError(f"provider '{provider}' is not configured")

    parts: dict[str, Any] = {
        "provider": spec.name,
        "model": spec.model,
        "reasoning": spec.reasoning,
        "harness": harness,
        "harness_version": HARNESS_VERSION[harness],
        "category": cat.category.id,
        "intents": intents_hash,
        "locations": {"map": cal.web.locations, "default": cal.web.default_location},
        "answer": {
            "protocol": ANSWER_PROTOCOL,
            "extractor": "cross_provider",
            "extractor_prompt": text_sha256(
                template_path("shortlist_extractor", category.path, cat.answer.extractor_prompt)
            ),
            "extractor_model": extractor_provider(cal, provider).model,
        },
    }
    if harness == "bb":
        parts["blackbox"] = spec.blackbox.model_dump(mode="json")
        # A provider default and an omitted domain filter leave the native tool request unchanged.
        if spec.blackbox.tool_execution == "provider_default":
            parts["blackbox"].pop("tool_execution")
        for field in ("allowed_domains", "blocked_domains"):
            if parts["blackbox"][field] is None:
                parts["blackbox"].pop(field)
    else:
        dependencies = {}
        for package in ("litellm", "trafilatura"):
            try:
                dependencies[package] = version(package)
            except PackageNotFoundError:
                dependencies[package] = "not-installed"
        parts["dependencies"] = dependencies
        wb = spec.whitebox
        if wb is None:
            raise ValueError(f"provider '{provider}' has no white box")
        settings = wb.model_dump(mode="json", exclude={"system_prompt"})
        if harness == "replay":
            # replay serves the URLs the black box cited instead of a search engine (§8)
            settings.pop("search")
            settings.pop("results_k")
        else:
            engine = cal.search_engines.get(wb.search)
            settings["search_provider"] = engine.provider if engine else None
            settings["search_language"] = engine.language if engine else None
            settings["search_timeout_s"] = engine.timeout_s if engine else None
        parts["whitebox"] = settings
        parts["system_prompt"] = text_sha256(
            template_path("whitebox_system", calibration.path, wb.system_prompt)
        )
        fetcher = cal.web.fetcher
        parts["web"] = {
            "source": "replay" if cal.web.mode == "replay" else "live",
            "user_agent": fetcher.user_agent,
            "timeout_s": fetcher.timeout_s,
            "respect_robots": fetcher.respect_robots,
            "max_bytes": fetcher.max_bytes,
            "max_redirects": fetcher.max_redirects,
        }
        # The optional DoH resolver is versioned as part of the white-box configuration.
        if fetcher.dns == "cloudflare":
            parts["web"]["dns"] = CLOUDFLARE_DNS_VERSION
    return sha256_hex(canonical_json(parts))
