"""Public method names and the immutable identities used by saved replay jobs."""

from __future__ import annotations

from typing import Any

from brao import __version__
from brao.config.hashing import canonical_json, sha256_hex
from brao.errors import ConfigError

Record = dict[str, Any]
OPENAI = "openai-graybox"
ANTHROPIC = "anthropic-graybox"

# Increment the affected component when behavior changes without a setting change.
# Document extraction, action selection and continuations also carry their own revisions.
COMPONENTS = {
    OPENAI: {"action_history": 1},
    ANTHROPIC: {"client_fetch": 1},
}
# A legacy run must keep its exact key, including the historical method string.
# These baselines stay frozen even when a current component changes.
_ARCHIVES = {
    "openai-graybox-v2": (OPENAI, {"action_history": 1}),
    "anthropic-native-search-client-fetch-v6": (ANTHROPIC, {"client_fetch": 1}),
}


def collection_id(kind: str, provider: str, scenarios: list[str]) -> tuple[str, str]:
    name = "pool:" + canonical_json(sorted(scenarios)) if len(scenarios) > 1 else scenarios[0]
    return name, f"graybox-{kind}-{provider}-" + sha256_hex(name)[:16]


def original_stage(panel: Record) -> str:
    """Retrospective Agreement has its own output ID, but A still belongs to the A/B run."""
    provider = panel["design"].get("provider", "openai")
    return collection_id("ab", provider, panel["scenarios"])[1]


def compatible(design: Record, method: str) -> bool:
    if design.get("documents", {}).get("version") != 2:
        return False
    saved = design.get("method")
    if saved in _ARCHIVES:
        return _ARCHIVES[saved] == (method, COMPONENTS[method])
    return saved == method and design.get("components") == COMPONENTS[method]


def protocol_hash(design: Record) -> str:
    # A packaging-only release must not create new pairs or invalidate completed jobs.
    material = {k: v for k, v in design.items() if k not in ("brao_version", "protocol_hash")}
    return sha256_hex(canonical_json(material))


def freeze(design: Record, previous: Record) -> str:
    if previous.get("method") in _ARCHIVES:
        design["method"] = previous["method"]
        design.pop("components", None)
    else:
        design["components"] = dict(COMPONENTS[design["method"]])
        design["brao_version"] = previous.get("brao_version", __version__)
    digest = protocol_hash(design)
    if previous and protocol_hash(previous) != digest:
        raise ConfigError("graybox differs from the frozen check plan, use a new study name")
    return digest


def public_design(design: Record) -> Record:
    """Expose the real collection hash, even for an archive published by newer code."""
    name = design.get("method")
    if name in _ARCHIVES:
        return {
            **design,
            "method": _ARCHIVES[name][0],
            "brao_version": None,
            "protocol_hash": protocol_hash(design),
        }
    if name in COMPONENTS and "protocol_hash" not in design:
        return {**design, "protocol_hash": protocol_hash(design)}
    return design
