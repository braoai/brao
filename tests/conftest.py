"""Shared test setup.

Every test runs with the network blocked (pytest-socket, see addopts in pyproject.toml); tests
marked `@pytest.mark.live` get sockets back and are only collected with `pytest -m live`.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = REPO_ROOT / "tests" / "fixtures"
EXAMPLES = FIXTURES / "panel"


def _live_requested(config: pytest.Config) -> bool:
    """True only if the -m expression names `live` positively (e.g. `-m live`).

    Any other -m (e.g. `-m "not slow"`) replaces the default `not live`; live tests must still not
    run then: they need keys and cost money.
    """
    expression = str(config.getoption("markexpr") or "")
    return re.search(r"(?<!not )\blive\b", expression) is not None


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    live = _live_requested(config)
    skip = pytest.mark.skip(reason="live test: run with `pytest -m live` (needs keys, costs money)")
    for item in items:
        if item.get_closest_marker("live") is not None:
            item.add_marker(pytest.mark.enable_socket if live else skip)


@pytest.fixture
def kit(tmp_path: Path) -> Path:
    """A writable copy of the examples and documentation."""
    # Large immutable report snapshots are tested in place.
    shutil.copytree(
        REPO_ROOT / "examples", tmp_path / "examples", ignore=shutil.ignore_patterns("reports")
    )
    shutil.copytree(FIXTURES, tmp_path / "examples", dirs_exist_ok=True)
    shutil.copytree(REPO_ROOT / "docs", tmp_path / "docs")
    return tmp_path / "examples" / "panel"


@pytest.fixture
def video_kit(kit: Path) -> Path:
    """A small editable study using the installed skill's manufacturer registry."""
    from ruamel.yaml import YAML

    assets = REPO_ROOT / "skills/brao-study/assets"
    root = kit.parent / "video-bars"
    root.mkdir()
    shutil.copyfile(assets / "video-bars.yml", root / "entities.yml")
    shutil.copyfile(assets / "providers.yml", root / "providers.yml")
    yaml = YAML()
    cfg = yaml.load(assets / "study.yml")
    cfg["company"] = "neat_bar_2"
    cfg["category"]["entities"] = "entities.yml"
    cfg["budget"]["pricing"] = "../pricing.yaml"
    cfg["modules"]["mentioned_options"] = cfg["modules"].pop("mentioned_rivals")
    cfg["scenarios"] = {
        "pilot": [["opening", "certification"], "guest_laptop", "mentioned_options"]
    }
    for key in ("control", "scenario_labels"):
        cfg.pop(key)
    cfg["enumerate"]["modules"] = ["certification", "guest_laptop"]
    cfg["analysis"] = {
        "method": "fixed",
        "confidence": 90,
        "half_width_pp": 10,
        "primary_comparisons": [{"metric": "recommended", "turn": "final"}],
    }
    yaml.dump(cfg, root / "study.yml")
    return root


@pytest.fixture
def order_snapshot(tmp_path: Path) -> Path:
    """Independent scripted starts in two orders, with a known agreement baseline."""
    import json

    orders = [["certification", "kit_cost"], ["kit_cost", "certification"]]
    questions = {"certification": "Is it certified?", "kit_cost": "What does the kit cost?"}
    prompts = [[questions[k] for k in order] + ["Which would you choose?"] for order in orders]
    data = {
        "schema": "brao.order-funnel.v1",
        "model": "claude",
        "design": {
            "method": "balanced-independent-orders-v1",
            "order_catalog": "all-permutations-v1",
            "mention_method": "contextual",
            "confidence": 90,
            "provider": "anthropic",
            "harness": "bb",
            "buyer_mode": "scripted",
            "company": "vendor",
            "recommendation_endpoint": "last_substantive",
            "brief": "enumerate",
            "ending": None,
        },
        "orders": orders,
        "prompts": prompts,
        "requirements": questions,
        "hits_at": [1, 3],
        "rows": [],
        "cells": [[{}] * 3 for _ in orders],
        "answers": {},
        "texts": {},
        "web": {},
        "webMetrics": {},
        "finalCells": [],
        "buyer_first_named_turn_by_order": [None, None],
    }
    url = "https://docs.example.org/page"
    for idx in range(272):
        repeat, order = divmod(idx, 2)
        turns = []
        for t, topic in enumerate([*orders[order], "choice"], 1):
            key = f"reply-{idx}-{t}"
            yes = repeat < (52, 102)[order]
            turns.append(
                {
                    "modules": [topic],
                    "key": key,
                    "status": "answered",
                    "sourceTurn": t,
                    "answered": True,
                    "m": True,
                    "r": yes,
                }
            )
            data["answers"][key] = {"blob": key, "rank": 1 if yes else None}
            data["texts"][key] = "Choose Vendor" if yes else "Skip Vendor"
            missing = repeat == 0 and topic == "certification"
            data["web"][key] = {
                "sources": [{"url": url}],
                "returned_pages": [{"url": url}],
                "actions": [] if missing else [{"kind": "fetch", "url": url}],
                "complete": {"sources": True, "requested": not missing, "returned": True},
            }
        data["rows"].append(
            {
                "id": idx,
                "order": order,
                "turns": turns,
                "ending": "open",
                "lastQuestion": prompts[order][-1],
            }
        )
    folder = tmp_path / "orders"
    folder.mkdir()
    (folder / "report.json").write_text(json.dumps(data))
    return folder
