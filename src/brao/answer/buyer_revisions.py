"""Select original provider replies from frozen seller controls and order studies."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from sqlalchemy import Engine, select

from brao.answer.discovery import CONTROL_EXTRACTOR, CONTROL_PHASE
from brao.answer.mentions import mentioned, response_object
from brao.answer.products import read_products
from brao.calibration.data import matched_shortlist
from brao.calibration.rank_metrics import seller_metrics
from brao.category.mentioned_competitors import VENDOR_ROLES
from brao.category.scenario_policy import SCENARIO_METHOD, assigned_paths
from brao.config.hashing import sha256_hex
from brao.errors import ConfigError
from brao.runners.study import Study
from brao.storage import schema as t
from brao.storage.blobs import BlobStore
from brao.vendors.match import VendorMatcher, registry_hash


class BuyerStage(StrEnum):
    scenarios = "scenarios"
    enumerate = "enumerate"
    control = "control"


@dataclass
class BuyerSelection:
    study: Study
    company: str
    stages: tuple[BuyerStage, ...]
    providers: tuple[str, ...]
    box: str
    buyer_mode: str | None = None

    def protocol(self) -> dict[str, Any]:
        return {
            "version": "buyer-answer-revision-v1",
            "company": self.company,
            "mention_method": "contextual" if self.study.mention_target else "aliases",
            "registry_sha256": registry_hash(self.study.pack.vendors),
            "control_prompt_sha256": sha256_hex(CONTROL_EXTRACTOR),
            "vendor_roles_sha256": sha256_hex(VENDOR_ROLES),
        }

    def sources(
        self, engine: Engine, run_keys: Sequence[str] | None, include_successful: bool
    ) -> list[dict[str, Any]]:
        from brao.calibration.company_check import collection_mode
        from brao.calibration.order_catalog import order_stage

        name = self.study.cal.experiment.name
        r = t.runs.c
        base = select(t.runs).where(
            r.experiment == name,
            r.category == self.study.cat.category.id,
            r.harness == self.box,
            r.status == "done",
            r.answer_blob.is_not(None),
            r.extraction.in_(
                ("failed", "extractor", "partial") if include_successful else ("failed",)
            ),
        )
        requested = set(run_keys or ())
        found: set[tuple[str, str]] = set()
        modes: dict[str, set[str]] = {}
        answers = []
        with engine.connect() as conn:
            plans = conn.execute(
                select(t.check_plans.c.stage, t.check_plans.c.plan).where(
                    t.check_plans.c.experiment == name
                )
            )
            for phase, plan in plans:
                if phase == CONTROL_PHASE and "control" in self.stages:
                    stage = "control"
                    design = plan
                    hashes = design["providers"]
                elif "control" in self.stages and phase.startswith("control-route-"):
                    stage = "control"
                    design = plan["design"]
                    hashes = {design["provider"]: design["harness_hash"]}
                elif "scenarios" in self.stages and phase.startswith("routes-"):
                    design = plan["design"]
                    if design.get("method") != SCENARIO_METHOD or design["harness"] != self.box:
                        continue
                    stage = "scenarios"
                    hashes = {design["provider"]: design["harness_hash"]}
                    starts = conn.scalars(
                        select(t.dialogue_starts.c.observation).where(
                            t.dialogue_starts.c.experiment == name,
                            t.dialogue_starts.c.stage == phase,
                        )
                    )
                    conditional = {
                        key for key, part in design["closing_parts"].items() if part["rule"]
                    }
                    needs_roles = {
                        key
                        for key in design["scenario_ids"]
                        if any(end in conditional for _, end, _ in assigned_paths(design, key))
                    }
                    role_keys = {
                        a["run_key"]
                        for start in starts
                        if start["scenario"] in needs_roles
                        for a in start["turns"]
                        if a["topic"] != "@decision"
                    }
                elif "enumerate" in self.stages and phase.startswith("orders-"):
                    design = plan["design"]
                    source = design["provider"]
                    expected = order_stage(
                        source,
                        self.box,
                        design["brief"],
                        design["layout"],
                        design["ending"],
                        independent=True,
                    )
                    if (
                        phase not in (expected, f"{expected}-{design['buyer_mode']}")
                        or design["harness"] != self.box
                    ):
                        continue
                    stage = "enumerate"
                    hashes = {source: design["harness_hash"]}
                else:
                    continue
                mode = collection_mode(design)
                if self.buyer_mode and mode != self.buyer_mode and stage != "control":
                    continue
                if design["company"] != self.company:
                    raise ConfigError("the selected company differs from the frozen buyer study")
                for provider in self.providers:
                    if provider not in hashes:
                        continue
                    found.add((stage, provider))
                    query = base.where(
                        r.provider == provider, r.phase == phase, r.harness_hash == hashes[provider]
                    )
                    for row in conn.execute(query).mappings():
                        if requested and row["run_key"] not in requested:
                            continue
                        if mode and stage != "control":
                            modes.setdefault(stage, set()).add(mode)
                        roles = None
                        if stage == "control":
                            roles = (
                                VENDOR_ROLES
                                if phase.startswith("control-route-")
                                else CONTROL_EXTRACTOR
                            )
                        elif stage == "scenarios":
                            if row["run_key"] in role_keys:
                                roles = VENDOR_ROLES
                        elif row["intent_id"] not in design["reviewed_dialogues"]:
                            brief = row["intent_id"].partition("/")[0]
                            if brief in design.get("mentioned_comparisons", {}):
                                roles = VENDOR_ROLES
                        answers.append(
                            {
                                **row,
                                "source_stage": stage,
                                "role_template": roles,
                                "buyer_mode": mode,
                            }
                        )
        if any(len(values) > 1 for values in modes.values()):
            raise ConfigError("select --buyer-mode adaptive or --buyer-mode scripted")
        missing = [
            (stage, p) for stage in self.stages for p in self.providers if (stage, p) not in found
        ]
        if missing:
            raise ConfigError(
                "no frozen buyer collection for "
                + ", ".join(f"{s}/{p}/{self.box}" for s, p in missing)
            )
        if requested - {row["run_key"] for row in answers}:
            raise ConfigError(
                "run keys outside the saved buyer selection or requiring --include-successful"
            )
        return sorted(
            answers,
            key=lambda row: (row["phase"], row["repeat_idx"], row["intent_id"], row["run_key"]),
        )

    def result(
        self,
        source: dict[str, Any],
        latest: dict[str, Any] | None,
        blobs: BlobStore,
        matcher: VendorMatcher,
    ) -> dict[str, Any]:
        answer = blobs.available_text(source["answer_blob"])
        names = latest["names"] if latest and latest["status"] == "done" else None
        ids = matched_shortlist(names, matcher, len(names)) if names is not None else None
        metrics = seller_metrics(self.company, ids, None)
        evidence = None
        target = self.study.mention_target
        issue = None
        if target and answer is not None and latest:
            raw = blobs.available_text(latest["response_blob"])
            if raw is not None:
                obj = response_object(raw)
                if target.legacy:
                    evidence, issue = target.validate_evidence(obj, answer)
                else:
                    products = read_products(obj, answer, target)
                    evidence, issue = products.evidence, products.mention_issue
                    metrics = seller_metrics(self.company, ids, products.grade)
            else:
                issue = latest.get("error") or "missing_extractor_response"
            if metrics["recommended"] and evidence and evidence["role"] == "absent":
                issue = "mention_conflicts_with_recommendation"
        return {
            "stage": source["source_stage"],
            "buyer_mode": source.get("buyer_mode"),
            "phase": source["phase"],
            "box": self.box,
            "intent_id": source["intent_id"],
            "repeat": source["repeat_idx"],
            "mentioned": mentioned(
                answer,
                self.company,
                matcher,
                target,
                evidence,
                recommended=metrics["recommended"] is True,
            ),
            "mention_evidence": evidence,
            **({"mention_issue": issue} if issue else {}),
            **metrics,
        }
