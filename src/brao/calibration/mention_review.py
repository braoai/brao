"""Use individually reviewed passages from saved replies to resume a blocked closing."""

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import Connection

from brao.answer.mentions import MentionTarget, apply_mention_review
from brao.calibration.closing_preview import add_closing_previews
from brao.calibration.order_catalog import OrderCatalog
from brao.config.hashing import sha256_hex
from brao.errors import ConfigError
from brao.storage.blobs import BlobStore

Record = dict[str, Any]


class ReviewedLabel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_key: str
    answer_blob: str
    role: Literal["absent", "mentioned", "recommended", "ruled_out"]
    quote: str = Field(min_length=1, max_length=400)


class MentionReview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    study: str
    stage: str
    company: str
    reviewer: str = Field(min_length=1)
    labels: list[ReviewedLabel] = Field(min_length=1)


def load_mention_review(
    path: Path,
    study: str,
    catalog: OrderCatalog,
    receipts: dict[int, Record],
    recovered: dict[int, Record],
    blobs: BlobStore,
) -> dict[str, dict[str, str]]:
    unknowns = {
        t["run_key"]: t
        for obs in (*receipts.values(), *recovered.values())
        for t in obs["turns"]
        if t["answered"] and t.get("mention") is None
    }
    return validate_review(
        path,
        study,
        catalog.stage,
        catalog.design["company"],
        catalog.tree.study.mention_target,
        unknowns,
        blobs,
    )


def validate_review(
    path: Path,
    study: str,
    stage: str,
    company: str,
    target: MentionTarget | None,
    unknowns: dict[str, Record],
    blobs: BlobStore,
) -> dict[str, dict[str, str]]:
    try:
        review = MentionReview.model_validate_json(path.read_bytes())
    except (OSError, ValidationError) as exc:
        raise ConfigError(f"invalid mention review: {exc}") from exc
    if not target or (review.study, review.stage, review.company) != (study, stage, company):
        raise ConfigError("review must match the study, stage and contextual company")
    labels: dict[str, dict[str, str]] = {}
    for row in review.labels:
        t = unknowns.get(row.run_key)
        if t is None or t["answer_blob"] != row.answer_blob or row.run_key in labels:
            raise ConfigError(
                f"expected a unique unresolved saved reply and its hash: {row.run_key}"
            )
        answer = blobs.available_text(row.answer_blob)
        if not answer or sha256_hex(answer) != row.answer_blob or not row.quote.strip():
            raise ConfigError(f"saved evidence missing for {row.run_key}")
        if row.role == "absent":
            valid = row.quote in answer and t.get("rank") is None
        elif target.product_version == 7:
            # The named reviewer resolves the meaning of an abbreviated
            # reference. Verify provenance and rank without a second text parser.
            valid = row.quote in answer
        else:
            valid = target.names_product(row.quote, answer)
        if not target.legacy and (row.role == "recommended") != (t.get("rank") is not None):
            valid = False
        if not valid:
            raise ConfigError(f"review conflicts with the saved passage or rank: {row.run_key}")
        labels[row.run_key] = {
            "role": row.role,
            "quote": row.quote,
            "answer_blob": row.answer_blob,
            "reviewer": review.reviewer,
        }
    return labels


def reviewed_observation(obs: Record, labels: dict[str, dict[str, str]]) -> Record:
    turns = []
    for t in obs["turns"]:
        evidence = labels.get(t["run_key"])
        if evidence and t.get("mention") is None and t["answer_blob"] == evidence["answer_blob"]:
            t = {
                **t,
                "mention": evidence["role"] != "absent",
                "mention_evidence": apply_mention_review(t.get("mention_evidence"), evidence),
            }
        turns.append(t)
    return {**obs, "turns": turns}


def reviewed_closings(
    conn: Connection,
    blobs: BlobStore,
    catalog: OrderCatalog,
    receipts: dict[int, Record],
    unknowns: dict[int, Record],
    labels: dict[str, dict[str, str]],
) -> dict[int, str]:
    design = catalog.design
    policy = design.get("mentioned_comparisons", {}).get(design["brief"])
    company_rule = policy["conditions"]["company"] if policy else None
    candidates = [
        {**reviewed_observation(receipts[i], labels), "start": i}
        for i, item in unknowns.items()
        if item["status"] != "recovered"
        and (item["reason"] == "closing evidence unresolved" or item["network_retry"])
        and (receipts[i].get("ending") or {}).get("kind") == "unknown"
        and any(t["run_key"] in labels for t in receipts[i]["turns"])
    ]
    if not candidates or not company_rule:
        return {}
    replay: Record = {
        "design": design,
        "receipts": candidates,
        "complete_starts": max(r["start"] for r in candidates) + 1,
    }
    add_closing_previews(conn, blobs, replay, catalog)
    return {
        r["start"]: kind
        for r in candidates
        if (kind := replay["closing_previews"]["dialogues"][str(r["start"])][company_rule]["kind"])
        in ("named", "open")
    }
