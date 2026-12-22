"""Database schema (SQLAlchemy Core, portable SQL).

Large payloads (page HTML and text, search results, transcripts, answers) never live in rows: rows
hold blob hashes (storage/blobs.py). Timestamps are ISO 8601 UTC strings.

Tables for diagnostics and experiments (pages, variants, forks, labels) arrive with their
milestones, after the calibration study's decision point.
"""

from __future__ import annotations

from sqlalchemy import (
    JSON,
    Column,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Table,
)

SCHEMA_VERSION = 7

metadata = MetaData()

schema_info = Table(
    "schema_info",
    metadata,
    Column("id", Integer, primary_key=True),  # single row, id = 1
    Column("version", Integer, nullable=False),
    Column("created_at", String, nullable=False),
    Column("created_by", String, nullable=False),  # brao version
)

blobs = Table(
    "blobs",
    metadata,
    Column("sha256", String(64), primary_key=True),
    Column("size", Integer, nullable=False),  # bytes before compression
    Column("media_type", String, nullable=False),
    Column("created_at", String, nullable=False),
)

experiments = Table(
    "experiments",
    metadata,
    Column("name", String, primary_key=True),
    Column("kind", String, nullable=False),  # calibration | check
    Column("category", String, nullable=False),
    Column("created_at", String, nullable=False),
)

check_plans = Table(
    "check_plans",
    metadata,
    Column("experiment", String, primary_key=True),
    Column("stage", String, primary_key=True),
    Column("plan", JSON, nullable=False),
)

agreement_plans = Table(
    "agreement_plans",
    metadata,
    Column("experiment", String, primary_key=True),
    Column("plan", JSON, nullable=False),
)

# Admitting a wave survives interruption even before the first dialogue finishes.
dialogue_waves = Table(
    "order_family_waves",
    metadata,
    Column("experiment", String, primary_key=True),
    Column("stage", String, primary_key=True),
    Column("wave", Integer, primary_key=True),
)

# Paid partial transcripts remain in the run ledger until a start completes.
dialogue_starts = Table(
    "order_family_starts",
    metadata,
    Column("experiment", String, primary_key=True),
    Column("stage", String, primary_key=True),
    Column("start", Integer, primary_key=True),
    Column("observation", JSON, nullable=False),
)

# Recovered outcomes supplement receipts already used for adaptive decisions.
dialogue_recoveries = Table(
    "order_family_recoveries",
    metadata,
    Column("experiment", String, primary_key=True),
    Column("stage", String, primary_key=True),
    Column("start", Integer, primary_key=True),
    Column("observation", JSON, nullable=False),
)

# An admission freezes its order set and per-order repeat count before provider calls.
dialogue_allocations = Table(
    "order_family_allocations",
    metadata,
    Column("experiment", String, primary_key=True),
    Column("stage", String, primary_key=True),
    Column("wave", Integer, primary_key=True),
    Column("allocation", JSON, nullable=False),
)

# Every configuration an experiment ran with (audit): a snapshot of the resolved config in a blob.
experiment_configs = Table(
    "experiment_configs",
    metadata,
    Column("experiment", String, ForeignKey("experiments.name"), primary_key=True),
    Column("config_hash", String(64), primary_key=True),
    Column("snapshot_blob", String(64), ForeignKey("blobs.sha256"), nullable=False),
    Column("created_at", String, nullable=False),
)

intents = Table(
    "intents",
    metadata,
    Column("category", String, primary_key=True),
    Column("intents_hash", String(64), primary_key=True),  # hash of the frozen intents file
    Column("intent_id", String, primary_key=True),
    Column("source", String, nullable=False),  # curated | generated
    Column("split", String, nullable=False),  # train | holdout (calibration), dev | test (check)
    Column("persona", JSON, nullable=False),
    Column("requirements", JSON, nullable=False),  # requirement ids
    Column("brief", String, nullable=False),
    Column("paraphrases", JSON, nullable=False),
    Column("source_url", String),  # curated intents: where the query was found
)

# Registry snapshots: vendor matching is post-hoc and versioned by registry hash (METRICS §0).
vendors = Table(
    "vendors",
    metadata,
    Column("registry_hash", String(64), primary_key=True),
    Column("vendor_id", String, primary_key=True),
    Column("category", String, nullable=False),
    Column("name", String, nullable=False),
    Column("aliases", JSON, nullable=False),
    Column("domains", JSON, nullable=False),
    Column("url_patterns", JSON, nullable=False),
)

runs = Table(
    "runs",
    metadata,
    Column("run_key", String(64), primary_key=True),
    Column("experiment", String, ForeignKey("experiments.name"), nullable=False),
    Column("phase", String, nullable=False),  # pilot | tune | main | replay | ...
    Column("category", String, nullable=False),
    Column("provider", String, nullable=False),
    Column("harness", String, nullable=False),  # bb | wb | replay
    Column("harness_hash", String(64), nullable=False),
    Column("intent_id", String, nullable=False),
    Column("paraphrase_id", Integer, nullable=False),
    Column("repeat_idx", Integer, nullable=False),
    Column("answer_format", String, nullable=False),  # freeform
    Column("arm", String),
    Column("fork_id", String),
    Column("status", String, nullable=False),  # pending | running | done | failed
    Column("attempt", Integer, nullable=False),  # 0 until first started
    Column("created_at", String, nullable=False),
    Column("started_at", String),
    Column("finished_at", String),
    Column("model_version", String),  # as reported by the provider
    Column("extraction", String),  # extractor | partial | failed | refused
    Column("answer_blob", String(64), ForeignKey("blobs.sha256")),
    Column("error", String),  # short, redacted
    Index("ix_runs_experiment_status", "experiment", "status"),
)

# OpenTelemetry-like spans. Attributes stay small; payloads go to blobs.
events = Table(
    "events",
    metadata,
    Column("span_id", String(32), primary_key=True),
    Column("run_key", String(64), ForeignKey("runs.run_key"), nullable=False),
    Column("attempt", Integer, nullable=False),
    Column("parent_id", String(32)),
    Column("name", String, nullable=False),
    Column("start", String, nullable=False),
    Column("end", String),
    Column("status", String, nullable=False),  # ok | error
    Column("attributes", JSON, nullable=False),
    Index("ix_events_run", "run_key", "attempt"),
)

# Shortlists keep the names as the agent wrote them; matching to vendor ids happens at analysis
# time.
shortlists = Table(
    "shortlists",
    metadata,
    Column("run_key", String(64), ForeignKey("runs.run_key"), primary_key=True),
    Column("rank", Integer, primary_key=True),
    Column("raw_name", String, nullable=False),
)

citations = Table(
    "citations",
    metadata,
    Column("run_key", String(64), ForeignKey("runs.run_key"), primary_key=True),
    Column("idx", Integer, primary_key=True),
    Column("url", String, nullable=False),
    Column("title", String),
    Column("kind", String, nullable=False),  # answer | search_result | fetched
)

# Every cost, including failed and crashed attempts: money spent is money spent.
costs = Table(
    "costs",
    metadata,
    Column("cost_id", Integer, primary_key=True, autoincrement=True),
    Column("experiment", String),  # null only for costs outside any experiment
    Column("run_key", String(64), ForeignKey("runs.run_key")),  # null: not tied to a run
    Column("attempt", Integer),
    Column("kind", String, nullable=False),  # llm | tool | search_api | estimate (booked)
    Column("provider", String, nullable=False),
    Column("item", String, nullable=False),  # model, tool or search API
    Column("input_tokens", Integer, nullable=False),
    Column("output_tokens", Integer, nullable=False),
    Column("cache_read_tokens", Integer, nullable=False),
    Column("cache_write_tokens", Integer, nullable=False),
    Column("units", Integer, nullable=False),
    Column("usd", Float),  # null when pricing.yaml has no price for the item
    Column("pricing_hash", String(64)),
    Column("created_at", String, nullable=False),
    Index("ix_costs_run", "run_key"),
)

# Append-only extraction attempts. Original buyer runs/shortlists/citations are never rewritten.
answer_extractions = Table(
    "answer_extractions",
    metadata,
    Column("extraction_id", String(64), primary_key=True),
    Column("extraction_key", String(64), nullable=False),
    Column("run_key", String(64), ForeignKey("runs.run_key"), nullable=False),
    Column("run_attempt", Integer, nullable=False),
    Column("answer_blob", String(64), ForeignKey("blobs.sha256"), nullable=False),
    Column("revision", String(64), nullable=False),
    Column("definition_blob", String(64), ForeignKey("blobs.sha256"), nullable=False),
    Column("attempt", Integer, nullable=False),
    Column("status", String, nullable=False),  # running | done | partial | failed
    Column("names", JSON),  # null: no complete list (partial/failed/missing), []: valid empty list
    Column("requested_model", String, nullable=False),
    Column("served_model", String),
    Column("prompt_blob", String(64), ForeignKey("blobs.sha256"), nullable=False),
    Column("response_blob", String(64), ForeignKey("blobs.sha256")),
    Column("error", String),
    Column("created_at", String, nullable=False),
    Column("finished_at", String),
    Index("ix_extraction_revision_run", "revision", "run_key"),
    Index("ix_extraction_attempt", "extraction_key", "attempt", unique=True),
)

# Re-extraction spend counts towards caps, but not the cost of generating one buyer answer.
extraction_costs = Table(
    "extraction_costs",
    metadata,
    Column("cost_id", Integer, ForeignKey("costs.cost_id"), primary_key=True),
    Column(
        "extraction_id", String(64), ForeignKey("answer_extractions.extraction_id"), nullable=False
    ),
)
