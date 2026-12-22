"""Explicit, content-bound sources for recorded-trajectory replay (not METRICS §8).

Source rows, recordings and blobs must be in the configured stores. A mapping identifies
individual attempts, never "the latest" recording. Validate the entire selected plan before
creating model clients or spending money; replay jobs live in separate ledger phases.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Annotated, Final, Literal

from pydantic import Field, ValidationError
from sqlalchemy import Engine, select

from brao.config.base import ProviderName, StrictModel
from brao.config.hashing import canonical_json, harness_hash, sha256_hex
from brao.config.yaml_io import YamlLoadError, load_yaml
from brao.errors import ConfigError
from brao.runners.jobs import Job
from brao.runners.study import Study
from brao.storage import schema as t
from brao.web.layer import web_contract
from brao.web.recording import RecordingStore, ReplayError

VERSION: Final = "wb-recorded-replay-v1"
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Index = Annotated[int, Field(strict=True, ge=0)]


class ReplayBinding(StrictModel):
    provider: ProviderName
    intent_id: str
    paraphrase_id: Index
    repeat_idx: Index
    source_run_key: Digest
    source_attempt: Annotated[int, Field(strict=True, gt=0)]
    recording: Digest
    digest: Digest

    @property
    def slot(self) -> tuple[str, str, int, int]:
        return self.provider, self.intent_id, self.paraphrase_id, self.repeat_idx


class ReplayMap(StrictModel):
    version: Literal["wb-recorded-replay-v1"] = VERSION
    phase: Literal["smoke", "main"]
    bindings: Annotated[list[ReplayBinding], Field(min_length=1)]


def live_hash(study: Study, provider: str) -> str:
    cal = study.cal.model_copy(update={"web": study.cal.web.model_copy(update={"mode": "record"})})
    return harness_hash(
        replace(study.calibration, model=cal),
        study.category,
        provider=provider,
        harness="wb",
        intents_hash=study.intents_hash,
    )


def validate_source(
    binding: ReplayBinding, study: Study, engine: Engine, store: RecordingStore, phase: str
) -> None:
    provider = study.cal.provider(binding.provider)
    if provider is None:
        raise ConfigError(f"replay provider {binding.provider} is not configured")
    info = store.inspect(binding.recording, web_contract(study.cal, provider))
    source = {
        "run_key": binding.source_run_key,
        "attempt": binding.source_attempt,
        "intents_hash": study.intents_hash,
    }
    identity = sha256_hex(
        canonical_json({"run_key": binding.source_run_key, "attempt": binding.source_attempt})
    )
    if (
        info["source"] != source
        or info["digest"] != binding.digest
        or binding.recording != identity
    ):
        raise ReplayError("replay source identity, frozen intents or digest mismatch")
    with engine.connect() as conn:
        row = (
            conn.execute(select(t.runs).where(t.runs.c.run_key == binding.source_run_key))
            .mappings()
            .first()
        )
        results = (
            conn.execute(
                select(t.events.c.attributes).where(
                    t.events.c.run_key == binding.source_run_key,
                    t.events.c.attempt == binding.source_attempt,
                    t.events.c.name == "wb.result",
                )
            )
            .scalars()
            .all()
        )
    expected = {
        "provider": binding.provider,
        "intent_id": binding.intent_id,
        "paraphrase_id": binding.paraphrase_id,
        "repeat_idx": binding.repeat_idx,
        "category": study.cat.category.id,
        "phase": phase,
        "harness": "wb",
        "harness_hash": live_hash(study, binding.provider),
    }
    if row is None or any(row[key] != value for key, value in expected.items()):
        raise ReplayError("source run does not match replay slot or current agent configuration")
    if (
        len(results) != 1
        or results[0].get("recording") != binding.recording
        or results[0].get("mode") != "record"
    ):
        raise ReplayError("source attempt has no completed recorded buyer answer")


def export_map(study: Study, jobs: list[Job], engine: Engine, store: RecordingStore) -> ReplayMap:
    if study.cal.web.mode != "record" or not jobs:
        raise ConfigError("replay-map needs a nonempty source plan with web.mode: record")
    bindings = []
    for job in jobs:
        with engine.connect() as conn:
            row = (
                conn.execute(select(t.runs).where(t.runs.c.run_key == job.spec.run_key))
                .mappings()
                .first()
            )
        if row is None or row["status"] != "done":
            raise ReplayError(f"source plan is incomplete: {job.spec.run_key}")
        recording = sha256_hex(
            canonical_json({"run_key": job.spec.run_key, "attempt": row["attempt"]})
        )
        info = store.inspect(recording)
        binding = ReplayBinding.model_validate(
            {
                "provider": job.spec.provider,
                "intent_id": job.spec.intent_id,
                "paraphrase_id": job.spec.paraphrase_id,
                "repeat_idx": job.spec.repeat_idx,
                "source_run_key": job.spec.run_key,
                "source_attempt": row["attempt"],
                "recording": recording,
                "digest": info["digest"],
            }
        )
        validate_source(binding, study, engine, store, job.spec.phase)
        bindings.append(binding)
    return ReplayMap.model_validate({"phase": jobs[0].spec.phase, "bindings": bindings})


def bind_jobs(
    path: Path, study: Study, jobs: list[Job], engine: Engine, store: RecordingStore
) -> tuple[list[Job], dict[str, ReplayBinding]]:
    try:
        mapping = ReplayMap.model_validate(load_yaml(path.resolve()).data)
    except (YamlLoadError, ValidationError, OSError) as exc:
        raise ConfigError(f"invalid replay map: {exc}") from exc
    slots = [b.slot for b in mapping.bindings]
    recordings = [b.recording for b in mapping.bindings]
    if len(set(slots)) != len(slots) or len(set(recordings)) != len(recordings):
        raise ConfigError("replay map contains duplicate slots or reused recordings")
    if not jobs or any(j.spec.phase != mapping.phase for j in jobs):
        raise ConfigError("replay map phase does not match the selected plan")
    names = {j.spec.provider for j in jobs}
    selected = {b.slot: b for b in mapping.bindings if b.provider in names}
    expected = {
        (j.spec.provider, j.spec.intent_id, j.spec.paraphrase_id, j.spec.repeat_idx) for j in jobs
    }
    if set(selected) != expected:
        raise ConfigError("replay map must cover exactly the selected providers' plan slots")
    bound, sources = [], {}
    for job in jobs:
        spec = job.spec
        binding = selected[spec.provider, spec.intent_id, spec.paraphrase_id, spec.repeat_idx]
        validate_source(binding, study, engine, store, mapping.phase)
        spec = replace(
            spec,
            phase=f"{spec.phase}-recorded-replay",
            harness_hash=sha256_hex(
                canonical_json(
                    {"version": VERSION, "agent": spec.harness_hash, "source": binding.model_dump()}
                )
            ),
        )
        bound.append(replace(job, spec=spec))
        sources[spec.run_key] = binding
    return bound, sources
