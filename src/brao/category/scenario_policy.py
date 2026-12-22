"""One buyer trajectory per start, drawn from priorities or observed survey prefixes."""

from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, Field, ValidationError
from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

from brao.config.base import Id, Name, StrictModel, distinct
from brao.config.hashing import canonical_json, sha256_hex
from brao.errors import ConfigError

STOP = "@stop"
CLOSING = "@decision"
CONTINUE = "@continue"
SCENARIO_METHOD = "buyer-scenarios-v2"


class SurveyPath(StrictModel):
    topics: Annotated[list[Id], AfterValidator(distinct)]
    ending: Id = Field(description="continue to the next module, stop, or ask a named closing")
    count: int = Field(gt=0, strict=True)


class SurveyPaths(StrictModel):
    version: Literal[1]
    study: Name
    paths: list[SurveyPath] = Field(min_length=1)
    incomplete_responses: int = Field(default=0, ge=0, strict=True)
    stop_offered: bool = Field(default=False, strict=True)

    @property
    def permits_stop(self) -> bool:
        return self.stop_offered or any(path.ending == "stop" for path in self.paths)

    @classmethod
    def load(cls, path: Path) -> SurveyPaths:
        try:
            return cls.model_validate(YAML(typ="safe").load(path.read_text(encoding="utf-8")))
        except (OSError, YAMLError, ValidationError, UnicodeError) as exc:
            raise ConfigError(f"cannot read survey paths from {path}: {exc}") from exc

    def continuations(self, prefix: list[str]) -> dict[str, int]:
        weights: Counter[str] = Counter()
        for row in self.paths:
            if row.topics[: len(prefix)] == prefix:
                next_step = (
                    row.topics[len(prefix)] if len(row.topics) > len(prefix) else "@" + row.ending
                )
                weights[next_step] += row.count
        return dict(sorted(weights.items()))


def draw(weights: dict[str, int], seed: int, start: int, prefix: list[str]) -> str:
    """Integer weights keep their empirical ratios after eligibility filtering."""
    position = random.Random(sha256_hex(canonical_json([seed, start, prefix]))).randrange(
        sum(weights.values())
    )
    for key, weight in sorted(weights.items()):
        if position < weight:
            return key
        position -= weight
    raise AssertionError("weighted draw exhausted its choices")


@dataclass
class SurveyJourney:
    snapshot: SurveyPaths
    before: list[str]
    after: list[str]
    ending: str

    def paths(self) -> Iterator[tuple[list[str], str, int]]:
        for path in self.snapshot.paths:
            topics = [*self.before, *path.topics]
            if path.ending == "continue":
                yield topics + self.after, self.ending, path.count
            else:
                yield topics, path.ending, path.count


def survey_journey(design: dict[str, Any], scenario: str) -> SurveyJourney | None:
    if snapshot := design.get("survey"):
        return SurveyJourney(SurveyPaths.model_validate(snapshot), [], [], "stop")
    modules = design.get("survey_modules", {})
    if not modules:
        return None
    priority = design["priorities"][scenario]
    for i, key in enumerate(priority):
        if key in modules:
            return SurveyJourney(
                SurveyPaths.model_validate(modules[key]),
                priority[:i],
                priority[i + 1 :],
                design["scenario_endings"][scenario],
            )
    return None


def assigned_paths(design: dict[str, Any], scenario: str) -> Iterator[tuple[list[str], str, int]]:
    if journey := survey_journey(design, scenario):
        yield from journey.paths()
    else:
        yield design["priorities"][scenario], design["scenario_endings"][scenario], 1


def write_survey(path: Path, survey: SurveyPaths) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    from brao.calibration.report_folder import write_text

    write_text(path, json.dumps(survey.model_dump(), indent=2, ensure_ascii=False) + "\n")
