"""Validate the confidence level for a new or resumed study."""

from typing import Any

from brao.config.base import DEFAULT_CONFIDENCE
from brao.errors import ConfigError


def error_probability(confidence: float) -> float:
    if not 0 < confidence < 100:
        raise ConfigError("--confidence must be strictly between 0 and 100")
    return (100 - confidence) / 100


def confidence_fields(
    requested: float | None,
    frozen: dict[str, Any] | None,
    *,
    default: float = DEFAULT_CONFIDENCE,
) -> dict[str, float]:
    if frozen is not None and "confidence" not in frozen:
        raise ConfigError("The saved plan is missing its confidence level.")
    level = frozen["confidence"] if frozen is not None else default
    if requested is not None:
        if frozen is not None and requested != level:
            raise ConfigError(f"The frozen plan uses {level:g}% confidence. Use a new study name.")
        level = requested
    error_probability(level)
    return {"confidence": level}
