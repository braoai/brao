"""Config models and validation (`brao validate`)."""

from typing import TYPE_CHECKING, Any

from brao.config.issues import ConfigIssue, Severity

if TYPE_CHECKING:
    from brao.config.loader import ConfigKind, LoadedConfig, ValidationReport, validate_path

__all__ = [
    "ConfigIssue",
    "ConfigKind",
    "LoadedConfig",
    "Severity",
    "ValidationReport",
    "validate_path",
]


def __getattr__(name: str) -> Any:
    # The loader registers buyer models which themselves import config.base.
    if name in {"ConfigKind", "LoadedConfig", "ValidationReport", "validate_path"}:
        from brao.config import loader

        return getattr(loader, name)
    raise AttributeError(name)
