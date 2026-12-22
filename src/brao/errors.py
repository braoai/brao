"""Exit codes and the exception hierarchy shared by the CLI and library code."""

from __future__ import annotations

from enum import IntEnum
from typing import ClassVar


class ExitCode(IntEnum):
    OK = 0
    ERROR = 1
    CONFIG_ERROR = 2
    CHECKPOINT = 3  # human action needed: fact confirmation or budget approval
    BUDGET_CAP = 4


class BraoError(Exception):
    """Base class for errors that end a CLI command with a specific exit code."""

    exit_code: ClassVar[ExitCode] = ExitCode.ERROR


class ProvidersUnavailable(BraoError):
    """Unavailable buyer, extractor or search services reported by a collection stage."""

    def __init__(self, message: str, providers: set[str]) -> None:
        super().__init__(message)
        self.providers = providers


class ConfigError(BraoError):
    exit_code = ExitCode.CONFIG_ERROR


class CheckpointRequired(BraoError):
    exit_code = ExitCode.CHECKPOINT


class BudgetCapReached(BraoError):
    exit_code = ExitCode.BUDGET_CAP


class ReservationDenied(BudgetCapReached):
    """The shared allowance refused a reservation before the external call."""


class SnapshotUnavailable(Exception):
    """Stop before a transient source failure can become experimental evidence."""


class ProviderCapReached(BudgetCapReached):
    """One provider's cap: that provider stops, the others go on."""

    def __init__(self, message: str, provider: str) -> None:
        super().__init__(message)
        self.provider = provider


class NotImplementedYet(BraoError):
    """A CLI command that exists as a stub until its milestone lands."""

    def __init__(self, command: str, milestone: str) -> None:
        super().__init__(f"`{command}` is not implemented yet")
        self.command = command
        self.milestone = milestone
