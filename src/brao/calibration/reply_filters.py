"""Match saved replies within the same dialogue."""

from __future__ import annotations

from collections.abc import Collection, Iterable
from dataclasses import dataclass
from typing import Any

from brao.errors import ConfigError

_VALUES = {"true": True, "yes": True, "false": False, "no": False, "unknown": None}


def question_ids(token: str) -> set[str]:
    """Match a bundled question by its full token or one component."""
    return {token} if token.startswith("~") else {token, *token.split("+")}


@dataclass(frozen=True)
class ReplyFilter:
    turn: str | None
    question: str | None
    events: dict[str, bool | None]

    def applies(self, turn: str, questions: Collection[str]) -> bool:
        return (self.turn is None or self.turn == turn) and (
            self.question is None or self.question in questions
        )

    @property
    def only_unknown(self) -> bool:
        return bool(self.events) and all(value is None for value in self.events.values())


def reply_filters(
    expressions: list[str] | None,
    turns: Collection[str],
    metrics: Collection[str],
    questions: Collection[str],
) -> list[ReplyFilter]:
    result = []
    for expression in expressions or ():
        fields = {}
        for item in expression.split(","):
            key, sep, value = (part.strip() for part in item.partition("="))
            if not sep or not key or not value or "=" in value:
                raise ConfigError("--where expects comma-separated key=value conditions")
            if key in fields:
                raise ConfigError(
                    f"duplicate --where key {key!r}. Repeat --where for another step."
                )
            fields[key] = value
        turn = fields.pop("turn", None)
        question = fields.pop("question", None)
        if turn is None and question is None:
            raise ConfigError("--where needs turn=NUMBER, turn=final or question=MODULE")
        if turn is not None and turn not in turns:
            raise ConfigError(f"unknown --where turn {turn!r}. Choose from " + ", ".join(turns))
        if question is not None and question not in questions:
            raise ConfigError(
                f"no saved --where question ID {question!r}. Choose from "
                + ", ".join(sorted(questions))
                + ". Use turn=final alone for the final outcome."
            )
        events = {}
        for key, value in fields.items():
            if key not in metrics:
                raise ConfigError(
                    f"unknown --where event {key!r}. Choose from " + ", ".join(metrics)
                )
            if value.lower() not in _VALUES:
                raise ConfigError(f"--where {key} expects true, false, yes, no or unknown")
            events[key] = _VALUES[value.lower()]
        result.append(ReplyFilter(turn, question, events))
    return result


def cohort_summary(
    turn: str, metric: str, expressions: list[str], values: Iterable[bool | None]
) -> dict[str, Any]:
    """Report the target outcome before --outcome and pagination. No causal inference."""
    outcomes = list(values)
    n = len(outcomes)
    hits, unknown = outcomes.count(True), outcomes.count(None)
    return {
        "where": expressions,
        "turn": turn,
        "metric": metric,
        "total": n,
        "hits": hits,
        "misses": n - hits - unknown,
        "unknown": unknown,
        "rate_pct": [100 * hits / n, 100 * (hits + unknown) / n] if n else None,
    }
