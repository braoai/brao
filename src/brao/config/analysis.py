"""Contrasts of assigned scenarios or reviewed question orders, declared before collection."""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from brao.config.base import NonEmptyStr, StrictModel


class PrimaryComparison(StrictModel):
    a: NonEmptyStr | None = None
    b: NonEmptyStr | None = None
    scope: Literal["paths", "openings"] = "paths"
    metric: NonEmptyStr
    turn: Literal["final"] | Annotated[int, Field(gt=0, strict=True)] = "final"

    @model_validator(mode="after")
    def check_pair(self) -> Self:
        if self.b is not None and (self.a is None or self.a == self.b):
            raise ValueError("specify a distinct a before b")
        return self


class AnalysisPlan(StrictModel):
    method: Literal["fixed", "sequential"] = "fixed"
    confidence: float | None = Field(default=None, gt=0, lt=100)
    half_width_pp: float | None = Field(default=None, gt=0, lt=100)
    repeats: int | None = Field(default=None, gt=0, strict=True)
    primary_comparisons: list[PrimaryComparison] = Field(min_length=1)

    @model_validator(mode="after")
    def check_target(self) -> Self:
        if self.method == "fixed" and self.repeats and self.half_width_pp:
            raise ValueError("fixed analysis accepts either repeats or half_width_pp")
        return self
