"""Configuration for page experiments with a frozen case panel (page-check.yaml)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from brao.config.base import (
    DistinctList,
    FileRef,
    HttpUrl,
    Name,
    NonEmptyStr,
    NonNegativeInt,
    OpenFraction,
    PositiveInt,
    Probability,
    ProviderName,
    ProvidersSelection,
    RefKind,
    RelPath,
    StrictModel,
    TelemetryOff,
    Version,
    sqlite_path,
)
from brao.config.calibration import Budget, Storage


class CheckInfo(StrictModel):
    name: Name
    seed: int
    panel: RelPath
    proposal_prompt: RelPath | None = None
    review_prompt: RelPath | None = None
    governance: RelPath


class Crawl(StrictModel):
    same_site_depth: NonNegativeInt
    max_pages: PositiveInt


class Target(StrictModel):
    vendor: NonEmptyStr  # id in entities.yml (checked by the loader)
    url: HttpUrl | None = None
    hypothesis: RelPath | None = None
    crawl: Crawl

    @model_validator(mode="after")
    def _page_source(self) -> Target:
        if (self.url is None) == (self.hypothesis is None):
            raise ValueError("choose target.url or target.hypothesis")
        return self


class HypothesisPage(StrictModel):
    url: HttpUrl = Field(description="Final URL of the page to test in graybox.")
    control: RelPath = Field(
        description="Original UTF-8 HTML, Markdown or text file, relative to this YAML file."
    )
    variant: RelPath | None = Field(
        default=None, description="Edited UTF-8 file in the control format. Required for HTML."
    )


class PageHypothesis(StrictModel):
    """One hypothesis tested as a single coordinated change to the listed pages."""

    id: Name
    proposal: NonEmptyStr = Field(description="The change and the expected buyer outcome.")
    pages: list[HypothesisPage] = Field(min_length=1)

    @model_validator(mode="after")
    def _distinct_urls(self) -> PageHypothesis:
        from brao.web.http import public_url

        urls = [public_url(page.url) for page in self.pages]
        if len(set(urls)) != len(urls):
            raise ValueError("each hypothesis page needs a distinct fetch URL")
        return self

    def file_refs(self) -> list[FileRef]:
        refs = []
        for i, page in enumerate(self.pages):
            refs.append(FileRef(("pages", i, "control"), page.control, RefKind.INPUT))
            if page.variant is not None:
                refs.append(FileRef(("pages", i, "variant"), page.variant, RefKind.INPUT))
        return refs


class Facts(StrictModel):
    sheet: RelPath


class DevTestSplit(StrictModel):
    dev: OpenFraction
    test: OpenFraction

    @model_validator(mode="after")
    def _sums_to_one(self) -> DevTestSplit:
        if abs(self.dev + self.test - 1) > 1e-9:
            raise ValueError("dev + test must equal 1")
        return self


class Cases(StrictModel):
    n: PositiveInt
    ids: DistinctList[NonEmptyStr] | None = None
    # Optional ICP focus: persona dimensions and/or `requirements` -> allowed values.
    filter: dict[str, DistinctList[NonEmptyStr]] | None = None
    split: DevTestSplit

    @model_validator(mode="after")
    def _matches_ids(self) -> Cases:
        if self.ids is not None and len(self.ids) != self.n:
            raise ValueError("cases.n must match the number of explicit cases.ids")
        return self


class Measurement(StrictModel):
    providers: DistinctList[ProviderName]
    repeats: PositiveInt


class Diagnosis(StrictModel):
    providers: ProvidersSelection
    repeats: PositiveInt
    reference_competitors: PositiveInt
    extractor_precision_min: Probability


class ExposedPrefixes(StrictModel):
    screen: PositiveInt
    confirm: PositiveInt


class ExperimentBootstrap(StrictModel):
    B: PositiveInt
    cluster: Literal["intent"]


class Experiment(StrictModel):
    providers: ProvidersSelection
    max_variants: PositiveInt  # the user decides how many variants to test (no fixed cap)
    fork: Literal["first_exposure"]
    mode: Literal["screen", "confirm"]
    min_exposed_prefixes: ExposedPrefixes
    low_exposure_threshold: Probability
    forced_exposure_scenario: bool
    familywise_alpha: float = Field(default=0.10, gt=0, lt=1)
    permutations: PositiveInt
    bootstrap: ExperimentBootstrap


class CheckReport(StrictModel):
    out: RelPath
    formats: DistinctList[Literal["md", "html", "json"]]


class CheckConfig(StrictModel):
    version: Version
    check: CheckInfo
    target: Target
    facts: Facts | None = None
    cases: Cases
    measurement: Measurement
    diagnosis: Diagnosis
    experiment: Experiment
    budget: Budget
    storage: Storage
    report: CheckReport
    telemetry: TelemetryOff = False

    def file_refs(self) -> list[FileRef]:
        refs = [
            FileRef(("check", "panel"), self.check.panel, RefKind.INPUT),
            FileRef(("check", "governance"), self.check.governance, RefKind.INPUT),
            *(
                FileRef(("check", key), path, RefKind.INPUT)
                for key, path in (
                    ("proposal_prompt", self.check.proposal_prompt),
                    ("review_prompt", self.check.review_prompt),
                )
                if path is not None
            ),
            FileRef(("budget", "pricing"), self.budget.pricing, RefKind.INPUT),
            FileRef(("storage", "url"), sqlite_path(self.storage.url), RefKind.OUTPUT),
            FileRef(("storage", "blobs"), self.storage.blobs, RefKind.OUTPUT),
            FileRef(("report", "out"), self.report.out, RefKind.OUTPUT),
        ]
        if self.facts is not None:
            refs.append(FileRef(("facts", "sheet"), self.facts.sheet, RefKind.INPUT))
        if self.target.hypothesis is not None:
            refs.append(FileRef(("target", "hypothesis"), self.target.hypothesis, RefKind.INPUT))
        return refs
