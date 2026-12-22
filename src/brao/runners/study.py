"""Runtime settings shared by buyer dialogues and fixed case panels."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

from brao.answer.mentions import RECOMMENDATION_RULE, MentionTarget, alias_design
from brao.budget.pricing import Pricing
from brao.category.commands import AgentPack, Pack
from brao.category.dialogues import BuyerTurn
from brao.category.intents import Intent, read_jsonl
from brao.category.mentioned_competitors import VENDOR_ROLES, Ending
from brao.config.calibration import CalibrationConfig, PanelConfig, StudySettings
from brao.config.category import RequirementsFile
from brao.config.entities import EntitiesFile
from brao.config.hashing import file_sha256
from brao.config.loader import LoadedConfig, resolve_runtime, validate_path
from brao.config.pricing import PricingFile
from brao.errors import ConfigError
from brao.prompts import read_template, template_path
from brao.vendors.match import VendorMatcher


@dataclass(frozen=True)
class Study:
    calibration: LoadedConfig
    pack: AgentPack
    intents: list[Intent]  # the frozen intents, in file order
    intents_hash: str  # sha256 of the frozen intents file
    pricing: Pricing  # calibration budget.pricing
    extractor_prompt: str  # post-response extraction; never sent to the buyer agent

    kind: str = "calibration"
    buyer_turns: dict[str, BuyerTurn] = field(default_factory=dict)

    buyer_prefixes: dict[str, str] = field(default_factory=dict)
    buyer_skipped: frozenset[str] = frozenset()

    # Exact attempt numbers authorized for exhausted connection failures on this invocation.
    connection_retry_limits: dict[str, int] = field(default_factory=dict)
    # After observing this arm and repeat. Frozen templates stay available.
    buyer_endings: dict[str, Ending] = field(default_factory=dict)
    mention_target: MentionTarget | None = None
    alias_version: int = 1
    fixed_paired_mode: str | None = None

    @property
    def mention_design(self) -> dict[str, str]:
        return (
            self.mention_target.design if self.mention_target else alias_design(self.alias_version)
        )

    def product_matcher(self) -> VendorMatcher:
        target = self.mention_target
        return VendorMatcher(
            self.pack.vendors,
            exact_names=target is not None and not target.legacy,
            legacy_aliases=self.alias_version == 1,
            legacy_groups=(target.product_version < 5 if target else self.alias_version < 3),
        )

    def extraction_template(self, roles: str | None = None) -> str:
        """Use the same criteria for estimation and execution, including named closings."""
        template = roles or self.extractor_prompt
        # Contextual protocols already include their criteria in the role instructions.
        if self.mention_target is None and self.alias_version >= 4:
            return RECOMMENDATION_RULE + "\n\n" + template
        return template

    def vendor_role_template(self, intent_id: str) -> str | None:
        turn = self.buyer_turns.get(intent_id)
        return (
            VENDOR_ROLES
            if turn and (turn.discover_vendors or (turn.mentioned_comparison and not turn.final))
            else None
        )

    def attempt_limit(self, run_key: str) -> int:
        return self.connection_retry_limits.get(run_key, 3)

    @property
    def cal(self) -> CalibrationConfig:
        model = self.calibration.model
        assert isinstance(model, CalibrationConfig)
        return model

    @property
    def cat(self) -> StudySettings:
        return self.pack.model

    @property
    def category(self) -> LoadedConfig:
        return self.pack.config


def load_study(path: Path) -> Study:
    """Validate a fixed panel and load its registry and frozen cases."""
    report = validate_path(path)
    if report.failed():
        problems = "; ".join(issue.format() for issue in report.errors[:5])
        raise ConfigError(f"{path}: invalid config ({problems}); run `brao validate {path}`")
    root = report.files[report.path]
    cfg = root.model
    if not isinstance(cfg, PanelConfig):
        raise ConfigError(f"{path}: expected a panel config, got a {root.kind.value} config")
    cal = resolve_runtime(root, report.files[root.resolve(cfg.provider_config)])
    entities = report.files[root.resolve(cfg.category.entities)].model
    requirements = report.files[root.resolve(cfg.requirements)].model
    assert isinstance(entities, EntitiesFile)
    vendors = entities.registry
    assert isinstance(requirements, RequirementsFile)
    pack = Pack(root, cfg, vendors, requirements)
    frozen = cfg.intents.frozen
    if frozen is None:
        raise ConfigError(
            f"{root.path}: supply a frozen intent catalog with its path and SHA-256 digest"
        )
    intents_path = root.resolve(frozen.path)
    intents_hash = file_sha256(intents_path)
    if intents_hash != frozen.sha256:
        raise ConfigError(f"{intents_path} changed after it was frozen (sha256 mismatch)")
    pricing_path = root.resolve(cfg.budget.pricing)
    prices = report.files[pricing_path].model
    assert isinstance(prices, PricingFile)
    answer = pack.model.answer
    try:
        items = read_jsonl(intents_path)
    except (ValueError, TypeError) as exc:
        raise ConfigError(f"invalid frozen intents file {intents_path}: {exc}") from exc
    policy = cfg.intents.shortlist_request
    expected_policy = policy.model_dump() if policy else None
    if any(item.request_policy != expected_policy for item in items):
        raise ConfigError("shortlist_request differs from the frozen panel; freeze a new panel")
    return Study(
        calibration=replace(root, model=cal),
        pack=pack,
        intents=items,
        intents_hash=intents_hash,
        pricing=Pricing(prices),
        extractor_prompt=read_template(
            template_path("shortlist_extractor", root.path, answer.extractor_prompt)
        ),
    )
