"""Load and validate brao configs.

Three passes, all issues collected (never stop at the first one):

1. raw YAML: secret scan and `<placeholder>` scan on every scalar;
2. schema: one pydantic model per file (`extra="forbid"`, typed values, local invariants);
3. references and cross-file checks, in a separate pass with their own positioned issues
   (pydantic skips `model_validator`s once any field fails, so cross-checks do not live there).

File references are resolved relative to the file that contains them, never to the working
directory.
"""

from __future__ import annotations

import difflib
import hashlib
import os
import re
import types
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, TypeVar, Union, get_args, get_origin

from pydantic import BaseModel, ValidationError

from brao.config.base import (
    FileRef,
    RefKind,
    StrictModel,
    find_placeholders,
    has_placeholder,
)
from brao.config.briefs import BriefStudy, MentionedComparisonModule
from brao.config.calibration import (
    CalibrationConfig,
    Design,
    PanelConfig,
    Provider,
    ProviderConfig,
    ProviderTools,
    StudyInfo,
    StudySettings,
    model_provider,
)
from brao.config.category import EntityRegistry, RequirementsFile, train_size
from brao.config.check import CheckConfig, PageHypothesis
from brao.config.entities import EntitiesFile
from brao.config.facts import FactSheet
from brao.config.governance import REGEX_SECTIONS, GovernanceConfig
from brao.config.issues import ConfigIssue, Loc, Severity, display_path, format_loc
from brao.config.pricing import PricingFile
from brao.config.yaml_io import YamlDoc, YamlLoadError, load_yaml
from brao.prompts import placeholders
from brao.redact import looks_like_secret, register_secret_env
from brao.vendors.names import normalize_name


class ConfigKind(StrEnum):
    PANEL = "panel"
    PROVIDERS = "providers"
    CHECK = "check"
    HYPOTHESIS = "hypothesis"
    STUDY = "study"
    GOVERNANCE = "governance"
    FACTS = "facts"
    ENTITIES = "entities"
    REQUIREMENTS = "requirements"
    PRICING = "pricing"


# A registry may also declare groups. detect_kind uses the remaining keys to
# distinguish it from a requirements file.
_SIGNATURES: dict[ConfigKind, frozenset[str]] = {
    ConfigKind.STUDY: frozenset({"modules", "scenarios"}),
    ConfigKind.PANEL: frozenset({"intents", "design"}),
    ConfigKind.PROVIDERS: frozenset({"providers", "web"}),
    ConfigKind.CHECK: frozenset({"check", "target"}),
    ConfigKind.HYPOTHESIS: frozenset({"proposal", "pages"}),
    ConfigKind.GOVERNANCE: frozenset({"edits", "always_reject"}),
    ConfigKind.FACTS: frozenset({"vendor", "status"}),
    ConfigKind.ENTITIES: frozenset({"entities"}),
    ConfigKind.REQUIREMENTS: frozenset({"groups"}),
    ConfigKind.PRICING: frozenset({"currency"}),
}

_MODELS: dict[ConfigKind, type[StrictModel]] = {
    ConfigKind.STUDY: BriefStudy,
    ConfigKind.PANEL: PanelConfig,
    ConfigKind.PROVIDERS: ProviderConfig,
    ConfigKind.CHECK: CheckConfig,
    ConfigKind.HYPOTHESIS: PageHypothesis,
    ConfigKind.GOVERNANCE: GovernanceConfig,
    ConfigKind.FACTS: FactSheet,
    ConfigKind.ENTITIES: EntitiesFile,
    ConfigKind.REQUIREMENTS: RequirementsFile,
    ConfigKind.PRICING: PricingFile,
}

# Keys that would hold a secret value: secrets live only in the environment (`*_env` keys).
_SECRET_KEY = re.compile(
    r"^(?:api_?key|secret|token|password|passwd|access_key|secret_key)$"
    r"|_(?:api_?key|secret|token|password)$",
    re.IGNORECASE,
)
_NULL_TAG = "tag:yaml.org,2002:null"


def detect_kind(data: dict[str, Any]) -> list[ConfigKind]:
    """Kinds that fit the top-level keys: a unique signature match, else the best key overlap.

    The fallback keeps a typo in one top-level key (`targe:`) from hiding which kind the file is,
    so the schema pass can report the typo itself.
    """
    keys = set(data)
    exact = [kind for kind, signature in _SIGNATURES.items() if signature <= keys]
    if len(exact) == 1:
        return exact
    scores = {kind: len(keys & _top_level_keys(kind)) / len(keys) for kind in ConfigKind}
    best = max(scores.values(), default=0.0)
    winners = [kind for kind, score in scores.items() if score == best]
    if best >= 0.5 and len(winners) == 1:
        return winners
    return exact


def _top_level_keys(kind: ConfigKind) -> set[str]:
    return {info.alias or name for name, info in _MODELS[kind].model_fields.items()}


@dataclass(frozen=True)
class LoadedConfig:
    kind: ConfigKind
    doc: YamlDoc
    model: StrictModel | None  # None when schema validation failed

    @property
    def path(self) -> Path:
        return self.doc.path

    @property
    def base_dir(self) -> Path:
        return self.doc.path.parent

    def resolve(self, value: str) -> Path:
        """Resolve a file reference written in this config (relative to the config's folder)."""
        # A study can live under the agent's linked skill directory. Follow that
        # directory before applying relative references such as ../../../examples.
        return Path(os.path.normpath(self.base_dir.resolve() / value))


@dataclass
class ValidationReport:
    path: Path
    kind: ConfigKind | None
    issues: list[ConfigIssue]
    files: dict[Path, LoadedConfig]

    @property
    def errors(self) -> list[ConfigIssue]:
        return [i for i in self.issues if i.severity is Severity.ERROR]

    @property
    def warnings(self) -> list[ConfigIssue]:
        return [i for i in self.issues if i.severity is Severity.WARNING]

    @property
    def infos(self) -> list[ConfigIssue]:
        return [i for i in self.issues if i.severity is Severity.INFO]

    def failed(self, *, strict: bool = False) -> bool:
        return bool(self.errors) or (strict and bool(self.warnings))

    def configs(self, kind: ConfigKind) -> list[LoadedConfig]:
        return [c for c in self.files.values() if c.kind is kind]


def resolve_runtime(root: LoadedConfig, tools: LoadedConfig) -> CalibrationConfig:
    """Combine the study's model choices with only their matching provider profiles."""
    cfg = root.model
    profiles = tools.model
    assert isinstance(cfg, StudySettings)
    assert isinstance(profiles, ProviderConfig)
    providers = []
    by_name: dict[str, ProviderTools] = {p.name: p for p in profiles.providers}
    for choice in cfg.models:
        profile = by_name.get(choice.provider)
        if profile is None or profile.blackbox is None:
            continue
        wb = profile.whitebox
        if wb and wb.system_prompt:
            wb = wb.model_copy(update={"system_prompt": str(tools.resolve(wb.system_prompt))})
        providers.append(
            Provider(
                name=choice.provider,
                model=choice.assistant,
                reasoning=choice.reasoning,
                api_key_env=profile.api_key_env,
                blackbox=profile.blackbox,
                graybox=profile.graybox,
                whitebox=wb,
            )
        )
    design = Design(concurrency=profiles.concurrency, agreement=cfg.agreement)
    runtime = CalibrationConfig(
        experiment=StudyInfo(name=cfg.name, seed=cfg.seed),
        providers=providers,
        roles={m.provider: m for m in cfg.models},
        profiles=by_name,
        search_engines=profiles.search_engines,
        web=profiles.web.model_copy(
            update={"snapshot_dir": str(tools.resolve(profiles.web.snapshot_dir))}
        ),
        design=design,
        budget=cfg.budget,
        storage=cfg.storage,
        report=cfg.report,
    )
    if isinstance(cfg, PanelConfig):
        runtime = runtime.model_copy(
            update={
                "design": design.model_copy(
                    update={"pilot": cfg.design.pilot, "repeats": cfg.design.repeats}
                ),
                "reliability": cfg.reliability,
            }
        )
    return runtime


def validate_path(
    path: Path, kind: ConfigKind | None = None, *, follow_refs: bool = True
) -> ValidationReport:
    """Validate a config and, by default, its referenced files."""
    return _Validator().run(path, kind, follow_refs=follow_refs)


# --- internals ---------------------------------------------------------------------------------


@dataclass
class _Pack:
    """A panel and any references that passed validation."""

    panel: PanelConfig
    vendors: EntityRegistry | None
    requirements: RequirementsFile | None

    @property
    def vendor_ids(self) -> list[str] | None:
        return [v.id for v in self.vendors.vendors] if self.vendors else None

    @property
    def requirement_ids(self) -> set[str] | None:
        if self.requirements is None:
            return None
        return {r.id for group in self.requirements.groups.values() for r in group}


@dataclass
class _Validator:
    issues: list[ConfigIssue] = field(default_factory=list)
    files: dict[Path, LoadedConfig] = field(default_factory=dict)
    failed_paths: set[Path] = field(default_factory=set)
    expanded: set[Path] = field(default_factory=set)

    def run(self, path: Path, kind: ConfigKind | None, *, follow_refs: bool) -> ValidationReport:
        root = self._load(path, kind)
        if root is not None and follow_refs:
            self._expand(root, is_root=True)
        self.issues.sort(key=ConfigIssue.sort_key)
        return ValidationReport(
            path=_norm(path),
            kind=root.kind if root else kind,
            issues=self.issues,
            files=self.files,
        )

    # -- issues --

    def _add(
        self,
        cfg: LoadedConfig,
        severity: Severity,
        loc: Loc,
        message: str,
        code: str,
        *,
        at_key: bool = False,
    ) -> None:
        pos = cfg.doc.locate(loc, at_key=at_key)
        self.issues.append(
            ConfigIssue(severity, message, code, cfg.path, format_loc(loc), pos.line, pos.col)
        )

    def _error(self, cfg: LoadedConfig, loc: Loc, message: str, code: str = "invalid") -> None:
        self._add(cfg, Severity.ERROR, loc, message, code)

    # -- loading --

    def _load(
        self,
        path: Path,
        expected: ConfigKind | None,
        referrer: tuple[LoadedConfig, Loc] | None = None,
    ) -> LoadedConfig | None:
        path = _norm(path)
        if path in self.files:
            cached = self.files[path]
            if expected is not None and cached.kind is not expected and referrer is not None:
                cfg, loc = referrer
                self._error(cfg, loc, f"expected a {expected} config, got a {cached.kind} config")
                return None
            return cached
        if path in self.failed_paths:
            return None
        if not path.is_file():
            if referrer is None:  # referenced files are reported by the reference check
                message = "not a file (a directory)" if path.is_dir() else "file not found"
                self.issues.append(ConfigIssue(Severity.ERROR, message, "missing-file", file=path))
            self.failed_paths.add(path)
            return None
        try:
            doc = load_yaml(path)
        except YamlLoadError as exc:
            self.issues.append(exc.issue)
            self.failed_paths.add(path)
            return None

        detected = detect_kind(doc.data)
        if expected is None:
            if len(detected) != 1:
                found = f" (looks like: {', '.join(detected)})" if detected else ""
                self.issues.append(
                    ConfigIssue(
                        Severity.ERROR,
                        "cannot tell which kind of config this is"
                        f"{found}; pass --kind {{{','.join(k.value for k in ConfigKind)}}}",
                        "kind",
                        file=path,
                        line=1,
                        col=1,
                    )
                )
                self.failed_paths.add(path)
                return None
            kind = detected[0]
        else:
            kind = expected
            if detected and kind not in detected and referrer is not None:
                cfg, loc = referrer
                self._error(
                    cfg,
                    loc,
                    f"expected a {expected} config, this looks like a {detected[0]} config",
                )
                self.failed_paths.add(path)
                return None

        self._scan_scalars(doc, kind)
        model = self._validate_schema(doc, kind)
        if isinstance(model, ProviderConfig):
            register_secret_env(
                *(p.api_key_env for p in model.providers),
                *(e.api_key_env for e in model.search_engines.values()),
            )
        loaded = LoadedConfig(kind, doc, model)
        self.files[path] = loaded
        return loaded

    def _scan_scalars(self, doc: YamlDoc, kind: ConfigKind) -> None:
        for loc, node in doc.scalars():
            value = node.value
            if not isinstance(value, str) or not value:
                continue
            pos = doc.locate(loc)
            where = (doc.path, format_loc(loc), pos.line, pos.col)
            key = loc[-1] if loc and isinstance(loc[-1], str) else ""
            is_null = str(getattr(node.tag, "value", node.tag)) == _NULL_TAG
            if looks_like_secret(value) or (key and _SECRET_KEY.search(key) and not is_null):
                self.issues.append(
                    ConfigIssue(
                        Severity.ERROR,
                        "looks like a secret: configs never hold credentials; set an environment "
                        "variable and reference it by name (e.g. api_key_env: ANTHROPIC_API_KEY)",
                        "secret",
                        *where,
                    )
                )
                continue
            if kind is ConfigKind.GOVERNANCE and loc and loc[0] in REGEX_SECTIONS:
                continue
            if found := find_placeholders(value):
                self.issues.append(
                    ConfigIssue(
                        Severity.WARNING,
                        f"placeholder {', '.join(dict.fromkeys(found))}: fill in before live runs",
                        "placeholder",
                        *where,
                    )
                )

    def _validate_schema(self, doc: YamlDoc, kind: ConfigKind) -> StrictModel | None:
        model_cls = _MODELS[kind]
        try:
            return model_cls.model_validate(doc.data)
        except ValidationError as exc:
            for err in exc.errors(include_url=False, include_input=False, include_context=False):
                self.issues.append(_schema_issue(doc, model_cls, err))
            return None

    # -- expansion: references and cross-file checks --

    def _expand(self, cfg: LoadedConfig, *, is_root: bool = False) -> None:
        if cfg.path in self.expanded:
            return
        self.expanded.add(cfg.path)
        model = cfg.model
        if model is None:
            self._expand_raw(cfg)
            return
        if isinstance(model, ProviderConfig):
            self._provider_tools(cfg, model)
        elif isinstance(model, PanelConfig):
            self._panel(cfg, model)
        elif isinstance(model, BriefStudy):
            self._brief_study(cfg, model)
        elif isinstance(model, CheckConfig):
            self._check(cfg)
        elif isinstance(model, PageHypothesis):
            self._check_refs(cfg, model.file_refs())
        elif isinstance(model, EntitiesFile):
            self._entity_registry(cfg, model.registry)
        elif isinstance(model, RequirementsFile):
            self._requirements(cfg, model)
        elif isinstance(model, FactSheet) and is_root:
            self._add(
                cfg,
                Severity.INFO,
                ("facts",),
                "skipped: the page study checks requirement IDs and the vendor",
                "skipped",
            )

    def _expand_raw(self, cfg: LoadedConfig) -> None:
        """Schema failed: still validate the configs it references, so their errors show too."""
        for loc, kind in _RAW_REFS.get(cfg.kind, ()):
            value = _dig(cfg.doc.data, loc)
            if not isinstance(value, str) or has_placeholder(value):
                continue
            if not cfg.resolve(value).is_file():
                self._error(
                    cfg, loc, f"file not found: {display_path(cfg.resolve(value))}", "missing-file"
                )
                continue
            child = self._ref(cfg, loc, value, kind)
            if child is not None:
                self._expand(child)

    def _check_refs(self, cfg: LoadedConfig, refs: Iterable[FileRef]) -> None:
        for ref in refs:
            if has_placeholder(ref.value):
                continue
            target = cfg.resolve(ref.value)
            shown = display_path(target)
            if ref.kind is RefKind.INPUT:
                if not target.exists():
                    self._error(cfg, ref.loc, f"file not found: {shown}", "missing-file")
                elif not target.is_file():
                    self._error(cfg, ref.loc, f"not a file: {shown}", "missing-file")
            elif ref.kind is RefKind.ARTIFACT and not target.exists():
                self._add(
                    cfg,
                    Severity.INFO,
                    ref.loc,
                    f"not created yet: {shown} ({ref.hint})",
                    "artifact-missing",
                )

    def _ref(
        self, cfg: LoadedConfig, loc: Loc, value: str, kind: ConfigKind
    ) -> LoadedConfig | None:
        if has_placeholder(value):
            return None
        return self._load(cfg.resolve(value), kind, referrer=(cfg, loc))

    def _study_inputs(
        self, cfg: LoadedConfig, model: StudySettings
    ) -> tuple[CalibrationConfig | None, EntityRegistry | None, PricingFile | None]:
        refs = [
            FileRef(("provider_config",), model.provider_config, RefKind.INPUT),
            FileRef(("category", "entities"), model.category.entities, RefKind.INPUT),
            FileRef(("budget", "pricing"), model.budget.pricing, RefKind.INPUT),
        ]
        if prompt := model.answer.extractor_prompt:
            loc = ("answer", "extractor_prompt")
            refs.append(FileRef(loc, prompt, RefKind.INPUT))
            path = cfg.resolve(prompt)
            if path.is_file() and not has_placeholder(prompt):
                try:
                    keys = placeholders(path.read_text(encoding="utf-8-sig"))
                except (OSError, UnicodeError):
                    self._error(cfg, loc, "cannot read extractor prompt as UTF-8")
                else:
                    if keys != {"category", "answer"}:
                        self._error(
                            cfg, loc, "use exactly the {category} and {answer} placeholders"
                        )
        self._check_refs(cfg, refs)
        vendor_cfg = self._ref(
            cfg, ("category", "entities"), model.category.entities, ConfigKind.ENTITIES
        )
        if vendor_cfg:
            self._expand(vendor_cfg)
        entities = _model_of(vendor_cfg, EntitiesFile)
        vendors = entities.registry if entities else None
        prices = _model_of(
            self._ref(cfg, ("budget", "pricing"), model.budget.pricing, ConfigKind.PRICING),
            PricingFile,
        )
        tools = self._ref(cfg, ("provider_config",), model.provider_config, ConfigKind.PROVIDERS)
        if tools:
            self._expand(tools)
        profiles = _model_of(tools, ProviderConfig)
        if tools is None or profiles is None:
            return None, vendors, prices
        by_name = {p.name: p for p in profiles.providers}
        for index, roles in enumerate(model.models):
            for role in ("assistant", "buyer", "extractor", "verifier"):
                selected = getattr(roles, role)
                if selected is None:
                    continue
                name = model_provider(selected)
                if name not in by_name:
                    self._error(
                        cfg,
                        ("models", index, role),
                        f"missing provider settings for {name} in {model.provider_config}",
                        "unknown-ref",
                    )
                elif role == "assistant" and by_name[name].blackbox is None:
                    self._error(
                        cfg,
                        ("models", index, role),
                        f"set blackbox options for {name} in {model.provider_config}",
                        "unknown-ref",
                    )
                if prices and selected not in prices.models:
                    self._add(
                        cfg,
                        Severity.WARNING,
                        ("models", index, role),
                        f"no price for '{selected}' in pricing.yaml",
                        "unpriced",
                    )
        return resolve_runtime(cfg, tools), vendors, prices

    def _panel(
        self, cfg: LoadedConfig, model: PanelConfig
    ) -> tuple[CalibrationConfig | None, _Pack]:
        cal, vendors, pricing = self._study_inputs(cfg, model)
        refs = [FileRef(("requirements",), model.requirements, RefKind.INPUT)]
        if frozen := model.intents.frozen:
            refs.append(FileRef(("intents", "frozen", "path"), frozen.path, RefKind.INPUT))
            target = cfg.resolve(frozen.path)
            if (
                target.is_file()
                and hashlib.sha256(target.read_bytes()).hexdigest() != frozen.sha256
            ):
                self._error(
                    cfg,
                    ("intents", "frozen", "sha256"),
                    f"{display_path(target)} changed after it was frozen",
                    "frozen-changed",
                )
        self._check_refs(cfg, refs)
        reqs = self._ref(cfg, ("requirements",), model.requirements, ConfigKind.REQUIREMENTS)
        if reqs:
            self._expand(reqs)
        if cal and pricing:
            self._unpriced(cfg, cal, pricing)
        n_train = train_size(model.intents.n, model.intents.split.train)
        if model.design.pilot.intents > n_train:
            self._error(
                cfg,
                ("design", "pilot", "intents"),
                f"the pilot uses train cases only; the panel has {n_train}",
            )
        return cal, _Pack(model, vendors, _model_of(reqs, RequirementsFile))

    def _entity_registry(self, cfg: LoadedConfig, model: EntityRegistry) -> None:
        domain_owner: dict[str, str] = {}
        for vendor in model.vendors:
            loc: Loc = ("entities", vendor.id)
            for d_index, domain in enumerate(vendor.domains):
                owner = domain_owner.setdefault(domain, vendor.id)
                if owner != vendor.id:
                    self._error(
                        cfg,
                        (*loc, "domains", d_index),
                        f"domain '{domain}' already belongs to '{owner}'",
                    )
            if not vendor.domains and not vendor.url_patterns:
                self._add(
                    cfg,
                    Severity.WARNING,
                    loc,
                    f"entity '{vendor.id}' has neither domains nor url_patterns: "
                    "URLs can never be matched to it",
                    "unmatchable",
                )

    def _requirements(self, cfg: LoadedConfig, model: RequirementsFile) -> None:
        owner: dict[str, str] = {}
        for group, items in model.groups.items():
            for index, req in enumerate(items):
                if req.id in owner:
                    self._error(
                        cfg,
                        ("groups", group, index, "id"),
                        f"duplicate requirement id '{req.id}' (first in group '{owner[req.id]}')",
                    )
                else:
                    owner[req.id] = group

    def _provider_tools(self, cfg: LoadedConfig, model: ProviderConfig) -> None:
        names = {p.name for p in model.providers}
        for index, provider in enumerate(model.providers):
            wb = provider.whitebox
            if wb is None:
                continue
            loc: Loc = ("providers", index, "whitebox")
            if wb.search not in model.search_engines:
                self._error(
                    cfg,
                    (*loc, "search"),
                    f"search engine '{wb.search}' is not configured in search_engines",
                    "unknown-ref",
                )
            if wb.system_prompt:
                self._check_refs(
                    cfg, [FileRef((*loc, "system_prompt"), wb.system_prompt, RefKind.INPUT)]
                )
        if not model.web.fetcher.respect_robots:
            self._add(
                cfg,
                Severity.WARNING,
                ("web", "fetcher", "respect_robots"),
                "robots.txt is ignored: brao respects it by default",
                "polite",
            )
        serp = model.search_engines.get("google_serp")
        if serp is not None and serp.provider is None:
            self._error(
                cfg,
                ("search_engines", "google_serp"),
                "provider is required: the SERP API provider that serves Google results",
            )
        for key in model.concurrency:
            if key not in names:
                self._error(
                    cfg,
                    ("concurrency", key),
                    f"'{key}' is not one of the configured providers",
                    "unknown-ref",
                )

    def _unpriced(self, cfg: LoadedConfig, model: CalibrationConfig, pricing: PricingFile) -> None:
        """Notes for what pricing.yaml does not cover yet (live stages refuse to run without it)."""
        for provider in model.providers:
            for kind, item in provider.blackbox_price_items()[1:]:
                if kind == "tool" and item not in pricing.tools:
                    self._add(
                        cfg,
                        Severity.WARNING,
                        ("provider_config",),
                        f"no price for tool '{item}' in pricing.yaml: costs cannot be estimated",
                        "unpriced",
                    )
        used = {p.whitebox.search for p in model.providers if p.whitebox is not None}
        for engine in sorted(used & set(model.search_engines)):
            if engine not in pricing.search_apis:
                self._add(
                    cfg,
                    Severity.WARNING,
                    ("search_engines", engine),
                    f"no price for search API '{engine}' in pricing.yaml: "
                    "costs cannot be estimated",
                    "unpriced",
                )

    # check

    def _brief_study(self, cfg: LoadedConfig, model: BriefStudy) -> None:
        cal, vendors, prices_model = self._study_inputs(cfg, model)
        if cal is None:
            return
        if prices_model:
            self._unpriced(cfg, cal, prices_model)
        if vendors:
            if model.company not in {v.id for v in vendors.vendors}:
                self._error(cfg, ("company",), f"unknown company registry ID: {model.company}")
            from brao.vendors.match import VendorMatcher

            matcher = VendorMatcher(vendors)
            policies = {
                ("modules", key): module.conditions
                for key, module in model.modules.items()
                if isinstance(module, MentionedComparisonModule)
            }
            if model.enumerate and (branch := model.enumerate.competitor_branch):
                policies[("enumerate", "competitor_branch")] = branch.conditions
            known_groups = set(matcher.groups.values()) | set(vendors.groups)
            for path, conditions in policies.items():
                if conditions is None:
                    continue
                groups = conditions.alternatives.groups
                loc = (*path, "conditions", "alternatives", "groups")
                if isinstance(groups, dict):
                    for field, criterion in groups.items():
                        if field not in vendors.field_order:
                            self._error(cfg, (*loc, field), f"unknown entity field: {field}")
                            continue
                        if isinstance(criterion, list):
                            vocabulary = vendors.dictionaries.get(field)
                            for index, value in enumerate(criterion):
                                if vocabulary and value not in vocabulary:
                                    self._error(
                                        cfg, (*loc, field, index), f"unknown {field} key: {value}"
                                    )
                elif isinstance(groups, list):
                    for index, group in enumerate(groups):
                        if group not in known_groups:
                            self._error(cfg, (*loc, index), f"unknown vendor group: {group}")
                elif groups != "any" and model.company not in matcher.groups:
                    self._error(
                        cfg,
                        loc,
                        f"groups: {groups} requires a registry group for {model.company!r}",
                    )
            seen = {model.company}
            aliases: dict[str, str] = {}
            for i, rival in enumerate(model.competitors):
                vendor = matcher.vendor_id(rival.name)
                if not normalize_name(rival.name) or vendor in seen:
                    self._error(
                        cfg,
                        ("competitors", i, "name"),
                        "name a distinct competitor other than the target company",
                    )
                seen.add(vendor)
                for alias in (rival.name, *rival.aliases):
                    alias_id = matcher.vendor_id(alias)
                    if (
                        not normalize_name(alias)
                        or aliases.setdefault(alias_id, vendor) != vendor
                        or (not alias_id.startswith("other:") and alias_id != vendor)
                    ):
                        self._error(
                            cfg,
                            ("competitors", i, "aliases"),
                            "competitor aliases must identify one distinct rival",
                        )

    def _check(self, cfg: LoadedConfig) -> None:
        model = cfg.model
        if not isinstance(model, CheckConfig):
            return
        self._check_refs(cfg, model.file_refs())
        info = model.check
        panel_cfg = self._ref(cfg, ("check", "panel"), info.panel, ConfigKind.PANEL)
        panel = _model_of(panel_cfg, PanelConfig)
        calibration, pack = None, None
        if panel_cfg and panel:
            calibration, pack = self._panel(panel_cfg, panel)
        elif panel_cfg:
            self._expand(panel_cfg)
        governance_cfg = self._ref(
            cfg, ("check", "governance"), info.governance, ConfigKind.GOVERNANCE
        )
        facts_cfg = (
            self._ref(cfg, ("facts", "sheet"), model.facts.sheet, ConfigKind.FACTS)
            if model.facts is not None
            else None
        )
        self._ref(cfg, ("budget", "pricing"), model.budget.pricing, ConfigKind.PRICING)

        if model.target.hypothesis:
            hypothesis_cfg = self._ref(
                cfg, ("target", "hypothesis"), model.target.hypothesis, ConfigKind.HYPOTHESIS
            )
            if hypothesis_cfg is not None:
                self._expand(hypothesis_cfg)
                hypothesis = _model_of(hypothesis_cfg, PageHypothesis)
                if (
                    hypothesis
                    and pack
                    and pack.vendors
                    and not has_placeholder(model.target.vendor)
                ):
                    from brao.vendors.match import VendorMatcher

                    matcher = VendorMatcher(pack.vendors)
                    for i, page in enumerate(hypothesis.pages):
                        if matcher.match_url(page.url) != model.target.vendor:
                            self._error(
                                hypothesis_cfg,
                                ("pages", i, "url"),
                                "page URL must match the target vendor in the registry",
                            )
        facts = _model_of(facts_cfg, FactSheet)
        if governance_cfg is not None:
            self.expanded.add(governance_cfg.path)
        if facts_cfg is not None:
            self.expanded.add(facts_cfg.path)

        if calibration is not None:
            self._check_providers(cfg, model, calibration)
        if pack is not None:
            self._check_against_pack(cfg, model, pack, facts_cfg, facts)

    def _check_providers(
        self, cfg: LoadedConfig, model: CheckConfig, calibration: CalibrationConfig
    ) -> None:
        configured = {p.name for p in calibration.providers}
        for index, name in enumerate(model.measurement.providers):
            if name not in configured:
                self._error(
                    cfg,
                    ("measurement", "providers", index),
                    f"provider '{name}' is not configured in the panel",
                    "unknown-ref",
                )
        for section in ("diagnosis", "experiment"):
            selection = getattr(model, section).providers
            if selection == "auto":
                continue
            for index, name in enumerate(selection):
                provider = calibration.provider(name)
                if provider is None:
                    self._error(
                        cfg,
                        (section, "providers", index),
                        f"provider '{name}' is not configured in the panel",
                        "unknown-ref",
                    )

    def _check_against_pack(
        self,
        cfg: LoadedConfig,
        model: CheckConfig,
        pack: _Pack,
        facts_cfg: LoadedConfig | None,
        facts: FactSheet | None,
    ) -> None:
        vendor = model.target.vendor
        vendor_ids = pack.vendor_ids
        if has_placeholder(vendor):
            self._add(
                cfg,
                Severity.INFO,
                ("target", "vendor"),
                "skipped: registry lookup waits for a real vendor id",
                "skipped",
            )
        elif vendor_ids is not None and vendor not in vendor_ids:
            self._error(
                cfg,
                ("target", "vendor"),
                f"'{vendor}' is not in entities.yml"
                + _suggest(vendor, vendor_ids)
                + " (add the vendor to the registry first)",
                "unknown-ref",
            )
        if model.cases.n > pack.panel.intents.n:
            self._error(cfg, ("cases", "n"), f"the panel has {pack.panel.intents.n} cases")
        # Other filters use metadata on the actual frozen cases at selection time.
        if model.cases.filter and pack.requirement_ids is not None:
            for index, value in enumerate(model.cases.filter.get("requirements", [])):
                if value not in pack.requirement_ids:
                    self._error(
                        cfg,
                        ("cases", "filter", "requirements", index),
                        f"unknown requirement '{value}'" + _suggest(value, pack.requirement_ids),
                    )
        if facts is None or facts_cfg is None:
            return
        if (
            not has_placeholder(facts.vendor)
            and not has_placeholder(vendor)
            and facts.vendor != vendor
        ):
            self._error(
                facts_cfg,
                ("vendor",),
                f"'{facts.vendor}' does not match target.vendor '{vendor}' in "
                f"{display_path(cfg.path)}",
            )
        requirement_ids = pack.requirement_ids
        if requirement_ids is None:
            return
        for index, fact in enumerate(facts.facts):
            if fact.requirement is not None and fact.requirement not in requirement_ids:
                self._error(
                    facts_cfg,
                    ("facts", index, "requirement"),
                    f"unknown requirement '{fact.requirement}'"
                    + _suggest(fact.requirement, requirement_ids),
                    "unknown-ref",
                )


_STUDY_REFS: tuple[tuple[Loc, ConfigKind], ...] = (
    (("provider_config",), ConfigKind.PROVIDERS),
    (("category", "entities"), ConfigKind.ENTITIES),
    (("budget", "pricing"), ConfigKind.PRICING),
)
_RAW_REFS: dict[ConfigKind, tuple[tuple[Loc, ConfigKind], ...]] = {
    ConfigKind.CHECK: (
        (("target", "hypothesis"), ConfigKind.HYPOTHESIS),
        (("budget", "pricing"), ConfigKind.PRICING),
        (("check", "panel"), ConfigKind.PANEL),
        (("check", "governance"), ConfigKind.GOVERNANCE),
        (("facts", "sheet"), ConfigKind.FACTS),
    ),
    ConfigKind.STUDY: _STUDY_REFS,
    ConfigKind.PANEL: (*_STUDY_REFS, (("requirements",), ConfigKind.REQUIREMENTS)),
}


def _dig(data: Any, loc: Loc) -> Any:
    for part in loc:
        if not isinstance(data, dict) or part not in data:
            return None
        data = data[part]
    return data


def _norm(path: Path) -> Path:
    return Path(os.path.normpath(path.absolute()))


M = TypeVar("M", bound=StrictModel)


def _model_of(cfg: LoadedConfig | None, model_cls: type[M]) -> M | None:
    if cfg is not None and isinstance(cfg.model, model_cls):
        return cfg.model
    return None


def _suggest(value: str, choices: Iterable[str]) -> str:
    match = difflib.get_close_matches(value, list(choices), n=1, cutoff=0.6)
    return f" (did you mean '{match[0]}'?)" if match else ""


def _schema_issue(doc: YamlDoc, model_cls: type[BaseModel], err: Any) -> ConfigIssue:
    loc: Loc = tuple(err["loc"])
    kind = err["type"]
    if kind == "extra_forbidden":
        pos = doc.locate(loc, at_key=True)
        key = str(loc[-1])
        allowed = _allowed_keys(model_cls, loc[:-1])
        message = f"unknown key '{key}'" + _suggest(key, allowed)
        if allowed and len(allowed) <= 12:
            message += f"; allowed: {', '.join(sorted(allowed))}"
        return ConfigIssue(
            Severity.ERROR,
            message,
            "unknown-key",
            doc.path,
            format_loc(pos.matched),
            pos.line,
            pos.col,
        )
    if kind == "missing":
        pos = doc.locate(loc, at_key=True)
        return ConfigIssue(
            Severity.ERROR,
            "required key is missing",
            "missing-key",
            doc.path,
            format_loc((*pos.matched, loc[-1])),
            pos.line,
            pos.col,
        )
    pos = doc.locate(loc)
    message = str(err["msg"]).removeprefix("Value error, ")
    if loc == ("version",) and kind == "literal_error":
        message += ' (quote it: version: "0.1")'

    return ConfigIssue(
        Severity.ERROR, message, "invalid", doc.path, format_loc(pos.matched), pos.line, pos.col
    )


def _allowed_keys(model_cls: type[BaseModel], loc: Loc) -> set[str]:
    """Field names (aliases) of the model(s) reached by walking `loc` through the schema."""
    candidates: list[type[BaseModel]] = [model_cls]
    for part in loc:
        if not isinstance(part, str):
            continue
        next_candidates: list[type[BaseModel]] = []
        for candidate in candidates:
            for name, info in candidate.model_fields.items():
                if part in (name, info.alias):
                    next_candidates.extend(_models_in(info.annotation))
        if next_candidates:
            candidates = next_candidates
    return {info.alias or name for c in candidates for name, info in c.model_fields.items()}


def _models_in(annotation: Any) -> list[type[BaseModel]]:
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return [annotation]
    origin = get_origin(annotation)
    if origin is Annotated:
        return _models_in(get_args(annotation)[0])
    if origin in (list, tuple, dict, Union, types.UnionType):
        return [m for arg in get_args(annotation) for m in _models_in(arg)]
    return []
