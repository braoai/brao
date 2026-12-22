"""Customer-authored briefs. Product fit is supplied by the seller, outside buyer dialogue."""

from __future__ import annotations

import re
from itertools import pairwise
from typing import Annotated, Any, Literal, Self

from pydantic import (
    AfterValidator,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    TypeAdapter,
    ValidationInfo,
    field_validator,
    model_serializer,
    model_validator,
)

from brao.config.analysis import AnalysisPlan
from brao.config.base import (
    DistinctList,
    HttpUrl,
    Id,
    NonEmptyStr,
    PositiveInt,
    RelPath,
    StrictModel,
    distinct,
)
from brao.config.calibration import StudySettings
from brao.config.locales import DEFAULT, TAG, canonical_tag
from brao.config.verification import GatedFinal, VerificationRule, VerificationSchedule
from brao.prompts import placeholders

MentionMethod = Literal["aliases", "contextual"]
ComparisonStatus = Literal["mentioned", "recommended"]
ComparisonFallback = Literal["stop", "decision"]


class Competitor(StrictModel):
    name: NonEmptyStr
    aliases: list[NonEmptyStr] = Field(default_factory=list)
    main_competitor: bool = False
    suggested_by_seller: bool | None = None


class AlternativeCondition(StrictModel):
    min: int = Field(default=1, ge=1, strict=True)
    status: ComparisonStatus = "mentioned"
    groups: (
        Literal["any", "other", "same"]
        | DistinctList[Id]
        | Annotated[
            dict[Id, Literal["same", "other"] | DistinctList[NonEmptyStr]], Field(min_length=1)
        ]
    ) = Field(default="any", description="Apply all field comparisons before min and priority.")
    unknown_groups: Literal["keep", "exclude"] | None = Field(
        default=None, description="For field rules using other, exclude unknown values by default."
    )

    @model_validator(mode="after")
    def check_filter(self) -> Self:
        if self.unknown_groups is not None and (
            not isinstance(self.groups, dict) or "other" not in self.groups.values()
        ):
            raise ValueError("unknown_groups requires a field filter using other")
        return self

    @model_serializer(mode="wrap")
    def serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        # A study without a group restriction keeps its original frozen design.
        data: dict[str, Any] = handler(self)
        if self.groups == "any":
            data.pop("groups", None)
        if self.unknown_groups is None:
            data.pop("unknown_groups", None)
        return data


class ComparisonConditions(StrictModel):
    company: ComparisonStatus = "mentioned"
    alternatives: AlternativeCondition = Field(default_factory=AlternativeCondition)
    vendors: dict[NonEmptyStr, ComparisonStatus] = Field(default_factory=dict)


class MentionedOptions(StrictModel):
    conditions: ComparisonConditions | None = None
    max_options: int | None = Field(
        default=None,
        ge=2,
        le=4,
        strict=True,
        description="Total choices including the seller for mentioned selection. Defaults to 3.",
    )
    priority: DistinctList[NonEmptyStr] | None = None


class CompetitorBranch(MentionedOptions):
    question: NonEmptyStr
    selection: Literal["fixed", "random", "mentioned"] = "fixed"
    count: int | None = Field(
        default=None, ge=1, le=3, strict=True, description="Number of rivals for random selection."
    )

    @model_validator(mode="after")
    def validate_draw(self) -> Self:
        if (self.selection == "random") != (self.count is not None):
            raise ValueError("set count only for random selection (1 to 3 competitors)")
        if self.selection == "mentioned":
            if placeholders(self.question) != {"options"}:
                raise ValueError("the mentioned comparison question must include {options}")
            return self
        if any(value is not None for value in (self.conditions, self.max_options, self.priority)):
            raise ValueError("conditions, max_options and priority require mentioned selection")
        if placeholders(self.question) != {"company", "competitor"}:
            raise ValueError("the pairwise question must include {company} and {competitor}")
        return self


class BriefParts(StrictModel):
    """Normalized input to the permutation compiler."""

    opening: str
    requirements: dict[Id, NonEmptyStr] = Field(default_factory=dict)
    decision: str
    # Extra messages around the permuted topics, and text joined to the last topic.
    before: dict[str, str] = Field(default_factory=dict)
    after: dict[str, str] = Field(default_factory=dict)
    trailing: str = ""

    @property
    def fixed_turns(self) -> int:
        return len(self.before) + len(self.after) + int(bool(self.decision))

    def topic_messages(self, groups: list[list[str]]) -> list[str]:
        messages = [" ".join(self.requirements[k] for k in group) for group in groups]
        messages[0] = " ".join(filter(None, (self.opening, messages[0])))
        messages[-1] = " ".join(filter(None, (messages[-1], self.trailing)))
        return [*self.before.values(), *messages, *self.after.values()]


class DialogueLabels(StrictModel):
    requirements: dict[Id, NonEmptyStr] = Field(default_factory=dict)
    decision: NonEmptyStr | None = None
    before: list[str] = Field(default_factory=list)
    after: list[str] = Field(default_factory=list)
    trailing: str = ""
    # Report metadata, excluded from the frozen buyer language and collection keys.
    opening_modules: list[Id] = Field(default_factory=list)
    trailing_modules: list[Id] = Field(default_factory=list)
    decision_modules: list[Id] = Field(default_factory=list)
    control_modules: list[Id] = Field(default_factory=list)
    list_items: dict[Id, dict[Id, NonEmptyStr]] = Field(default_factory=dict)


def list_item_spans(text: str, labels: dict[str, str]) -> list[tuple[int, int, str]]:
    """Locate the literal items to permute, preserving the separators in the buyer's clause."""
    if len(labels) < 2:
        raise ValueError("list order needs at least two distinct items")
    spans = []
    for key, label in labels.items():
        left = r"(?<!\w)" if re.match(r"\w", label[0]) else ""
        right = r"(?!\w)" if re.match(r"\w", label[-1]) else ""
        matches = list(re.finditer(left + re.escape(label) + right, text))
        if len(matches) != 1:
            raise ValueError(f"list item {key!r} must occur exactly once in the buyer clause")
        spans.append((*matches[0].span(), key))
    spans.sort()
    if any(left[1] > right[0] for left, right in pairwise(spans)):
        raise ValueError("list item labels must not overlap")
    return spans


class BuyerBrief(StrictModel):
    """Internal permutation panel compiled from the buyer's modules."""

    id: Id
    text: NonEmptyStr
    parts: BriefParts
    # Presentation only. Editing a caption must not change a frozen study or its run keys.
    display: DialogueLabels = Field(default_factory=DialogueLabels, exclude=True)
    shared_decision: bool = False
    # With generated orders the depth sets how many buyer messages disclose the requirements.
    max_buyer_turns: int | None = Field(default=None, ge=2, strict=True)
    dialogue_lengths: DistinctList[Annotated[int, Field(ge=2, strict=True)]] | None = None
    competitor_branch: CompetitorBranch | None = None
    # Explicit grouping: each list is one buyer message; each scenario uses every requirement.
    schedules: dict[Id, list[DistinctList[Id]]] | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def preserve_text(self) -> Self:
        parts = self.parts
        if self.display.requirements.keys() - parts.requirements.keys():
            raise ValueError("display labels must name requirements in this brief")
        if self.max_buyer_turns is not None and self.max_buyer_turns <= parts.fixed_turns:
            raise ValueError("max_buyer_turns must leave room for the permuted modules")
        if self.dialogue_lengths:
            if min(self.dialogue_lengths) <= parts.fixed_turns:
                raise ValueError("dialogue_lengths must leave room for the permuted modules")
            if self.max_buyer_turns is not None or self.schedules:
                raise ValueError("choose dialogue_lengths on its own for automatic grouping")
            maximum = len(parts.requirements) + parts.fixed_turns
            if max(self.dialogue_lengths) > maximum:
                raise ValueError(f"the brief supports at most {maximum} turns including the ending")
        for clause, labels in self.display.list_items.items():
            if clause not in parts.requirements:
                raise ValueError(f"list_items refers to unknown buyer clause {clause!r}")
            list_item_spans(parts.requirements[clause], labels)
        if self.competitor_branch and not parts.requirements:
            raise ValueError("competitor_branch needs a dialogue with topic modules")
        for name, groups in (self.schedules or {}).items():
            if self.competitor_branch and name.startswith("vs__"):
                raise ValueError(f"reserved competitor branch name: {name}")
            if name == "control":
                raise ValueError(f"reserved scenario name: {name}")
            fields = [key for group in groups for key in group]
            if sorted(fields) != sorted(parts.requirements):
                raise ValueError("each schedule must present every requirement exactly once")
            if (
                self.max_buyer_turns is not None
                and len(groups) + parts.fixed_turns > self.max_buyer_turns
            ):
                raise ValueError(f"schedule {name} exceeds max_buyer_turns")
        return self


class ModuleDetails(StrictModel):
    label: NonEmptyStr | None = None
    verify: Annotated[list[Id], AfterValidator(distinct)] = Field(
        default_factory=list,
        description="Named rules to check on the answer to this question.",
        json_schema_extra={"uniqueItems": True},
    )


class SurveyModule(StrictModel):
    survey: RelPath = Field(description="Frozen buyer-path snapshot, relative to study.yml.")
    label: NonEmptyStr | None = None


class TextModule(ModuleDetails):
    text: NonEmptyStr
    list_items: dict[Id, NonEmptyStr] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_items(self) -> Self:
        if self.list_items:
            list_item_spans(self.text, self.list_items)
        return self


class DecisionModule(ModuleDetails):
    """An open final question in the buyer's own words."""

    selection: Literal["decision"]
    question: NonEmptyStr


class ComparisonModule(ModuleDetails):
    question: NonEmptyStr

    @model_validator(mode="after")
    def options_in_question(self) -> Self:
        if placeholders(self.question) != {"options"}:
            raise ValueError("the comparison question must include {options}")
        return self


class FixedComparisonModule(ComparisonModule):
    selection: Literal["fixed"]
    competitor: NonEmptyStr


class MentionedComparisonModule(ComparisonModule, MentionedOptions):
    selection: Literal["mentioned"]
    fallback: Id = Field(
        default="stop",
        description="Stop or ask the named decision module when conditions are unmet.",
    )

    @property
    def fallback_module(self) -> str | None:
        return None if self.fallback == "stop" else self.fallback


TerminalModule = Annotated[
    DecisionModule | FixedComparisonModule | MentionedComparisonModule,
    Field(discriminator="selection"),
]


class SharedModule(StrictModel):
    module: Id
    at: Literal["start", "end"]
    merge: bool = Field(
        default=False,
        strict=True,
        description="Join the next message at the start, or the preceding message at the end.",
    )


class Enumeration(StrictModel):
    modules: DistinctList[Id] = Field(
        description="Text modules to permute, in the order used to generate the first path.",
        json_schema_extra={"uniqueItems": True},
    )
    shared: list[SharedModule] = Field(default_factory=list)
    max_buyer_turns: int | None = Field(default=None, ge=2, strict=True)
    dialogue_lengths: DistinctList[Annotated[int, Field(ge=2, strict=True)]] | None = None
    schedules: dict[Id, list[DistinctList[Id]]] | None = None
    competitor_branch: CompetitorBranch | None = None


_Rules = dict[Id, VerificationRule]
_RULES = TypeAdapter(_Rules)


class PageAudit(StrictModel):
    """Apply the same reference facts to each explicitly listed document."""

    urls: DistinctList[HttpUrl] = Field(json_schema_extra={"uniqueItems": True})
    verify: DistinctList[Id] = Field(json_schema_extra={"uniqueItems": True})

    @field_validator("urls")
    @classmethod
    def public_pages(cls, urls: list[str]) -> list[str]:
        from brao.web.urls import page_url

        pages = {page_url(url) for url in urls}
        if None in pages or len(pages) != len(urls):
            raise ValueError("use distinct HTTP(S) pages without credentials")
        return urls


class BriefStudy(StudySettings):
    model_config = ConfigDict(serialize_by_alias=True)

    company: Id
    mention_method: MentionMethod = "aliases"
    modules: dict[Id, NonEmptyStr | TextModule | TerminalModule | SurveyModule] = Field(
        min_length=1
    )
    locale: Annotated[str, AfterValidator(canonical_tag)] = Field(
        default=DEFAULT,
        pattern=TAG,
        description="Locale for factual verification, e.g. en, en-GB or ru-RU.",
    )
    verification_rules: _Rules = Field(default_factory=dict)
    audit: list[PageAudit] = Field(
        default_factory=list,
        description="Page groups and factual rules for a standalone brao web audit.",
    )
    verify: dict[Id, VerificationSchedule] = Field(
        default_factory=dict, description="Apply a named rule to each turn or the final answer."
    )
    scenarios: dict[Id, list[Id | list[Id]]] = Field(min_length=1)
    scenario_labels: dict[Id, NonEmptyStr] = Field(
        default_factory=dict, description="Reader-facing titles for named scenarios."
    )
    control_scenario: Id | None = Field(
        default=None,
        alias="control",
        description=(
            "Reserve a scenario for control. If omitted, run all scenarios "
            "and use the first for check control."
        ),
    )
    analysis: AnalysisPlan | None = None
    enumerate: Enumeration | None = None
    competitors: list[Competitor] = Field(default_factory=list)
    buyer_mode: Literal["adaptive", "scripted"] | None = Field(
        default=None,
        description=(
            "Optional default for Scenarios and Enumerate. "
            "Use --buyer-mode to override it for one run. Defaults to adaptive."
        ),
    )
    recommendation_endpoint: Literal["last_substantive", "explicit_final"] | None = None
    requirement_order: Literal["sample", "all"] | None = None
    selector_max_tokens: PositiveInt = 1536
    control_repeats: PositiveInt = 3
    max_rounds: PositiveInt

    @model_serializer(mode="wrap")
    def serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        if not self.audit:
            data.pop("audit", None)
        return data

    @field_validator("verification_rules", mode="before")
    @classmethod
    def _localized_rules(cls, value: Any, info: ValidationInfo) -> _Rules:
        # References need the same parsing rules as quotes, even when the YAML
        # places locale after verification_rules. Pydantic uses declaration order.
        return _RULES.validate_python(value, context={"locale": info.data.get("locale", DEFAULT)})

    @property
    def control(self) -> str:
        return self.control_scenario or next(iter(self.scenarios))

    @property
    def default_scenarios(self) -> list[str]:
        return [name for name in self.scenarios if name != self.control_scenario] or [self.control]

    def module(self, key: str) -> TextModule | TerminalModule | SurveyModule:
        module = self.modules[key]
        return TextModule(text=module) if isinstance(module, str) else module

    def groups(self, scenario: str) -> list[list[str]]:
        return [[step] if isinstance(step, str) else step for step in self.scenarios[scenario]]

    def message(self, group: list[str]) -> str:
        modules = (self.module(key) for key in group)
        return " ".join(
            m.text if isinstance(m, TextModule) else m.question
            for m in modules
            if not isinstance(m, SurveyModule)
        )

    def label(self, key: str) -> str:
        module = self.modules[key]
        caption = None if isinstance(module, str) else module.label
        return caption or key.replace("_", " ")

    def assignment(self, name: str) -> tuple[list[list[str]], str]:
        groups = self.groups(name)
        last = groups[-1][0]
        if len(groups[-1]) == 1 and isinstance(
            self.modules[last], (DecisionModule, ComparisonModule)
        ):
            return groups[:-1], last
        return groups, "stop"

    @property
    def default_decision(self) -> str | None:
        """Resolve the survey's open-question shortcut when the choice is unambiguous."""
        if isinstance(self.modules.get("decision"), DecisionModule):
            return "decision"
        choices = [
            key for key, module in self.modules.items() if isinstance(module, DecisionModule)
        ]
        return choices[0] if len(choices) == 1 else None

    @property
    def single_message_control(self) -> bool:
        groups = self.groups(self.control)
        return len(groups) == 1 and not isinstance(
            self.modules[groups[0][0]], (ComparisonModule, SurveyModule)
        )

    def context(self, name: str) -> str:
        return " ".join(
            self.message(group)
            for group in self.groups(name)
            if not isinstance(self.modules[group[0]], ComparisonModule)
        )

    def _enumerated_panel(self, plan: Enumeration) -> BuyerBrief:
        ordered = [s for s in plan.shared if s.at == "start"]
        ending = [s for s in plan.shared if s.at == "end"]
        keys = [s.module for s in ordered] + plan.modules + [s.module for s in ending]
        if unknown := set(keys) - self.modules.keys():
            raise ValueError(f"enumerate: unknown module {min(unknown)!r}")
        if len(set(keys)) != len(keys):
            raise ValueError("enumerate: a module may appear only once across modules and shared")
        topics: dict[str, TextModule] = {}
        for key in plan.modules:
            module = self.module(key)
            if not isinstance(module, TextModule):
                raise ValueError(f"enumerate.modules: {key} must be a text module")
            topics[key] = module
        decision = None
        for step in plan.shared:
            module = self.module(step.module)
            if isinstance(module, DecisionModule):
                if not ending or step != ending[-1]:
                    raise ValueError("enumerate.shared: a decision must be the last end module")
                if step.merge and plan.competitor_branch:
                    raise ValueError("competitor_branch requires a separate open decision")
                if not step.merge:
                    decision = ending.pop().module
            elif not isinstance(module, TextModule):
                raise ValueError("enumerate.shared accepts text and a final decision module")

        # An empty inner group marks the adjacent permuted topic. Resolve the
        # boundaries once so every order, including grouped schedules, uses the same layout.
        before: list[list[str]] = [[]]
        for step in reversed(ordered):
            if not step.merge:
                before.insert(0, [])
            before[0].insert(0, step.module)
        prefix = before.pop()
        after: list[list[str]] = [[]]
        for step in ending:
            if not step.merge:
                after.append([])
            after[-1].append(step.module)
        suffix = after.pop(0)

        def caption(group: list[str]) -> str:
            return " + ".join(self.label(k) for k in group)

        return BuyerBrief(
            id=self.control_scenario or "enumerate",
            text=self.message(keys),
            parts=BriefParts(
                opening=self.message(prefix),
                requirements={k: m.text for k, m in topics.items()},
                decision=self.message([decision]) if decision else "",
                before={"+".join(g): self.message(g) for g in before},
                after={"+".join(g): self.message(g) for g in after},
                trailing=self.message(suffix),
            ),
            display=DialogueLabels(
                requirements={k: self.label(k) for k in topics},
                decision=self.label(decision) if decision else None,
                list_items={k: m.list_items for k, m in topics.items() if m.list_items},
                before=[caption(g) for g in before],
                after=[caption(g) for g in after],
                trailing=caption(suffix),
                opening_modules=prefix,
                trailing_modules=suffix,
                decision_modules=[decision] if decision else [],
                control_modules=keys,
            ),
            shared_decision=decision is not None,
            max_buyer_turns=plan.max_buyer_turns,
            dialogue_lengths=plan.dialogue_lengths,
            schedules=plan.schedules,
            competitor_branch=plan.competitor_branch,
        )

    def panel(self, name: str | None = None) -> BuyerBrief:
        """A named control and the permutation design are independent."""
        if name is None and self.enumerate:
            return self._enumerated_panel(self.enumerate)
        name = name or self.control
        words = {k: self.module(k) for g in self.groups(name) for k in g}
        decisions = [k for k, m in words.items() if isinstance(m, DecisionModule)]
        topics = {k: m for k, m in words.items() if isinstance(m, TextModule)}
        parts = BriefParts(
            opening="",
            requirements={k: m.text for k, m in topics.items()},
            decision=self.message(decisions),
        )
        last = self.modules[self.groups(name)[-1][0]]
        text = self.context(name) or (
            last.question
            if isinstance(last, ComparisonModule)
            else self.label(self.groups(name)[0][0])
        )
        return BuyerBrief(
            id=name,
            text=text,
            parts=parts,
            display=DialogueLabels(
                requirements={k: self.label(k) for k in topics},
                decision=self.label(decisions[-1]) if decisions else None,
                decision_modules=decisions,
                control_modules=[k for k in words if not isinstance(words[k], ComparisonModule)],
                list_items={k: m.list_items for k, m in topics.items() if m.list_items},
            ),
        )

    @property
    def panels(self) -> list[BuyerBrief]:
        return [self.panel()]

    @model_validator(mode="after")
    def module_references(self) -> Self:
        references = set(self.verify)
        for module in self.modules.values():
            if isinstance(module, ModuleDetails):
                references.update(module.verify)
        audit_rules = {name for group in self.audit for name in group.verify}
        references.update(audit_rules)
        if unknown := references - self.verification_rules.keys():
            raise ValueError(f"unknown verification rule {min(unknown)!r}")
        for name in sorted(audit_rules):
            if self.verification_rules[name].type != "factual":
                raise ValueError(f"audit.verify requires a factual rule, got {name!r}")
        if any(self.verification_rules[key].type == "factual" for key in references):
            for index, roles in enumerate(self.models):
                if roles.verifier is None:
                    raise ValueError(f"models[{index}].verifier is required for factual checks")
        for schedule in self.verify.values():
            if isinstance(schedule, GatedFinal) and (
                schedule.when_asked not in self.modules
                or isinstance(self.modules[schedule.when_asked], SurveyModule)
            ):
                raise ValueError(f"when_asked must name a question module: {schedule.when_asked}")
        if self.control not in self.scenarios:
            raise ValueError(f"control refers to unknown scenario {self.control!r}")
        if unknown_labels := self.scenario_labels.keys() - self.scenarios.keys():
            raise ValueError(f"scenario_labels refers to unknown scenario {min(unknown_labels)!r}")
        for key in ("stop", "continue"):
            if key in self.modules:
                raise ValueError(f"{key} is reserved for survey routing and dialogue endings")
        if sum(c.main_competitor for c in self.competitors) > 3:
            raise ValueError("select at most three main competitors per study")
        branch = self.enumerate.competitor_branch if self.enumerate else None
        if branch and branch.count and branch.count > len(self.competitors):
            raise ValueError("random comparison count exceeds the study's competitor pool")
        for key, module in self.modules.items():
            if (
                isinstance(module, MentionedComparisonModule)
                and (fallback := module.fallback_module)
                and not isinstance(self.modules.get(fallback), DecisionModule)
            ):
                raise ValueError(
                    f"{key}: fallback must be stop or a module with selection: decision"
                )
        for name in self.scenarios:
            groups = self.groups(name)
            if not groups or any(not group for group in groups):
                raise ValueError(f"{name}: each scenario needs at least one nonempty buyer message")
            keys = [key for group in groups for key in group]
            unknown = set(keys) - self.modules.keys()
            if unknown:
                raise ValueError(f"{name}: unknown module {sorted(unknown)[0]!r}")
            if len(keys) != len(set(keys)):
                raise ValueError(f"{name}: a module can appear only once in the scenario")
            surveys = [key for key in keys if isinstance(self.modules[key], SurveyModule)]
            if len(surveys) > 1:
                raise ValueError(f"{name}: use one survey per scenario")
            if surveys and any(surveys[0] in group and len(group) > 1 for group in groups):
                raise ValueError(f"{name}: a survey expands into turns and must be a separate step")
            if any(isinstance(self.modules[k], DecisionModule) for k in keys[:-1]):
                raise ValueError(f"{name}: a decision module must end the last message")
            for index, group in enumerate(groups):
                if any(isinstance(self.modules[k], ComparisonModule) for k in group) and (
                    index != len(groups) - 1 or len(group) != 1
                ):
                    raise ValueError(
                        f"{name}: a competitor module must be the last, separate message"
                    )
        self.panel()
        return self
