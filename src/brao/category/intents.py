"""Read and validate the frozen case catalog used by page experiments."""

from __future__ import annotations

import json
import random
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML

from brao.config.category import ShortlistRequest, train_size
from brao.config.hashing import canonical_json, sha256_hex


class IntentError(ValueError):
    pass


@dataclass
class Intent:
    id: str
    source: str  # curated | generated
    persona: dict[str, str]
    requirements: list[str]
    texts: list[str]  # text 0: brief / real query; then paraphrases
    source_url: str | None = None
    generator: dict[str, Any] = field(default_factory=dict)  # requested and served models
    split: str | None = None  # assigned at freeze

    requested_counts: list[int | None] | None = None
    request_policy: dict[str, Any] | None = None

    def to_json(self) -> str:
        data = asdict(self)
        if self.requested_counts is None:
            del data["requested_counts"]
        if self.request_policy is None:
            del data["request_policy"]
        return canonical_json(data)

    @classmethod
    def from_json(cls, line: str) -> Intent:
        data = json.loads(line)
        counts = data.get("requested_counts")
        if counts is not None and (
            not isinstance(counts, list)
            or len(counts) != len(data["texts"])
            or any(n is not None and (type(n) is not int or n < 1) for n in counts)
        ):
            raise IntentError(f"{data.get('id')}: invalid requested_counts")
        policy = data.get("request_policy")
        if (policy is None) != (counts is None):
            raise IntentError(f"{data.get('id')}: length assignments need their frozen policy")
        if counts is not None:
            settings = ShortlistRequest.model_validate(policy)
            if any(n is not None and not settings.min <= n <= settings.max for n in counts):
                raise IntentError(f"{data.get('id')}: requested count outside frozen range")
        return cls(**data)


_NUMBER = r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|a couple of)"
_COUNT_REQUEST = re.compile(
    rf"\btop[ -]+{_NUMBER}\b|"
    rf"\b(?:recommend|suggest|shortlist|list|compare|give me|which|name|looking for|"
    rf"options?[: ]+|list of)\s+(?:me\s+|the\s+|your\s+|at most\s+|up to\s+|between\s+)?"
    rf"{_NUMBER}(?:\s*(?:to|and|[-–])\s*{_NUMBER})?\s+"
    r"(?:[A-Za-z]+[- ]+){0,2}"
    r"(?:vendors?|products?|options?|solutions?|recommendations?|tools?|platforms?)\b",
    re.I,
)


def neutral_wording(text: str) -> None:
    if _COUNT_REQUEST.search(text):
        raise IntentError("remove the existing shortlist count from the reviewed buyer wording")


def draw_shortlist_counts(items: Sequence[Intent], policy: ShortlistRequest, seed: int) -> None:
    for item in items:
        counts: list[int | None] = []
        for idx, text in enumerate(item.texts):
            try:
                neutral_wording(text)
            except IntentError as exc:
                raise IntentError(f"{item.id}, wording {idx}: {exc}") from exc
            rng = random.Random(canonical_json([seed, item.id, idx, "shortlist-count-v1"]))
            n = (
                None
                if rng.random() < policy.unspecified_probability
                else rng.randint(policy.min, policy.max)
            )
            if n is not None:
                noun = "option" if n == 1 else "options"
                item.texts[idx] = f"{text.rstrip()}\n\nPlease recommend {n} {noun}."
            counts.append(n)
        item.requested_counts = counts
        item.request_policy = policy.model_dump()


def read_jsonl(path: Path) -> list[Intent]:
    return [
        Intent.from_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line
    ]


def write_jsonl(path: Path, intents: Sequence[Intent]) -> str:
    """Write intents sorted by id (one canonical JSON object per line); returns the sha256."""
    data = "".join(i.to_json() + "\n" for i in sorted(intents, key=lambda i: i.id))
    path.write_text(data, encoding="utf-8")
    return sha256_hex(data)


# --- generation -------------------------------------------------------------------------------


def assign_split(intents: Sequence[Intent], *, train: float, seed: int) -> list[Intent]:
    """Train/holdout by intent, stratified by source, deterministic for a seed."""
    import random

    rng = random.Random(seed)
    result: list[Intent] = []
    for source in sorted({i.source for i in intents}):
        group = sorted((i for i in intents if i.source == source), key=lambda i: i.id)
        rng.shuffle(group)
        n_train = train_size(len(group), train)
        for index, intent in enumerate(group):
            intent.split = "train" if index < n_train else "holdout"
            result.append(intent)
    return sorted(result, key=lambda i: i.id)


_FROZEN_NULL = re.compile(r"^(?P<indent>[ \t]+)frozen:[ \t]*null(?P<comment>[ \t]*#.*)?$", re.M)


def record_frozen(panel_path: Path, relpath: str, sha256: str) -> None:
    """Set `intents.frozen` in the panel configuration, keeping every other line exactly as it was.

    The usual `frozen: null` line is replaced in place (indent and comment kept); any other shape
    falls back to a YAML round trip.
    """
    text = panel_path.read_text(encoding="utf-8")
    found = list(_FROZEN_NULL.finditer(text))
    if len(found) == 1:
        match = found[0]
        indent, comment = match.group("indent"), match.group("comment") or ""
        block = f"{indent}frozen:{comment}\n{indent}  path: {relpath}\n{indent}  sha256: {sha256}"
        panel_path.write_text(text[: match.start()] + block + text[match.end() :], "utf-8")
        return
    yaml = YAML()  # round-trip
    yaml.preserve_quotes = True
    data = yaml.load(text)
    data["intents"]["frozen"] = {"path": relpath, "sha256": sha256}
    with panel_path.open("w", encoding="utf-8") as handle:
        yaml.dump(data, handle)
