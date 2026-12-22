"""One user-defined attribute schema per study, compiled into the search registry."""

from __future__ import annotations

from functools import cached_property
from typing import Annotated, Literal

from pydantic import Field, ValidationError, model_validator

from brao.config.base import DistinctList, Id, NonEmptyStr, StrictModel
from brao.config.category import EntityRegistry, Vendor, VendorGroup
from brao.vendors.names import normalize_name

Spellings = Annotated[list[NonEmptyStr], Field(min_length=1)]
_RESERVED = {"domains", "url_patterns", "display_name", "mention_aliases"}


class Attribute(StrictModel):
    type: Literal["string"]
    description: NonEmptyStr


class Matching(StrictModel):
    fallback: DistinctList[Id] = Field(
        description="Minimum fields for nulls. Every supplied value must match."
    )


class EntitiesFile(StrictModel):
    fields: dict[Id, Attribute] = Field(alias="schema", min_length=1)
    matching: Matching | None = None
    dictionaries: dict[Id, dict[Id, Spellings]] = Field(default_factory=dict)
    entities: dict[Id, dict[Id, NonEmptyStr | list[NonEmptyStr]]] = Field(min_length=1)

    @model_validator(mode="after")
    def check_fields(self) -> EntitiesFile:
        if invalid := _RESERVED.intersection(self.fields):
            raise ValueError(f"reserved attribute names: {sorted(invalid)}")
        if self.matching:
            if unknown := set(self.matching.fallback) - self.fields.keys():
                raise ValueError(f"matching.fallback: unknown schema fields {sorted(unknown)}")
            if len(self.matching.fallback) == len(self.fields):
                raise ValueError("matching.fallback must leave at least one field optional")
        for key, vocabulary in self.dictionaries.items():
            if key not in self.fields or not vocabulary:
                raise ValueError(f"dictionaries.{key} must name a schema field and have entries")
            for code, spellings in vocabulary.items():
                for word in [code, *spellings]:
                    normalized = normalize_name(word)
                    if not normalized:
                        raise ValueError(f"dictionaries.{key}.{code}: invalid alias {word!r}")
        # Eagerly compile so that validate and every runner reject the same input.
        _ = self.registry
        return self

    @cached_property
    def registry(self) -> EntityRegistry:
        entries: list[Vendor] = []
        owners: dict[str, str] = {}
        first = next(iter(self.fields))
        for entity_id, row in self.entities.items():
            location = f"entities.{entity_id}"
            if extra := set(row) - self.fields.keys() - _RESERVED:
                raise ValueError(f"{location}: unknown fields {sorted(extra)}")
            attributes: dict[str, list[str]] = {}
            for key in self.fields:
                value = row.get(key)
                if not value:
                    raise ValueError(f"{location}.{key} requires a value")
                if key in self.dictionaries:
                    if not isinstance(value, str) or value not in self.dictionaries[key]:
                        raise ValueError(f"{location}.{key} requires a key from dictionaries.{key}")
                    words = self.dictionaries[key][value]
                else:
                    words = [value] if isinstance(value, str) else value
                if any(not normalize_name(w) for w in words):
                    raise ValueError(f"{location}.{key} requires a letter or digit")
                attributes[key] = words
            parts = [v[0] for v in attributes.values()]
            name = row.get("display_name", " ".join(parts))
            if not isinstance(name, str) or not normalize_name(name):
                raise ValueError(f"{location}.display_name requires a name")
            # Index single-field variations, not the Cartesian product of aliases.
            # Composite matches are checked field by field by contextual extraction.
            aliases = []
            for i, words in enumerate(attributes.values()):
                for word in words:
                    full = " ".join([*parts[:i], word, *parts[i + 1 :]])
                    if full != name:
                        aliases.append(full)
            # Explicit prose aliases also identify a name in a non-contextual
            # comparison or a priority list.
            if isinstance(row.get("mention_aliases"), list):
                aliases.extend(row["mention_aliases"])
            # Shared spellings are legitimate. Resolve overlaps per answer using
            # all attributes. Stable display names are needed for ranked results.
            owner = owners.setdefault(normalize_name(name), entity_id)
            if owner != entity_id:
                raise ValueError(
                    f"{location}: display name also used by '{owner}', set display_name"
                )
            group = row[first] if first in self.dictionaries else None
            try:
                entry = Vendor.model_validate(
                    {
                        "id": entity_id,
                        "name": name,
                        "group": group,
                        "attributes": attributes,
                        "aliases": list(dict.fromkeys(aliases)),
                        **{
                            k: row[k]
                            for k in ("domains", "url_patterns", "mention_aliases")
                            if k in row
                        },
                    }
                )
            except ValidationError as exc:
                error = exc.errors()[0]
                path = ".".join(map(str, error["loc"]))
                raise ValueError(f"{location}.{path}: {error['msg']}") from exc
            entries.append(entry)
        # Canonical names must round-trip through the saved rank table. This
        # only affects name-based lookups. The field index retains every alias.
        entries = [
            entry.model_copy(
                update={
                    "aliases": [
                        word for word in entry.aliases if normalize_name(word) not in owners
                    ]
                }
            )
            for entry in entries
        ]
        return EntityRegistry(
            vendors=entries,
            descriptions={k: item.description for k, item in self.fields.items()},
            field_order=tuple(self.fields),
            fallback_fields=tuple(self.matching.fallback) if self.matching else (),
            dictionaries=self.dictionaries,
            dictionary_keys={
                entity_id: {field: str(row[field]) for field in self.dictionaries}
                for entity_id, row in self.entities.items()
            },
            groups={k: VendorGroup(aliases=v) for k, v in self.dictionaries.get(first, {}).items()},
        )
