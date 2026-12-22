"""YAML loading with source positions.

Data is loaded with ruamel's safe loader into plain Python types (no ruamel scalar subclasses
reach the pydantic models). Positions come from the composed node tree of the same text, so any
validation location (pydantic `loc` or a cross-check path) can be mapped to `file:line:col`.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML
from ruamel.yaml.constructor import DuplicateKeyError
from ruamel.yaml.error import MarkedYAMLError, YAMLError
from ruamel.yaml.nodes import MappingNode, Node, ScalarNode, SequenceNode

from brao.config.issues import ConfigIssue, Loc, LocPart, Severity

_DUPLICATE_KEY = re.compile(r'found duplicate key "(?P<key>.*?)" with value')


class YamlLoadError(Exception):
    def __init__(self, issue: ConfigIssue) -> None:
        super().__init__(issue.message)
        self.issue = issue


@dataclass(frozen=True, slots=True)
class Position:
    matched: Loc  # the prefix of the requested loc that exists in the document
    line: int | None  # 1-based
    col: int | None  # 1-based


@dataclass(frozen=True)
class YamlDoc:
    path: Path
    data: Any
    root: Node | None

    def locate(self, loc: Sequence[LocPart], *, at_key: bool = False) -> Position:
        """Map `loc` to the deepest existing node.

        Parts that do not exist in the document are skipped rather than ending the walk: pydantic
        inserts union / validator tags (e.g. "function-after[...]") between real keys. With
        `at_key`, the position of the last matched mapping key is returned instead of its value.
        """
        node = self.root
        if node is None:
            return Position((), 1, 1)
        matched: list[LocPart] = []
        mark = node.start_mark
        for part in loc:
            child = _child(node, part)
            if child is None:
                continue
            key_node, value_node = child
            matched.append(part)
            node = value_node
            mark = (
                key_node.start_mark if (at_key and key_node is not None) else value_node.start_mark
            )
        return Position(tuple(matched), mark.line + 1, mark.column + 1)

    def scalars(self) -> Iterator[tuple[Loc, ScalarNode]]:
        """Every scalar value (not keys) with its loc."""
        if self.root is not None:
            yield from _walk_scalars(self.root, ())


def _child(node: Node, part: LocPart) -> tuple[Node | None, Node] | None:
    if isinstance(node, MappingNode):
        for key_node, value_node in node.value:
            if isinstance(key_node, ScalarNode) and key_node.value == str(part):
                return key_node, value_node
    elif isinstance(node, SequenceNode) and isinstance(part, int) and 0 <= part < len(node.value):
        return None, node.value[part]
    return None


def _walk_scalars(node: Node, loc: Loc) -> Iterator[tuple[Loc, ScalarNode]]:
    if isinstance(node, ScalarNode):
        yield loc, node
    elif isinstance(node, MappingNode):
        for key_node, value_node in node.value:
            key = key_node.value if isinstance(key_node, ScalarNode) else str(key_node)
            yield from _walk_scalars(value_node, (*loc, key))
    elif isinstance(node, SequenceNode):
        for index, item in enumerate(node.value):
            yield from _walk_scalars(item, (*loc, index))


def _alias_cycle(root: Node) -> Node | None:
    """A node that contains itself through aliases (`a: &x [*x]`), or None."""
    on_path: set[int] = set()
    done: set[int] = set()

    def visit(node: Node) -> Node | None:
        if id(node) in on_path:
            return node
        if id(node) in done or isinstance(node, ScalarNode):
            return None
        on_path.add(id(node))
        children: list[Node] = []
        if isinstance(node, MappingNode):
            children = [n for pair in node.value for n in pair]
        elif isinstance(node, SequenceNode):
            children = list(node.value)
        for child in children:
            if (found := visit(child)) is not None:
                return found
        on_path.discard(id(node))
        done.add(id(node))
        return None

    return visit(root)


def _issue(path: Path, message: str, code: str, mark: Any = None) -> ConfigIssue:
    line = mark.line + 1 if mark is not None else None
    col = mark.column + 1 if mark is not None else None
    return ConfigIssue(Severity.ERROR, message, code, file=path, line=line, col=col)


def load_yaml(path: Path) -> YamlDoc:
    """Load one YAML file. Raises YamlLoadError with a positioned, secret-free message."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise YamlLoadError(_issue(path, f"cannot read file: {exc}", "unreadable")) from exc
    try:
        root = YAML(typ="safe", pure=True).compose(text)
        if root is not None and (cycle := _alias_cycle(root)) is not None:
            raise YamlLoadError(
                _issue(
                    path, "recursive alias: a node contains itself", "yaml-syntax", cycle.start_mark
                )
            )
        data = YAML(typ="safe", pure=True).load(text)
    except YamlLoadError:
        raise
    except DuplicateKeyError as exc:
        # The default message quotes both values, which may be secrets: report the key only.
        found = _DUPLICATE_KEY.search(str(exc.problem or ""))
        key = f" '{found.group('key')}'" if found else ""
        raise YamlLoadError(
            _issue(path, f"duplicate key{key}", "duplicate-key", exc.problem_mark)
        ) from exc
    except MarkedYAMLError as exc:
        # problem/context only: str(exc) would echo the offending source line.
        parts = [p for p in (exc.context, exc.problem) if p]
        message = "invalid YAML: " + ("; ".join(parts) or "syntax error")
        raise YamlLoadError(_issue(path, message, "yaml-syntax", exc.problem_mark)) from exc
    except YAMLError as exc:
        raise YamlLoadError(_issue(path, "invalid YAML", "yaml-syntax")) from exc
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        # Raised while constructing values (e.g. date 2026-02-30, `!!int abc`). The exception text
        # can quote the value, so it is not shown.
        raise YamlLoadError(
            _issue(
                path,
                "invalid value: an impossible date, a number that cannot be parsed or a bad "
                f"!!tag ({type(exc).__name__})",
                "yaml-value",
            )
        ) from exc
    if data is None:
        raise YamlLoadError(_issue(path, "file is empty", "empty"))
    if not isinstance(data, dict):
        mark = root.start_mark if root is not None else None
        raise YamlLoadError(_issue(path, "top level must be a mapping", "not-mapping", mark))
    return YamlDoc(path=path, data=data, root=root)
