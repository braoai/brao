"""Align a saved question across answer positions without treating it as a primary test."""

from collections.abc import Iterator, Mapping
from itertools import combinations, product
from typing import Any

from brao.errors import ConfigError


def positions(
    module: str, left: Mapping[int, Any], right: Mapping[int, Any] | None
) -> Iterator[tuple[int, int | None]]:
    """Without explicit branches compare each earlier position to each later one."""
    for side, selection in (("A", left), ("B", right)):
        if selection is not None and not selection:
            raise ConfigError(
                f"no saved question for module {module!r} in selection {side}. "
                "Check the module ID and paths with brao report overview."
            )
    if right is not None:
        yield from product(sorted(left), sorted(right))
    elif len(left) == 1:
        yield next(iter(left)), None
    else:
        yield from combinations(sorted(left), 2)
