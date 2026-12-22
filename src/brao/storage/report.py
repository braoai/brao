"""Atomically save a private, redacted derived report."""

import json
from pathlib import Path
from typing import Any

from brao.storage.ledger import clean


def save_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write the derived report atomically; source content lives only in private blobs.
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(clean(report), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    temp.replace(path)
