"""Publish and locate the two files that make up an interactive report."""

import json
import os
import shlex
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Any

from brao.calibration.report_labels import SEARCH_MODE_LABELS
from brao.errors import ConfigError

# Public directory -> stage accepted by "brao report funnel --stage".
FUNNEL_STAGES = ("scenarios", "enumerate")


def study_report_archive(root: Path, study: str) -> Path:
    return root / ".runs" / study


def _published_selection(directory: Path) -> tuple[str | None, str | None]:
    """Resolve legacy shortcuts where neither the folder nor the stage names the mode."""
    from brao.calibration.order_snapshot import ORDER_SCHEMA
    from brao.calibration.scenario_funnel import SCHEMA

    source = directory / "report.json"
    try:
        data = json.loads(source.read_bytes())
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ConfigError(f"cannot read {source}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"expected a saved report in {source}")
    kind = {
        SCHEMA: "scenarios",
        ORDER_SCHEMA: "enumerate",
    }.get(data.get("schema", ""))
    mode = data.get("design", {}).get("buyer_mode")
    return kind, mode if mode in ("adaptive", "scripted") else None


def study_funnel(
    study_path: Path, collection: str = "funnel", buyer_mode: str | None = None
) -> Path:
    """Resolve a collection without opening the database or guessing by modification time."""
    from brao.config.briefs import BriefStudy
    from brao.config.loader import ConfigKind, validate_path

    if collection != "funnel" and collection not in FUNNEL_STAGES:
        raise ConfigError("choose a buyer report: " + ", ".join((*FUNNEL_STAGES, "funnel")))
    validation = validate_path(study_path, ConfigKind.STUDY, follow_refs=False)
    if validation.failed():
        raise ConfigError(validation.errors[0].format())
    config = validation.files[validation.path]
    assert isinstance(config.model, BriefStudy)
    root = config.resolve(config.model.report.out)
    archive = study_report_archive(root, config.model.name).resolve()
    quoted = shlex.quote(str(study_path))
    # Older releases published both collections through a single funnel/ link.
    # Preserve that link and avoid listing a republished stage twice.
    choices: dict[Path, Path] = {}
    other_study = None
    folders = (*FUNNEL_STAGES, "funnel") if collection == "funnel" else (collection, "funnel")
    for folder in folders:
        legacy = folder == "funnel" and collection != "funnel"
        if legacy and choices:
            break
        entries = [root / folder]
        if folder in FUNNEL_STAGES:
            entries = [*(root / folder / m for m in ("adaptive", "scripted")), *entries]
        if folder == "enumerate":
            # A study may have been republished in just one buyer mode since the rename.
            old = root / "per_order"
            entries.extend([old / "adaptive", old / "scripted", old])
        selected_modes: set[str] = set()
        for entry in entries:
            if not all((entry / name).is_file() for name in ("funnel.html", "report.json")):
                continue
            target = entry.resolve()
            if target.is_relative_to(archive.parent) and target.parent != archive:
                other_study = entry
                continue
            mode = entry.name
            if entry.parent == root and (buyer_mode or legacy or folder == "enumerate"):
                kind, recorded = _published_selection(entry)
                if legacy and kind != collection:
                    continue
                mode = recorded or ""
            if buyer_mode and mode != buyer_mode:
                continue
            if entry.is_relative_to(root / "per_order") and mode in selected_modes:
                continue
            selected_modes.add(mode)
            choices.setdefault(target, entry)
    if len(choices) == 1:
        return next(iter(choices.values()))
    if choices:
        commands = []
        for entry in choices.values():
            if entry.name in ("funnel", "per_order"):
                commands.append(f"brao report open {shlex.quote(str(entry))}")
                continue
            folder = entry.name if entry.parent == root else entry.parent.name
            kind = "enumerate" if folder == "per_order" else folder
            suffix = "" if entry.parent == root else f" --buyer-mode {entry.name}"
            commands.append(f"brao report open {kind} {quoted}{suffix}")
        raise ConfigError("choose a published funnel: " + " or ".join(commands))
    stage = collection if collection in FUNNEL_STAGES else "scenarios"
    problem = (
        f"{other_study} points to a different study"
        if other_study
        else f"no published funnel at {root / collection}"
    )
    mode_option = f" --buyer-mode {buyer_mode}" if buyer_mode else ""
    raise ConfigError(
        f"{problem}{mode_option}. To publish saved replies, "
        f"run brao report funnel {quoted} --stage {stage}{mode_option}"
    )


def report_entry(directory: Path, *parts: str) -> Path:
    """Public location for a saved stage, or the directory itself for standalone reports."""
    archive = directory.parent.parent
    if archive.name != ".runs":
        return directory
    return archive.parent.joinpath(*parts)


def publish_entry(directory: Path, *parts: str) -> Path:
    """Switch the public entry to a complete stage without copying its evidence."""
    entry = report_entry(directory, *parts)
    if entry == directory:
        return entry
    root = directory.parents[2]
    if len(parts) == 2 and parts[0] in FUNNEL_STAGES and entry.parent.is_symlink():
        # Migrate only BRAO's own flat shortcut. The original archive stays
        # untouched, and the previous mode remains browsable after the switch.
        original = entry.parent.resolve()
        if original.parent != directory.parent or not (original / "report.json").is_file():
            raise ConfigError(f"cannot migrate a different study's report: {entry.parent}")
        _, old_mode = _published_selection(original)
        if old_mode is None:
            raise ConfigError(f"cannot infer the saved buyer mode at {original}")
        with TemporaryDirectory(dir=root) as tmp:
            replacement = Path(tmp) / "modes"
            replacement.mkdir()
            (replacement / old_mode).symlink_to(
                os.path.relpath(original, entry.parent), target_is_directory=True
            )
            previous = entry.parent.replace(Path(tmp) / "original")
            try:
                replacement.replace(entry.parent)
            except OSError:
                previous.replace(entry.parent)
                raise
    if entry.parent != root and entry.parent.is_symlink():
        raise ConfigError(f"expected a report directory at {entry.parent}")
    entry.parent.mkdir(parents=True, exist_ok=True)
    target = Path(os.path.relpath(directory, entry.parent))
    if entry.is_symlink():
        if entry.readlink() == target:
            return entry
        if not entry.resolve().is_relative_to((root / ".runs").resolve()):
            raise ConfigError(f"cannot replace a link to a different report location: {entry}")
    elif entry.exists():
        raise ConfigError(f"cannot publish report over an existing file or directory: {entry}")
    with TemporaryDirectory(dir=entry.parent) as tmp:
        link = Path(tmp) / "entry"
        link.symlink_to(target, target_is_directory=True)
        link.replace(entry)
    return entry


def write_text(path: Path, text: str) -> None:
    temporary_path = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
            temporary_path = Path(f.name)
            f.write(text)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def publish_report(directory: Path, template: str, data: dict[str, Any]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    loader = Path(__file__).with_name("report_loader.js").read_text(encoding="utf-8")
    # Single-harness viewers only need the label for their own collection.
    harness = data.get("design", {}).get("harness")
    labels = (
        {harness: SEARCH_MODE_LABELS[harness]}
        if harness in SEARCH_MODE_LABELS
        else SEARCH_MODE_LABELS
    )
    page = template.replace("{{REPORT_LOADER}}", loader).replace(
        "{{SEARCH_MODE_LABELS}}", json.dumps(labels)
    )
    if "orders" in data and "finalCells" in data:
        data = {**data, "study_type": "scenarios", "collection": "enumerate"}
    elif "rows" in data and "scenario_ids" in data.get("design", {}):
        data = {**data, "study_type": "scenarios", "collection": "scenarios"}
    document = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    write_text(directory / "funnel.html", page)
    write_text(directory / "report.json", document)


def report_source(source: Path) -> Path:
    """A report folder is unambiguous. A study output folder can contain several reports."""
    if source.is_dir():
        direct = source / "report.json"
        if direct.is_file():
            return direct
        reports = sorted(
            p
            for pattern in (
                "*/report.json",
                "per_order/*/report.json",
                "agreement/*/report.json",
                "ab/*/report.json",
                *(f"{folder}/*/report.json" for folder in FUNNEL_STAGES),
            )
            for p in source.glob(pattern)
            if p.is_file()
        )
        # A legacy funnel link and a collection link can share an archive.
        reports = list({p.resolve(): p for p in reports}.values())
        if len(reports) == 1:
            return reports[0]
        if reports:
            raise ConfigError(
                "choose a report folder: " + ", ".join(str(p.parent) for p in reports)
            )
        raise ConfigError(f"no report.json in {source} or its report folders")
    if source.name == "funnel.html":
        return source.resolve().with_name("report.json")
    if source.suffix.lower() != ".json":
        raise ConfigError("supply a report folder or a saved report JSON file")
    return source
