"""Read one reviewable, respondent-level Google Forms survey into a path snapshot."""

from __future__ import annotations

import csv
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

from brao.category.scenario_policy import CLOSING, CONTINUE, STOP, SurveyPath, SurveyPaths
from brao.config.briefs import BriefStudy, SurveyModule, TextModule
from brao.errors import ConfigError

Record = dict[str, Any]


def _google(url: str, params: dict[str, str]) -> Record:
    token = os.environ.get("BRAO_GOOGLE_ACCESS_TOKEN")
    if not token:
        raise ConfigError(
            "provide a read-only OAuth access token in BRAO_GOOGLE_ACCESS_TOKEN "
            "or use a Forms CSV export"
        )
    request = Request(url + "?" + urlencode(params), headers={"Authorization": "Bearer " + token})
    try:
        with urlopen(request, timeout=30) as resp:
            payload = json.load(resp)
            if not isinstance(payload, dict):
                raise ConfigError("Google returned an invalid response")
            return payload
    except HTTPError as exc:
        raise ConfigError(
            f"Google returned HTTP {exc.code}; check access to the form responses and token scopes"
        ) from exc
    except (OSError, URLError, ValueError) as exc:
        raise ConfigError("could not read the Google survey") from exc


def _pages(url: str, params: dict[str, str], field: str) -> list[Record]:
    rows = []
    while True:
        response = _google(url, params)
        rows.extend(response.get(field, []))
        if not (token := response.get("nextPageToken")):
            return rows
        params = {**params, "pageToken": token}


def google_rows(
    source: str, steps: list[str], form: str | None, offered: set[str] | None = None
) -> list[list[str]]:
    url = urlsplit(source)
    identifier = r"([a-zA-Z0-9_-]+)"
    if url.hostname == "drive.google.com" and (
        match := re.fullmatch(r"/drive/(?:u/\d+/)?folders/" + identifier + r"/?", url.path)
    ):
        folder = match[1]
        files = _pages(
            "https://www.googleapis.com/drive/v3/files",
            {
                "q": (
                    f"'{folder}' in parents and trashed = false "
                    "and mimeType = 'application/vnd.google-apps.form'"
                ),
                "fields": "nextPageToken,files(id,name)",
                "supportsAllDrives": "true",
                "includeItemsFromAllDrives": "true",
            },
            "files",
        )
        candidates = [f for f in files if form is None or f["id"] == form]
        if len(candidates) != 1:
            raise ConfigError(
                "select one accessible Google Form with --form ID: "
                + ", ".join(f"{f['name']} ({f['id']})" for f in files)
            )
        form_id = candidates[0]["id"]
    elif (
        url.hostname == "docs.google.com"
        and (
            match := re.fullmatch(
                r"/forms/(?:u/\d+/)?d/" + identifier + r"(?:/(?:edit|viewform))?/?", url.path
            )
        )
        and not form
    ):
        form_id = match[1]
    else:
        raise ConfigError("use a Google Form edit URL, a Drive folder URL, or a CSV file")
    base = "https://forms.googleapis.com/v1/forms/" + form_id
    metadata = _google(base, {})
    aliases: dict[str, set[str]] = {}
    options: dict[str, set[str]] = {}
    for item in metadata.get("items", []):
        questions = (
            [item["questionItem"]["question"]]
            if "questionItem" in item
            else item.get("questionGroupItem", {}).get("questions", [])
        )
        for q in questions:
            qid = q["questionId"]
            choices = q.get("choiceQuestion") or item.get("questionGroupItem", {}).get(
                "grid", {}
            ).get("columns", {})
            options[qid] = {opt["value"] for opt in choices.get("options", []) if "value" in opt}
            row = q.get("rowQuestion", {}).get("title")
            for label in (
                qid,
                row,
                (item.get("title", "") + " [" + row + "]") if row else item.get("title"),
            ):
                if label:
                    aliases.setdefault(label, set()).add(qid)
    ids: list[str] = []
    for step in steps:
        if len(aliases.get(step, set())) != 1:
            raise ConfigError(f"select a unique Google question title or ID for {step!r}")
        ids.extend(aliases[step])
    if len(set(ids)) != len(ids):
        raise ConfigError("each survey step must identify a different question")
    if offered is not None:
        for qid in ids:
            offered.update(options[qid])
    rows = []
    for respondent in _pages(base + "/responses", {}, "responses"):
        values = []
        for qid in ids:
            answers = (
                respondent.get("answers", {}).get(qid, {}).get("textAnswers", {}).get("answers", [])
            )
            if len(answers) > 1:
                raise ConfigError("a survey step must record one next action per respondent")
            values.append(answers[0]["value"] if answers else "")
        rows.append(values)
    return rows


def import_survey(
    source: str, study: BriefStudy, steps: list[str], mapping: Path | None, form: str | None
) -> SurveyPaths:
    if not steps or len(steps) != len(set(steps)):
        raise ConfigError(
            "supply distinct --step column titles or question IDs in buyer turn order"
        )
    topics = {key: m for key in study.modules if isinstance((m := study.module(key)), TextModule)}
    usable = {key for key, module in study.modules.items() if not isinstance(module, SurveyModule)}
    endings = usable - topics.keys()
    default_decision = study.default_decision
    labels: dict[str, set[str]] = defaultdict(set)
    for key in usable:
        labels[study.label(key)].add(key)
        if key in topics:
            labels[topics[key].text].add(key)
    names = {label: next(iter(keys)) for label, keys in labels.items() if len(keys) == 1}
    names.update({key: key for key in usable})
    names.update({key: key for key in (STOP, CONTINUE, "@unknown")})
    if default_decision:
        names[CLOSING] = default_decision
    offered: set[str] = set()
    try:
        if mapping:
            aliases = YAML(typ="safe").load(mapping.read_text(encoding="utf-8"))
            targets = usable | {STOP, CONTINUE, "@unknown"}
            if CLOSING in names:
                targets.add(CLOSING)
            if not isinstance(aliases, dict) or any(
                not isinstance(k, str) or not isinstance(v, str) or v not in targets
                for k, v in aliases.items()
            ):
                raise ConfigError(
                    "map response labels to known modules, @stop, @decision, @continue or @unknown"
                )
            names.update(
                {label: names[key] if key == CLOSING else key for label, key in aliases.items()}
            )
            if not source.startswith("https://"):
                offered.update(aliases)
        if source.startswith("https://"):
            rows = google_rows(source, steps, form, offered)
        else:
            if form:
                raise ConfigError("--form selects a Google Drive folder entry")
            local = Path(source)
            if local.is_dir():
                files = sorted(
                    p for p in local.iterdir() if p.is_file() and p.suffix.lower() == ".csv"
                )
                if len(files) != 1:
                    raise ConfigError(
                        f"expected one responses CSV in {local}; found {len(files)}. "
                        "Supply the CSV path to select one."
                    )
                local = files[0]
            with local.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                if not reader.fieldnames or any(reader.fieldnames.count(s) != 1 for s in steps):
                    raise ConfigError("select unique CSV column headers with --step")
                rows = [[r[s] or "" for s in steps] for r in reader]
    except (OSError, YAMLError, csv.Error, UnicodeError) as exc:
        raise ConfigError(f"could not read the survey: {exc}") from exc
    counts: Counter[tuple[tuple[str, ...], str]] = Counter()
    incomplete = 0
    for i, values in enumerate(rows, 1):
        path = []
        ending: str | None = "continue"
        for j, value in enumerate(values):
            raw = value.strip()
            if not raw or raw == "@unknown" or names.get(raw) == "@unknown":
                ending = None
                break
            if raw not in names:
                raise ConfigError(
                    f"response {i}, step {j + 1}: map {raw!r} to a topic or "
                    "terminal action with --mapping"
                )
            key = names[raw]
            if key in (STOP, CONTINUE) or key in endings:
                if any(v.strip() for v in values[j + 1 :]):
                    raise ConfigError(f"response {i} has answers after its closing action")
                ending = key.removeprefix("@")
                break
            if key in path:
                raise ConfigError(f"response {i} repeats topic {key}; review the step mapping")
            path.append(key)
        if ending is not None:
            counts[tuple(path), ending] += 1
        else:
            incomplete += 1
    if not counts:
        raise ConfigError("no complete buyer paths; mark a known ending with @stop or @decision")
    return SurveyPaths(
        version=1,
        study=study.name,
        incomplete_responses=incomplete,
        stop_offered=any(names.get(label) == STOP for label in offered)
        or any(ending == "stop" for _, ending in counts),
        paths=[
            SurveyPath.model_validate({"topics": list(p), "ending": e, "count": n})
            for (p, e), n in sorted(counts.items())
        ],
    )
