"""Serve a published funnel and its JSON on loopback."""

import json
import os
import shutil
import socket
import webbrowser
from collections.abc import Callable
from contextlib import suppress
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from socketserver import BaseServer
from urllib.parse import quote, urlsplit

from brao.calibration.report_folder import report_source
from brao.errors import ConfigError


def published_files(source: Path) -> tuple[str, dict[str, Path]]:
    document = report_source(source).resolve()
    directory = document.parent
    if document.name != "report.json" or not (directory / "funnel.html").is_file():
        raise ConfigError(
            "select a published report folder, or export the saved JSON with "
            "brao report funnel SOURCE --out DIRECTORY"
        )
    try:
        data = json.loads(document.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ConfigError(f"cannot open {document}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError("expected a saved BRAO report object")
    folders = [directory]
    if data.get("control_graph"):
        folders.append(directory.parent / "control")
    if data.get("stage") == "control" and data.get("study_stage") in ("smoke", "agreement"):
        folders.append(directory.parent / data["study_stage"])
    files = {}
    for folder in folders:
        if folder.is_symlink():
            continue
        for name in ("funnel.html", "report.json"):
            file = folder / name
            if file.is_file() and not file.is_symlink():
                files[f"/{quote(folder.name, safe='')}/{name}"] = file
    entry = f"/{quote(directory.name, safe='')}/funnel.html"
    if entry not in files or entry.replace("/funnel.html", "/report.json") not in files:
        raise ConfigError("the report folder needs both funnel.html and report.json")
    return entry, files


class ReportHandler(BaseHTTPRequestHandler):
    def __init__(
        self,
        request: socket.socket,
        client_address: tuple[str, int],
        server: BaseServer,
        *,
        files: dict[str, Path],
    ) -> None:
        self.files = files
        super().__init__(request, client_address, server)

    def log_message(self, format: str, *args: object) -> None:
        pass

    def do_GET(self) -> None:
        self.send_report(body=True)

    def do_HEAD(self) -> None:
        self.send_report(body=False)

    def send_report(self, *, body: bool) -> None:
        path = self.files.get(urlsplit(self.path).path)
        if path is None or path.is_symlink():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        try:
            stream = path.open("rb")
        except OSError:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        with stream:
            self.send_response(HTTPStatus.OK)
            mime = "application/json" if path.suffix == ".json" else "text/html"
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(os.fstat(stream.fileno()).st_size))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            if body:
                shutil.copyfileobj(stream, self.wfile)


def serve_report(source: Path, *, launch_browser: bool, echo: Callable[[str], None]) -> None:
    route, files = published_files(source)
    handler = partial(ReportHandler, files=files)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    except OSError as exc:
        raise ConfigError(f"could not start the local report server: {exc}") from exc
    with server:
        url = f"http://127.0.0.1:{server.server_port}{route}"
        echo(f"{url}\nPress Ctrl+C to stop.")
        if launch_browser:
            webbrowser.open(url)
        with suppress(KeyboardInterrupt):
            server.serve_forever()
