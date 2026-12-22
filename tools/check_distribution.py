"""Verify the sdist and both wheel builds against the reviewed package files."""

import subprocess
import sys
import tarfile
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile


def manifest() -> dict[str, bytes]:
    # The build patterns alone cannot distinguish a reviewed Python module from
    # an untracked local script. Require an independent inventory in a checkout
    # or the frozen list produced alongside the clean export.
    if Path(".git").exists():
        tracked = subprocess.check_output(
            ["git", "ls-files", "-z", "skills/brao-study", "examples", "src/brao"]
        ).decode()
        reviewed = set(tracked.rstrip("\0").split("\0"))
    elif Path("PACKAGE_FILES.txt").is_file():
        reviewed = set(Path("PACKAGE_FILES.txt").read_text().splitlines())
    else:
        raise SystemExit("Verify in a Git checkout or supply its reviewed PACKAGE_FILES.txt.")
    # The full snapshots are repository downloads. Keep the CLI package small
    # and keep the manifest strict for any other files under examples/.
    reviewed -= {
        f"examples/smartsheet/reports/{stage}/{name}"
        for stage in ("funnel", "agreement", "ab")
        for name in ("funnel.html", "report.json")
    }
    config = tomllib.loads(Path("pyproject.toml").read_text())
    paths = {
        path.as_posix(): path.read_bytes()
        for pattern in config["tool"]["hatch"]["build"]["include"]
        for path in Path().glob(pattern.lstrip("/"))
        if path.is_file()
    }
    if missing_or_extra := paths.keys() ^ reviewed:
        raise SystemExit(f"Review the package manifest for {sorted(missing_or_extra)}")
    return paths


def check_source(path: Path, expected: dict[str, bytes]) -> None:
    with tarfile.open(path) as archive:
        root = path.name.removesuffix(".tar.gz") + "/"
        files = [member for member in archive if not member.isdir()]
        assert all(m.isfile() and m.name.startswith(root) for m in files)
        names = {m.name.removeprefix(root) for m in files}
        assert len(names) == len(files)
        extra = {"pyproject.toml", "README.md", "LICENSE", "PKG-INFO", ".gitignore"}
        assert not names - expected.keys() - extra, names - expected.keys() - extra
        for name, content in expected.items():
            file = archive.extractfile(root + name)
            assert file is not None, name
            assert file.read() == content, name


def check_wheel(path: Path, expected: dict[str, bytes]) -> None:
    # Keep path checks independent of Hatch's mapping. Both examples and skill
    # references must resolve after the package leaves the checkout.
    prefixes = {"src": "", "skills": "brao/_skills/", "examples": "brao/examples/"}
    packaged = {}
    for name, content in expected.items():
        root, relative = name.split("/", 1)
        packaged[prefixes[root] + relative] = content
    metadata = path.name.rsplit("-", 3)[0] + ".dist-info/"
    with ZipFile(path) as wheel, TemporaryDirectory() as work:
        names = set(wheel.namelist())
        assert len(names) == len(wheel.namelist())
        extras = {
            metadata + name
            for name in ("METADATA", "WHEEL", "entry_points.txt", "licenses/LICENSE", "RECORD")
        }
        assert names == packaged.keys() | extras, names ^ (packaged.keys() | extras)
        for name, content in packaged.items():
            assert wheel.read(name) == content, name
        wheel.extractall(work)
        # Import from this wheel even when CI has an editable copy installed.
        subprocess.run(
            [
                sys.executable,
                "-c",
                """from pathlib import Path
from brao import cli
assert Path(cli.__file__).resolve().parent == Path('brao').resolve()
for agent in ('codex', 'claude-code'):
    assert cli.main(['skill', 'install', '--agent', agent]) == 0
for study in ('brao/examples/smartsheet/study.yml', '.agents/skills/brao-study/assets/study.yml',
              '.claude/skills/brao-study/assets/survey-study.yml'):
    assert cli.main(['validate', str(Path(study).resolve()), '--strict']) == 0
""",
            ],
            cwd=work,
            check=True,
        )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run distribution checks without Python optimization.")
    dist = Path(sys.argv[1])
    expected = manifest()
    (source,) = dist.glob("*.tar.gz")
    check_source(source, expected)
    for folder in (dist, dist / "direct"):
        (wheel,) = folder.glob("*.whl")
        check_wheel(wheel, expected)
