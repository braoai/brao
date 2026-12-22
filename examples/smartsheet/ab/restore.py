"""Rebuild the exact two experimental pages from a supplied original snapshot."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

CONTROL = "867ad0829a49ca4b7562eac0b60ea54d566868852b835626fa93aca8c6de1e32"
VARIANT = "0b9c3ab4f8ae45de54bfc7728119e558bac0fba4f769ec82852fbf6ed263e72c"
ANCHOR = b"<h3><span>Large-scale report limits</span></h3>"


def restore(original: Path, destination: Path) -> None:
    raw = original.read_bytes()
    if sha256(raw).hexdigest() != CONTROL or raw.count(ANCHOR) != 1:
        raise SystemExit("The supplied HTML differs from the original study snapshot.")
    # Keep every original byte, including whitespace around the insertion.
    example = Path(__file__).with_name("scale-b.html").read_bytes()
    start = example.index(b"<h3>When to use large-scale sheets</h3>")
    end = example.index(b"</p>", start) + len(b"</p>")
    edited = raw.replace(ANCHOR, example[start:end] + ANCHOR, 1)
    if sha256(edited).hexdigest() != VARIANT:
        raise SystemExit("The insertion differs from the reviewed study edit.")
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "scale-a.html").write_bytes(raw)
    (destination / "scale-b.html").write_bytes(edited)
    print(f"Verified both study snapshots in {destination}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path, help="Local copy of the original HTML")
    parser.add_argument("destination", type=Path, help="New folder for verified pages")
    args = parser.parse_args()
    restore(args.original, args.destination)
