"""Generate or verify the source integrity manifest from tracked repository files."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "SOURCE_MANIFEST.json"


def expected():
    paths = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode("utf-8").split("\0")
    data = {}
    for name in sorted(set(paths) - {"", MANIFEST.name}):
        path = ROOT / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Not a regular source file: {name}")
        data[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return json.dumps(data, indent=2, sort_keys=True).encode("utf-8") + b"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Refresh manifest after staging intended files.")
    args = parser.parse_args()
    payload = expected()
    if args.write:
        MANIFEST.write_bytes(payload)
    elif MANIFEST.read_bytes() != payload:
        raise SystemExit("Source manifest mismatch: modified, added or removed tracked files.")
    print(f"Verified manifest: {len(json.loads(payload))} tracked files")


if __name__ == "__main__":
    main()
