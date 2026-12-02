"""Write ``manifest.json`` for a frozen data folder (SHA-256 of every file).

    python -m tools.freeze_manifest data/ --protocol-version 0.1 --container-digest <digest>

The manifest lets every Kaggle run verify that it reads exactly the frozen inputs
(``common.data.verify_manifest``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from common.data import file_sha256
from common.env import MANIFEST_NAME, MANIFEST_PROJECT

SKIP_NAMES = {MANIFEST_NAME, "README.md", "dataset-metadata.json", ".DS_Store"}


def build_manifest(
    root: str | Path, protocol_version: str = "unset", container_digest: str | None = None
) -> dict:
    root = Path(root)
    files = {
        str(path.relative_to(root)): file_sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name not in SKIP_NAMES and not path.name.startswith(".")
    }
    return {
        "project": MANIFEST_PROJECT,
        "protocol_version": protocol_version,
        "container_digest": container_digest,
        "files": files,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("root", nargs="?", default="data")
    parser.add_argument("--protocol-version", default="unset")
    parser.add_argument("--container-digest", default=None)
    args = parser.parse_args(argv)
    manifest = build_manifest(args.root, args.protocol_version, args.container_digest)
    target = Path(args.root) / MANIFEST_NAME
    target.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {target} ({len(manifest['files'])} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
