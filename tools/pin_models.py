"""Resolve Hugging Face commit SHAs and write them into configs/models.yaml.

    pip install huggingface_hub
    python tools/pin_models.py            # show the SHAs that would be pinned
    python tools/pin_models.py --write    # write them into configs/models.yaml

Run this once on Day 1 and commit the result: every stream then uses the same exact revisions.
It needs internet access (a read-only call to the Hugging Face Hub) and is not run by the tests.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import yaml

from common.models import TODO_PIN


def pin_in_text(text: str, key: str, sha: str) -> str:
    """Replace the ``revision:`` line inside the model block ``key`` (comments are preserved)."""
    pattern = re.compile(
        rf"(^  {re.escape(key)}:\n(?:    .*\n)*?    revision: )(\S+)", flags=re.MULTILINE
    )
    new_text, count = pattern.subn(rf"\g<1>{sha}", text, count=1)
    if count != 1:
        raise KeyError(f"could not find a revision line for model {key!r}")
    return new_text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/models.yaml")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--only", nargs="*", help="model keys to pin (default: all unpinned)")
    args = parser.parse_args(argv)

    from huggingface_hub import HfApi

    path = Path(args.config)
    text = path.read_text(encoding="utf-8")
    models = yaml.safe_load(text)["models"]
    api = HfApi()
    for key, entry in models.items():
        if args.only and key not in args.only:
            continue
        if entry.get("revision") != TODO_PIN:
            continue
        sha = api.model_info(entry["hf_id"]).sha
        print(f"{key}: {entry['hf_id']} -> {sha}")
        text = pin_in_text(text, key, sha)
    if args.write:
        path.write_text(text, encoding="utf-8")
        print(f"updated {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
