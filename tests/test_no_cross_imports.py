"""Streams must stay independent: no stream imports another stream.

Allowed in ``stream*/``: the standard library, third-party libraries, ``common`` and the
stream's own modules. ``common`` must not import any stream.
"""

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STREAM_RE = re.compile(r"^stream\d+$")


def stream_dirs():
    return sorted(p for p in ROOT.iterdir() if p.is_dir() and STREAM_RE.match(p.name))


def violations(source: str, own_package: str | None) -> list[str]:
    """Return a description of every import of a *different* stream, or of an escaping import."""
    found = []
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if STREAM_RE.match(top) and top != own_package:
                    found.append(f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.level >= 2:
                found.append(f"relative import escaping the package (level {node.level})")
            elif node.level == 0 and node.module:
                top = node.module.split(".")[0]
                if STREAM_RE.match(top) and top != own_package:
                    found.append(f"from {node.module} import ...")
        elif isinstance(node, ast.Call):
            name = getattr(node.func, "attr", getattr(node.func, "id", ""))
            if name in ("import_module", "__import__") and node.args:
                arg = node.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    top = arg.value.split(".")[0]
                    if STREAM_RE.match(top) and top != own_package:
                        found.append(f"dynamic import of {arg.value}")
    return found


def test_there_are_four_streams():
    assert [p.name for p in stream_dirs()] == ["stream1", "stream2", "stream3", "stream4"]


def test_no_stream_imports_another_stream():
    problems = []
    for directory in stream_dirs():
        for path in directory.rglob("*.py"):
            for issue in violations(path.read_text(encoding="utf-8"), directory.name):
                problems.append(f"{path.relative_to(ROOT)}: {issue}")
    assert not problems, "cross-stream imports found:\n" + "\n".join(problems)


def test_common_does_not_import_any_stream():
    problems = []
    for path in (ROOT / "common").rglob("*.py"):
        for issue in violations(path.read_text(encoding="utf-8"), None):
            problems.append(f"{path.relative_to(ROOT)}: {issue}")
    assert not problems, "common imports a stream:\n" + "\n".join(problems)


def test_the_checker_actually_catches_violations():
    assert violations("import stream2.run", "stream1")
    assert violations("from stream3 import x", "stream1")
    assert violations("from stream3.rankers import x", "stream1")
    assert violations("import importlib\nimportlib.import_module('stream4.memory')", "stream1")
    assert violations("from .. import stream2", "stream1")
    assert not violations("import stream1.graph\nfrom stream1.methods import x", "stream1")
    assert not violations("import numpy\nfrom common.metrics import accuracy", "stream1")
    assert violations("import stream1", None)  # common importing any stream
