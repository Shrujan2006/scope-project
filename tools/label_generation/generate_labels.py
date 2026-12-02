"""Ground-truth label generation (SKELETON). Run OFF Kaggle: it needs a Docker daemon.

For every frozen task the script runs the repository's tests inside a container pinned by image
digest, once on the base commit and once with the patch applied, several times each:

    docker run  ->  pytest -n auto (pytest-xdist)  ->  JUnit XML (+ coverage.py data)

Repeated runs identify flaky tests (outcome differs between repeats). Flaky tests are dropped
from the labels and counted: ``label_noise_rate = flaky / (stable + flaky)``. A regression is a
stable test that passes on the base commit and fails with the patch.

What exists and is tested offline: JUnit parsing, repeat aggregation, regression and
label-noise computation, ``LabelRecord`` construction and the ``docker run`` command builder.

What is TODO: preparing the repository checkout (clone, check out ``base_commit``, apply the
patch), collecting per-test coverage, and the batch loop around ``execute_task``. By default
the script only prints the plan (``--execute`` is required to call Docker).

Usage:
    python -m tools.label_generation.generate_labels --tasks data/tasks.jsonl \\
        --repos-dir /path/to/clones --image python@sha256:<digest> --repeats 5 --out data/labels
"""

from __future__ import annotations

import argparse
import re
import subprocess
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

from common.schema import LabelRecord, read_jsonl, write_jsonl

IMAGE_DIGEST_RE = re.compile(r".+@sha256:[0-9a-f]{64}$")
Outcomes = dict[str, str]  # test id -> "passed" | "failed" | "skipped"


def parse_junit_xml(xml_text: str) -> Outcomes:
    """Map ``classname::name`` to passed / failed (failure or error) / skipped."""
    root = ET.fromstring(xml_text)
    outcomes: Outcomes = {}
    for case in root.iter("testcase"):
        test_id = f"{case.get('classname', '')}::{case.get('name', '')}"
        if case.find("failure") is not None or case.find("error") is not None:
            outcomes[test_id] = "failed"
        elif case.find("skipped") is not None:
            outcomes[test_id] = "skipped"
        else:
            outcomes[test_id] = "passed"
    return outcomes


def aggregate_runs(runs: list[Outcomes]) -> tuple[Outcomes, list[str]]:
    """Combine repeated runs. Returns (stable outcomes, flaky test ids).

    A test is stable if it appears in every run with the same outcome; it is flaky if its
    outcome differs between runs. Tests missing from some runs are neither (they are dropped).
    """
    if not runs:
        return {}, []
    seen: dict[str, set[str]] = defaultdict(set)
    count: dict[str, int] = defaultdict(int)
    for run in runs:
        for test_id, outcome in run.items():
            seen[test_id].add(outcome)
            count[test_id] += 1
    stable, flaky = {}, []
    for test_id, outcomes in seen.items():
        if len(outcomes) > 1:
            flaky.append(test_id)
        elif count[test_id] == len(runs):
            stable[test_id] = next(iter(outcomes))
    return stable, sorted(flaky)


def label_noise_rate(n_flaky: int, n_stable: int) -> float:
    total = n_flaky + n_stable
    return n_flaky / total if total else 0.0


def build_label_record(
    task: dict,
    before_runs: list[Outcomes],
    after_runs: list[Outcomes],
) -> LabelRecord:
    """Turn repeated base-commit and patched runs into one ``LabelRecord``."""
    before, flaky_before = aggregate_runs(before_runs)
    after, flaky_after = aggregate_runs(after_runs)
    flaky = sorted(set(flaky_before) | set(flaky_after))
    tests = sorted(
        t
        for t in set(before) & set(after)
        if t not in flaky and before[t] != "skipped" and after[t] != "skipped"
    )
    regressions = [t for t in tests if before[t] == "passed" and after[t] == "failed"]
    return LabelRecord(
        task_id=task["task_id"],
        repo=task["repo"],
        split=task["split"],
        tests=tests,
        regressions=regressions,
        flaky_tests=flaky,
        label_noise_rate=label_noise_rate(len(flaky), len(tests)),
        base_commit=task.get("base_commit"),
    )


def docker_test_command(
    image: str,
    repo_dir: str | Path,
    junit_name: str = "junit.xml",
    workers: str = "auto",
    with_coverage: bool = True,
) -> list[str]:
    """The ``docker run`` command for one test run. No network, repo mounted at /work."""
    pytest_cmd = [
        "python", "-m", "pytest",
        "-n", workers,  # pytest-xdist
        "-p", "no:cacheprovider",
        f"--junitxml=/work/.scope/{junit_name}",
    ]  # fmt: skip
    if with_coverage:  # coverage.py through pytest-cov
        pytest_cmd += ["--cov", "--cov-report=json:/work/.scope/coverage.json"]
    return [
        "docker", "run", "--rm", "--network", "none",
        "-v", f"{Path(repo_dir).resolve()}:/work", "-w", "/work",
        image, *pytest_cmd,
    ]  # fmt: skip


def run_in_container(image: str, repo_dir: Path, junit_name: str) -> Outcomes:
    """Run the suite once and parse the JUnit file. Requires Docker."""
    (Path(repo_dir) / ".scope").mkdir(exist_ok=True)
    cmd = docker_test_command(image, repo_dir, junit_name)
    subprocess.run(cmd, check=False, timeout=60 * 60)  # failing tests give a non-zero exit code
    return parse_junit_xml((Path(repo_dir) / ".scope" / junit_name).read_text(encoding="utf-8"))


def execute_task(task: dict, repos_dir: Path, image: str, repeats: int) -> LabelRecord:
    """TODO: prepare the checkout, then run ``repeats`` times before and after the patch."""
    raise NotImplementedError(
        "TODO: clone the repository under repos_dir, check out base_commit, run the container "
        f"{repeats}x, apply the patch, run it {repeats}x again, then call build_label_record"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tasks", default="data/tasks.jsonl")
    parser.add_argument("--repos-dir", default="data/repos")
    parser.add_argument("--image", required=True, help="container image pinned by sha256 digest")
    parser.add_argument("--repeats", type=int, default=5, help="runs per condition, >= 2")
    parser.add_argument("--out", default="data/labels")
    parser.add_argument("--execute", action="store_true", help="really run Docker (default: plan)")
    args = parser.parse_args(argv)

    if args.repeats < 2:
        parser.error("--repeats must be at least 2 to detect flaky tests")
    if not IMAGE_DIGEST_RE.match(args.image):
        parser.error("--image must be pinned by digest, e.g. python@sha256:<64 hex characters>")

    tasks = list(read_jsonl(args.tasks))
    print(f"{len(tasks)} tasks, {args.repeats} runs x 2 conditions each, image {args.image}")
    if not args.execute:
        print("plan only; pass --execute to run Docker")
        return 0

    by_repo: dict[str, list[LabelRecord]] = defaultdict(list)
    for task in tasks:
        by_repo[task["repo"]].append(
            execute_task(task, Path(args.repos_dir), args.image, args.repeats)
        )
    for repo, records in by_repo.items():
        write_jsonl(Path(args.out) / f"{repo.replace('/', '__')}.jsonl", records)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
