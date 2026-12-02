"""Environment detection and path configuration (Kaggle and local).

On Kaggle:
    /kaggle/input/...   read-only: frozen data (Kaggle Dataset), model weights, earlier outputs
    /kaggle/working/... read-write, kept only if the notebook is saved as a version

Locally everything lives under the repository checkout. Every location can be overridden with
an environment variable, so the same code runs in both places:

    SCOPE_DATA_DIR      frozen task lists, labels and splits
    SCOPE_OUTPUT_DIR    run outputs (one sub-folder per stream)
    SCOPE_CACHE_DIR     LLM response cache and loop checkpoints
    SCOPE_MODELS_DIR    folder holding downloaded model weights
"""

from __future__ import annotations

import json
import os
import platform
import random
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

KAGGLE_ROOT = "/kaggle"
KAGGLE_INPUT = Path("/kaggle/input")
KAGGLE_WORKING = Path("/kaggle/working")
FROZEN_DATASET_SLUG = "scope-frozen-data"
MANIFEST_NAME = "manifest.json"
MANIFEST_PROJECT = "scope"


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def is_kaggle(
    environ: Mapping[str, str] | None = None,
    exists: Callable[[str], bool] = os.path.exists,
) -> bool:
    """True inside a Kaggle notebook (env var set by Kaggle, or /kaggle exists)."""
    environ = os.environ if environ is None else environ
    return "KAGGLE_KERNEL_RUN_TYPE" in environ or exists(KAGGLE_ROOT)


def _is_scope_manifest(path: Path) -> bool:
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("project") == MANIFEST_PROJECT
    except (OSError, ValueError, AttributeError):
        return False


def find_frozen_data_dir(
    environ: Mapping[str, str] | None = None,
    kaggle_input: Path = KAGGLE_INPUT,
    on_kaggle: bool | None = None,
    root: Path | None = None,
) -> Path:
    """Locate the frozen-data folder.

    Order: ``SCOPE_DATA_DIR``; on Kaggle ``/kaggle/input/<slug>`` and then any mounted dataset
    (up to 3 levels deep, since Kaggle's mount layout has changed over time) whose
    ``manifest.json`` says ``"project": "scope"``; finally ``<repo>/data``.
    """
    environ = os.environ if environ is None else environ
    if environ.get("SCOPE_DATA_DIR"):
        return Path(environ["SCOPE_DATA_DIR"])
    on_kaggle = is_kaggle(environ) if on_kaggle is None else on_kaggle
    if on_kaggle and kaggle_input.exists():
        direct = kaggle_input / FROZEN_DATASET_SLUG
        if (direct / MANIFEST_NAME).exists():
            return direct
        for depth in (1, 2, 3):
            pattern = "/".join(["*"] * depth) + "/" + MANIFEST_NAME
            for manifest in sorted(kaggle_input.glob(pattern)):
                if _is_scope_manifest(manifest):
                    return manifest.parent
    return (root or repo_root()) / "data"


@dataclass
class Paths:
    repo_root: Path
    data_dir: Path
    outputs_dir: Path
    cache_dir: Path
    models_dir: Path
    on_kaggle: bool

    def stream_output_dir(self, stream: str) -> Path:
        return self.outputs_dir / stream

    def ensure(self) -> Paths:
        for directory in (self.outputs_dir, self.cache_dir):
            directory.mkdir(parents=True, exist_ok=True)
        return self


def get_paths(
    environ: Mapping[str, str] | None = None,
    on_kaggle: bool | None = None,
    kaggle_input: Path = KAGGLE_INPUT,
    kaggle_working: Path = KAGGLE_WORKING,
    root: Path | None = None,
) -> Paths:
    environ = os.environ if environ is None else environ
    on_kaggle = is_kaggle(environ) if on_kaggle is None else on_kaggle
    root = root or repo_root()
    base = kaggle_working if on_kaggle else root
    cache_default = base / "cache" if on_kaggle else root / ".cache"
    models_default = kaggle_input if on_kaggle else root / "models"
    return Paths(
        repo_root=root,
        data_dir=find_frozen_data_dir(environ, kaggle_input, on_kaggle, root),
        outputs_dir=Path(environ.get("SCOPE_OUTPUT_DIR") or base / "outputs"),
        cache_dir=Path(environ.get("SCOPE_CACHE_DIR") or cache_default),
        models_dir=Path(environ.get("SCOPE_MODELS_DIR") or models_default),
        on_kaggle=on_kaggle,
    )


# ------------------------------------------------------------------------------------ GPU


@dataclass
class GPUInfo:
    count: int = 0
    names: list[str] = field(default_factory=list)
    memory_gb: list[float] = field(default_factory=list)
    compute_capability: list[tuple[int, int]] = field(default_factory=list)
    source: str = "none"


def _detect_with_torch() -> GPUInfo | None:
    try:
        import torch
    except Exception:
        return None
    try:
        if not torch.cuda.is_available():
            return GPUInfo(source="torch")
        n = torch.cuda.device_count()
        props = [torch.cuda.get_device_properties(i) for i in range(n)]
        return GPUInfo(
            count=n,
            names=[p.name for p in props],
            memory_gb=[round(p.total_memory / 1024**3, 1) for p in props],
            compute_capability=[(p.major, p.minor) for p in props],
            source="torch",
        )
    except Exception:
        return None


def _detect_with_nvidia_smi() -> GPUInfo | None:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        ).stdout
    except Exception:
        return None
    info = GPUInfo(source="nvidia-smi")
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        info.names.append(parts[0])
        info.memory_gb.append(round(float(parts[1]) / 1024, 1))
        if len(parts) > 2 and "." in parts[2]:
            major, minor = parts[2].split(".")[:2]
            info.compute_capability.append((int(major), int(minor)))
    info.count = len(info.names)
    return info


def detect_gpus() -> GPUInfo:
    """Describe the visible GPUs (torch first, ``nvidia-smi`` as fallback, else none)."""
    return _detect_with_torch() or _detect_with_nvidia_smi() or GPUInfo()


def choose_dtype(gpu: GPUInfo) -> str:
    """``bfloat16`` only if every GPU supports it (compute capability >= 8.0).

    Kaggle's T4 (7.5) and P100 (6.0) have no bf16 support, so they get ``float16``.
    """
    if gpu.count == 0:
        return "float32"
    if gpu.compute_capability and all(cc >= (8, 0) for cc in gpu.compute_capability):
        return "bfloat16"
    return "float16"


# ---------------------------------------------------------------------------- seeds / report


def set_seeds(seed: int) -> None:
    """Seed ``random``, NumPy and (if installed) torch."""
    import importlib.util

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    import numpy as np

    np.random.seed(seed)
    if importlib.util.find_spec("torch") is not None:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def git_commit(root: Path | None = None) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(root or repo_root()), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def describe_environment(paths: Paths | None = None) -> dict[str, Any]:
    paths = paths or get_paths()
    gpu = detect_gpus()
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "on_kaggle": paths.on_kaggle,
        "gpu": asdict(gpu),
        "recommended_dtype": choose_dtype(gpu),
        "paths": {k: str(v) for k, v in asdict(paths).items() if k != "on_kaggle"},
        "git_commit": git_commit(paths.repo_root),
    }
