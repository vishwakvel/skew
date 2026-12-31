"""What a lock records: the exact files and the versions they ran on."""

import hashlib
import platform
from collections.abc import Sequence
from pathlib import Path

import torch

VERSIONS = {"python": platform.python_version(), "torch": torch.__version__, "machine": platform.machine()}


def hashes(root: Path, patterns: Sequence[str]) -> dict[str, str]:
    files = sorted(f for p in patterns for f in root.glob(p))
    return {str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
