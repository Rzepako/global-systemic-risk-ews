"""Portable paths and artifact lookup for the public thesis repository."""

from __future__ import annotations

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
REPRODUCED_DIR = REPO_ROOT / "reproduced"

def artifact(name: str) -> Path:
    """Return the unique repository artifact with the requested file name."""
    matches = [path for path in REPO_ROOT.rglob(name) if "reproduced" not in path.parts]
    if not matches:
        raise FileNotFoundError(f"Repository artifact not found: {name}")
    if len(matches) > 1:
        rendered = "\n".join(str(path) for path in matches)
        raise RuntimeError(f"Artifact name is ambiguous: {name}\n{rendered}")
    return matches[0]


def output_dir(stage: str) -> Path:
    """Create and return an isolated directory for optional reproductions."""
    path = REPRODUCED_DIR / stage
    path.mkdir(parents=True, exist_ok=True)
    return path
