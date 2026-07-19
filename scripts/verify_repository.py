"""Verify file hashes and scan publication scripts for internal metadata."""

from __future__ import annotations

import csv
import hashlib
import re
import sys
from pathlib import Path

from repo_paths import REPO_ROOT


FORBIDDEN_SCRIPT_PATTERNS = {
    "absolute_windows_path": re.compile(r"(?:[A-Z]:\\|C:\\Users\\)", re.IGNORECASE),
    "internal_working_terms": re.compile(
        r"abomination|codex|chatgpt|quarantine|\brescue\b|p-hacking|TODO|FIXME|HACK",
        re.IGNORECASE,
    ),
}

PUBLICATION_SECURITY_PATTERNS = {
    "private_key": re.compile(
        r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"
    ),
    "github_token": re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{20,}\b"),
    "openai_key": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    "aws_access_key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "credential_assignment": re.compile(
        r"\b(?:password|passwd|api[_-]?key|secret|access[_-]?token)\b"
        r"\s*[=:]\s*[\"']?([^\s,;\"']{6,})",
        re.IGNORECASE,
    ),
    "email_address": re.compile(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    ),
    "absolute_windows_path": re.compile(r"\b[A-Za-z]:\\"),
}

TEXT_SUFFIXES = {
    ".py", ".md", ".json", ".csv", ".txt", ".cff", ".toml",
    ".yml", ".yaml", ".ini", ".cfg",
}

FORBIDDEN_PATH_PATTERN = re.compile(
    r"(^|/)(?:\.env(?:\..*)?|\.rhistory|\.rdata|\.ruserdata|\.venv|venv|env|"
    r"\.pytest_cache|\.ipynb_checkpoints|\.idea|\.vscode|__pycache__)(?:/|$)|"
    r"(?:\.bak|\.backup|\.tmp|\.temp|~)$|~\$|\.docm?$",
    re.IGNORECASE,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    manifest_path = REPO_ROOT / "ARTIFACT_MANIFEST.csv"
    if not manifest_path.is_file():
        print("FAIL: ARTIFACT_MANIFEST.csv is missing")
        return 1

    missing: list[str] = []
    mismatches: list[str] = []
    with manifest_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        path = REPO_ROOT / row["path"]
        if not path.is_file():
            missing.append(row["path"])
        elif sha256(path) != row["sha256"]:
            mismatches.append(row["path"])

    manifested = {row["path"].replace("\\", "/") for row in rows}
    ignored_parts = {"reproduced", "__pycache__", ".git"}
    actual = {
        path.relative_to(REPO_ROOT).as_posix()
        for path in REPO_ROOT.rglob("*")
        if path.is_file()
        and path.name != "ARTIFACT_MANIFEST.csv"
        and not ignored_parts.intersection(path.relative_to(REPO_ROOT).parts)
        and path.suffix not in {".pyc", ".pyo"}
    }
    unmanifested = sorted(actual - manifested)

    scan_hits: list[str] = []
    excluded_from_content_scan = {"verify_repository.py"}
    for path in sorted((REPO_ROOT / "scripts").glob("*.py")):
        if path.name in excluded_from_content_scan:
            continue
        text = path.read_text(encoding="utf-8")
        for name, pattern in FORBIDDEN_SCRIPT_PATTERNS.items():
            if pattern.search(text):
                scan_hits.append(f"{path.name}: {name}")

    security_hits: list[str] = []
    forbidden_paths: list[str] = []
    large_files: list[str] = []
    duplicate_groups: list[list[str]] = []
    hashes: dict[str, list[str]] = {}
    publication_files = [
        path for path in REPO_ROOT.rglob("*")
        if path.is_file()
        and path.name != "ARTIFACT_MANIFEST.csv"
        and not ignored_parts.intersection(path.relative_to(REPO_ROOT).parts)
        and path.suffix not in {".pyc", ".pyo"}
    ]
    for path in publication_files:
        relative = path.relative_to(REPO_ROOT).as_posix()
        if FORBIDDEN_PATH_PATTERN.search(relative):
            forbidden_paths.append(relative)
        if path.stat().st_size > 50 * 1024 * 1024:
            large_files.append(relative)
        hashes.setdefault(sha256(path), []).append(relative)
        if path.name == "verify_repository.py":
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES and path.name != ".gitignore":
            continue
        try:
            content = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            continue
        for name, pattern in PUBLICATION_SECURITY_PATTERNS.items():
            if pattern.search(content):
                security_hits.append(f"{relative}: {name}")
    duplicate_groups = sorted(
        sorted(paths) for paths in hashes.values() if len(paths) > 1
    )

    required_files = ["README.md", ".gitignore", "CITATION.cff", "requirements.txt"]
    missing_required = [name for name in required_files if not (REPO_ROOT / name).is_file()]
    print(f"manifest files: {len(rows)}")
    print(f"missing files: {len(missing)}")
    print(f"hash mismatches: {len(mismatches)}")
    print(f"unmanifested files: {len(unmanifested)}")
    print(f"publication scan hits: {len(scan_hits)}")
    print(f"security or personal-data hits: {len(security_hits)}")
    print(f"forbidden temporary/environment paths: {len(forbidden_paths)}")
    print(f"files over 50 MiB: {len(large_files)}")
    print(f"duplicate file groups: {len(duplicate_groups)}")
    print(f"missing required repository files: {len(missing_required)}")
    failures = (
        missing + mismatches + unmanifested + scan_hits + security_hits
        + forbidden_paths + large_files + missing_required
    )
    for value in failures:
        print(f"- {value}")
    for group in duplicate_groups:
        print(f"- duplicate: {', '.join(group)}")
    passed = not failures and not duplicate_groups
    print("REPOSITORY_INTEGRITY_PASS" if passed else "REPOSITORY_INTEGRITY_FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
