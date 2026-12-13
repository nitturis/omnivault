"""Recursive intake scanner, project marker protection, and destination routing."""
from __future__ import annotations

import os
import time
from datetime import datetime
from pathlib import Path
from typing import Iterator


def safe_destination(path: Path) -> Path:
    """Avoid overwriting existing files while preserving the original filename."""
    if not path.exists():
        return path
    stem, suffix = path.stem, path.suffix
    counter = 1
    while True:
        candidate = path.with_name(f"{stem}__{counter}{suffix}")
        if not candidate.exists():
            return candidate
        counter += 1


def is_protected_path(candidate: Path, protected_roots: set[Path]) -> bool:
    """Return True if candidate matches or lies inside any protected root."""
    resolved = candidate.resolve()
    return any(resolved == root or root in resolved.parents for root in protected_roots)


_SYSTEM_SKIP_DIRS = {"lost+found", "$RECYCLE.BIN", "System Volume Information"}


def _walk_eligible_dirs(
    source: Path, config: dict, excluded_dest_roots: set[Path]
) -> Iterator[tuple[Path, list[str]]]:
    """Yield `(dir_path, filenames)` topdown while guarding projects, hidden dirs, and vaults."""
    protected_names = set(config.get("protected_names", []))
    project_markers = set(config.get("project_markers", []))
    protected_roots = {
        Path(p).expanduser().resolve() for p in config.get("protected_roots", [])
    }
    source_resolved = source.resolve()

    for root, dirs, files in os.walk(source, topdown=True, followlinks=False):
        root_path = Path(root)

        if is_protected_path(root_path, protected_roots) or root_path.resolve() in excluded_dest_roots:
            dirs[:] = []
            continue

        # Preserve any subtree (below the configured source root) that looks like an active project
        if root_path != source_resolved and any(
            (root_path / marker).exists() for marker in project_markers
        ):
            dirs[:] = []
            continue

        dirs[:] = [
            d for d in dirs
            if d not in protected_names
            and d not in _SYSTEM_SKIP_DIRS
            and not d.startswith(".")
            and not (root_path / d).is_symlink()
            and (root_path / d).resolve() not in excluded_dest_roots
            and not is_protected_path(root_path / d, protected_roots)
        ]
        yield root_path, files


def iter_source_files(
    source: Path, config: dict, excluded_dest_roots: set[Path]
) -> Iterator[Path]:
    """Yield eligible intake files while protecting projects, hidden files, and vaults."""
    ignored_ext = {x.lower() for x in config["ignored_extensions"]}
    min_age = int(config["max_file_age_minutes"]) * 60
    now = time.time()

    for root_path, files in _walk_eligible_dirs(source, config, excluded_dest_roots):
        for filename in files:
            path = root_path / filename
            if filename.startswith(".") or path.is_symlink():
                continue
            if path.suffix.lower() in ignored_ext:
                continue
            try:
                stat = path.stat()
            except OSError:
                continue
            if now - stat.st_mtime < min_age or not path.is_file():
                continue
            yield path


def prune_empty_dirs_in_source(
    source: Path,
    config: dict,
    excluded_dest_roots: set[Path],
    *,
    apply: bool = False,
) -> tuple[list[Path], list[tuple[Path, str]]]:
    """Find or remove empty non-protected subdirectories inside `source` (never removes `source` itself)."""
    source_resolved = source.resolve()
    candidates = [
        rp for rp, _ in _walk_eligible_dirs(source_resolved, config, excluded_dest_roots)
        if rp != source_resolved
    ]
    pruned: list[Path] = []
    pruned_set: set[Path] = set()
    errors: list[tuple[Path, str]] = []

    for rp in reversed(candidates):
        try:
            entries = list(rp.iterdir())
        except OSError as exc:
            errors.append((rp, str(exc)))
            continue
        remaining = [e for e in entries if e not in pruned_set]
        if remaining:
            continue
        if apply:
            try:
                rp.rmdir()
            except OSError as exc:
                errors.append((rp, str(exc)))
                continue
        pruned.append(rp)
        pruned_set.add(rp)

    return pruned, errors


def build_destination(
    file_path: Path,
    source: Path,
    label: str,
    destination: Path,
    config: dict,
    category: str,
    source_cfg: dict | None = None,
) -> Path:
    """Compute collision-safe destination path under DataVault/03_Resources/<Category>/<Year>."""
    source_cfg = source_cfg or {}
    year = datetime.fromtimestamp(file_path.stat().st_mtime).strftime("%Y")
    include_label = source_cfg.get(
        "include_label_in_path", config.get("include_label_in_path", True)
    )
    target_dir = destination / "03_Resources" / category / year
    if include_label and label:
        target_dir = target_dir / label

    preserve_subfolders = source_cfg.get(
        "preserve_source_subfolders", config["preserve_source_subfolders"]
    )
    if preserve_subfolders:
        try:
            relative_parent = file_path.parent.relative_to(source)
            if str(relative_parent) != ".":
                strip_leading = int(source_cfg.get("strip_leading_dirs", 0))
                parts = (
                    relative_parent.parts[strip_leading:]
                    if strip_leading > 0
                    else relative_parent.parts
                )
                if parts:
                    target_dir = target_dir.joinpath(*parts)
        except ValueError:
            pass
    return safe_destination(target_dir / file_path.name)

