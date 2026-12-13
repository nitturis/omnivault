"""Configuration loader, drive profiling, and pre-flight sanity checks."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

APP_DIR = Path.home() / ".local" / "share" / "omnivault"
DEFAULT_CONFIG = Path.home() / ".config" / "omnivault" / "config.json"

DEFAULT_CONFIG_DATA: dict = {
    "destination": "~/DataVault",
    "sources": [
        {"path": "~/Downloads", "label": "Downloads"},
        {"path": "~/Desktop", "label": "Desktop"},
    ],
    "protected_roots": [
        "~/Projects",
        "~/Work",
        "~/workspace",
        "~/omnivault",
    ],
    "protected_names": [
        ".git", ".venv", "venv", "node_modules", "__pycache__",
        ".idea", ".vscode", "build", "dist", ".cache",
    ],
    "project_markers": [
        ".git", "pyproject.toml", "package.json", "Cargo.toml",
        "go.mod", "pom.xml", "build.gradle", "Makefile",
    ],
    "ignored_extensions": [".part", ".crdownload", ".tmp", ".swp", ".lock"],
    "max_file_age_minutes": 5,
    "preserve_source_subfolders": True,
    "quarantine_duplicates": True,
    "dedup_scope": "storage_aware",
    "ai_categories": ["Documents", "Presentations", "Spreadsheets", "Development"],
}


def load_config(path: Path) -> dict:
    """Load JSON config, creating a starter file if missing and filling defaults."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(DEFAULT_CONFIG_DATA, indent=2) + "\n")
        print(f"Created starter config: {path}")
    config = json.loads(path.read_text())
    for key, value in DEFAULT_CONFIG_DATA.items():
        config.setdefault(key, value)
    return config


def _existing_ancestor(path: Path) -> Path:
    for candidate in (path, *path.parents):
        if candidate.exists():
            return candidate
    return Path("/")


def _device_id(path: Path) -> int:
    return _existing_ancestor(path).stat().st_dev


def resolve_source_targets(
    item: dict, config: dict, app_dir: Path | None = None
) -> tuple[Path, Path]:
    """Resolve destination DataVault and same-filesystem quarantine root for a source."""
    base_app = app_dir or APP_DIR
    dest_raw = item.get("destination") or config["destination"]
    destination = Path(dest_raw).expanduser().resolve()

    q_raw = item.get("quarantine") or config.get("quarantine")
    if q_raw:
        quarantine_root = Path(q_raw).expanduser().resolve()
    elif _device_id(destination) == _device_id(base_app):
        quarantine_root = (base_app / "quarantine").resolve()
    else:
        quarantine_root = (destination / ".omnivault_quarantine").resolve()

    return destination, quarantine_root


def drive_profile(path: Path) -> dict:
    """Inspect block device media tier (write-cycle endurance) and partition headroom."""
    anchor = _existing_ancestor(path)
    st = anchor.stat()
    maj, min_ = os.major(st.st_dev), os.minor(st.st_dev)
    usage = shutil.disk_usage(anchor)
    free_pct = (usage.free / usage.total * 100.0) if usage.total else 0.0

    dev_name = "unknown"
    media = "unknown"
    tier = 2
    sys_block = Path(f"/sys/dev/block/{maj}:{min_}")
    if sys_block.exists():
        resolved = sys_block.resolve()
        parent = resolved.parent if (resolved / "partition").exists() else resolved
        dev_name = parent.name
        rot_file = parent / "queue" / "rotational"
        rotational = rot_file.read_text().strip() if rot_file.exists() else "1"
        if dev_name.startswith("nvme"):
            media, tier = "nvme", 4
        elif dev_name.startswith("mmcblk"):
            media, tier = "mmc/sd", 1
        elif rotational == "0":
            media, tier = "ssd", 3
        else:
            media, tier = "hdd", 2

    return {
        "device": dev_name,
        "media": media,
        "tier": tier,
        "free_bytes": usage.free,
        "used_bytes": usage.used,
        "total_bytes": usage.total,
        "free_pct": free_pct,
    }


def _drive_score(prof: dict, config: dict | None = None) -> tuple[int, int, float]:
    cfg = config or {}
    min_free_pct = float(cfg.get("storage_min_free_pct", 10.0))
    min_free_gib = float(cfg.get("storage_min_free_gib", 5.0))
    tier_overrides = cfg.get("drive_tier_overrides", {})
    tier = int(tier_overrides.get(prof["media"], prof["tier"]))
    healthy = int(prof["free_pct"] >= min_free_pct and prof["free_bytes"] >= min_free_gib * (1024 ** 3))
    return (healthy, tier, prof["free_pct"])


def pick_preferred_drive(
    dest_a: Path, dest_b: Path, config: dict | None = None
) -> tuple[Path, str]:
    """Choose the better destination drive using write-cycle tier and partition headroom."""
    a = drive_profile(dest_a)
    b = drive_profile(dest_b)

    winner = dest_a if _drive_score(a, config) >= _drive_score(b, config) else dest_b
    w_prof = a if winner == dest_a else b
    reason = f"{w_prof['media']}:{w_prof['device']} ({w_prof['free_pct']:.1f}% free)"
    return winner, reason


def rank_destinations(
    destinations: list[Path], config: dict | None = None
) -> list[dict]:
    """Rank unique destination paths from healthiest/highest-endurance to lowest."""
    seen: set[Path] = set()
    ranked: list[dict] = []
    for d in destinations:
        rd = d.expanduser().resolve()
        if rd in seen:
            continue
        seen.add(rd)
        prof = drive_profile(rd)
        score = _drive_score(prof, config)
        ranked.append(
            {
                "destination": str(rd),
                **prof,
                "healthy": bool(score[0]),
                "effective_tier": score[1],
            }
        )
    ranked.sort(key=lambda item: (item["healthy"], item["effective_tier"], item["free_pct"]), reverse=True)
    return ranked


def run_sanity_checks(
    config: dict, sources: list[dict], apply: bool, app_dir: Path | None = None
) -> list[str]:
    """Check config paths, disk locality, and protected_roots for typos/footguns."""
    warnings: list[str] = []
    project_markers = set(config.get("project_markers", []))

    for raw in config.get("protected_roots", []):
        p = Path(raw).expanduser()
        if not p.exists():
            warnings.append(f"protected_roots path missing (typo or unused): {raw}")

    for item in sources:
        src = Path(item["path"]).expanduser().resolve()
        dest, q_root = resolve_source_targets(item, config, app_dir=app_dir)
        if not src.exists() or not src.is_dir():
            warnings.append(f"source missing or not a directory: {item['path']}")
            continue
        if _device_id(src) != _device_id(dest):
            warnings.append(
                f"cross-filesystem move configured: {src} -> {dest} (copy+verify instead of instant rename)"
            )
        if _device_id(dest) != _device_id(q_root):
            warnings.append(
                f"cross-filesystem quarantine configured: {dest} vs {q_root}"
            )
        root_markers = [m for m in project_markers if (src / m).exists()]
        if root_markers:
            warnings.append(
                f"project marker(s) {root_markers} found directly in source root {src} (ignored for root)"
            )
        if apply:
            free_bytes = shutil.disk_usage(dest if dest.exists() else dest.parent).free
            if free_bytes < 2 * 1024 ** 3:
                warnings.append(f"low free space (<2 GiB) at destination {dest}")
    return warnings

