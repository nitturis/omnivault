"""Installer & archive TTL lifecycle, dpkg/history correlation, RUNBOOK.md, and `ov clean`."""
from __future__ import annotations

import gzip
import sqlite3
import time
from datetime import datetime
from pathlib import Path

from omnivault.config import APP_DIR, _device_id, resolve_source_targets
from omnivault.core.archive_inspector import archive_stem, inspect_archive_parity, is_supported_archive
from omnivault.core.deduplicator import atomic_move
from omnivault.core.scanner import safe_destination
from omnivault.core.xattr_manager import read_provenance_xattrs
from omnivault.db.repository import (
    get_provenance_for_file,
    mark_lifecycle_quarantined,
    upsert_lifecycle_artifact,
)

DEFAULT_TTL_DAYS = 14
INSTALLER_EXTENSIONS = {".deb", ".rpm", ".appimage", ".whl", ".msi", ".exe", ".run", ".iso"}


def is_installer_file(path: Path) -> bool:
    return path.suffix.lower() in INSTALLER_EXTENSIONS


def infer_deb_package_name(filename: str) -> str | None:
    if not filename.lower().endswith(".deb"):
        return None
    stem = filename[:-4]
    if "_" in stem:
        return stem.split("_", 1)[0].strip() or None
    return stem.strip() or None


def default_dpkg_logs() -> list[Path]:
    logs = sorted(Path("/var/log").glob("dpkg.log*"))
    return [p for p in logs if p.is_file()]


def default_history_paths() -> list[Path]:
    candidates = [
        Path.home() / ".bash_history",
        Path.home() / ".zsh_history",
    ]
    return [p for p in candidates if p.exists() and p.is_file()]


def _read_lines_maybe_gzip(path: Path) -> list[str]:
    try:
        if path.suffix == ".gz":
            with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as fh:
                return fh.read().splitlines()
        return path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return []


def correlate_dpkg_log(
    deb_path: Path, *, dpkg_logs: list[Path] | None = None
) -> list[str]:
    """Find matching install/upgrade lines in `/var/log/dpkg.log*` for a `.deb` artifact."""
    pkg = infer_deb_package_name(deb_path.name)
    if not pkg:
        return []
    logs = dpkg_logs if dpkg_logs is not None else default_dpkg_logs()
    matches: list[str] = []
    tokens = (f" install {pkg}:", f" install {pkg} ", f" upgrade {pkg}:", f" upgrade {pkg} ")
    for log_path in logs:
        for line in _read_lines_maybe_gzip(log_path):
            if any(tok in line for tok in tokens):
                matches.append(line.strip())
    return matches[-10:]


def correlate_shell_history(
    artifact_path: Path, *, history_paths: list[Path] | None = None
) -> list[str]:
    """Find recent shell commands mentioning the installer or archive filename."""
    paths = history_paths if history_paths is not None else default_history_paths()
    needles = {artifact_path.name}
    stem = archive_stem(artifact_path)
    if len(stem) >= 4:
        needles.add(stem)

    matches: list[str] = []
    for hist in paths:
        for raw in _read_lines_maybe_gzip(hist):
            line = raw
            if line.startswith(": ") and ";" in line:
                line = line.split(";", 1)[1]
            if any(n in line for n in needles):
                clean = line.strip()
                if clean and clean not in matches:
                    matches.append(clean)
    return matches[-15:]


def _quarantine_root_for_path(
    file_path: Path, config: dict, *, app_dir: Path | None = None
) -> tuple[Path, Path]:
    """Return (vault_root, quarantine_root) on the same filesystem as `file_path`."""
    base_app = app_dir or APP_DIR
    f_dev = _device_id(file_path)
    for item in config.get("sources", []):
        dest, q_root = resolve_source_targets(item, config, app_dir=base_app)
        if _device_id(dest) == f_dev:
            return dest, q_root
    default_dest = Path(config.get("destination", "~/DataVault")).expanduser().resolve()
    if _device_id(default_dest) == f_dev:
        return default_dest, (base_app / "quarantine").resolve()
    return file_path.parent, (file_path.parent / ".omnivault_quarantine").resolve()


def generate_runbook_markdown(
    *,
    file_row: sqlite3.Row,
    artifact_kind: str,
    classification: str,
    provenance: dict,
    dpkg_lines: list[str],
    shell_lines: list[str],
    archive_info: dict | None,
    quarantine_path: Path,
) -> str:
    """Render an audit & re-installation RUNBOOK.md document."""
    lines = [
        f"# OmniVault Artifact Runbook — {file_row['original_filename']}",
        "",
        f"- **Generated:** {datetime.now().isoformat(timespec='seconds')}",
        f"- **Artifact Kind:** `{artifact_kind}` (`{classification}`)",
        f"- **SHA-256:** `{file_row['sha256']}`",
        f"- **Size (bytes):** `{file_row['size_bytes']}`",
        f"- **Original Path:** `{file_row['original_path']}`",
        f"- **Vaulted Path:** `{file_row['current_path']}`",
        f"- **Quarantine Path:** `{quarantine_path}`",
        "",
        "## Provenance",
        f"- **Origin URL:** {provenance.get('origin_url') or '_unknown_'}",
        f"- **Referrer:** {provenance.get('referrer') or '_unknown_'}",
        f"- **Page / Tab Title:** {provenance.get('tab_title') or '_unknown_'}",
        f"- **Source App:** {provenance.get('source_app') or '_unknown_'}",
        "",
    ]

    if archive_info:
        lines.extend(
            [
                "## Archive Verification",
                f"- **Classification:** `{archive_info['classification']}`",
                f"- **Extracted Directory:** `{archive_info.get('extracted_dir') or 'none'}`",
                f"- **Members Matched:** {archive_info['matched_members']} / {archive_info['total_members']} "
                f"(modified={archive_info['modified_members']}, missing={archive_info['missing_members']})",
                "",
            ]
        )

    lines.append("## Installation / Extraction Evidence")
    if dpkg_lines:
        lines.append("### `dpkg.log` Entries")
        lines.append("```text")
        lines.extend(dpkg_lines)
        lines.append("```")
    if shell_lines:
        lines.append("### Shell History Commands")
        lines.append("```bash")
        lines.extend(shell_lines)
        lines.append("```")
    if not dpkg_lines and not shell_lines:
        lines.append("_No `dpkg.log` or shell history commands matched automatically._")

    lines.extend(
        [
            "",
            "## Recovery",
            "To restore the raw artifact from quarantine:",
            "```bash",
            f"ov restore {file_row['id']} --apply",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def run_cleanup(
    conn: sqlite3.Connection,
    config: dict,
    *,
    ttl_days: int | None = None,
    approve: bool = False,
    search_dirs: list[Path] | None = None,
    dpkg_logs: list[Path] | None = None,
    history_paths: list[Path] | None = None,
    app_dir: Path | None = None,
    limit: int | None = None,
) -> dict:
    """Audit TTL-expired installers/archives and quarantine approved items safely."""
    effective_ttl = (
        ttl_days if ttl_days is not None else int(config.get("installer_ttl_days", DEFAULT_TTL_DAYS))
    )
    now_ts = time.time()
    cutoff_ts = now_ts - effective_ttl * 86400

    rows = conn.execute(
        "SELECT * FROM files WHERE status = 'active' ORDER BY id DESC"
    ).fetchall()

    actions: list[dict] = []
    counts = {
        "quarantined_installers": 0,
        "quarantined_archives": 0,
        "flagged_review": 0,
        "runbooks_written": 0,
        "skipped_young": 0,
    }

    inspected = 0
    for row in rows:
        if limit is not None and inspected >= limit:
            break
        path = Path(row["current_path"])
        is_inst = is_installer_file(path)
        is_arch = is_supported_archive(path)
        if not (is_inst or is_arch):
            continue
        if not path.exists() or not path.is_file():
            continue

        inspected += 1
        mtime = float(row["mtime"] or path.stat().st_mtime)
        age_days = max(0.0, (now_ts - mtime) / 86400.0)
        if mtime > cutoff_ts:
            counts["skipped_young"] += 1
            continue

        file_id = int(row["id"])
        vault_root, q_root = _quarantine_root_for_path(path, config, app_dir=app_dir)
        year = datetime.fromtimestamp(mtime).strftime("%Y")
        month = datetime.now().strftime("%Y-%m")

        prov_row = get_provenance_for_file(conn, file_id, path)
        xattrs = read_provenance_xattrs(path)
        prov = {
            "origin_url": (prov_row["origin_url"] if prov_row else None) or xattrs.get("origin_url"),
            "referrer": (prov_row["referrer"] if prov_row else None) or xattrs.get("referrer"),
            "tab_title": (prov_row["tab_title"] if prov_row else None) or xattrs.get("tab_title"),
            "source_app": (prov_row["source_app"] if prov_row else None) or xattrs.get("source_app"),
        }

        if is_inst:
            dpkg_hits = correlate_dpkg_log(path, dpkg_logs=dpkg_logs)
            hist_hits = correlate_shell_history(path, history_paths=history_paths)
            classification = "installed_with_evidence" if (dpkg_hits or hist_hits) else "expired_installer"
            qpath = safe_destination(q_root / "installers" / month / path.name)
            runbook_dest = safe_destination(
                vault_root / "03_Resources" / "Runbooks" / year / f"{path.stem}__RUNBOOK.md"
            )

            if not approve:
                upsert_lifecycle_artifact(
                    conn,
                    file_id=file_id,
                    artifact_kind="installer",
                    ttl_days=effective_ttl,
                    age_days=round(age_days, 2),
                    classification=classification,
                )
                actions.append(
                    {
                        "action": "WOULD_QUARANTINE_INSTALLER",
                        "file_id": file_id,
                        "path": str(path),
                        "quarantine_path": str(qpath),
                        "runbook_path": str(runbook_dest),
                        "classification": classification,
                        "age_days": round(age_days, 1),
                    }
                )
                counts["quarantined_installers"] += 1
                continue

            runbook_md = generate_runbook_markdown(
                file_row=row,
                artifact_kind="installer",
                classification=classification,
                provenance=prov,
                dpkg_lines=dpkg_hits,
                shell_lines=hist_hits,
                archive_info=None,
                quarantine_path=qpath,
            )
            runbook_dest.parent.mkdir(parents=True, exist_ok=True)
            runbook_dest.write_text(runbook_md)
            counts["runbooks_written"] += 1

            atomic_move(path, qpath, row["sha256"])
            now = datetime.now().isoformat(timespec="seconds")
            mark_lifecycle_quarantined(
                conn,
                file_id=file_id,
                new_status="installer_quarantined",
                source_path=path,
                quarantine_path=qpath,
                sha256=row["sha256"],
                details=f"{classification}; runbook={runbook_dest}",
                now=now,
            )
            upsert_lifecycle_artifact(
                conn,
                file_id=file_id,
                artifact_kind="installer",
                ttl_days=effective_ttl,
                age_days=round(age_days, 2),
                classification=classification,
                runbook_path=str(runbook_dest),
                quarantine_path=str(qpath),
            )
            actions.append(
                {
                    "action": "QUARANTINED_INSTALLER",
                    "file_id": file_id,
                    "path": str(path),
                    "quarantine_path": str(qpath),
                    "runbook_path": str(runbook_dest),
                    "classification": classification,
                    "age_days": round(age_days, 1),
                }
            )
            counts["quarantined_installers"] += 1
            continue

        # Archive lifecycle: verify extraction parity before ever quarantining
        arch_info = inspect_archive_parity(
            conn,
            row,
            search_dirs=search_dirs,
            link_provenance=approve,
        )
        cls = arch_info["classification"]
        if cls != "exact_match":
            upsert_lifecycle_artifact(
                conn,
                file_id=file_id,
                artifact_kind="archive",
                ttl_days=effective_ttl,
                age_days=round(age_days, 2),
                classification=cls,
            )
            actions.append(
                {
                    "action": "KEEP_FOR_REVIEW",
                    "file_id": file_id,
                    "path": str(path),
                    "classification": cls,
                    "extracted_dir": arch_info.get("extracted_dir"),
                    "age_days": round(age_days, 1),
                }
            )
            counts["flagged_review"] += 1
            continue

        hist_hits = correlate_shell_history(path, history_paths=history_paths)
        qpath = safe_destination(q_root / "archives" / month / path.name)
        runbook_dest = safe_destination(
            vault_root / "03_Resources" / "Runbooks" / year / f"{archive_stem(path)}__RUNBOOK.md"
        )
        if not approve:
            upsert_lifecycle_artifact(
                conn,
                file_id=file_id,
                artifact_kind="archive",
                ttl_days=effective_ttl,
                age_days=round(age_days, 2),
                classification=cls,
            )
            actions.append(
                {
                    "action": "WOULD_QUARANTINE_ARCHIVE",
                    "file_id": file_id,
                    "path": str(path),
                    "quarantine_path": str(qpath),
                    "runbook_path": str(runbook_dest),
                    "classification": cls,
                    "extracted_dir": arch_info.get("extracted_dir"),
                    "age_days": round(age_days, 1),
                }
            )
            counts["quarantined_archives"] += 1
            continue

        runbook_md = generate_runbook_markdown(
            file_row=row,
            artifact_kind="archive",
            classification=cls,
            provenance=prov,
            dpkg_lines=[],
            shell_lines=hist_hits,
            archive_info=arch_info,
            quarantine_path=qpath,
        )
        runbook_dest.parent.mkdir(parents=True, exist_ok=True)
        runbook_dest.write_text(runbook_md)
        counts["runbooks_written"] += 1

        atomic_move(path, qpath, row["sha256"])
        now = datetime.now().isoformat(timespec="seconds")
        mark_lifecycle_quarantined(
            conn,
            file_id=file_id,
            new_status="archive_quarantined",
            source_path=path,
            quarantine_path=qpath,
            sha256=row["sha256"],
            details=f"{cls}; extracted_dir={arch_info.get('extracted_dir')}; runbook={runbook_dest}",
            now=now,
        )
        upsert_lifecycle_artifact(
            conn,
            file_id=file_id,
            artifact_kind="archive",
            ttl_days=effective_ttl,
            age_days=round(age_days, 2),
            classification=cls,
            runbook_path=str(runbook_dest),
            quarantine_path=str(qpath),
        )
        actions.append(
            {
                "action": "QUARANTINED_ARCHIVE",
                "file_id": file_id,
                "path": str(path),
                "quarantine_path": str(qpath),
                "runbook_path": str(runbook_dest),
                "classification": cls,
                "extracted_dir": arch_info.get("extracted_dir"),
                "age_days": round(age_days, 1),
            }
        )
        counts["quarantined_archives"] += 1

    conn.commit()
    return {"ttl_days": effective_ttl, "approved": approve, "counts": counts, "actions": actions}

