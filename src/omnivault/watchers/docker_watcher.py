"""ML weight deduplication and Docker bind-mount scratch governance."""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import time
from datetime import datetime
from pathlib import Path

from omnivault.config import APP_DIR, _device_id, resolve_source_targets
from omnivault.core.deduplicator import atomic_move
from omnivault.core.hasher import get_file_sha256
from omnivault.core.scanner import safe_destination
from omnivault.db.repository import record_event

ML_WEIGHT_EXTENSIONS = {
    ".safetensors", ".gguf", ".bin", ".pt", ".pth", ".ckpt", ".onnx", ".tflite", ".whl",
}
DOCKER_INTERNAL_PREFIX = Path("/var/lib/docker")


def is_docker_internal(path: Path) -> bool:
    """Return True if path lies inside Docker's internal storage (`/var/lib/docker`)."""
    resolved = path.resolve()
    return resolved == DOCKER_INTERNAL_PREFIX or DOCKER_INTERNAL_PREFIX in resolved.parents


def default_ml_cache_dirs(config: dict | None = None) -> list[Path]:
    """Return configured and standard ML/pip cache directories that currently exist."""
    candidates: list[Path] = []
    if config:
        for raw in config.get("ml_cache_roots", []):
            candidates.append(Path(raw).expanduser())
        for item in config.get("sources", []):
            dest = Path(item.get("destination") or config["destination"]).expanduser()
            candidates.append(dest / "02_Areas" / "ml_cache")
    candidates.extend(
        [
            Path.home() / "DataVault" / "02_Areas" / "ml_cache",
            Path.home() / ".cache" / "huggingface",
            Path.home() / ".cache" / "torch",
            Path.home() / ".cache" / "pip",
        ]
    )
    seen: set[Path] = set()
    existing: list[Path] = []
    for p in candidates:
        rp = p.resolve()
        if rp not in seen and rp.exists() and rp.is_dir():
            seen.add(rp)
            existing.append(rp)
    return existing


def get_cache_status(config: dict | None = None) -> dict:
    """Summarize ML cache environment variables and directory sizes."""
    ml_base = os.environ.get("OMNIVAULT_ML_CACHE", str(Path.home() / "DataVault" / "02_Areas" / "ml_cache"))
    env_vars = {
        "OMNIVAULT_ML_CACHE": ml_base,
        "HF_HOME": os.environ.get("HF_HOME", ""),
        "TORCH_HOME": os.environ.get("TORCH_HOME", ""),
        "PIP_CACHE_DIR": os.environ.get("PIP_CACHE_DIR", ""),
        "UV_CACHE_DIR": os.environ.get("UV_CACHE_DIR", ""),
    }

    dirs_info: list[dict] = []
    for p in default_ml_cache_dirs(config):
        total_b = 0
        file_n = 0
        for root, _, files in os.walk(p, followlinks=False):
            rp = Path(root)
            for fname in files:
                fp = rp / fname
                try:
                    if fp.is_file() and not fp.is_symlink():
                        total_b += fp.stat().st_size
                        file_n += 1
                except OSError:
                    continue
        dirs_info.append({"path": str(p), "files": file_n, "bytes": total_b})
    return {"env": env_vars, "directories": dirs_info}


def audit_ml_caches(
    conn: sqlite3.Connection,
    config: dict,
    *,
    search_dirs: list[Path] | None = None,
    min_bytes: int = 1024 * 1024,
    apply: bool = False,
    mode: str = "hardlink",
    app_dir: Path | None = None,
) -> dict:
    """Find and optionally deduplicate identical ML weights across caches/projects."""
    if mode not in ("hardlink", "quarantine"):
        raise ValueError(f"Unsupported dedup mode: {mode!r}")

    roots = (
        [Path(d).expanduser().resolve() for d in search_dirs]
        if search_dirs
        else default_ml_cache_dirs(config)
    )
    base_app = app_dir or APP_DIR

    files_by_hash: dict[str, list[tuple[Path, int, int, int]]] = {}
    scanned = 0
    for root in roots:
        if not root.exists() or not root.is_dir() or is_docker_internal(root):
            continue
        for r, dirs, files in os.walk(root, topdown=True, followlinks=False):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            rp = Path(r)
            for fname in files:
                fp = rp / fname
                if fp.suffix.lower() not in ML_WEIGHT_EXTENSIONS or fp.is_symlink():
                    continue
                try:
                    st = fp.stat()
                except OSError:
                    continue
                if not fp.is_file() or st.st_size < min_bytes:
                    continue
                scanned += 1
                digest, _ = get_file_sha256(
                    fp, conn=conn, size_bytes=st.st_size, mtime=st.st_mtime, use_cache=True
                )
                files_by_hash.setdefault(digest, []).append((fp, st.st_size, st.st_dev, st.st_ino))

    conn.commit()

    actions: list[dict] = []
    reclaimable_bytes = 0
    reclaimed_bytes = 0
    deduped = 0

    for digest, entries in files_by_hash.items():
        if len(entries) < 2:
            continue
        entries.sort(key=lambda item: str(item[0]))
        canon_path, canon_size, canon_dev, canon_ino = entries[0]

        for dup_path, dup_size, dup_dev, dup_ino in entries[1:]:
            # Already hardlinked to canonical inode -> zero wasted space
            if dup_dev == canon_dev and dup_ino == canon_ino:
                continue

            reclaimable_bytes += dup_size
            same_fs = dup_dev == canon_dev

            if mode == "hardlink" and same_fs:
                action_name = "HARDLINK_DEDUP" if apply else "WOULD_HARDLINK"
                if apply:
                    tmp_link = dup_path.with_name(dup_path.name + ".omnivault-link")
                    try:
                        os.link(canon_path, tmp_link)
                        os.replace(tmp_link, dup_path)
                    finally:
                        tmp_link.unlink(missing_ok=True)
                    record_event(
                        conn,
                        "ml_cache_hardlinked",
                        dup_path,
                        canon_path,
                        digest,
                        f"Hardlinked {dup_size} bytes",
                    )
                    reclaimed_bytes += dup_size
                    deduped += 1
                actions.append(
                    {
                        "action": action_name,
                        "sha256": digest,
                        "size_bytes": dup_size,
                        "canonical": str(canon_path),
                        "duplicate": str(dup_path),
                    }
                )
                continue

            # Cross-filesystem or explicit quarantine mode -> safe move to ml_cache quarantine
            q_root = (base_app / "quarantine").resolve()
            for item in config.get("sources", []):
                dest, src_q = resolve_source_targets(item, config, app_dir=base_app)
                if _device_id(dest) == dup_dev:
                    q_root = src_q
                    break
            qpath = safe_destination(q_root / "ml_cache" / datetime.now().strftime("%Y-%m") / dup_path.name)
            action_name = "QUARANTINED_ML_DUP" if apply else "WOULD_QUARANTINE_ML_DUP"
            if apply:
                atomic_move(dup_path, qpath, digest)
                record_event(
                    conn,
                    "ml_cache_quarantined",
                    dup_path,
                    qpath,
                    digest,
                    f"Duplicate of {canon_path} ({dup_size} bytes)",
                )
                reclaimed_bytes += dup_size
                deduped += 1
            actions.append(
                {
                    "action": action_name,
                    "sha256": digest,
                    "size_bytes": dup_size,
                    "canonical": str(canon_path),
                    "duplicate": str(dup_path),
                    "quarantine_path": str(qpath),
                }
            )

    if apply:
        conn.commit()

    return {
        "applied": apply,
        "mode": mode,
        "roots": [str(r) for r in roots],
        "scanned": scanned,
        "duplicate_actions": len(actions),
        "deduped": deduped,
        "reclaimable_bytes": reclaimable_bytes,
        "reclaimed_bytes": reclaimed_bytes,
        "actions": actions,
    }


def inspect_docker_bind_mounts(*, docker_bin: str | None = None) -> dict:
    """Read-only inspection of Docker bind mounts via CLI, never touching `/var/lib/docker`."""
    exe = docker_bin or shutil.which("docker")
    if not exe:
        return {"available": False, "error": "docker CLI not found", "mounts": []}

    try:
        ps = subprocess.run(
            [exe, "ps", "-a", "-q"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except OSError as exc:
        return {"available": False, "error": str(exc), "mounts": []}

    if ps.returncode != 0:
        return {
            "available": False,
            "error": ps.stderr.strip() or f"docker ps exited {ps.returncode}",
            "mounts": [],
        }

    ids = [cid.strip() for cid in ps.stdout.splitlines() if cid.strip()]
    if not ids:
        return {"available": True, "containers": 0, "mounts": []}

    insp = subprocess.run(
        [exe, "inspect", *ids],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if insp.returncode != 0:
        return {
            "available": False,
            "error": insp.stderr.strip() or f"docker inspect exited {insp.returncode}",
            "mounts": [],
        }

    try:
        containers = json.loads(insp.stdout)
    except json.JSONDecodeError as exc:
        return {"available": False, "error": str(exc), "mounts": []}

    mounts: list[dict] = []
    for c in containers:
        cname = str(c.get("Name", "")).lstrip("/")
        running = bool(c.get("State", {}).get("Running", False))
        for m in c.get("Mounts", []):
            if m.get("Type") != "bind":
                continue
            src = Path(str(m.get("Source", "")))
            if is_docker_internal(src):
                continue
            mounts.append(
                {
                    "container": cname,
                    "running": running,
                    "source": str(src),
                    "destination": str(m.get("Destination", "")),
                }
            )
    return {"available": True, "containers": len(containers), "mounts": mounts}


def audit_docker_scratch_mounts(
    conn: sqlite3.Connection,
    config: dict,
    *,
    scratch_dirs: list[Path] | None = None,
    ttl_days: int = 14,
    approve: bool = False,
    docker_bin: str | None = None,
    app_dir: Path | None = None,
) -> dict:
    """Audit orphaned stale files in configured/bind-mounted scratch dirs without touching /var/lib/docker."""
    docker_info = inspect_docker_bind_mounts(docker_bin=docker_bin)
    active_running_roots = {
        Path(m["source"]).resolve()
        for m in docker_info.get("mounts", [])
        if m.get("running")
    }

    configured = [
        Path(p).expanduser().resolve()
        for p in (scratch_dirs or config.get("docker_scratch_roots", []))
    ]
    stopped_bind_roots = [
        Path(m["source"]).resolve()
        for m in docker_info.get("mounts", [])
        if not m.get("running")
    ]

    # Never audit /var/lib/docker or any protected root
    protected = {Path(p).expanduser().resolve() for p in config.get("protected_roots", [])}
    candidates: list[Path] = []
    seen: set[Path] = set()
    for p in [*configured, *stopped_bind_roots]:
        if p in seen or not p.exists() or not p.is_dir() or is_docker_internal(p):
            continue
        if any(p == pr or pr in p.parents for pr in protected):
            continue
        if any(p == ar or ar in p.parents for ar in active_running_roots):
            continue
        seen.add(p)
        candidates.append(p)

    now_ts = time.time()
    cutoff_ts = now_ts - ttl_days * 86400
    base_app = app_dir or APP_DIR
    findings: list[dict] = []
    orphan_bytes = 0
    quarantined = 0

    for root in candidates:
        for r, dirs, files in os.walk(root, topdown=True, followlinks=False):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            rp = Path(r)
            for fname in files:
                fp = rp / fname
                if fname.startswith(".") or fp.is_symlink():
                    continue
                try:
                    st = fp.stat()
                except OSError:
                    continue
                if not fp.is_file() or st.st_mtime > cutoff_ts:
                    continue

                age_days = (now_ts - st.st_mtime) / 86400.0
                orphan_bytes += st.st_size

                q_root = (base_app / "quarantine").resolve()
                for item in config.get("sources", []):
                    dest, src_q = resolve_source_targets(item, config, app_dir=base_app)
                    if _device_id(dest) == st.st_dev:
                        q_root = src_q
                        break
                qpath = safe_destination(q_root / "docker_scratch" / datetime.now().strftime("%Y-%m") / fp.name)

                if not approve:
                    findings.append(
                        {
                            "action": "ORPHAN_SCRATCH_PREVIEW",
                            "path": str(fp),
                            "size_bytes": st.st_size,
                            "age_days": round(age_days, 1),
                            "quarantine_path": str(qpath),
                        }
                    )
                    continue

                digest, _ = get_file_sha256(
                    fp, conn=conn, size_bytes=st.st_size, mtime=st.st_mtime, use_cache=True
                )
                atomic_move(fp, qpath, digest)
                record_event(
                    conn,
                    "docker_scratch_quarantined",
                    fp,
                    qpath,
                    digest,
                    f"Orphan scratch ({round(age_days, 1)}d)",
                )
                quarantined += 1
                findings.append(
                    {
                        "action": "ORPHAN_SCRATCH_QUARANTINED",
                        "path": str(fp),
                        "size_bytes": st.st_size,
                        "age_days": round(age_days, 1),
                        "quarantine_path": str(qpath),
                    }
                )

    if approve:
        conn.commit()

    return {
        "docker_available": docker_info.get("available", False),
        "docker_error": docker_info.get("error"),
        "audited_dirs": [str(p) for p in candidates],
        "ttl_days": ttl_days,
        "approved": approve,
        "orphan_count": len(findings),
        "orphan_bytes": orphan_bytes,
        "quarantined": quarantined,
        "findings": findings,
    }

