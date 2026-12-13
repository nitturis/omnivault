"""Portable full-disk discovery and single-command OmniVault onboarding for Linux PCs."""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from omnivault.bridge.install_manifest import install_native_manifests
from omnivault.config import APP_DIR, DEFAULT_CONFIG_DATA, drive_profile, rank_destinations
from omnivault.core.semantic import check_ollama_health
from omnivault.db.repository import connect_db
from omnivault.systemd_mgr import install_user_units

_PSEUDO_FS = {
    "tmpfs", "devtmpfs", "proc", "sysfs", "cgroup", "cgroup2", "pstore",
    "securityfs", "debugfs", "tracefs", "configfs", "fusectl", "hugetlbfs",
    "mqueue", "binfmt_misc", "autofs", "efivarfs", "rpc_pipefs", "nsfs",
    "overlay", "squashfs", "fuse.portal", "fuse.gvfsd-fuse", "devpts", "ramfs",
}
_SYSTEM_MOUNT_PREFIXES = (
    "/boot", "/snap", "/sys", "/proc", "/dev", "/var", "/usr", "/etc", "/tmp",
)
_DEV_ROOT_NAMES = {
    "projects", "work", "workspace", "workspaces", "git", "repos", "repo",
    "src", "dev", "development", "envs", "venvs", "virtualenvs",
    "anaconda3", "miniconda3", "mambaforge", "omnivault", "personaldevelopment",
    "internship_codebase", "go", "cargo", "snap", "public", "templates",
    "timeshift", "timeshift-autosnap",
}
_INTAKE_NAMES = {"downloads", "desktop", "documents", "pictures", "videos", "music"}
_SKIP_DIR_NAMES = {"datavault", "lost+found", "$recycle.bin", "system volume information"}

_HOOK_MARKER_START = "# >>> omnivault initialize >>>"
_HOOK_MARKER_END = "# <<< omnivault initialize <<<"


def _is_user_mount(mount_point: Path, home_dir: Path) -> bool:
    s = str(mount_point)
    if s == "/":
        return True
    if mount_point == home_dir or mount_point in home_dir.parents or home_dir in mount_point.parents:
        return True
    if s.startswith(("/media/", "/mnt/", "/run/media/")):
        return True
    for pref in _SYSTEM_MOUNT_PREFIXES:
        if s == pref or s.startswith(pref + "/"):
            return False
    return True


def _parse_proc_mounts(proc_mounts_path: Path = Path("/proc/mounts")) -> list[tuple[Path, str, str]]:
    """Return [(mount_point, fs_type, opts)] from /proc/mounts."""
    entries: list[tuple[Path, str, str]] = []
    if not proc_mounts_path.exists():
        return entries
    for line in proc_mounts_path.read_text(errors="replace").splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        raw_mp = parts[1].replace("\\040", " ")
        fs_type = parts[2]
        opts = parts[3]
        entries.append((Path(raw_mp), fs_type, opts))
    return entries


def discover_mounts(
    *,
    home_dir: Path | None = None,
    extra_roots: list[Path] | None = None,
    proc_mounts_path: Path = Path("/proc/mounts"),
) -> list[dict]:
    """Discover writable user-facing drives/mounts and propose per-mount DataVault paths."""
    home = (home_dir or Path.home()).expanduser().resolve()
    candidates: list[Path] = [home]

    for mp, fs_type, opts in _parse_proc_mounts(proc_mounts_path):
        if fs_type in _PSEUDO_FS or fs_type.startswith("fuse.snapfuse"):
            continue
        if "ro" in opts.split(","):
            continue
        if not _is_user_mount(mp, home):
            continue
        if not mp.exists() or not mp.is_dir():
            continue
        if str(mp) == "/" and home != Path("/"):
            # On rootfs, vault lives under home rather than /DataVault.
            continue
        if mp not in candidates:
            candidates.append(mp.resolve())

    explicit_set = {r.expanduser().resolve() for r in (extra_roots or [])}
    for root in extra_roots or []:
        rr = root.expanduser().resolve()
        if rr.exists() and rr.is_dir() and rr not in candidates:
            candidates.append(rr)

    seen_devs: set[int] = set()
    vault_map: dict[Path, Path] = {}
    mount_for_vault: dict[Path, Path] = {}
    for base in candidates:
        try:
            st = base.stat()
            if not os.access(base, os.W_OK | os.X_OK):
                continue
        except OSError:
            continue
        if base != home and base not in explicit_set and st.st_dev in seen_devs:
            # Same filesystem already represented (keep the first/home mount).
            continue
        seen_devs.add(st.st_dev)
        vault_path = (home / "DataVault") if base == home else (base / "DataVault")
        vault_map[vault_path.resolve()] = vault_path.resolve()
        mount_for_vault[vault_path.resolve()] = base

    ranked = rank_destinations(list(vault_map.values()))
    drives: list[dict] = []
    for item in ranked:
        vpath = Path(item["destination"]).resolve()
        drives.append(
            {
                **item,
                "mount_root": str(mount_for_vault[vpath]),
                "ml_cache_candidate": str(vpath / "02_Areas" / "ml_cache"),
            }
        )
    return drives


def _find_project_marker(root: Path, markers: set[str], max_depth: int = 2) -> str | None:
    """Return first matched project/env marker within max_depth inside root, else None."""
    try:
        entries = list(root.iterdir())
    except OSError:
        return None
    for entry in entries:
        if entry.name in markers:
            return entry.name
    if max_depth <= 1:
        return None
    for entry in entries:
        if entry.is_dir() and not entry.is_symlink() and not entry.name.startswith("."):
            hit = _find_project_marker(entry, markers, max_depth=max_depth - 1)
            if hit:
                return f"{entry.name}/{hit}"
    return None


def classify_pc_folders(
    *,
    home_dir: Path | None = None,
    drives: list[dict] | None = None,
    config_template: dict | None = None,
) -> tuple[list[dict], list[dict]]:
    """Scan home & writable mount roots to separate intake `sources` from `protected_roots`."""
    home = (home_dir or Path.home()).expanduser().resolve()
    cfg = config_template or DEFAULT_CONFIG_DATA
    markers = set(cfg.get("project_markers", [])) | {"conda-meta", "pyvenv.cfg", ".venv"}
    active_drives = drives if drives is not None else discover_mounts(home_dir=home)

    sources: list[dict] = []
    protected: list[dict] = []
    seen_sources: set[Path] = set()
    seen_protected: set[Path] = set()

    for drv in active_drives:
        mount_root = Path(drv["mount_root"]).resolve()
        vault_dest = Path(drv["destination"]).resolve()
        is_home_root = mount_root == home

        try:
            children = sorted(mount_root.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            continue

        for child in children:
            if not child.is_dir() or child.is_symlink():
                continue
            cname_low = child.name.lower()
            if child.name.startswith(".") or cname_low in _SKIP_DIR_NAMES:
                continue
            resolved_child = child.resolve()
            if resolved_child == vault_dest:
                continue

            if cname_low in _DEV_ROOT_NAMES:
                if resolved_child not in seen_protected:
                    seen_protected.add(resolved_child)
                    protected.append({"path": str(resolved_child), "reason": "known_dev_or_system_dir"})
                continue

            marker_hit = _find_project_marker(resolved_child, markers, max_depth=2)
            if marker_hit and cname_low not in _INTAKE_NAMES:
                if resolved_child not in seen_protected:
                    seen_protected.add(resolved_child)
                    protected.append({"path": str(resolved_child), "reason": f"marker:{marker_hit}"})
                continue

            if is_home_root and cname_low not in _INTAKE_NAMES:
                # Avoid pulling arbitrary custom home top-level folders unless recognized intake or non-project mount root.
                if marker_hit is None:
                    continue

            if resolved_child not in seen_sources:
                seen_sources.add(resolved_child)
                label = child.name if is_home_root else f"{mount_root.name}_{child.name}"
                sources.append(
                    {
                        "path": str(resolved_child),
                        "label": label,
                        "destination": str(vault_dest),
                    }
                )

    return sources, protected


def build_onboard_config(
    *,
    home_dir: Path | None = None,
    extra_roots: list[Path] | None = None,
    proc_mounts_path: Path = Path("/proc/mounts"),
) -> dict:
    """Discover drives/folders and construct a complete portable OmniVault config dict."""
    drives = discover_mounts(
        home_dir=home_dir,
        extra_roots=extra_roots,
        proc_mounts_path=proc_mounts_path,
    )
    primary_dest = drives[0]["destination"] if drives else str(((home_dir or Path.home()) / "DataVault").resolve())
    sources, protected_info = classify_pc_folders(home_dir=home_dir, drives=drives)

    cfg = dict(DEFAULT_CONFIG_DATA)
    cfg["destination"] = primary_dest
    cfg["sources"] = sources
    cfg["protected_roots"] = [p["path"] for p in protected_info]
    cfg.setdefault("storage_min_free_pct", 10.0)
    cfg.setdefault("storage_min_free_gib", 5.0)
    cfg.setdefault("drive_tier_overrides", {})

    ml_drives = sorted(
        drives,
        key=lambda d: (d["healthy"], d["effective_tier"], d["free_bytes"]),
        reverse=True,
    )
    recommended_ml_cache = (
        ml_drives[0]["ml_cache_candidate"]
        if ml_drives
        else str(Path(primary_dest) / "02_Areas" / "ml_cache")
    )

    return {
        "config": cfg,
        "drives": drives,
        "sources_detail": sources,
        "protected_detail": protected_info,
        "recommended_ml_cache": recommended_ml_cache,
    }


def _check_xattr_writable(directory: Path) -> bool | None:
    """Return True/False if user.* xattrs work on existing writable directory, or None if not created yet."""
    if not directory.exists() or not hasattr(os, "setxattr"):
        return None if not directory.exists() else False
    try:
        with tempfile.NamedTemporaryFile(dir=directory, prefix=".ov_xattr_", delete=True) as tf:
            os.setxattr(tf.name, "user.omnivault.probe", b"1")
            return os.getxattr(tf.name, "user.omnivault.probe") == b"1"
    except OSError:
        return False


def probe_environment(drives: list[dict], *, ollama_host: str | None = None) -> dict:
    """Check Python, systemd --user, flock, xattr, PyMuPDF, and Ollama readiness."""
    xattr_map = {}
    for d in drives:
        dest = Path(d["destination"])
        probe_dir = dest if dest.exists() else Path(d["mount_root"])
        xattr_map[str(dest)] = _check_xattr_writable(probe_dir)

    sys_ok = False
    if shutil.which("systemctl"):
        proc = subprocess.run(
            ["systemctl", "--user", "show-environment"],
            capture_output=True,
            check=False,
        )
        sys_ok = proc.returncode == 0

    ollama = check_ollama_health(ollama_host) if ollama_host else check_ollama_health()
    return {
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "python_ok": sys.version_info >= (3, 11),
        "flock_bin": shutil.which("flock"),
        "notify_send_bin": shutil.which("notify-send"),
        "systemctl_user_ok": sys_ok,
        "pdf_extractor_fitz": importlib.util.find_spec("fitz") is not None,
        "xattr_support": xattr_map,
        "ollama_available": ollama["available"],
        "ollama_models": ollama.get("models", []),
    }


def _resolve_hook_source() -> Path:
    packaged = Path(__file__).resolve().parent.parent / "data" / "omnivault_env.sh"
    if packaged.exists():
        return packaged
    repo_hook = Path(__file__).resolve().parents[3] / "shell_hooks" / "omnivault_env.sh"
    return repo_hook


def install_shell_hook(
    *,
    app_dir: Path,
    ml_cache_dir: Path,
    rc_path: Path | None = None,
    apply: bool = False,
) -> dict:
    """Install `omnivault_env.sh` into app_dir and add an idempotent block to ~/.bashrc."""
    target_hook = (app_dir / "omnivault_env.sh").expanduser().resolve()
    target_rc = (rc_path or (Path.home() / ".bashrc")).expanduser().resolve()
    block = (
        f"{_HOOK_MARKER_START}\n"
        f'export OMNIVAULT_ML_CACHE="{ml_cache_dir}"\n'
        f'if [ -f "{target_hook}" ]; then\n'
        f'    source "{target_hook}"\n'
        f"fi\n"
        f"{_HOOK_MARKER_END}\n"
    )

    if not apply:
        return {
            "applied": False,
            "hook_path": str(target_hook),
            "rc_path": str(target_rc),
            "block": block,
        }

    src_hook = _resolve_hook_source()
    target_hook.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_hook, target_hook)

    existing = target_rc.read_text() if target_rc.exists() else ""
    if _HOOK_MARKER_START in existing and _HOOK_MARKER_END in existing:
        pre, rest = existing.split(_HOOK_MARKER_START, 1)
        _, post = rest.split(_HOOK_MARKER_END, 1)
        new_rc = pre.rstrip() + ("\n\n" if pre.strip() else "") + block + post.lstrip("\n")
    else:
        sep = "\n\n" if existing and not existing.endswith("\n") else ("\n" if existing else "")
        new_rc = existing + sep + block

    target_rc.parent.mkdir(parents=True, exist_ok=True)
    target_rc.write_text(new_rc)
    return {
        "applied": True,
        "hook_path": str(target_hook),
        "rc_path": str(target_rc),
        "block": block,
    }


def run_onboard(
    *,
    config_path: Path,
    db_path: Path,
    home_dir: Path | None = None,
    extra_roots: list[Path] | None = None,
    proc_mounts_path: Path = Path("/proc/mounts"),
    rc_path: Path | None = None,
    unit_dir: Path | None = None,
    bridge_targets: dict[str, Path] | None = None,
    apply: bool = False,
    force_config: bool = False,
    enable_services: bool = False,
    install_hook: bool = True,
    install_bridge: bool = False,
    with_ui: bool = True,
    ui_port: int = 8765,
    ui_lan: bool = False,
    ui_read_only: bool = False,
    ui_token: str | None = None,
    with_watch: bool = False,
    with_index: bool = True,
    index_limit: int = 250,
) -> dict:
    """Discover disks/folders across a PC and preview or provision OmniVault end-to-end."""
    plan = build_onboard_config(
        home_dir=home_dir,
        extra_roots=extra_roots,
        proc_mounts_path=proc_mounts_path,
    )
    env_probe = probe_environment(plan["drives"])

    cfg_target = config_path.expanduser().resolve()
    db_target = db_path.expanduser().resolve()
    app_dir = db_target.parent
    cfg_exists = cfg_target.exists()
    will_write_config = (not cfg_exists) or force_config

    ml_cache_path = Path(plan["recommended_ml_cache"])
    hook_res = (
        install_shell_hook(
            app_dir=app_dir,
            ml_cache_dir=ml_cache_path,
            rc_path=rc_path,
            apply=apply,
        )
        if install_hook
        else None
    )

    unit_res = install_user_units(
        config_path=cfg_target,
        db_path=db_target,
        lock_path=app_dir / "omnivault.lock",
        unit_dir=unit_dir,
        apply_scan=True,
        write_files=apply,
        enable_timer=bool(apply and enable_services),
        include_ui=with_ui,
        ui_port=ui_port,
        ui_lan=ui_lan,
        ui_read_only=ui_read_only,
        ui_token=ui_token,
        include_watch=with_watch,
        include_index=with_index,
        index_limit=index_limit,
    )

    bridge_res = (
        install_native_manifests(
            db_path=db_target,
            launcher_path=app_dir / "bin" / "omnivault_bridge.sh",
            targets=bridge_targets,
            write_files=apply,
        )
        if install_bridge
        else None
    )

    config_status = "preview_new" if not cfg_exists else ("preview_overwrite" if force_config else "preserved_existing")
    created_vaults: list[str] = []
    if apply:
        if will_write_config:
            cfg_target.parent.mkdir(parents=True, exist_ok=True)
            if cfg_exists and force_config:
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                backup_cfg = cfg_target.with_name(f"{cfg_target.name}.bak_{stamp}")
                shutil.copy2(cfg_target, backup_cfg)
            cfg_target.write_text(json.dumps(plan["config"], indent=2) + "\n")
            config_status = "overwritten" if cfg_exists else "created"
        else:
            config_status = "preserved_existing"

        conn = connect_db(db_target)
        conn.close()

        for d in plan["drives"]:
            vp = Path(d["destination"])
            vp.mkdir(parents=True, exist_ok=True)
            created_vaults.append(str(vp))
        ml_cache_path.mkdir(parents=True, exist_ok=True)

    return {
        "applied": apply,
        "config_path": str(cfg_target),
        "config_status": config_status,
        "db_path": str(db_target),
        "created_vaults": created_vaults,
        "plan": plan,
        "environment": env_probe,
        "shell_hook": hook_res,
        "systemd": unit_res,
        "bridge": bridge_res,
    }
