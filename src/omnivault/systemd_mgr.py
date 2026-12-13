"""User-level systemd service and timer generator/installer for OmniVault."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

USER_SYSTEMD_DIR = Path.home() / ".config" / "systemd" / "user"


def resolve_ov_command() -> str:
    """Resolve the executable command used inside systemd ExecStart."""
    ov_bin = shutil.which("ov")
    if ov_bin:
        return ov_bin
    return f"{sys.executable} -m omnivault.cli"


def render_unit_files(
    *,
    config_path: Path,
    db_path: Path,
    lock_path: Path,
    apply: bool = True,
    ov_cmd: str | None = None,
) -> tuple[str, str]:
    """Render user-level `omnivault.service` and `omnivault.timer` unit contents."""
    cmd = ov_cmd or resolve_ov_command()
    flock_bin = shutil.which("flock") or "/usr/bin/flock"
    apply_flag = " --apply" if apply else ""
    exec_line = (
        f"{flock_bin} -n {lock_path} "
        f"{cmd} scan --config {config_path} --db {db_path} --no-lock{apply_flag}"
    )

    service = (
        "[Unit]\n"
        "Description=OmniVault Periodic Intake Organizer & Deduplicator\n"
        "After=default.target\n\n"
        "[Service]\n"
        "Type=oneshot\n"
        f"ExecStart={exec_line}\n"
        "StandardOutput=journal\n"
        "StandardError=journal\n"
    )

    timer = (
        "[Unit]\n"
        "Description=Run OmniVault intake reconciliation twice daily\n\n"
        "[Timer]\n"
        "OnBootSec=5min\n"
        "OnUnitActiveSec=12h\n"
        "Persistent=true\n\n"
        "[Install]\n"
        "WantedBy=timers.target\n"
    )
    return service, timer


def render_ui_unit(
    *,
    config_path: Path,
    db_path: Path,
    port: int = 8765,
    lan: bool = False,
    read_only: bool = False,
    auth_token: str | None = None,
    ov_cmd: str | None = None,
) -> str:
    """Render user-level `omnivault-ui.service` unit for the responsive web explorer."""
    cmd = ov_cmd or resolve_ov_command()
    flags = [f"--config {config_path}", f"--db {db_path}", f"--port {int(port)}", "--no-open"]
    if lan:
        flags.append("--lan")
    if read_only:
        flags.append("--read-only")
    if auth_token:
        flags.append(f"--token {auth_token}")
    exec_line = f"{cmd} ui {' '.join(flags)}"
    return (
        "[Unit]\n"
        "Description=OmniVault Responsive Web Explorer\n"
        "After=network-online.target\n\n"
        "[Service]\n"
        "Type=simple\n"
        f"ExecStart={exec_line}\n"
        "Restart=on-failure\n"
        "RestartSec=5s\n"
        "StandardOutput=journal\n"
        "StandardError=journal\n\n"
        "[Install]\n"
        "WantedBy=default.target\n"
    )


def render_watch_unit(
    *,
    config_path: Path,
    db_path: Path,
    apply: bool = True,
    ov_cmd: str | None = None,
) -> str:
    """Render user-level `omnivault-watch.service` unit for real-time intake watching."""
    cmd = ov_cmd or resolve_ov_command()
    apply_flag = " --apply" if apply else ""
    exec_line = f"{cmd} watch --config {config_path} --db {db_path}{apply_flag}"
    return (
        "[Unit]\n"
        "Description=OmniVault Real-Time Intake Watcher\n"
        "After=default.target\n\n"
        "[Service]\n"
        "Type=simple\n"
        f"ExecStart={exec_line}\n"
        "Restart=on-failure\n"
        "RestartSec=5s\n"
        "StandardOutput=journal\n"
        "StandardError=journal\n\n"
        "[Install]\n"
        "WantedBy=default.target\n"
    )


def render_index_units(
    *,
    config_path: Path,
    db_path: Path,
    lock_path: Path,
    limit: int = 250,
    ov_cmd: str | None = None,
) -> tuple[str, str]:
    """Render background `omnivault-index.service` + `omnivault-index.timer` for FTS5 + eligible AI sync."""
    cmd = ov_cmd or resolve_ov_command()
    flock_bin = shutil.which("flock") or "/usr/bin/flock"
    exec_line = (
        f"{flock_bin} -n {lock_path} "
        f"{cmd} ai sync --config {config_path} --db {db_path} --limit {int(limit)}"
    )
    service = (
        "[Unit]\n"
        "Description=OmniVault Background FTS5 & Eligible AI Indexer\n"
        "After=default.target\n\n"
        "[Service]\n"
        "Type=oneshot\n"
        "Nice=15\n"
        f"ExecStart={exec_line}\n"
        "StandardOutput=journal\n"
        "StandardError=journal\n"
    )
    timer = (
        "[Unit]\n"
        "Description=Sync OmniVault FTS5 & eligible AI embeddings hourly\n\n"
        "[Timer]\n"
        "OnBootSec=3min\n"
        "OnUnitActiveSec=1h\n"
        "Persistent=true\n\n"
        "[Install]\n"
        "WantedBy=timers.target\n"
    )
    return service, timer


def install_user_units(
    *,
    config_path: Path,
    db_path: Path,
    lock_path: Path,
    unit_dir: Path | None = None,
    apply_scan: bool = True,
    write_files: bool = False,
    enable_timer: bool = False,
    include_ui: bool = False,
    ui_port: int = 8765,
    ui_lan: bool = False,
    ui_read_only: bool = False,
    ui_token: str | None = None,
    include_watch: bool = False,
    include_index: bool = False,
    index_limit: int = 250,
) -> dict:
    """Render and optionally write/enable user-level systemd units (dry-run by default)."""
    target_dir = unit_dir or USER_SYSTEMD_DIR
    service_txt, timer_txt = render_unit_files(
        config_path=config_path,
        db_path=db_path,
        lock_path=lock_path,
        apply=apply_scan,
    )
    service_path = target_dir / "omnivault.service"
    timer_path = target_dir / "omnivault.timer"

    ui_service_path = target_dir / "omnivault-ui.service"
    ui_service_txt = (
        render_ui_unit(
            config_path=config_path,
            db_path=db_path,
            port=ui_port,
            lan=ui_lan,
            read_only=ui_read_only,
            auth_token=ui_token,
        )
        if include_ui
        else None
    )

    watch_service_path = target_dir / "omnivault-watch.service"
    watch_service_txt = (
        render_watch_unit(
            config_path=config_path,
            db_path=db_path,
            apply=apply_scan,
        )
        if include_watch
        else None
    )

    index_service_path = target_dir / "omnivault-index.service"
    index_timer_path = target_dir / "omnivault-index.timer"
    index_service_txt, index_timer_txt = (
        render_index_units(
            config_path=config_path,
            db_path=db_path,
            lock_path=lock_path.with_name("omnivault-index.lock"),
            limit=index_limit,
        )
        if include_index
        else (None, None)
    )

    if not write_files:
        return {
            "written": False,
            "enabled": False,
            "enabled_units": [],
            "service_path": str(service_path),
            "timer_path": str(timer_path),
            "service": service_txt,
            "timer": timer_txt,
            "ui_service_path": str(ui_service_path) if include_ui else None,
            "ui_service": ui_service_txt,
            "watch_service_path": str(watch_service_path) if include_watch else None,
            "watch_service": watch_service_txt,
            "index_service_path": str(index_service_path) if include_index else None,
            "index_timer_path": str(index_timer_path) if include_index else None,
            "index_service": index_service_txt,
            "index_timer": index_timer_txt,
        }

    target_dir.mkdir(parents=True, exist_ok=True)
    service_path.write_text(service_txt)
    timer_path.write_text(timer_txt)
    if ui_service_txt is not None:
        ui_service_path.write_text(ui_service_txt)
    if watch_service_txt is not None:
        watch_service_path.write_text(watch_service_txt)
    if index_service_txt is not None and index_timer_txt is not None:
        index_service_path.write_text(index_service_txt)
        index_timer_path.write_text(index_timer_txt)

    enabled = False
    enabled_units: list[str] = []
    if enable_timer:
        subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
        units_to_enable = ["omnivault.timer"]
        if include_ui:
            units_to_enable.append("omnivault-ui.service")
        if include_watch:
            units_to_enable.append("omnivault-watch.service")
        if include_index:
            units_to_enable.append("omnivault-index.timer")
        for u in units_to_enable:
            subprocess.run(["systemctl", "--user", "enable", "--now", u], check=True)
            enabled_units.append(u)
        enabled = True

    return {
        "written": True,
        "enabled": enabled,
        "enabled_units": enabled_units,
        "service_path": str(service_path),
        "timer_path": str(timer_path),
        "service": service_txt,
        "timer": timer_txt,
        "ui_service_path": str(ui_service_path) if include_ui else None,
        "ui_service": ui_service_txt,
        "watch_service_path": str(watch_service_path) if include_watch else None,
        "watch_service": watch_service_txt,
        "index_service_path": str(index_service_path) if include_index else None,
        "index_timer_path": str(index_timer_path) if include_index else None,
        "index_service": index_service_txt,
        "index_timer": index_timer_txt,
    }
