"""Ubuntu desktop notifications via `notify-send` with graceful headless fallback."""
from __future__ import annotations

import os
import shutil
import subprocess


def send_notification(
    title: str,
    body: str,
    *,
    urgency: str = "normal",
    notify_bin: str | None = None,
    env: dict[str, str] | None = None,
) -> bool:
    """Send a desktop notification via `notify-send`, returning False if unavailable."""
    binary = notify_bin or shutil.which("notify-send")
    if not binary:
        return False

    proc_env = env if env is not None else os.environ
    if not (
        proc_env.get("DISPLAY")
        or proc_env.get("WAYLAND_DISPLAY")
        or proc_env.get("DBUS_SESSION_BUS_ADDRESS")
    ):
        return False

    try:
        res = subprocess.run(
            [binary, "--app-name=OmniVault", f"--urgency={urgency}", title, body],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return res.returncode == 0
    except OSError:
        return False


def notify_scan_summary(
    counts: dict[str, int],
    *,
    apply: bool,
    notify_bin: str | None = None,
    env: dict[str, str] | None = None,
) -> bool:
    """Notify desktop user when an applied scan quarantines duplicates or hits errors."""
    if not apply:
        return False

    dups = int(counts.get("DUPLICATE", 0))
    errs = int(counts.get("ERROR", 0))
    moved = int(counts.get("MOVE", 0))
    if dups == 0 and errs == 0:
        return False

    parts = []
    if dups:
        parts.append(f"{dups} duplicate(s) quarantined")
    if moved:
        parts.append(f"{moved} file(s) organized")
    if errs:
        parts.append(f"{errs} error(s)")

    urgency = "critical" if errs > 0 else "normal"
    return send_notification(
        "OmniVault Scan Complete",
        ", ".join(parts),
        urgency=urgency,
        notify_bin=notify_bin,
        env=env,
    )

