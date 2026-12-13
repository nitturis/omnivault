"""Native Messaging host manifest generator/installer for Chrome, Chromium, and Firefox."""
from __future__ import annotations

import json
import os
from pathlib import Path

from omnivault.bridge.native_host import HOST_NAME
from omnivault.systemd_mgr import resolve_ov_command

FIREFOX_EXT_ID = "omnivault@local"
DEFAULT_CHROME_EXT_ID = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"


def default_host_targets(home: Path | None = None) -> dict[str, Path]:
    """Return NativeMessagingHosts manifest paths for installed browser directories."""
    base = home or Path.home()
    targets = {
        "chrome": base / ".config" / "google-chrome" / "NativeMessagingHosts" / f"{HOST_NAME}.json",
        "chromium": base / ".config" / "chromium" / "NativeMessagingHosts" / f"{HOST_NAME}.json",
        "firefox": base / ".mozilla" / "native-messaging-hosts" / f"{HOST_NAME}.json",
    }
    snap_ff = base / "snap" / "firefox" / "common" / ".mozilla"
    if snap_ff.exists():
        targets["firefox_snap"] = snap_ff / "native-messaging-hosts" / f"{HOST_NAME}.json"
    return targets


def build_manifests(
    launcher_path: Path,
    *,
    chrome_ext_id: str = DEFAULT_CHROME_EXT_ID,
    firefox_ext_id: str = FIREFOX_EXT_ID,
) -> tuple[dict, dict]:
    """Build Chrome/Chromium and Firefox Native Messaging manifest dictionaries."""
    common = {
        "name": HOST_NAME,
        "description": "OmniVault pre-flight download deduplicator and provenance bridge",
        "path": str(launcher_path),
        "type": "stdio",
    }
    chrome_manifest = {
        **common,
        "allowed_origins": [f"chrome-extension://{chrome_ext_id}/"],
    }
    firefox_manifest = {
        **common,
        "allowed_extensions": [firefox_ext_id],
    }
    return chrome_manifest, firefox_manifest


def install_native_manifests(
    *,
    db_path: Path,
    launcher_path: Path,
    targets: dict[str, Path] | None = None,
    chrome_ext_id: str = DEFAULT_CHROME_EXT_ID,
    firefox_ext_id: str = FIREFOX_EXT_ID,
    write_files: bool = False,
) -> dict:
    """Preview or write Native Messaging launcher script and browser manifests."""
    host_targets = targets if targets is not None else default_host_targets()
    ov_cmd = resolve_ov_command()
    launcher_script = f"#!/usr/bin/env bash\nexec {ov_cmd} bridge serve --db \"{db_path}\"\n"
    chrome_m, firefox_m = build_manifests(
        launcher_path,
        chrome_ext_id=chrome_ext_id,
        firefox_ext_id=firefox_ext_id,
    )

    rendered: dict[str, dict] = {}
    for browser, path in host_targets.items():
        manifest = firefox_m if "firefox" in browser else chrome_m
        rendered[browser] = {"path": str(path), "manifest": manifest}

    if not write_files:
        return {
            "written": False,
            "launcher_path": str(launcher_path),
            "launcher_script": launcher_script,
            "targets": rendered,
        }

    launcher_path.parent.mkdir(parents=True, exist_ok=True)
    launcher_path.write_text(launcher_script)
    os.chmod(launcher_path, 0o755)

    for browser, info in rendered.items():
        p = Path(info["path"])
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(info["manifest"], indent=2) + "\n")

    return {
        "written": True,
        "launcher_path": str(launcher_path),
        "launcher_script": launcher_script,
        "targets": rendered,
    }

