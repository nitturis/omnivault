#!/usr/bin/env python3
"""Onboarding tests: portable multi-drive discovery, protected root detection, and provisioning."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from omnivault import cli
from omnivault.core.onboarder import run_onboard


class OmniVaultOnboardTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.fake_home = self.root / "new_pc_home"
        self.fake_disk = self.root / "media_data"
        self.cfg_path = self.root / "cfg" / "config.json"
        self.db_path = self.root / "app" / "omnivault.db"
        self.rc_path = self.root / "home_rc" / ".bashrc"
        self.unit_dir = self.root / "systemd_user"
        self.proc_mounts = self.root / "proc_mounts"
        self.proc_mounts.write_text(f"/dev/sda1 {self.fake_disk} ext4 rw,relatime 0 0\n")

        # Seed realistic directories on a simulated brand-new PC
        (self.fake_home / "Downloads").mkdir(parents=True)
        (self.fake_home / "Documents").mkdir(parents=True)
        (self.fake_home / "Downloads" / "invoice.pdf").write_bytes(b"%PDF-1.4\ninvoice\n")
        (self.fake_home / "Projects" / "webapp" / ".git").mkdir(parents=True)
        (self.fake_home / "envs" / "ml" / "conda-meta").mkdir(parents=True)
        (self.fake_home / "CustomCode" / "pyproject.toml").parent.mkdir(parents=True)
        (self.fake_home / "CustomCode" / "pyproject.toml").write_text("[project]\nname='x'\n")

        (self.fake_disk / "ArchivesDump").mkdir(parents=True)
        (self.fake_disk / "ArchivesDump" / "notes.txt").write_text("external disk note")
        (self.fake_disk / "ClientRepo" / ".git").mkdir(parents=True)

        self.rc_path.parent.mkdir(parents=True)
        self.rc_path.write_text("# existing bashrc\nexport FOO=bar\n")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run_ov(self, *args: str) -> tuple[int, str]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(list(args))
        return rc, buf.getvalue()

    def test_onboard_dry_run_discovers_sources_and_protected_without_mutations(self) -> None:
        with mock.patch(
            "omnivault.core.onboarder.run_onboard",
            wraps=run_onboard,
        ):
            res = run_onboard(
                config_path=self.cfg_path,
                db_path=self.db_path,
                home_dir=self.fake_home,
                extra_roots=[self.fake_disk],
                proc_mounts_path=self.proc_mounts,
                rc_path=self.rc_path,
                unit_dir=self.unit_dir,
                apply=False,
                ui_lan=True,
                with_watch=True,
            )
        self.assertFalse(res["applied"])
        src_paths = {s["path"] for s in res["plan"]["sources_detail"]}
        prot_paths = {p["path"] for p in res["plan"]["protected_detail"]}
        self.assertIn(str((self.fake_home / "Downloads").resolve()), src_paths)
        self.assertIn(str((self.fake_disk / "ArchivesDump").resolve()), src_paths)
        self.assertIn(str((self.fake_home / "Projects").resolve()), prot_paths)
        self.assertIn(str((self.fake_home / "envs").resolve()), prot_paths)
        self.assertIn(str((self.fake_home / "CustomCode").resolve()), prot_paths)
        self.assertIn(str((self.fake_disk / "ClientRepo").resolve()), prot_paths)

        # CLI dry-run smoke check with isolated --home
        with mock.patch("omnivault.core.onboarder.discover_mounts") as m_dm:
            m_dm.return_value = res["plan"]["drives"]
            rc, out = self._run_ov(
                "onboard",
                "--config", str(self.cfg_path),
                "--db", str(self.db_path),
                "--home", str(self.fake_home),
                "--extra-root", str(self.fake_disk),
                "--rc", str(self.rc_path),
                "--unit-dir", str(self.unit_dir),
                "--lan",
                "--with-watch",
            )
        self.assertEqual(rc, 0)
        self.assertIn("OmniVault Full-Disk Onboarding (DRY-RUN):", out)

        # Dry-run creates nothing on disk.
        self.assertFalse(self.cfg_path.exists())
        self.assertFalse(self.db_path.exists())
        self.assertFalse(self.unit_dir.exists())
        self.assertNotIn("omnivault initialize", self.rc_path.read_text())

    def test_onboard_apply_provisions_config_db_hook_units_bridge_and_idempotency(self) -> None:
        bridge_targets = {
            "chrome": self.root / "chrome" / "com.omnivault.host.json",
            "firefox": self.root / "firefox" / "com.omnivault.host.json",
        }
        with mock.patch("omnivault.systemd_mgr.subprocess.run") as m_sub:
            res = run_onboard(
                config_path=self.cfg_path,
                db_path=self.db_path,
                home_dir=self.fake_home,
                extra_roots=[self.fake_disk],
                proc_mounts_path=self.proc_mounts,
                rc_path=self.rc_path,
                unit_dir=self.unit_dir,
                bridge_targets=bridge_targets,
                apply=True,
                enable_services=True,
                install_hook=True,
                install_bridge=True,
                with_ui=True,
                ui_port=8899,
                ui_lan=True,
                ui_read_only=True,
                with_watch=True,
            )

        self.assertTrue(res["applied"])
        self.assertEqual(res["config_status"], "created")
        self.assertTrue(self.cfg_path.exists())
        self.assertTrue(self.db_path.exists())
        self.assertTrue((self.fake_home / "DataVault").is_dir())
        self.assertTrue((self.fake_disk / "DataVault").is_dir())

        cfg = json.loads(self.cfg_path.read_text())
        src_paths = {s["path"] for s in cfg["sources"]}
        self.assertIn(str((self.fake_home / "Downloads").resolve()), src_paths)
        self.assertIn(str((self.fake_home / "Documents").resolve()), src_paths)
        self.assertIn(str((self.fake_disk / "ArchivesDump").resolve()), src_paths)
        # Dev/code folders must be in protected_roots, never sources.
        prot = set(cfg["protected_roots"])
        self.assertIn(str((self.fake_home / "Projects").resolve()), prot)
        self.assertIn(str((self.fake_home / "envs").resolve()), prot)
        self.assertIn(str((self.fake_home / "CustomCode").resolve()), prot)
        self.assertIn(str((self.fake_disk / "ClientRepo").resolve()), prot)
        self.assertFalse(prot & src_paths)

        # Shell hook copied & added once to bashrc
        copied_hook = self.db_path.parent / "omnivault_env.sh"
        self.assertTrue(copied_hook.exists())
        rc_txt = self.rc_path.read_text()
        self.assertIn("export FOO=bar", rc_txt)
        self.assertEqual(rc_txt.count("# >>> omnivault initialize >>>"), 1)
        self.assertIn(str(copied_hook.resolve()), rc_txt)

        # All 4 systemd unit files created & enabled cleanly
        self.assertTrue((self.unit_dir / "omnivault.service").exists())
        self.assertTrue((self.unit_dir / "omnivault.timer").exists())
        ui_txt = (self.unit_dir / "omnivault-ui.service").read_text()
        self.assertIn("--lan", ui_txt)
        self.assertIn("--read-only", ui_txt)
        self.assertIn("--port 8899", ui_txt)
        self.assertTrue((self.unit_dir / "omnivault-watch.service").exists())
        self.assertEqual(
            res["systemd"]["enabled_units"],
            [
                "omnivault.timer",
                "omnivault-ui.service",
                "omnivault-watch.service",
                "omnivault-index.timer",
            ],
        )
        self.assertGreaterEqual(m_sub.call_count, 4)

        # Bridge manifests created
        self.assertTrue(bridge_targets["chrome"].exists())
        self.assertTrue(bridge_targets["firefox"].exists())

        # Generated config works directly with `ov scan`
        rc_scan, _ = self._run_ov("scan", "--config", str(self.cfg_path), "--db", str(self.db_path))
        self.assertEqual(rc_scan, 0)

        # Re-running without --force preserves custom config edits & stays idempotent on bashrc
        cfg["custom_keep"] = "user_setting"
        self.cfg_path.write_text(json.dumps(cfg))
        with mock.patch("omnivault.core.onboarder.discover_mounts", return_value=res["plan"]["drives"]):
            rc2, _ = self._run_ov(
                "onboard",
                "--config", str(self.cfg_path),
                "--db", str(self.db_path),
                "--home", str(self.fake_home),
                "--extra-root", str(self.fake_disk),
                "--rc", str(self.rc_path),
                "--unit-dir", str(self.unit_dir),
                "--apply",
            )
        self.assertEqual(rc2, 0)
        self.assertEqual(json.loads(self.cfg_path.read_text()).get("custom_keep"), "user_setting")
        self.assertEqual(self.rc_path.read_text().count("# >>> omnivault initialize >>>"), 1)

        # Re-running with --force backs up existing config before overwriting
        with mock.patch("omnivault.core.onboarder.discover_mounts", return_value=res["plan"]["drives"]):
            rc3, _ = self._run_ov(
                "onboard",
                "--config", str(self.cfg_path),
                "--db", str(self.db_path),
                "--home", str(self.fake_home),
                "--extra-root", str(self.fake_disk),
                "--rc", str(self.rc_path),
                "--unit-dir", str(self.unit_dir),
                "--apply",
                "--force",
            )
        self.assertEqual(rc3, 0)
        self.assertIsNone(json.loads(self.cfg_path.read_text()).get("custom_keep"))
        backups = list(self.cfg_path.parent.glob("config.json.bak_*"))
        self.assertEqual(len(backups), 1)


if __name__ == "__main__":
    unittest.main()

