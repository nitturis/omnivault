#!/usr/bin/env python3
"""Phase 8 tests: ML cache env hooks, weight hardlink/quarantine dedup, and Docker scratch audit."""
from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from omnivault import cli
from omnivault.db.repository import connect_db
from omnivault.watchers.docker_watcher import (
    audit_docker_scratch_mounts,
    audit_ml_caches,
    is_docker_internal,
)


def _set_age_days(path: Path, days: float) -> None:
    ts = time.time() - days * 86400
    os.utime(path, (ts, ts))


class OmniVaultPhase8Tests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.dest = self.root / "DataVault"
        self.db_path = self.root / "app" / "omnivault.db"
        self.cfg_path = self.root / "config.json"
        self.config = {
            "destination": str(self.dest),
            "sources": [
                {
                    "path": str(self.root / "Downloads"),
                    "label": "Downloads",
                    "destination": str(self.dest),
                    "quarantine": str(self.root / "app" / "quarantine"),
                }
            ],
            "protected_roots": [],
            "protected_names": [".git", "__pycache__"],
            "project_markers": [".git"],
            "ignored_extensions": [".part", ".tmp"],
            "max_file_age_minutes": 5,
            "preserve_source_subfolders": True,
            "quarantine_duplicates": True,
            "dedup_scope": "storage_aware",
        }
        (self.root / "Downloads").mkdir(parents=True)
        self.cfg_path.write_text(json.dumps(self.config))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run_ov(self, *args: str) -> tuple[int, str]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(list(args))
        return rc, buf.getvalue()

    def test_shell_hook_exports_centralized_ml_cache_vars(self) -> None:
        hook = Path(__file__).resolve().parent.parent / "shell_hooks" / "omnivault_env.sh"
        res_syn = subprocess.run(["bash", "-n", str(hook)], capture_output=True, text=True, check=False)
        self.assertEqual(res_syn.returncode, 0, res_syn.stderr)

        fake_home = self.root / "home"
        fake_home.mkdir()
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(fake_home)}
        proc = subprocess.run(
            ["bash", "-c", f"source '{hook}' && printf '%s|%s|%s' \"$HF_HOME\" \"$TORCH_HOME\" \"$PIP_CACHE_DIR\""],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        hf, torch_h, pip_c = proc.stdout.split("|")
        expected_base = f"{fake_home}/DataVault/02_Areas/ml_cache"
        self.assertEqual(hf, f"{expected_base}/huggingface")
        self.assertEqual(torch_h, f"{expected_base}/torch")
        self.assertEqual(pip_c, f"{expected_base}/pip")
        self.assertTrue(Path(hf).is_dir())

    def test_ml_weight_hardlink_and_quarantine_deduplication(self) -> None:
        pa = self.root / "proj_a"
        pb = self.root / "proj_b"
        pa.mkdir()
        pb.mkdir()

        w1 = pa / "model.safetensors"
        w2 = pb / "model.safetensors"
        g1 = pa / "llm.gguf"
        g2 = pb / "llm.gguf"
        w1.write_bytes(b"safetensors-payload" * 100)
        w2.write_bytes(b"safetensors-payload" * 100)
        g1.write_bytes(b"gguf-payload" * 100)
        g2.write_bytes(b"gguf-payload" * 100)

        # Dry-run makes zero mutations
        rc_dry, out_dry = self._run_ov(
            "cache", "dedup",
            "--dir", str(pa), "--dir", str(pb),
            "--min-bytes", "100",
            "--config", str(self.cfg_path),
            "--db", str(self.db_path),
        )
        self.assertEqual(rc_dry, 0)
        self.assertIn("DRY-RUN", out_dry)
        self.assertIn("Duplicates: 2", out_dry)
        self.assertNotEqual(w1.stat().st_ino, w2.stat().st_ino)

        # Apply hardlink deduplication -> same inode, both paths readable
        rc_hl, out_hl = self._run_ov(
            "cache", "dedup",
            "--dir", str(pa), "--dir", str(pb),
            "--min-bytes", "100",
            "--mode", "hardlink", "--apply",
            "--config", str(self.cfg_path),
            "--db", str(self.db_path),
        )
        self.assertEqual(rc_hl, 0)
        self.assertIn("Duplicates: 2", out_hl)
        self.assertEqual(w1.stat().st_ino, w2.stat().st_ino)
        self.assertEqual(g1.stat().st_ino, g2.stat().st_ino)
        self.assertEqual(w2.stat().st_nlink, 2)

        # Re-running dedup sees 0 duplicates (already hardlinked)
        conn = connect_db(self.db_path)
        again = audit_ml_caches(conn, self.config, search_dirs=[pa, pb], min_bytes=100, apply=False)
        self.assertEqual(again["duplicate_actions"], 0)

        # Test quarantine mode on a fresh copy
        pc = self.root / "proj_c"
        pc.mkdir()
        g3 = pc / "llm.gguf"
        g3.write_bytes(b"gguf-payload" * 100)
        q_res = audit_ml_caches(
            conn, self.config, search_dirs=[pa, pc], min_bytes=100, apply=True, mode="quarantine",
            app_dir=self.root / "app",
        )
        conn.close()
        self.assertEqual(q_res["deduped"], 1)
        self.assertFalse(g3.exists())
        self.assertTrue(any((self.root / "app" / "quarantine" / "ml_cache").rglob("llm.gguf")))

    def test_docker_scratch_audit_never_touches_docker_internal_and_respects_running(self) -> None:
        self.assertTrue(is_docker_internal(Path("/var/lib/docker")))
        self.assertTrue(is_docker_internal(Path("/var/lib/docker/overlay2/abc")))
        self.assertFalse(is_docker_internal(self.root / "scratch"))

        active_dir = self.root / "active_scratch"
        stale_dir = self.root / "stopped_scratch"
        active_dir.mkdir()
        stale_dir.mkdir()

        active_f = active_dir / "old_in_running_container.bin"
        stale_old = stale_dir / "orphan_dump.bin"
        stale_new = stale_dir / "fresh_output.bin"
        active_f.write_bytes(b"active-bytes")
        stale_old.write_bytes(b"stale-bytes")
        stale_new.write_bytes(b"fresh-bytes")
        _set_age_days(active_f, 30)
        _set_age_days(stale_old, 30)
        _set_age_days(stale_new, 1)

        fake_inspect = json.dumps(
            [
                {
                    "Name": "/running_worker",
                    "State": {"Running": True},
                    "Mounts": [
                        {"Type": "bind", "Source": str(active_dir), "Destination": "/scratch"},
                        {"Type": "bind", "Source": "/var/lib/docker/volumes/x/_data", "Destination": "/internal"},
                    ],
                },
                {
                    "Name": "/stopped_worker",
                    "State": {"Running": False},
                    "Mounts": [
                        {"Type": "bind", "Source": str(stale_dir), "Destination": "/scratch"},
                    ],
                },
            ]
        )

        def fake_run(cmd, **_kwargs):
            if "ps" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout="c1\nc2\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout=fake_inspect, stderr="")

        conn = connect_db(self.db_path)
        with mock.patch("omnivault.watchers.docker_watcher.subprocess.run", side_effect=fake_run):
            dry = audit_docker_scratch_mounts(
                conn, self.config, scratch_dirs=[active_dir, stale_dir], ttl_days=14, approve=False,
                app_dir=self.root / "app",
            )
            self.assertEqual(dry["orphan_count"], 1)
            self.assertEqual(dry["quarantined"], 0)
            self.assertEqual(dry["audited_dirs"], [str(stale_dir.resolve())])
            self.assertTrue(stale_old.exists())

            app = audit_docker_scratch_mounts(
                conn, self.config, scratch_dirs=[active_dir, stale_dir], ttl_days=14, approve=True,
                app_dir=self.root / "app",
            )
            self.assertEqual(app["quarantined"], 1)
            self.assertFalse(stale_old.exists())
            self.assertTrue(stale_new.exists())
            self.assertTrue(active_f.exists())
            self.assertTrue(any((self.root / "app" / "quarantine" / "docker_scratch").rglob("orphan_dump.bin")))

        # Graceful degradation when docker is unavailable
        with mock.patch("omnivault.watchers.docker_watcher.shutil.which", return_value=None):
            no_docker = audit_docker_scratch_mounts(
                conn, self.config, scratch_dirs=[stale_dir], ttl_days=14, approve=False,
                docker_bin=None,
            )
            self.assertFalse(no_docker["docker_available"])
        conn.close()


if __name__ == "__main__":
    unittest.main()

