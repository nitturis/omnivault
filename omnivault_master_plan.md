# OmniVault — Unified Product & Implementation Plan

**Status:** Phase 9 Complete — All Phases (0–9) Implemented & Validated  
**Platform:** Ubuntu Linux 22.04 / 24.04+ (`ext4` / `btrfs`)  
**Primary Stack:** Python 3.11+ & SQLite (expanding to `sqlite-vec`, `Ollama`, `WebExtensions`, and `systemd`)  
**Execution Principle:** Implement sequentially, verify each phase with tests, and keep destructive or AI-driven actions gated behind review workflows.

---

## 1. Product Vision & Final Target

OmniVault is an **autonomous local file organizer, deduplicator, provenance engine, and searchable personal knowledge repository for Ubuntu**. It solves cognitive overload, duplicate multi-GB downloads, forgotten installers, and lost setup context across browsers, CLI scripts, and containers:

1. **Two-Tier Duplicate Prevention & Deduplication**
   - **Post-Write (Bottom-Half):** Authoritative cryptographic hashing (`SHA-256` in MVP, optional `BLAKE3` later) catches byte-identical files across all monitored intake and cache directories.
   - **Pre-Flight (Top-Half, Phase 5):** A Firefox/Chrome WebExtension checks URLs and exact byte sizes against SQLite via Native Messaging at 0% download progress to cancel redundant downloads before bandwidth is wasted.
   - **Semantic Similarity (Phase 7):** Local embeddings (`nomic-embed-text`) flag near-duplicate papers/PDFs as *advisory suggestions*—never automatic deletion.
   - **Archive-vs-Extracted Verification (Phase 6):** Read-only inspection of `.zip`/`.tar.*` manifests (member paths, sizes, CRC32/SHA-256) detects whether an archive has already been extracted or an extracted folder has a corresponding archive, distinguishing exact unmodified extractions from edited/partial ones.
   - **Storage-Aware Cross-Drive Deduplication (Phase 9):** Evaluates physical media endurance (`NVMe > SATA SSD > HDD > SD/MMC/USB` via `/sys/dev/block`) alongside partition free-space headroom to retain canonical copies on higher-endurance, healthy partitions and minimize redundant wear on low-endurance flash (`mmcblk`/USB).
2. **Automatic Provenance & Linux `xattr` Persistence**
   - Captures source URL, referrer, browser tab title, invoking process command (`/proc/<pid>/cmdline`), container context, and post-download shell commands.
   - Stores provenance in SQLite and mirrors key tags (`user.omnivault.origin_url`, `user.omnivault.sha256`) to Linux extended attributes (`xattr`) so metadata survives manual file moves.
3. **Hybrid PARA Storage & Workspace Protection**
   - Protects active software projects (`~/Projects`, `~/Work`, and any folder containing `.git`, `pyproject.toml`, `package.json`, `Makefile`, etc.).
   - Organizes intake folders into a clean `~/DataVault/` hierarchy (`01_Projects`, `02_Areas`, `03_Resources`, `04_Archives`, `05_Inbox_Review`).
4. **Ephemeral Installer & Archive Lifecycle & Auto-`RUNBOOK.md`**
   - Tracks installers and archives (`.deb`, `.AppImage`, `.tar.gz`, `.zip`, `.whl`, `.iso`) with configurable review TTLs.
   - Correlates installation evidence (`dpkg.log` / shell history) to auto-generate a `RUNBOOK.md` capturing where the artifact came from and how it was installed, and verifies archive-vs-extracted folder parity before quarantining redundant raw artifacts.
5. **Fast Local Search & Governance**
   - Unified CLI (`ov find`, `ov status`, `ov duplicates`, `ov report`, `ov clean`), full-text indexing, optional local web UI, and Docker/ML cache (`HF_HOME`, `TORCH_HOME`, `PIP_CACHE_DIR`) auditing.

---

## 2. Core Safety Invariants

- **Hybrid by Default:** Active repositories, virtual environments, and workspace roots are never scanned or reorganized.
- **Dry-Run First:** Every mutating operation defaults to preview mode (`--dry-run`) and requires explicit `--apply` or `--approve`.
- **Quarantine Before Purge:** Duplicates and obsolete installers move to `~/.local/share/omnivault/quarantine/` with full path history; permanent deletion never happens silently.
- **Per-File Atomic Persistence:** Filesystem moves and SQLite commits occur atomically per file so crashes never desynchronize disk state from the index.
- **Graceful Degradation:** Core organization, hashing, and search work offline even if Ollama, Docker, or browser extensions are stopped or uninstalled.

---

## 3. Target Repository Layout

```text
omnivault/
├── README.md
├── plan.md
├── omnivault.py                      # Phase 1 standalone starter (refactor into src/ in Phase 2)
├── pyproject.toml
├── systemd/
│   ├── omnivault.service             # User systemd service
│   └── omnivault.timer               # Scheduled intake reconciliation timer
├── src/
│   └── omnivault/
│       ├── config.py                 # Config loader, protected roots, TTL rules
│       ├── cli.py                    # Unified `ov` CLI (scan, find, status, report, clean)
│       ├── db/
│       │   ├── schema.sql            # SQLite + sqlite-vec schema
│       │   └── repository.py         # Transactions, incremental cache, search queries
│       ├── core/
│       │   ├── scanner.py            # Recursive intake walker & project marker guard
│       │   ├── hasher.py             # Streaming SHA-256 / BLAKE3 hasher
│       │   ├── deduplicator.py       # Exact & semantic duplicate handling
│       │   ├── archive_inspector.py  # Read-only .zip/.tar manifest & extracted-dir matcher
│       │   ├── classifier.py         # Rule-based + optional Ollama PARA router
│       │   ├── provenance.py         # Firefox places.sqlite, /proc/<pid>, shell history
│       │   ├── xattr_manager.py      # Linux user.omnivault.* extended attributes
│       │   └── lifecycle.py          # Installer TTL, RUNBOOK.md generator, quarantine
│       ├── watchers/
│       │   ├── fs_watcher.py         # Watchdog / fanotify real-time intake listener
│       │   └── docker_watcher.py     # Docker socket & shared ML cache auditor
│       ├── bridge/
│       │   ├── native_host.py        # Browser Native Messaging JSON stdio host
│       │   └── install_manifest.py   # Firefox/Chrome Native Messaging registration
│       └── ui/
│           └── notifier.py           # Ubuntu notify-send & zenity prompts
├── browser_extension/
│   ├── manifest.json
│   └── background.js
├── shell_hooks/
│   └── omnivault_env.sh              # Centralized HF_HOME/PIP_CACHE_DIR & curl/wget hooks
└── tests/
    └── test_mvp.py
```

---

## 4. Phased Execution Roadmap

### Phase 0 & 1 — Safe Intake Organizer & Exact Deduplication (Completed)
- **Deliverables:** `omnivault_starter_script.py`, `config.json` (synced to `~/.config/omnivault/config.json`), SQLite `files` & `events` tables, recursive intake scanner, project marker protection, same-device `os.replace` + cross-device verified `copy2`, per-source destinations + same-filesystem quarantine, `organised_folder` normalization, storage-aware cross-drive detection, per-file SQLite commits, and `tests/test_mvp.py`.
- **Acceptance Criteria:** Dry-run produces zero disk mutations; intra-run and cross-run byte duplicates move to quarantine; project directories with markers (`.git`, `pyproject.toml`, etc.) are untouched.

### Phase 2 — Modular Refactor, Incremental Caching & CLI Search (`ov`) (Completed)
- **Tasks:** Refactored `omnivault_starter_script.py` into `src/omnivault/` with `pyproject.toml`; implemented SQLite incremental `(path, size_bytes, mtime)` `hash_cache` + `files` cache lookup; implemented `ov init`, `ov scan` (`--vault`, `--no-cache`, `--apply`), `ov status`, `ov find`, `ov duplicates`, `ov restore`, and `ov report --storage`, verified by `tests/test_phase2.py`.
- **Acceptance Criteria:** Re-running `ov scan` on unchanged directories completes in milliseconds without rehashing large files; `ov find` locates files by name, category, date, or hash.

### Phase 3 — Full-Text Content Indexing & Local Web/Desktop UI (Completed)
- **Tasks:** Implemented SQLite `FTS5` (`file_fts`, `file_content_meta`, `file_tags`) with incremental `(size_bytes, mtime)` content extraction (`fitz`/`pypdf`/`pdftotext` for PDFs, stdlib ZIP/XML for `.docx`/`.odt`/`.pptx`, `.ipynb`, Markdown, and code files); added `ov index`, `ov find --text` / `--phrase` / `--tag`, `ov tag`, and localhost-only web explorer (`ov ui`) supporting open, reveal, tag, and dry-run-gated quarantine, verified by `tests/test_phase3.py`.
- **Acceptance Criteria:** Searching a phrase inside an indexed PDF returns the file path and opens it cleanly.

### Phase 4 — Ubuntu `systemd` Automation, `watchdog` & Desktop Notifications (Completed)
- **Tasks:** Implemented `flock` overlap lock (`src/omnivault/core/locking.py`), `notify-send` desktop alerts (`src/omnivault/ui/notifier.py`) with headless fallback, debounced real-time intake watcher (`src/omnivault/watchers/fs_watcher.py` + `ov watch` supporting optional `watchdog` and stdlib polling), and user-level `systemd` unit templates & CLI installer (`systemd/omnivault.service`, `systemd/omnivault.timer`, `src/omnivault/systemd_mgr.py`, `ov service install|status`), verified by `tests/test_phase4.py`.
- **Acceptance Criteria:** User-level systemd timer runs without root, prevents overlapping runs, and logs all actions to `journalctl`.

### Phase 5 — Provenance Capture & Top-Half Browser Extension (Completed)
- **Tasks:** Added `file_provenance` SQLite table + `check_preflight_duplicate()` (`src/omnivault/db/schema.sql`, `repository.py`), Linux `user.omnivault.*` extended attribute persistence (`src/omnivault/core/xattr_manager.py`), provenance collector with read-only Firefox `places.sqlite` fallback and `/proc/<pid>/cmdline` capture (`src/omnivault/core/provenance.py`, wired into `deduplicator.py`), Native Messaging stdio host & Chrome/Chromium/Firefox manifest installer (`src/omnivault/bridge/native_host.py`, `install_manifest.py`), Manifest V3 WebExtension (`browser_extension/`), `curl`/`wget` shell hooks (`shell_hooks/omnivault_env.sh`), and `ov provenance` / `ov bridge` CLI subcommands, verified by `tests/test_phase5.py`.
- **Acceptance Criteria:** Browser pre-flight check cancels duplicate downloads before completion; downloaded files retain `user.omnivault.origin_url` in `xattr`.

### Phase 6 — Installer & Archive Lifecycle, Extraction Verification, Auto-`RUNBOOK.md` & Cleanup Governance (Completed)
- **Tasks:**
  - Added `archive_members`, `archive_audit`, and `lifecycle_artifacts` SQLite tables (`src/omnivault/db/schema.sql`, `repository.py`), plus `ov restore` support for `installer_quarantined` and `archive_quarantined`.
  - Implemented read-only `.zip`/`.tar.*` manifest inspection & extracted-folder parity verification (`src/omnivault/core/archive_inspector.py`), classifying `exact_match`, `partial_or_modified`, `unextracted_archive`, and `orphan_extracted`, and inheriting `origin_url` provenance onto unmodified extracted files.
  - Implemented installer/archive TTL lifecycle (`default 14d`), `/var/log/dpkg.log*` + shell history correlation, auto-`RUNBOOK.md` generator, and dry-run-gated cleanup (`src/omnivault/core/lifecycle.py`), wired into `ov archives` and `ov clean --dry-run` / `--approve` (`src/omnivault/cli.py`), verified by `tests/test_phase6.py`.
- **Acceptance Criteria:** Installers and archives are never purged silently; every quarantined item has a recoverable path and optional `RUNBOOK.md`; unmodified extracted folders match their source `.zip`/`.tar.*` deterministically and inherit its `origin_url` provenance, while edited/partial extractions are preserved and flagged for manual review.

### Phase 7 — Optional Local AI Classification & Semantic Search (`Ollama`) (Completed)
- **Tasks:** Added `file_embeddings` and `ai_suggestions` SQLite tables + optional `sqlite_vec` extension loader with pure-SQLite cosine fallback (`src/omnivault/db/schema.sql`, `repository.py`); implemented `Ollama` client (`nomic-embed-text` + `llama3.2`) for incremental embeddings, semantic search (`ov find --semantic`), advisory near-duplicate detection (`ov duplicates --semantic` / `ov ai duplicates`), and `ai_suggestions` tag/PARA recommendations (`ov ai status|embed|tag|suggestions|accept`, plus `suggest_para_category_ai` in `classifier.py` and `Semantic` mode in `ov ui`), verified by `tests/test_phase7.py`.
- **Acceptance Criteria:** System operates normally when Ollama is stopped; AI tags/similarity scores are clearly labeled as suggestions.

### Phase 8 — Container & ML Cache Governance (Completed)
- **Tasks:** Updated `shell_hooks/omnivault_env.sh` to centralize `HF_HOME`, `TORCH_HOME`, `PIP_CACHE_DIR`, and `UV_CACHE_DIR` under `~/DataVault/02_Areas/ml_cache/`; built `src/omnivault/watchers/docker_watcher.py` (`audit_ml_caches` hardlink/quarantine weight deduplication and `audit_docker_scratch_mounts` read-only Docker bind-mount scratch auditor that strictly excludes `/var/lib/docker`); wired `ov cache status|dedup|docker` into `src/omnivault/cli.py`, verified by `tests/test_phase8.py`.
- **Acceptance Criteria:** Large `.safetensors`/`.gguf` weights are deduplicated across projects; Docker internal `/var/lib/docker` storage is never modified directly.

### Phase 9 — Backup, Recovery, Storage-Aware Placement & Hardening ✅ COMPLETED
- **Tasks:** Implement `ov db backup` / `ov db rebuild` (reconstructing SQLite from `DataVault` + `xattr`), add full multi-drive placement & write-cycle/partition-headroom scoring (`NVMe > SATA SSD > HDD > SD/MMC/USB` with configurable headroom thresholds so cross-drive deduplication retains canonical copies on the healthiest, highest-endurance drive), benchmark multi-GB file handling, and verify interrupted-copy recovery.
- **Acceptance Criteria:** Deleting SQLite and running `ov db rebuild` restores the file index and `xattr` provenance intact.
- **Completed:** Implemented `omnivault.core.recovery` (`backup_database`, `rebuild_database`, `recover_interrupted_copies`, `benchmark_hashing`), configurable drive scoring (`storage_min_free_pct`, `storage_min_free_gib`, `drive_tier_overrides`, `rank_destinations`, `pick_preferred_drive`), and `ov db backup|rebuild|recover|drives|benchmark` CLI commands, validated in `tests/test_phase9.py`.