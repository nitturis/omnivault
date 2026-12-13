# OmniVault — Product Requirements Document (PRD)

**Product Name:** OmniVault (`ov`)  
**Version:** `0.2.0`  
**Status:** Implemented & Live-Operational (Phases 0–9 + Post-Phase Enhancements)  
**Primary Stack:** Ubuntu Linux (`22.04` / `24.04+`), Python `3.11+` stdlib (`dependencies = []`, optional `numpy` / `fitz` / `pypdf` / `Ollama`), SQLite (WAL + FTS5 + `file_embeddings`), `systemd --user`, Linux `user.*` xattrs, WebExtensions (Chrome / Firefox)  

---

## 1. Executive Summary & Problem Statement

Developers, researchers, and power users accumulate thousands of heterogeneous files across Downloads, Desktop, Documents, secondary drives, SD cards, and ML/Docker caches. Common pain points include:
1. **Redundant storage waste & write-cycle wear:** Multi-GB duplicates across internal NVMe drives and external SD/HDD/USB partitions, plus repeated downloads of identical installers, archives, datasets, and model weights.
2. **Broken context & unfindable files:** Files lose origin URLs, install commands, and searchability once moved, while binary-heavy or messy directory trees make full-text and conceptual discovery slow.
3. **Fragile manual scripts:** Naive file organizers risk corrupting active Git repos, virtual environments (`conda`, `.venv`, `node_modules`), system snapshots (`timeshift`), or active partial downloads (`.part`, `.crdownload`).
4. **Desktop-only tooling:** Local search tools often fail on mobile/tablet/4K screens, fail when started headless before desktop login, or create accidental duplicate downloads when used locally.

OmniVault solves this as an **autonomous, dry-run-first, storage-aware local file organizer, deduplicator, provenance engine, full-text & AI knowledge explorer, and topic graph system**.

---

## 2. Core Safety & Reliability Invariants (Non-Negotiable)

| Invariant | Requirement | Enforcement |
| :--- | :--- | :--- |
| **Dry-Run First** | All mutating commands (`scan`, `restore`, `clean`, `service`, `bridge`, `db recover`, `cache dedup`, `prune`, `onboard`) MUST preview zero-mutation actions by default. | Explicit `--apply` or `--approve` flag required for filesystem writes/moves/deletes. |
| **Quarantine Before Purge** | Duplicates, stale installers, and manual removals move atomically into same-filesystem quarantine (`~/.local/share/omnivault/quarantine` or `<vault>/.omnivault_quarantine`) with full DB path/event provenance for `ov restore`. | Never permanently delete user files silently; purge requires explicit confirmation. |
| **Protected Workspace Boundary** | Active software projects, virtualenvs, system dirs, snapshots, hidden `.*` dirs, symlinks, and existing `DataVault` trees MUST never be reorganized or pruned. | Shared `_walk_eligible_dirs()` checks `protected_roots`, `protected_names`, `project_markers`, `excluded_dest_roots`, `.startswith(".")`, `lost+found`, and `is_symlink()`. |
| **Atomic Cross-Device Moves** | Moves within one filesystem use `os.replace`; cross-device moves stream to `*.omnivault-part`, verify `sha256` equality, fsync, rename atomically, then unlink source. | `atomic_move()` in `core/deduplicator.py` + `ov db recover` cleans interrupted `.omnivault-part` files. |
| **Advisory AI Only** | AI embeddings, near-duplicate warnings, and tag/PARA suggestions never auto-move, rename, or delete user files. | Stored in `ai_suggestions` (`status='suggested'`) until approved via `ov ai accept`. |
| **Single-Run Overlap Guard** | Concurrent `ov scan` / `ov index` background runs must never race on intake files. | Non-blocking `flock` locks (`omnivault.lock`, `omnivault-index.lock`, exit code `3` when busy). |
| **Graceful Offline Degradation** | Core scan, deduplication, FTS5 search, Web Explorer, and CLI must continue working when Ollama, Docker, PyMuPDF, NumPy, or browser extensions are absent/stopped. | Pure stdlib baseline with optional runtime acceleration. |

---

## 3. Target Personas & Device Interfaces

1. **Host Workstation User (Laptop / 4K Monitor):** Organizes drives automatically in background, launches local files (`Open (Host)` / `Reveal`), prevents accidental duplicate local downloads, searches via CLI or Web UI.
2. **LAN Mobile / Tablet / Secondary Laptop User:** Connects over local Wi-Fi (`ov ui --lan`) to browse, run multi-key or semantic topic searches, view PDFs/docs inline (`View`), or save remote copies (`Save`) to the mobile device with touch-friendly `44px+` controls and legible Light/Dark themes.
3. **New-PC Setup User:** Installs `omnivault` (`pip install .`) and runs one portable discovery command (`ov onboard`) to map all writable drives, separate dev projects from intake sources, configure ML cache hooks, and enable boot-persistent background services.

---

## 4. Functional Requirements

### FR-1: Multi-Drive Intake Organization, Normalization & Post-Move Pruning
- **Source & Destination Mapping (`config.py`, `scanner.py`, `deduplicator.py`):**
  - Supports multiple intake `sources` mapped to same-drive `DataVault` destinations (e.g., `~/XXXX -> ~/DataVault`, `/media/.../XXXX -> /media/.../DataVault`) to preserve disk endurance and minimize cross-drive copies.
  - Supports legacy `organised_folder` normalization (`DataVault/03_Resources/<Category>/<Year>/<Label>/...`).
  - Extension-based classification via `CATEGORY_BY_EXT` (`Documents`, `Presentations`, `Spreadsheets`, `Diagrams`, `Datasets`, `Models`, `Images`, `Videos`, `Audio`, `Archives`, `Installers`, `Development`, `Databases`, `Fonts`, `Unclassified`) plus configurable `category_extensions` overrides.
- **Empty Directory Cleanup (`prune_empty_dirs_in_source`, `ov prune`):**
  - Automatically removes newly emptied non-protected subdirectories bottom-up (`os.rmdir`) during `ov scan --apply` (when `prune_empty_dirs` is enabled, default `True`) and on demand via `ov prune [--apply]`.
  - Guarantees top-level source roots, protected paths, project subtrees, hidden dirs, and directories holding partial/young files are never removed.

### FR-2: Two-Tier Deduplication & Storage-Aware Multi-Drive Placement
- **Incremental Hashing (`hasher.py`):** Streaming SHA-256 keyed in SQLite `hash_cache` by `(path, size_bytes, mtime)`.
- **Intra-Drive & Cross-Drive Dedup (`config.py`, `deduplicator.py`):**
  - Intra-drive byte-identical duplicates route to same-filesystem quarantine (`duplicate_quarantined`).
  - Cross-drive `storage_aware` dedup (`rank_destinations()`, `pick_preferred_drive()`, `ov db drives`) inspects `/sys/dev/block` media endurance (`NVMe > SATA SSD > HDD > mmc/sd`) and live partition headroom (`storage_min_free_pct = 10.0`, `storage_min_free_gib = 5.0`, plus `drive_tier_overrides`), retaining canonical copies on the healthiest, highest-endurance drive and minimizing redundant writes to low-endurance flash.
- **Archive & Ephemeral Lifecycle Governance (`archive_inspector.py`, `lifecycle.py`):**
  - `ov archives` verifies `.zip` / `.tar.*` member paths, byte sizes, and CRC32 against extracted directories (`exact_match`, `modified_extract`, `partial_extract`, `unextracted`), inheriting archive provenance into extracted files (`--link-provenance`).
  - `ov clean` applies configurable TTL review (default `14` days) on `Installers` and `exact_match` archives, parses `dpkg`/shell history evidence, and generates per-artifact `RUNBOOK.md` records before moving artifacts to quarantine (`--approve`).

### FR-3: Provenance Capture, Linux `xattr` Mirroring & Browser Pre-Flight Bridge
- **Provenance Metadata (`provenance.py`, `xattr_manager.py`, `shell_hooks/omnivault_env.sh`):**
  - Captures `origin_url`, `referrer`, `tab_title`, `source_app`, `cmdline`, and capture timestamp in `file_provenance`.
  - Mirrors `user.omnivault.sha256`, `origin_url`, `referrer`, `tab_title`, `source_app`, and `file_id` onto filesystem extended attributes (`xattr`) so provenance survives manual moves; includes Firefox `places.sqlite` fallback and `curl`/`wget` shell wrappers.
- **Browser Native Messaging (`bridge/native_host.py`, `bridge/install_manifest.py`, `browser_extension/`):**
  - Pre-flight duplicate detection at 0% download progress by URL and exact byte size against SQLite (`ov bridge install --apply`, `ov bridge serve`).

### FR-4: Full-Text Search (FTS5), Multi-Key Querying & Live Index Lifecycle Sync
- **FTS5 Content Extraction (`indexer.py`, `ov index`):**
  - Incrementally extracts text from `.pdf` (`fitz` / `pypdf` / `pdftotext`, up to `100 MiB`), Office XML (`.docx`, `.odt`, `.pptx`, up to `100 MiB`), `.ipynb` and plain-text/code extensions (`.txt`, `.md`, `.csv`, `.tsv`, `.py`, `.json`, `.yaml`, `.sql`, etc., up to `10 MiB`), caching by `(size_bytes, mtime)`.
  - Non-text formats (images, audio, video, installers, archives, binary datasets) are skipped automatically as unsupported.
- **Multi-Key & Partial-Key Search (`repository.py`):**
  - `parse_search_keys()` supports `+`-delimited (`key1+key2+key3`) and space-separated queries while preserving tokens like `c++`.
  - `search_fts()` and `search_files()` match full and partial key overlaps (`OR` across keys when multi-key), ranking `N/N` full matches first followed by `(N-1)/N ... 1/N` partial matches and recording exact `matched_keys`.
- **Lifecycle Synchronization (`repository.py`, `semantic.py`, `fs_watcher.py`):**
  - Quarantining (`mark_manual_quarantined`, `mark_lifecycle_quarantined`) immediately purges stale entries via `remove_file_from_indexes()`.
  - Externally deleted/vanished files are marked `deleted_missing` and purged from `file_fts`, `file_content_meta`, `file_embeddings`, and pending `ai_suggestions` via `reconcile_missing_active_files()`, `_filter_existing_rows()`, `index_active_files()`, and `ov ai sync`.
  - `ov watch --apply` triggers incremental `sync_ai_and_fts_index()` automatically whenever new files are moved or deduplicated.

### FR-5: Local AI Embeddings, Eligible Category Scoping & Topic Graph / Tree
- **Eligible-Category Scoping (`semantic.py`, `config.py`):**
  - `DEFAULT_AI_CATEGORIES = ("Documents", "Presentations", "Spreadsheets", "Development")` (configurable via `ai_categories` in `config.json`, overridable via `--category` or `--all-categories`).
  - `embed_indexed_files()` (`nomic-embed-text`) sorts **un-embedded / modified files first** before applying `--limit`, ensuring paginated incremental runs advance cleanly through the backlog, and preloads FTS previews once (`_load_fts_preview_cache()`) to avoid repeated FTS table scans.
  - `suggest_ai_tags()` (`llama3.2`) skips files already having `ai_suggestions` unless `--file-id` is targeted explicitly.
- **Connected-Components Topic Graph & Spanning Tree (`topic_graph.py`):**
  - Computes top-K (`top_k=6`) cosine similarity edges `>= threshold` (`0.82` default) using vectorized NumPy matrix multiplication with a pure-Python fallback (`_compute_edges_pure`).
  - Clusters files into Topic Connected Components via Union-Find, separating isolated singletons.
  - Extracts a Maximum Spanning Tree (Kruskal's algorithm) per component rooted at the highest-centrality hub file, retains secondary cross-links for graph visualization, and generates TF-IDF topic labels (`keywords`, `avg_similarity`, `categories`, nested `tree`).
  - Exposed via `ov ai topics [--threshold ... --min-size ... --tree]` and cached `GET /api/topics`.

### FR-6: Responsive Web Explorer (`ov ui`) & LAN Multi-Device UX
- **Multi-Screen Legibility & Offline Fonts (`ui/web.py`):**
  - Offline/LAN-safe recognizable UI font stack (`"Atkinson Hyperlegible", "Inter", "Ubuntu", "Segoe UI", "Noto Sans", system-ui`) with tabular numbers (`tabular-nums`) and distinct monospace stack (`"JetBrains Mono", "Ubuntu Mono", "Cascadia Mono", "Fira Code", ui-monospace`) for paths, IDs, and byte sizes.
  - Fluid typography via CSS `clamp()` + dedicated breakpoints for **Mobile (`<= 640px`, `16px` inputs, `44px+` touch targets)**, **Tablet (`<= 1120px`)**, **Laptop**, and **4K (`>= 2100px`, `2240px` max-width + 2-column result grid)**.
  - Sticky header with persisted **Light/Dark** high-contrast theme toggle, **Text Scale** selector (`Auto` / `Compact` / `Large` / `4K+`), and keyboard shortcuts (`/`, `Esc`, `T`).
- **Unified 3-Engine Tile Search & Pagination (`ui/web.py`):**
  - Runs **Full-Text (FTS5)**, **Filename / Path**, and **Semantic AI (Ollama)** together (`mode=all`) and displays **4 clickable breakdown tiles** (`All Matches`, `Full-Text`, `Filename / Path`, `Semantic AI`), card-level engine badges, multi-key overlap chips (`2/3 keys: ...`), and selectable **`10 / 50 / 100` per page** pagination.
  - Silent `8s` background poll on `/api/stats` (`revision` diff) + **Sync Now** button (`POST /api/refresh`) keep open browser tabs synchronized with live disk/vault changes.
- **Local Network Serving & Duplicate-Safe Access (`ui/web.py`, `cli.py`):**
  - Loopback-only by default (`127.0.0.1`), opt-in LAN via `--lan` (`0.0.0.0` + `discover_lan_ips()` printout), optional `--read-only` (HTTP `403` on mutating `POST`s), and optional `--token` (`X-OmniVault-Token` / cookie / query param, HTTP `401` guard).
  - **Direct Inline View (`GET /api/view`):** Streams active indexed files securely in 1 MiB chunks (`Content-Disposition: inline`).
  - **Localhost / Server `Save` Disabled:** `_is_local_client()` detects loopback and local server host IPs, hides the **Save** button in UI, and returns HTTP `403` on `?download=1` locally so users never create duplicate downloads on the server host (`Save` stays active for remote LAN phones/tablets).
  - **Host Open / Reveal (`POST /api/open`, `/api/reveal`):** `_resolve_gui_env()` resolves `DISPLAY`, `WAYLAND_DISPLAY`, `XAUTHORITY`, and `DBUS_SESSION_BUS_ADDRESS` from `systemctl --user show-environment` / `/run/user/<uid>` for reliable `xdg-open` / `gio open` launching from boot-started `systemd --user` daemons, surfacing real exit errors on failure.
- **Topic Graph & Tree View Tab (`ui/web.py`):**
  - Interactive split view pairing collapsible Connected-Component Spanning Trees with a pan/zoom/drag `<svg>` Graph Canvas (cluster overview mode -> radial spanning-tree drill-down with solid tree edges & dashed cross-links, live threshold slider, min cluster size selector, topic/file filter, and node inspector).

### FR-7: ML & Docker Storage Governance
- **Centralized ML Caches & Hooks (`watchers/docker_watcher.py`, `data/omnivault_env.sh`):**
  - Exports `OMNIVAULT_ML_CACHE`, `HF_HOME`, `TORCH_HOME`, `PIP_CACHE_DIR`, and `UV_CACHE_DIR` pointing to the healthiest storage target.
  - `ov cache status`, `ov cache dedup` (same-FS hardlink or cross-FS quarantine deduplication of redundant `.safetensors` / `.gguf` / `.bin` weights), and `ov cache docker` (read-only audit rejecting `/var/lib/docker`, honoring running-container safety + 14-day TTL, `--approve` required for cleanup).

### FR-8: Portable Onboarding, Boot Autostart & Disaster Recovery
- **Zero-Touch Multi-Drive Onboarding (`onboarder.py`, `ov onboard`):**
  - Inspects `/proc/mounts` for writable user/external mounts (`drive_profile` / `rank_destinations`), recommends same-mount `DataVault` paths and healthiest `ML Cache` drive, auto-detects dev/code/snapshot exclusions (`protected_roots`) vs intake `sources`, probes runtime capabilities (`Python`, `systemd --user`, `flock`, `xattr`, `fitz`, `Ollama`), installs packaged [`omnivault_env.sh`](src/omnivault/data/omnivault_env.sh) idempotently into `~/.bashrc`, and writes/enables `systemd --user` services (preserving existing `config.json` unless `--force` creates a timestamped backup).
- **Boot-Persistent `systemd --user` Services (`systemd_mgr.py`, `ov service`):**
  - `omnivault.service` + `omnivault.timer` (twice-daily `ov scan --no-lock --apply`)
  - `omnivault-watch.service` (real-time `ov watch --apply` with post-move index sync)
  - `omnivault-ui.service` (`ov ui --no-open [--lan]`)
  - `omnivault-index.service` + `omnivault-index.timer` (hourly `Nice=15` `ov ai sync --limit 250`)
- **Backup, Rebuild & Benchmarks (`recovery.py`, `ov db`):**
  - `ov db backup`: Online WAL-consistent SQLite backup + `PRAGMA integrity_check`.
  - `ov db rebuild`: Reconstructs SQLite `files`, `hash_cache`, `file_provenance`, and `xattr` tags cleanly from `DataVault` + `xattr` provenance even after total DB deletion.
  - `ov db recover`: Dry-run-by-default cleanup of `*.omnivault-part` staging files.
  - `ov db benchmark`: Measures disk write + `fsync` and streaming SHA-256 MiB/s throughput.

---

## 5. System Architecture & Module Inventory

### Core Package Layout (`src/omnivault/`)
- **CLI Entrypoint:** `cli.py` (`ov` script exposing `21` subcommands: `init`, `scan`, `status`, `find`, `index`, `tag`, `ui`, `watch`, `service`, `onboard`, `duplicates`, `restore`, `report`, `provenance`, `bridge`, `archives`, `clean`, `ai`, `cache`, `db`, `prune`)
- **Config & Hardware Profiling:** `config.py`, `core/onboarder.py`, `systemd_mgr.py`
- **File Organization & Integrity:** `core/scanner.py`, `core/classifier.py`, `core/hasher.py`, `core/deduplicator.py`, `core/locking.py`, `core/recovery.py`
- **Provenance & Lifecycle:** `core/provenance.py`, `core/xattr_manager.py`, `core/archive_inspector.py`, `core/lifecycle.py`, `bridge/native_host.py`, `bridge/install_manifest.py`
- **Search, AI & Topic Graph:** `core/indexer.py`, `core/semantic.py`, `core/topic_graph.py`
- **Persistence (`db/`):** `db/schema.sql`, `db/repository.py`
- **Watchers & UI:** `watchers/fs_watcher.py`, `watchers/docker_watcher.py`, `ui/web.py`, `ui/notifier.py`
- **Packaged Assets & Client Integrations:** `data/omnivault_env.sh`, `shell_hooks/omnivault_env.sh`, `browser_extension/{manifest.json, background.js}`

### SQLite Data Model (`db/schema.sql`)
- **Core inventory & events:** `files`, `events`, `hash_cache`
- **Full-text & tags:** `file_fts` (FTS5 virtual table), `file_content_meta`, `file_tags`
- **Provenance & lifecycle:** `file_provenance`, `archive_members`, `archive_audit`, `lifecycle_artifacts`
- **AI vectors & suggestions:** `file_embeddings`, `ai_suggestions`

### HTTP API Contract (`ui/web.py`)
- `GET /` — Single-file responsive HTML/CSS/JS Explorer (`Search & Files` + `Topic Graph & Tree`)
- `GET /api/stats` — Vault counts, FTS/embedding totals, `categories`, `sources`, `lan_enabled`, `read_only`, `is_local_client`, `auth_required`, `revision`
- `GET /api/search` — Supports `mode=all|fts|meta|semantic`, `tile=all|fts|meta|semantic`, `q` (multi-key `key1+key2+key3`), `category`, `source`, `tag`, `page`, `page_size` (`10`/`50`/`100`), live vanished-file filtering, returning `tile_counts`, `keys`, `total_pages`, and per-item `match_types` / `matched_keys`
- `GET /api/topics` — Returns cached Connected Components (`nodes`, `edges`, `tree`, `keywords`, `avg_similarity`, `categories`), `clustered_files`, `singletons_count`
- `GET /api/view` — Streams active `file_id` inline or `?download=1` attachment (blocks `download=1` with `403` for localhost/server clients)
- `POST /api/refresh` — Reconciles missing disk files & updates FTS5 index
- `POST /api/open`, `POST /api/reveal`, `POST /api/tag`, `POST /api/quarantine` — Host file open/reveal with GUI env resolution, tagging, and two-step quarantine (`confirm=false` preview -> `confirm=true` move)

---

## 6. Non-Functional Requirements & Live Verification Benchmarks

- **Automated Test Coverage (`tests/`):** `38` unit tests across `10` test suites (`test_mvp.py`, `test_onboard.py`, `test_phase2.py`–`test_phase9.py`), all passing (`Ran 38 tests in 14.456s` — `OK`).
- **Observed Validation State (Ubuntu Linux reference workstation, 16-thread / 30 GiB RAM):**
  - **Multi-Drive Scale Tested:** `17,380` active files (`~226.6 GiB` across NVMe + SD partitions), `1,002` duplicates purged (`7.20 GiB` reclaimed), `694` leftover empty directories pruned.
  - **Search & AI Coverage:** `5,067` FTS5 full-text documents indexed; `4,125` of `5,831` eligible knowledge files embedded (`Documents`, `Presentations`, `Spreadsheets`, `Development`), clustering into `50` topic connected components (`3,090 / 4,125` clustered at `threshold=0.82` in `~1.4s`).
  - **Streaming Hash Throughput (`ov db benchmark --size-mb 16`):** `567.65 MiB/s` write+fsync, `416.05 MiB/s` SHA-256.
  - **Service Footprint:** `omnivault-ui.service` (`~89.7 MiB` cgroup / `101.6 MiB` RSS), `omnivault-watch.service` (`~74.8 MiB` cgroup / `104.6 MiB` RSS), `omnivault.service` & `omnivault-index.service` (`0 B` idle, ~`4–9s` CPU time per run), total `<1%` of 16-thread CPU capacity.

---

## 7. Known Operational Notes & Future Enhancements
1. **Onboarding Caveat on External Drives:** Top-level non-project folders on secondary drives (e.g., `/media/*`) and app folders nested inside `~/Documents` can appear as intake sources during automatic `ov onboard` scans; always review `ov onboard` dry-run output before `--apply --force`.
2. **Idle CPU Optimization:** Installing Python `watchdog` enables kernel `inotify` for `ov watch` instead of `5s` polling (~`5.9%` of 1 core), and widening or caching `/api/stats` reduces open-tab polling overhead.
3. **Optional `sqlite-vec` Acceleration:** Vector similarity currently uses SQLite BLOB storage + vectorized NumPy / stdlib math (already `<1.5s` for `4k+` vectors); `sqlite-vec` KNN indexing can be enabled automatically whenever the extension is installed.

