# OmniVault (`ov`)

**Autonomous, safety-first file organizer, storage-aware deduplicator, provenance engine, full-text + local AI search explorer, and topic graph for Ubuntu Linux.**

OmniVault keeps your active code repositories and virtual environments untouched while continuously organizing intake folders (`Downloads`, `Desktop`, `Documents`, secondary drives) into a clean PARA `DataVault` (`03_Resources/<Category>/<Year>/<Source>/...`), eliminating byte-identical duplicates across drives, preserving origin provenance in Linux `xattr`s, and serving a responsive local/LAN web explorer (`Mobile / Tablet / Laptop / 4K`).

> Detailed specifications: [`omnivault_prd.md`](omnivault_prd.md) · [`omnivault_master_plan.md`](omnivault_master_plan.md)

---

## Core Safety Guarantees

- **Dry-Run by Default:** Every mutating command (`ov scan`, `ov onboard`, `ov restore`, `ov clean`, `ov prune`, `ov service install`, `ov bridge install`, `ov db recover`, `ov cache dedup`) previews actions with zero disk changes unless `--apply` or `--approve` is passed.
- **Project & System Protection:** Automatically skips active codebases (`.git`, `pyproject.toml`, `package.json`, `Cargo.toml`, `go.mod`, `Makefile`, etc.), `conda`/`.venv`/`node_modules`, hidden `.*` directories, `timeshift`, `lost+found`, symlinks, and existing `DataVault` trees.
- **Quarantine Before Purge:** Duplicates and stale installers move atomically into same-filesystem quarantine (`~/.local/share/omnivault/quarantine` or `<vault>/.omnivault_quarantine`) with full SQLite history so anything can be restored with `ov restore <id> --apply`.
- **No Duplicate Local Downloads:** In the web UI, **Save** (file download) is disabled on `localhost` / the host machine to avoid creating new duplicates, while remaining available to remote phones/tablets on your LAN.

---

## Quick Self-Deploy on a Fresh Ubuntu PC

### 1. Prerequisites

- **OS:** Ubuntu `22.04` / `24.04+` (or Linux with `systemd --user`, `flock`, and `user.*` extended attributes on `ext4`/`btrfs`/`xfs`)
- **Python:** `3.11+` (core engine uses pure Python standard library — `dependencies = []`)
- **Optional Enhancements:**
  - `pymupdf` (`fitz`) or `poppler-utils` (`pdftotext`) for PDF full-text extraction
  - `numpy` for fast (<2s) Topic Graph clustering over thousands of embeddings (falls back to pure Python automatically)
  - [Ollama](https://ollama.com/) (`nomic-embed-text` + `llama3.2`) for local semantic search, topic clusters, and advisory AI tags

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/omnivault.git
cd omnivault

# 2. Install the `ov` CLI (recommended inside a dedicated venv or user Python)
pip install -e .

# Optional extras for PDF text extraction & fast Topic Graph clustering:
pip install pymupdf numpy

# Verify CLI
ov --help
```

*(Ensure `ov` is on your `PATH`, e.g., `~/.local/bin` or your Python environment's `bin/` directory.)*

---

### 2. Option A — Automatic Full-Disk Onboarding (Recommended)

`ov onboard` scans your home directory and mounted writable drives (`/media/*`, `/mnt/*`), separates dev/project/system roots (`protected_roots`) from intake `sources`, ranks drives by endurance tier (`NVMe > SATA SSD > HDD > mmc/sd`) and headroom, and previews the full setup before changing anything.

```bash
# Step 1: Preview discovery plan (zero changes)
ov onboard --lan --with-watch

# Step 2: Inspect the printed `Discovered Intake Sources` and `Auto-Protected Roots`.
#         Verify no credential/app folders on external drives are listed as intake sources.

# Step 3: Provision config.json, SQLite DB, DataVault folders, shell ML hook,
#         and boot-persistent systemd services (timer + LAN UI + watcher + hourly AI/FTS sync):
ov onboard --apply --enable --lan --with-watch
```

> **Tip for shared Wi-Fi / LAN:** Add `--read-only` (blocks remote tag/quarantine/open actions) and `--token <secret>` when onboarding:
> ```bash
> ov onboard --apply --enable --lan --read-only --token "your-secret-token" --with-watch
> ```

---

### 3. Option B — Manual Config from Template

If you prefer hand-curating your drives and exclusions first:

```bash
mkdir -p ~/.config/omnivault
cp config.example.json ~/.config/omnivault/config.json
nano ~/.config/omnivault/config.json   # Customize sources, destination, and protected_roots

ov init
ov service install --apply --enable --with-ui --lan --with-watch --with-index
```

---

### 4. First Organization & Indexing Run

After `config.json` is ready:

```bash
# 1. Dry-run preview of file moves & duplicates
ov scan

# 2. Apply organization (moves files atomically, quarantines duplicates, prunes empty source dirs)
ov scan --apply

# 3. Extract full text from PDF/DOCX/PPTX/Markdown/code/notebooks into SQLite FTS5
ov index

# 4. Reload your shell to activate centralized ML cache & curl/wget provenance hooks
source ~/.bashrc
```

Check overall health anytime:

```bash
ov status
ov db drives
```

---

### 5. Enable Optional Local AI Search & Topic Graph (Ollama)

Core organization and FTS5 search work without Ollama. To enable **Semantic AI Search**, **Topic Connected-Components Graph & Spanning Tree**, and **Advisory AI Tags**:

```bash
# Install Ollama (if not already installed) and pull local models:
curl -fsSL https://ollama.com/install.sh | sh
ollama pull nomic-embed-text
ollama pull llama3.2

# Run lifecycle-aware FTS5 + embedding sync across eligible categories
# (Documents, Presentations, Spreadsheets, Development):
ov ai sync

# Explore connected-component topic clusters & spanning trees in terminal:
ov ai topics --limit 10 --tree

# Optional: generate advisory AI tag suggestions (never modifies real tags until accepted)
ov ai tag --limit 25
ov ai suggestions
```

`omnivault-index.timer` (if enabled) runs `ov ai sync --limit 250` hourly in the background (`Nice=15`) to keep embeddings and deletions synchronized automatically.

---

### 6. Autostart on Boot & Background Services

When `--enable` is used with `ov onboard` or `ov service install`, OmniVault creates and starts up to 4 `systemd --user` units:

| Unit | Purpose | Schedule / Mode |
| :--- | :--- | :--- |
| `omnivault.timer` / `omnivault.service` | Periodic `ov scan --no-lock --apply` reconciliation | `5min` after boot, then every `12h` |
| `omnivault-watch.service` | Real-time intake watcher (`ov watch --apply`) + auto-index after moves | Always running |
| `omnivault-ui.service` | Responsive Web Explorer (`ov ui --no-open --lan`, port `8765`) | Always running |
| `omnivault-index.timer` / `omnivault-index.service` | Reconciles deleted files, updates FTS5 & eligible AI embeddings | `3min` after boot, then hourly (`250`/run) |

To ensure user services start on boot even before desktop GUI login:

```bash
loginctl enable-linger "$USER"
ov service status
```

---

## Using the Web Explorer (`ov ui`)

Open `http://127.0.0.1:8765/` locally or `http://<your-pc-lan-ip>:8765/` from a phone, tablet, laptop, or 4K display on your local network:

- **Unified 3-Engine Tile Search:** Queries **Full-Text (FTS5)**, **Filename / Path**, and **Semantic AI (Ollama)** together and presents clickable match-origin tiles (`All Matches`, `Full-Text`, `Filename / Path`, `Semantic AI`).
- **Multi-Key & Partial-Key Search:** Search `key1+key2+key3` (or space-separated words) — ranks exact `N/N` matches first while still surfacing partial (`2/3`, `1/3`) hits with matched-key badges.
- **Pagination & Multi-Screen Ergonomics:** Selectable `10 / 50 / 100` results per page, **Light / Dark** high-contrast themes, and **Auto / Compact / Large / 4K+** text scaling.
- **Topic Graph & Tree Tab:** Inspect connected topic components as collapsible spanning trees and pan/zoom SVG cluster graphs, with live similarity threshold tuning.
- **Duplicate-Safe Actions:** Use **View** for inline browser preview, **Open (Host)** / **Reveal** on the workstation, **Copy Path**, **+ Tag**, **Quarantine**, and **Sync Now** (`Save` downloads are only shown to remote LAN devices).

---

## Essential CLI Reference

| Task | Command |
| :--- | :--- |
| Dry-run / apply organization scan | `ov scan` / `ov scan --apply` |
| Remove leftover empty folders in sources | `ov prune` / `ov prune --apply` |
| Search by text, name, tag, hash, or semantic AI | `ov find --text "query"`, `ov find --semantic "concept"`, `ov find --tag mytag` |
| View database health, storage & duplicates | `ov status`, `ov report --storage`, `ov duplicates` |
| Restore a quarantined file | `ov restore <id_or_name> --apply` |
| Inspect `.zip`/`.tar.*` vs extracted dirs | `ov archives --dir ~/Downloads` |
| Review stale installers & archives (TTL cleanup) | `ov clean` / `ov clean --approve` |
| Install Chrome/Firefox pre-flight extension host | `ov bridge install --apply` |
| Audit ML caches & Docker scratch mounts | `ov cache status`, `ov cache dedup`, `ov cache docker` |
| Hot backup or rebuild SQLite from `DataVault` + `xattr` | `ov db backup`, `ov db rebuild --dry-run` -> `ov db rebuild` |
| Check drive tier/headroom ranking or benchmark disk | `ov db drives`, `ov db benchmark --size-mb 16` |

---

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```
