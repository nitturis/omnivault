# OmniVault — Local File Organizer, Deduplicator & Provenance Engine (Ubuntu)

OmniVault is a safety-first, local-first file organization and knowledge retrieval system designed for engineers and AI researchers on Ubuntu. It eliminates duplicate downloads, prevents installer/archive clutter, captures file provenance, and indexes documents for fast retrieval without touching your active codebases.

---

## 1. What the Current Starter (`omnivault.py`) Does
- **Intake-Only Scanning:** Recursively scans only explicitly configured intake folders (default: `~/Downloads` and `~/Desktop`).
- **Active Project Protection:** Automatically skips subtrees containing project markers (`.git`, `pyproject.toml`, `package.json`, `Cargo.toml`, `go.mod`, `Makefile`, etc.) as well as `~/Projects` and `~/Work`.
- **Deterministic Routing:** Sorts eligible files into `~/DataVault/03_Resources/<Category>/<Year>/<Source>/...` with collision-safe naming (`file__1.ext`).
- **Exact Byte Deduplication:** Computes streaming `SHA-256` hashes to catch byte-identical files even when renamed, moving duplicates to `~/.local/share/omnivault/quarantine/duplicates/`.
- **Atomic & Verified Moves:** Uses instant `os.replace()` on the same filesystem and verified `copy2` + re-hash checks across filesystems, committing SQLite records immediately per file.
- **Dry-Run by Default:** Never mutates files unless `--apply` is explicitly passed.

> **Roadmap:** See [`plan.md`](plan.md) for the complete 9-phase evolution (CLI search, full-text indexing, systemd automation, browser pre-flight duplicate blocking, installer `RUNBOOK.md` generation, Ollama semantic retrieval, and Docker/ML cache governance).

---

## 2. Quickstart & Installation

### 1. Setup Directory & Permissions
```bash
mkdir -p ~/omnivault
# Place omnivault.py inside ~/omnivault/
chmod +x ~/omnivault/omnivault.py
```
*Requires only Python 3.10+ standard library for Phase 1 (no `pip` packages needed yet).*

### 2. Initialize Config & SQLite Database
```bash
python3 ~/omnivault/omnivault.py --init
nano ~/.config/omnivault/config.json
```
Review `sources` and `protected_roots` in `config.json`. Only add staging/intake folders (e.g., `~/Downloads`, `~/Desktop`, `~/scratch`), never active Git workspaces.

### 3. Run Dry-Run Audit (Default)
```bash
python3 ~/omnivault/omnivault.py
```
Inspect every proposed `MOVE` and `DUPLICATE` action in the terminal output.

### 4. Apply Changes
```bash
python3 ~/omnivault/omnivault.py --apply
```
Or target a single configured source:
```bash
python3 ~/omnivault/omnivault.py --source "$HOME/Downloads" --apply
```

---

## 3. Database Inspection

The local SQLite index lives at `~/.local/share/omnivault/omnivault.db` (WAL mode enabled).

```bash
# Check indexed file counts by category and status
sqlite3 ~/.local/share/omnivault/omnivault.db \
  "SELECT category, status, COUNT(*) FROM files GROUP BY category, status;"

# Inspect recent lifecycle events
sqlite3 ~/.local/share/omnivault/omnivault.db \
  "SELECT event_time, event_type, source_path, destination_path FROM events ORDER BY id DESC LIMIT 10;"
```

---

## 4. Antigravity Agent Instructions

When prompting Antigravity agents to build the next milestones in this repository:
1. Always treat `plan.md` as the authoritative architectural roadmap.
2. Execute **one phase at a time** sequentially (currently ready for **Phase 1 verification tests** and **Phase 2 CLI & incremental caching**).
3. Preserve all safety invariants: dry-run default, no permanent deletion without explicit approval, and strict protection of project trees.