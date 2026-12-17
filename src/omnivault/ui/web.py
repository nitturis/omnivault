"""Responsive web explorer for searching, viewing, tagging, and quarantining files (loopback or LAN)."""
from __future__ import annotations

import gzip
import hmac
import ipaddress
import json
import mimetypes
import os
import shutil
import socket
import subprocess
import threading
import webbrowser
from functools import partial
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, quote, urlparse

from omnivault.core.deduplicator import quarantine_active_file
from omnivault.core.indexer import index_active_files
from omnivault.core.knn_index import rebuild_knn_index
from omnivault.core.ranking import rank_search_items
from omnivault.core.semantic import semantic_search
from omnivault.core.topic_graph import build_topic_graph
from omnivault.db.repository import (
    add_file_tag,
    cleanup_inactive_indexes,
    connect_db,
    fetch_fts_snippets,
    get_file_by_id,
    get_status_summary,
    matched_keys_in_texts,
    parse_regex_query,
    parse_search_keys,
    reconcile_missing_active_files,
    remove_file_from_indexes,
    remove_file_tag,
    search_files,
    search_fts,
    search_regex,
)

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
ALLOWED_PAGE_SIZES = (10, 50, 100)

INDEX_HTML = """<!doctype html>
<html lang="en" data-theme="dark" data-scale="auto">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover" />
<title>OmniVault Local Explorer</title>
<style>
  :root {
    --font-sans: "Atkinson Hyperlegible", "Inter", "Ubuntu", "Segoe UI", "Noto Sans", system-ui, -apple-system, sans-serif;
    --font-mono: "JetBrains Mono", "Ubuntu Mono", "Cascadia Mono", "Fira Code", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;

    --base-size: clamp(16px, 0.35vw + 14.5px, 20.5px);
    --radius-lg: 14px;
    --radius-md: 10px;
    --radius-sm: 7px;
    --tap-min: 44px;

    --bg: #0b1016;
    --bg-elev: #121922;
    --panel: #161f2b;
    --panel-hover: #1c2736;
    --border: #2c3b4f;
    --border-strong: #415672;
    --text: #f1f5f9;
    --text-soft: #cbd5e1;
    --muted: #9fb1c7;
    --accent: #60a5fa;
    --accent-ink: #061325;
    --accent-soft: rgba(96, 165, 250, 0.16);
    --ok: #34d399;
    --ok-soft: rgba(52, 211, 153, 0.14);
    --purple: #c084fc;
    --purple-soft: rgba(192, 132, 252, 0.16);
    --warn: #fbbf24;
    --warn-soft: rgba(251, 191, 36, 0.15);
    --danger: #f87171;
    --danger-soft: rgba(248, 113, 113, 0.14);
    --code-bg: #0d141d;
    --mark-bg: rgba(250, 204, 21, 0.28);
    --mark-ink: #fef08a;
    --shadow: 0 4px 18px rgba(0, 0, 0, 0.28);
  }

  html[data-theme="light"] {
    --bg: #f3f6fa;
    --bg-elev: #ffffff;
    --panel: #ffffff;
    --panel-hover: #f8fafc;
    --border: #cfd9e6;
    --border-strong: #94a3b8;
    --text: #0f172a;
    --text-soft: #1e293b;
    --muted: #475569;
    --accent: #1d4ed8;
    --accent-ink: #ffffff;
    --accent-soft: rgba(29, 78, 216, 0.10);
    --ok: #047857;
    --ok-soft: rgba(4, 120, 87, 0.10);
    --purple: #7e22ce;
    --purple-soft: rgba(126, 34, 206, 0.10);
    --warn: #b45309;
    --warn-soft: rgba(180, 83, 9, 0.12);
    --danger: #b91c1c;
    --danger-soft: rgba(185, 28, 28, 0.10);
    --code-bg: #f1f5f9;
    --mark-bg: #fde047;
    --mark-ink: #0f172a;
    --shadow: 0 2px 10px rgba(15, 23, 42, 0.08);
  }

  html[data-scale="sm"] { --base-size: 14.5px; }
  html[data-scale="lg"] { --base-size: 19px; }
  html[data-scale="4k"] { --base-size: 22px; }

  *, *::before, *::after { box-sizing: border-box; }

  html {
    font-size: var(--base-size);
    -webkit-text-size-adjust: 100%;
    scroll-behavior: smooth;
  }

  body {
    margin: 0;
    font-family: var(--font-sans);
    font-size: 1rem;
    line-height: 1.55;
    letter-spacing: 0.01em;
    background: var(--bg);
    color: var(--text);
    font-variant-numeric: tabular-nums;
    -webkit-font-smoothing: antialiased;
    -moz-osx-font-smoothing: grayscale;
    min-height: 100dvh;
  }

  :focus-visible { outline: 3px solid var(--accent); outline-offset: 2px; }

  header {
    position: sticky;
    top: 0;
    z-index: 20;
    background: var(--bg-elev);
    border-bottom: 1px solid var(--border);
    box-shadow: var(--shadow);
  }

  .header-inner {
    max-width: 1520px;
    margin: 0 auto;
    padding: 0.85rem clamp(0.85rem, 2.2vw, 2rem);
    display: flex;
    flex-wrap: wrap;
    gap: 0.75rem 1.25rem;
    align-items: center;
    justify-content: space-between;
  }

  .brand { display: flex; align-items: center; gap: 0.65rem; flex-wrap: wrap; }
  header h1 {
    margin: 0;
    font-size: clamp(1.1rem, 0.6vw + 0.95rem, 1.45rem);
    font-weight: 700;
    letter-spacing: -0.01em;
    color: var(--text);
  }

  .mode-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    background: var(--accent-soft);
    color: var(--accent);
  }
  .mode-pill.lan { background: var(--ok-soft); color: var(--ok); }
  .mode-pill.ro { background: var(--warn-soft); color: var(--warn); }

  .header-right { display: flex; align-items: center; flex-wrap: wrap; gap: 0.65rem; }
  .stats { display: flex; flex-wrap: wrap; gap: 0.45rem 1rem; font-size: 0.88rem; color: var(--muted); }
  .stats strong { color: var(--text); font-weight: 700; }
  .ui-prefs { display: flex; align-items: center; gap: 0.4rem; flex-wrap: wrap; }

  main {
    max-width: 1520px;
    margin: clamp(0.9rem, 2vw, 1.75rem) auto;
    padding: 0 clamp(0.85rem, 2.2vw, 2rem) 3rem;
  }

  .controls {
    display: grid;
    grid-template-columns: minmax(260px, 2.5fr) minmax(145px, 1fr) minmax(140px, 0.95fr) minmax(120px, 0.8fr) minmax(105px, 0.65fr) auto auto;
    gap: 0.65rem;
    margin-bottom: 0.9rem;
    padding: 0.85rem;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    box-shadow: var(--shadow);
  }
  button.regex-toggle.active {
    background: var(--warn-soft);
    border-color: var(--warn);
    color: var(--warn);
  }

  input, select, button {
    font-family: var(--font-sans);
    font-size: 0.96rem;
    line-height: 1.3;
    background: var(--bg-elev);
    color: var(--text);
    border: 1.5px solid var(--border);
    border-radius: var(--radius-sm);
    min-height: var(--tap-min);
    padding: 0.55rem 0.85rem;
    transition: border-color 0.15s ease, background-color 0.15s ease, transform 0.08s ease;
  }

  input::placeholder { color: var(--muted); opacity: 0.9; }
  input:hover, select:hover { border-color: var(--border-strong); }

  button {
    cursor: pointer;
    font-weight: 600;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 0.35rem;
    white-space: nowrap;
    touch-action: manipulation;
    user-select: none;
  }
  button:hover { background: var(--panel-hover); border-color: var(--border-strong); }
  button:active { transform: translateY(1px); }
  button:disabled { opacity: 0.45; cursor: not-allowed; }

  button.primary {
    background: var(--accent);
    color: var(--accent-ink);
    border-color: var(--accent);
    font-weight: 700;
    padding-inline: 1.25rem;
  }
  button.primary:hover { filter: brightness(1.08); background: var(--accent); }

  button.sm { min-height: 38px; padding: 0.42rem 0.8rem; font-size: 0.86rem; }
  button.pill-btn { min-height: 36px; padding: 0.3rem 0.68rem; font-size: 0.82rem; border-radius: 999px; }
  button.danger { border-color: var(--danger); color: var(--danger); background: var(--danger-soft); }
  button.danger:hover { background: var(--danger); color: #fff; }

  /* Search engine result tiles */
  .tiles {
    display: grid;
    grid-template-columns: repeat(4, minmax(140px, 1fr));
    gap: 0.65rem;
    margin-bottom: 0.85rem;
  }
  .tile {
    text-align: left;
    flex-direction: column;
    align-items: flex-start;
    padding: 0.7rem 0.9rem;
    border-radius: var(--radius-md);
    background: var(--panel);
    border: 1.5px solid var(--border);
    min-height: 68px;
    gap: 0.2rem;
    box-shadow: var(--shadow);
  }
  .tile.active {
    border-color: var(--accent);
    background: var(--accent-soft);
  }
  .tile-top { display: flex; width: 100%; justify-content: space-between; align-items: center; font-size: 0.84rem; color: var(--muted); font-weight: 600; }
  .tile.active .tile-top { color: var(--text); }
  .tile-count { font-family: var(--font-mono); font-size: 1.25rem; font-weight: 700; color: var(--text); }
  .tile-sub { font-size: 0.75rem; color: var(--muted); white-space: normal; }

  .status-bar {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.5rem 1rem;
    margin-bottom: 0.9rem;
    padding: 0.35rem 0.25rem;
    font-size: 0.92rem;
    color: var(--muted);
  }
  .status-hint { font-family: var(--font-mono); font-size: 0.8rem; }

  .pager {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.6rem;
    margin: 0.75rem 0;
    padding: 0.6rem 0.85rem;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
  }
  .pager-controls { display: flex; align-items: center; gap: 0.5rem; }

  .results-grid { display: grid; grid-template-columns: 1fr; gap: 0.9rem; }

  @media (min-width: 2100px) {
    :root { --base-size: clamp(19px, 0.55vw + 10px, 23px); }
    .header-inner, main { max-width: 2240px; }
    .results-grid.wide-2col { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1.15rem; }
  }

  @media (max-width: 1120px) {
    .controls { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    #q { grid-column: 1 / -1; }
    .controls button[type="submit"] { grid-column: 1 / -1; }
    .tiles { grid-template-columns: repeat(2, minmax(130px, 1fr)); }
  }

  @media (max-width: 640px) {
    :root { --tap-min: 46px; }
    .header-inner { padding: 0.75rem 0.85rem; }
    main { padding: 0 0.75rem 2.5rem; }
    .controls { grid-template-columns: 1fr; padding: 0.7rem; gap: 0.55rem; }
    #q, select, input, button { font-size: 16px; }
    .stats { font-size: 0.84rem; gap: 0.35rem 0.75rem; }
    .status-hint { display: none; }
    .tiles { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0.5rem; }
    .actions { width: 100%; display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0.45rem; }
    .actions button, .actions a.btn-link { min-height: 44px; width: 100%; }
  }

  .card {
    background: var(--panel);
    border: 1.5px solid var(--border);
    border-radius: var(--radius-md);
    padding: clamp(0.85rem, 1.4vw, 1.25rem);
    box-shadow: var(--shadow);
    transition: border-color 0.15s ease;
  }
  .card:hover { border-color: var(--border-strong); }

  .row-top { display: flex; justify-content: space-between; gap: 0.9rem 1.25rem; align-items: flex-start; flex-wrap: wrap; }
  .card-info { flex: 1 1 320px; min-width: 0; }
  .title-line { display: flex; align-items: center; flex-wrap: wrap; gap: 0.4rem 0.55rem; margin-bottom: 0.45rem; }

  .badge {
    display: inline-flex;
    align-items: center;
    padding: 0.18rem 0.62rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
    background: var(--accent-soft);
    color: var(--accent);
    white-space: nowrap;
  }
  .match-chip {
    display: inline-flex;
    align-items: center;
    padding: 0.15rem 0.55rem;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 700;
    white-space: nowrap;
  }
  .match-chip.fts { background: var(--ok-soft); color: var(--ok); }
  .match-chip.meta { background: var(--accent-soft); color: var(--accent); }
  .match-chip.semantic { background: var(--purple-soft); color: var(--purple); }
  .match-chip.regex { background: var(--warn-soft); color: var(--warn); font-family: var(--font-mono); }
  .match-chip.keys { background: var(--warn-soft); color: var(--warn); font-family: var(--font-mono); }
  .match-chip.rel { background: var(--code-bg); color: var(--muted); border: 1px solid var(--border); font-family: var(--font-mono); font-weight: 600; }

  .filename {
    font-weight: 700;
    font-size: clamp(1.04rem, 0.25vw + 0.98rem, 1.24rem);
    line-height: 1.35;
    color: var(--text);
    overflow-wrap: anywhere;
  }

  .meta-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 0.35rem 0.65rem;
    font-family: var(--font-mono);
    font-size: 0.82rem;
    color: var(--muted);
    margin-bottom: 0.45rem;
  }
  .meta-pills span { background: var(--code-bg); padding: 0.12rem 0.48rem; border-radius: 5px; border: 1px solid var(--border); }

  .path-row { display: flex; align-items: center; gap: 0.5rem; flex-wrap: wrap; margin-top: 0.35rem; }
  .path-code {
    font-family: var(--font-mono);
    font-size: 0.84rem;
    line-height: 1.45;
    color: var(--text-soft);
    background: var(--code-bg);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 0.28rem 0.55rem;
    overflow-wrap: anywhere;
    flex: 1 1 220px;
  }

  .tags-row { display: flex; flex-wrap: wrap; gap: 0.4rem; margin-top: 0.55rem; }
  .tag {
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    background: var(--ok-soft);
    color: var(--ok);
    border: 1px solid transparent;
    cursor: pointer;
    min-height: 30px;
  }
  .tag:hover { border-color: var(--ok); }

  .snippet {
    margin-top: 0.75rem;
    padding: 0.75rem 0.95rem;
    background: var(--code-bg);
    border-left: 3px solid var(--accent);
    border-radius: 0 var(--radius-sm) var(--radius-sm) 0;
    font-size: 0.93rem;
    line-height: 1.6;
    color: var(--text-soft);
    max-width: 85ch;
    overflow-wrap: break-word;
  }

  mark { background: var(--mark-bg); color: var(--mark-ink); font-weight: 700; padding: 0.05rem 0.22rem; border-radius: 3px; }

  .actions { display: flex; gap: 0.45rem; flex-wrap: wrap; align-items: center; }

  a.btn-link {
    text-decoration: none;
    font-family: var(--font-sans);
    font-weight: 600;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 0.35rem;
    min-height: 38px;
    padding: 0.42rem 0.8rem;
    font-size: 0.86rem;
    border-radius: var(--radius-sm);
    border: 1.5px solid var(--accent);
    color: var(--accent);
    background: var(--accent-soft);
    white-space: nowrap;
  }
  a.btn-link:hover { filter: brightness(1.08); }
  a.btn-link.secondary { border-color: var(--border); color: var(--text); background: var(--bg-elev); }
  a.btn-link.secondary:hover { border-color: var(--border-strong); background: var(--panel-hover); }

  .empty-state {
    text-align: center;
    padding: 2.5rem 1.25rem;
    background: var(--panel);
    border: 1.5px dashed var(--border);
    border-radius: var(--radius-md);
    color: var(--muted);
    font-size: 1rem;
  }

  .token-bar {
    display: none;
    margin-bottom: 0.9rem;
    padding: 0.85rem;
    background: var(--warn-soft);
    border: 1.5px solid var(--warn);
    border-radius: var(--radius-md);
    gap: 0.6rem;
    align-items: center;
    flex-wrap: wrap;
  }
  .token-bar.visible { display: flex; }

  /* Unified Side-by-Side Workspace (Results Left | Live Topic Graph & Tree Right) */
  .workspace-split {
    display: grid;
    grid-template-columns: minmax(0, 1.32fr) minmax(360px, 1fr);
    gap: 1.1rem;
    align-items: start;
  }
  .workspace-split.layout-list { grid-template-columns: 1fr; }
  .workspace-split.layout-list #topicSidePanel { display: none; }
  .workspace-split.layout-graph { grid-template-columns: 1fr; }
  .workspace-split.layout-graph #resultsCol { display: none; }
  @media (max-width: 1080px) {
    .workspace-split { grid-template-columns: 1fr; }
  }
  .topic-side-panel {
    position: sticky;
    top: 4.9rem;
    background: var(--panel);
    border: 1.5px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 0.85rem;
    box-shadow: var(--shadow);
  }
  @media (max-width: 1080px) { .topic-side-panel { position: static; } }
  .topic-controls-compact {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem 0.65rem;
    align-items: center;
    padding: 0.5rem 0.65rem;
    background: var(--code-bg);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    margin-bottom: 0.55rem;
    font-size: 0.82rem;
  }
  .tree-scroll { max-height: 36vh; overflow-y: auto; padding-right: 0.25rem; margin-top: 0.6rem; }
  .workspace-split.layout-graph .tree-scroll { max-height: 55vh; }
  details.comp-box {
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    margin-bottom: 0.45rem;
    background: var(--bg-elev);
  }
  details.comp-box.selected { border-color: var(--accent); }
  details.comp-box > summary {
    cursor: pointer;
    padding: 0.5rem 0.68rem;
    font-weight: 700;
    font-size: 0.88rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.5rem;
    list-style: none;
  }
  details.comp-box > summary::-webkit-details-marker { display: none; }
  .comp-meta { font-family: var(--font-mono); font-size: 0.76rem; color: var(--muted); white-space: nowrap; }
  .tree-node-list { list-style: none; margin: 0; padding: 0.2rem 0.65rem 0.55rem 0.85rem; border-top: 1px solid var(--border); }
  .tree-node-list ul { list-style: none; margin: 0.15rem 0 0.15rem 0.75rem; padding-left: 0.65rem; border-left: 1.5px dashed var(--border-strong); }
  .tree-item { display: flex; flex-wrap: wrap; align-items: center; gap: 0.35rem; padding: 0.2rem 0; font-size: 0.84rem; }
  .tree-sim { font-family: var(--font-mono); font-size: 0.72rem; color: var(--ok); background: var(--ok-soft); padding: 0.06rem 0.34rem; border-radius: 999px; }
  .tree-link { font-size: 0.76rem; color: var(--accent); text-decoration: none; cursor: pointer; background: none; border: none; min-height: 22px; padding: 0.08rem 0.3rem; }
  .graph-toolbar { display: flex; justify-content: space-between; align-items: center; gap: 0.45rem; flex-wrap: wrap; margin-bottom: 0.5rem; }
  svg#topicSvg {
    width: 100%;
    height: clamp(290px, 38vh, 500px);
    background: var(--code-bg);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    touch-action: none;
    cursor: grab;
  }
  .workspace-split.layout-graph svg#topicSvg { height: clamp(380px, 58vh, 680px); }
  svg#topicSvg:active { cursor: grabbing; }
  .graph-inspector {
    margin-top: 0.55rem;
    padding: 0.55rem 0.75rem;
    background: var(--code-bg);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    font-size: 0.84rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.5rem;
    flex-wrap: wrap;
  }
</style>
</head>
<body>
<header>
  <div class="header-inner">
    <div class="brand">
      <h1>OmniVault Local Explorer</h1>
      <span class="mode-pill" id="modeBadge">Localhost</span>
    </div>
    <div class="header-right">
      <div class="stats" id="stats">Loading index stats...</div>
      <div class="ui-prefs" aria-label="Display preferences">
        <button type="button" class="pill-btn" id="layoutBtn" title="Cycle layout: Split / Expand Graph / List Only">Graph: Side</button>
        <button type="button" class="pill-btn" id="syncBtn" title="Reconcile deleted/moved files & update search index">Sync Now</button>
        <button type="button" class="pill-btn" id="scaleBtn" title="Cycle text scale">Text: Auto</button>
        <button type="button" class="pill-btn" id="themeBtn" title="Switch Dark / Light theme">Theme: Dark</button>
      </div>
    </div>
  </div>
</header>
<main>
  <div class="token-bar" id="tokenBar">
    <strong>Access token required:</strong>
    <input id="tokenInput" type="password" placeholder="Enter OmniVault UI token" autocomplete="off" />
    <button type="button" class="primary sm" id="tokenSaveBtn">Unlock</button>
  </div>

  <form class="controls" id="searchForm">
    <input id="q" type="search" placeholder="Search keywords (tax+2025), /regex/i, or concepts..." autofocus />
    <select id="category" aria-label="Filter category"><option value="">All Categories</option></select>
    <select id="source" aria-label="Filter source"><option value="">All Sources</option></select>
    <input id="tag" type="text" placeholder="Tag filter" aria-label="Filter tag" />
    <select id="pageSize" aria-label="Results per page">
      <option value="10">10 / page</option>
      <option value="50" selected>50 / page</option>
      <option value="100">100 / page</option>
    </select>
    <button type="button" class="regex-toggle" id="regexBtn" aria-pressed="false" title="Toggle Regular Expression matching (or type /pattern/i or re:pattern)">.*</button>
    <button class="primary" type="submit">Search</button>
  </form>

  <section class="tiles" id="tiles" aria-label="Search type result breakdown">
    <button type="button" class="tile active" data-tile="all">
      <div class="tile-top"><span>All Matches</span><span>Combined</span></div>
      <div class="tile-count" id="tileAllCount">0</div>
      <div class="tile-sub">Full + partial key hits across all engines</div>
    </button>
    <button type="button" class="tile" data-tile="fts">
      <div class="tile-top"><span>Full-Text</span><span>FTS5</span></div>
      <div class="tile-count" id="tileFtsCount">0</div>
      <div class="tile-sub">Matches inside PDF, DOCX, CSV, code &amp; notes</div>
    </button>
    <button type="button" class="tile" data-tile="meta">
      <div class="tile-top"><span>Filename / Path</span><span>Metadata</span></div>
      <div class="tile-count" id="tileMetaCount">0</div>
      <div class="tile-sub">Matches file name, folder path, source, or tags</div>
    </button>
    <button type="button" class="tile" data-tile="semantic">
      <div class="tile-top"><span>Semantic AI</span><span>Ollama</span></div>
      <div class="tile-count" id="tileSemCount">0</div>
      <div class="tile-sub" id="tileSemSub">Conceptual vector matches</div>
    </button>
  </section>

  <div class="status-bar">
    <div class="msg" id="msg" role="status" aria-live="polite"></div>
    <div class="status-hint">Shortcuts: <code>/</code> search · <code>Esc</code> clear · <code>T</code> theme</div>
  </div>

  <div class="workspace-split" id="workspaceSplit">
    <div id="resultsCol">
      <div class="pager" id="pagerTop" style="display:none;">
        <div id="pagerSummary">Page 1 of 1</div>
        <div class="pager-controls">
          <button type="button" class="sm" id="prevBtn">← Prev</button>
          <button type="button" class="sm" id="nextBtn">Next →</button>
        </div>
      </div>

      <div class="results-grid wide-2col" id="results"></div>

      <div class="pager" id="pagerBottom" style="display:none;">
        <div id="pagerSummaryBottom">Page 1 of 1</div>
        <div class="pager-controls">
          <button type="button" class="sm" id="prevBtnBottom">← Prev</button>
          <button type="button" class="sm" id="nextBtnBottom">Next →</button>
        </div>
      </div>
    </div>

    <aside class="topic-side-panel" id="topicSidePanel" aria-label="Search Topic Graph and Tree">
      <div class="graph-toolbar">
        <strong id="graphTitle">Vault Topic Overview</strong>
        <div class="pager-controls">
          <button type="button" class="sm" id="graphOverviewBtn" style="display:none;">All Topics</button>
          <button type="button" class="sm" id="zoomOutBtn">-</button>
          <button type="button" class="sm" id="zoomInBtn">+</button>
          <button type="button" class="sm" id="zoomResetBtn">Reset</button>
        </div>
      </div>
      <div class="topic-controls-compact">
        <label for="topicThr">Sim <strong id="topicThrVal" style="font-family:var(--font-mono);">0.82</strong></label>
        <input id="topicThr" type="range" min="0.68" max="0.94" step="0.02" value="0.82" style="min-height:24px;padding:0;flex:1 1 85px;" />
        <label for="topicMinSize">Min</label>
        <select id="topicMinSize" style="min-height:30px;padding:0.2rem 0.45rem;font-size:0.82rem;">
          <option value="2" selected>2+</option>
          <option value="3">3+</option>
          <option value="5">5+</option>
        </select>
        <input id="topicFilter" type="search" placeholder="Filter clusters..." style="min-height:30px;padding:0.2rem 0.5rem;font-size:0.82rem;flex:1 1 110px;" />
      </div>
      <div class="msg" id="topicMsg" style="font-size:0.82rem;margin-bottom:0.45rem;">Loading topic clusters...</div>
      <svg id="topicSvg" viewBox="-420 -310 840 620" role="img" aria-label="Interactive Search Topic Graph"></svg>
      <div class="graph-inspector" id="graphInspector">
        <span>Click any topic bubble or node to inspect its tree and open/view files.</span>
      </div>
      <div class="graph-toolbar" style="margin-top:0.65rem;margin-bottom:0.2rem;">
        <strong style="font-size:0.9rem;">Connected Components Tree</strong>
        <span class="comp-meta" id="topicSummaryMeta"></span>
      </div>
      <div class="tree-scroll" id="topicTreeContainer"></div>
    </aside>
  </div>
</main>
<script>
const $ = (id) => document.getElementById(id);
let uiState = {
  read_only: false,
  lan_enabled: false,
  is_local_client: true,
  auth_required: false,
  revision: "",
};
let activeTile = "all";
let currentPage = 1;
let totalPages = 1;
let authToken = localStorage.getItem("ov_token") || "";

const scales = ["auto", "sm", "lg", "4k"];
const scaleLabels = { auto: "Text: Auto", sm: "Text: Compact", lg: "Text: Large", "4k": "Text: 4K+" };
function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  $("themeBtn").textContent = theme === "light" ? "Theme: Light" : "Theme: Dark";
  localStorage.setItem("ov_theme", theme);
}
function applyScale(scale) {
  const s = scales.includes(scale) ? scale : "auto";
  document.documentElement.dataset.scale = s;
  $("scaleBtn").textContent = scaleLabels[s];
  localStorage.setItem("ov_scale", s);
}
const savedTheme = localStorage.getItem("ov_theme")
  || (window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark");
applyTheme(savedTheme);
applyScale(localStorage.getItem("ov_scale") || "auto");
const savedPageSize = localStorage.getItem("ov_page_size");
if (savedPageSize && ["10", "50", "100"].includes(savedPageSize)) {
  $("pageSize").value = savedPageSize;
}

$("themeBtn").addEventListener("click", () => {
  applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
});
$("scaleBtn").addEventListener("click", () => {
  const cur = document.documentElement.dataset.scale || "auto";
  applyScale(scales[(scales.indexOf(cur) + 1) % scales.length]);
});

function authHeaders(extra = {}) {
  return authToken ? { ...extra, "X-OmniVault-Token": authToken } : extra;
}
function viewUrl(id, download = false) {
  const p = new URLSearchParams({ file_id: String(id) });
  if (download) p.set("download", "1");
  if (authToken) p.set("token", authToken);
  return "/api/view?" + p.toString();
}
function fmtBytes(b) {
  const u = ["B","KiB","MiB","GiB","TiB"]; let i = 0; let v = Number(b || 0);
  while (v >= 1024 && i < u.length - 1) { v /= 1024; i++; }
  return i === 0 ? `${v} B` : `${v.toFixed(2)} ${u[i]}`;
}
function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
}
function renderSnippet(raw) {
  if (!raw) return "";
  return esc(raw).replace(/\\[\\[/g, "<mark>").replace(/\\]\\]/g, "</mark>");
}
async function apiFetch(url, opts = {}) {
  opts.headers = authHeaders(opts.headers || {});
  const res = await fetch(url, opts);
  if (res.status === 401) $("tokenBar").classList.add("visible");
  return res;
}

$("tokenSaveBtn").addEventListener("click", () => {
  authToken = $("tokenInput").value.trim();
  if (authToken) {
    localStorage.setItem("ov_token", authToken);
    document.cookie = `ov_token=${encodeURIComponent(authToken)}; path=/; SameSite=Lax`;
  } else {
    localStorage.removeItem("ov_token");
  }
  $("tokenBar").classList.remove("visible");
  loadStats().then(() => runSearch(true));
});

async function loadStats() {
  const res = await apiFetch("/api/stats");
  if (!res.ok) {
    $("msg").textContent = "Authentication required or stats unavailable.";
    return null;
  }
  const data = await res.json();
  const prevRev = uiState.revision;
  uiState = {
    read_only: !!data.read_only,
    lan_enabled: !!data.lan_enabled,
    is_local_client: data.is_local_client !== false,
    auth_required: !!data.auth_required,
    revision: String(data.revision || ""),
  };
  const badge = $("modeBadge");
  if (uiState.read_only) {
    badge.textContent = uiState.lan_enabled ? "LAN · Read-Only" : "Read-Only";
    badge.className = "mode-pill ro";
  } else if (uiState.lan_enabled) {
    badge.textContent = uiState.is_local_client ? "Server Host (LAN On)" : "LAN Remote";
    badge.className = "mode-pill lan";
  } else {
    badge.textContent = "Localhost";
    badge.className = "mode-pill";
  }

  $("stats").innerHTML =
    `<span>Active: <strong>${data.active_count}</strong> (${fmtBytes(data.active_bytes)})</span>`
    + `<span>FTS5: <strong>${data.fts_indexed}</strong></span>`
    + `<span>AI Embedded: <strong>${data.embeddings_count ?? 0}</strong></span>`;

  const catSel = $("category");
  if (catSel.options.length <= 1) {
    for (const c of data.categories) {
      const o = document.createElement("option"); o.value = c; o.textContent = c; catSel.appendChild(o);
    }
  }
  const srcSel = $("source");
  if (srcSel.options.length <= 1) {
    for (const s of data.sources) {
      const o = document.createElement("option"); o.value = s; o.textContent = s; srcSel.appendChild(o);
    }
  }
  return { changed: prevRev !== "" && prevRev !== uiState.revision, data };
}

function updateTileUI(counts, semAvail, semErr) {
  $("tileAllCount").textContent = String(counts.all ?? 0);
  $("tileFtsCount").textContent = String(counts.fts ?? 0);
  $("tileMetaCount").textContent = String(counts.meta ?? 0);
  $("tileSemCount").textContent = String(counts.semantic ?? 0);
  $("tileSemSub").textContent = semAvail === false
    ? `Ollama offline (${semErr || "skipped"})`
    : "Conceptual vector matches";
  document.querySelectorAll("#tiles .tile").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.tile === activeTile);
  });
}

function updatePager(total, page, pageSize, pages) {
  totalPages = Math.max(1, pages || 1);
  currentPage = Math.min(Math.max(1, page || 1), totalPages);
  const show = total > 0;
  $("pagerTop").style.display = show ? "flex" : "none";
  $("pagerBottom").style.display = show ? "flex" : "none";
  const start = total === 0 ? 0 : (currentPage - 1) * pageSize + 1;
  const end = Math.min(total, currentPage * pageSize);
  const txt = `Showing ${start}–${end} of ${total} (${pageSize}/page) · Page ${currentPage} / ${totalPages}`;
  $("pagerSummary").textContent = txt;
  $("pagerSummaryBottom").textContent = txt;
  ["prevBtn", "prevBtnBottom"].forEach(id => { $(id).disabled = currentPage <= 1; });
  ["nextBtn", "nextBtnBottom"].forEach(id => { $(id).disabled = currentPage >= totalPages; });
}

let regexMode = localStorage.getItem("ov_regex") === "1";
function syncRegexBtn() {
  const b = $("regexBtn");
  if (!b) return;
  b.classList.toggle("active", regexMode);
  b.setAttribute("aria-pressed", regexMode ? "true" : "false");
  b.title = regexMode
    ? "Regex mode ON (click to turn off)"
    : "Toggle Regular Expression matching (or type /pattern/i or re:pattern)";
}
syncRegexBtn();
$("regexBtn").addEventListener("click", () => {
  regexMode = !regexMode;
  localStorage.setItem("ov_regex", regexMode ? "1" : "0");
  syncRegexBtn();
  if ($("q").value.trim()) runSearch(true);
});

async function runSearch(resetPage = false) {
  if (resetPage) currentPage = 1;
  const pageSize = Number($("pageSize").value || "50");
  const params = new URLSearchParams({
    q: $("q").value.trim(),
    mode: "all",
    tile: activeTile,
    regex: regexMode ? "1" : "0",
    category: $("category").value,
    source: $("source").value,
    tag: $("tag").value.trim(),
    page: String(currentPage),
    page_size: String(pageSize),
  });
  const res = await apiFetch("/api/search?" + params.toString());
  if (!res.ok) {
    $("msg").textContent = `Search blocked (HTTP ${res.status}).`;
    return;
  }
  const data = await res.json();
  const counts = data.tile_counts || { all: data.total || data.items.length, fts: 0, meta: 0, semantic: 0 };
  updateTileUI(counts, data.semantic_available, data.semantic_error);
  updatePager(data.total ?? data.items.length, data.page ?? 1, data.page_size ?? pageSize, data.total_pages ?? 1);

  if (data.regex_error) {
    $("msg").textContent = `Invalid regex: ${data.regex_error}`;
  } else {
    const keyInfo = data.keys && data.keys.length > 1 ? ` · keys=[${data.keys.join(", ")}]` : "";
    const rxInfo = data.regex ? ` · regex=/${data.regex_pattern || ""}/` : "";
    $("msg").textContent = `${data.total ?? data.items.length} matching file(s) in '${activeTile}'${rxInfo}${keyInfo}`;
  }

  // Trigger non-blocking side graph after /api/search so it reuses the cached search pool without contention
  if (resetPage && layoutMode !== "list") {
    loadTopicsGraph();
  }

  const container = $("results");
  container.innerHTML = "";
  if (!data.items.length) {
    container.innerHTML = `<div class="empty-state">No matching files found in this tile. Try switching to <strong>All Matches</strong> or broadening keywords.</div>`;
    return;
  }
  for (const item of data.items) {
    const card = document.createElement("article");
    card.className = "card";
    const tagsHtml = (item.tags || []).map(t =>
      uiState.read_only
        ? `<span class="tag">#${esc(t)}</span>`
        : `<span class="tag" data-act="untag" data-id="${item.id}" data-tag="${esc(t)}" title="Click to remove tag">#${esc(t)} ×</span>`
    ).join("");

    const mtypes = item.match_types || [];
    const engineChips = [
      mtypes.includes("regex") ? `<span class="match-chip regex">Regex</span>` : "",
      mtypes.includes("fts") ? `<span class="match-chip fts">Full-Text</span>` : "",
      mtypes.includes("meta") ? `<span class="match-chip meta">Filename/Path</span>` : "",
      mtypes.includes("semantic")
        ? `<span class="match-chip semantic">Semantic ${item.similarity ? Math.round(item.similarity * 100) + "%" : ""}</span>`
        : "",
    ].join("");
    const keysChip = (item.total_keys && item.total_keys > 1 && item.matched_keys && item.matched_keys.length)
      ? `<span class="match-chip keys">${item.matched_keys.length}/${item.total_keys} keys: ${esc(item.matched_keys.join(", "))}</span>`
      : "";
    const relChip = (typeof item.relevance_score === "number" && item.relevance_score > 0)
      ? `<span class="match-chip rel" title="Hybrid relevance score (keys + field boosts + BM25 + semantic)">Rel ${item.relevance_score.toFixed(1)}</span>`
      : "";

    const snipHtml = item.snippet ? `<div class="snippet">${renderSnippet(item.snippet)}</div>` : "";
    const saveLink = uiState.is_local_client
      ? ""
      : `<a class="btn-link secondary" href="${viewUrl(item.id, true)}">Save</a>`;
    const writeActions = uiState.read_only ? "" : `
      <button type="button" class="sm" data-act="open" data-id="${item.id}" title="Open file on host desktop">Open (Host)</button>
      <button type="button" class="sm" data-act="reveal" data-id="${item.id}" title="Reveal folder on host">Reveal</button>
      <button type="button" class="sm" data-act="tag" data-id="${item.id}">+ Tag</button>
      <button type="button" class="sm danger" data-act="quarantine" data-id="${item.id}">Quarantine</button>
    `;
    card.innerHTML = `
      <div class="row-top">
        <div class="card-info">
          <div class="title-line">
            <span class="badge">${esc(item.category)}</span>
            ${engineChips}
            ${keysChip}
            ${relChip}
            <span class="filename">${esc(item.filename)}</span>
          </div>
          <div class="meta-pills">
            <span>id=${item.id}</span>
            <span>${fmtBytes(item.size_bytes)}</span>
            ${item.source_label ? `<span>${esc(item.source_label)}</span>` : ""}
            ${item.first_seen ? `<span>${esc(String(item.first_seen).slice(0, 10))}</span>` : ""}
          </div>
          <div class="path-row">
            <code class="path-code">${esc(item.current_path)}</code>
            <button type="button" class="sm" data-act="copy" data-path="${esc(item.current_path)}">Copy Path</button>
          </div>
          ${tagsHtml ? `<div class="tags-row">${tagsHtml}</div>` : ""}
        </div>
        <div class="actions">
          <a class="btn-link" href="${viewUrl(item.id, false)}" target="_blank" rel="noopener">View</a>
          ${saveLink}
          ${writeActions}
        </div>
      </div>
      ${snipHtml}
    `;
    container.appendChild(card);
  }
}

async function postJson(url, body = {}) {
  const res = await apiFetch(url, {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(body),
  });
  return { ok: res.ok, data: await res.json() };
}

$("syncBtn").addEventListener("click", async () => {
  $("syncBtn").disabled = true;
  $("syncBtn").textContent = "Syncing...";
  try {
    const r = await postJson("/api/refresh", {});
    if (r.ok) {
      $("msg").textContent = `Synced index: missing_purged=${r.data.missing_removed}, newly_indexed=${r.data.fts_indexed_new}`;
      await loadStats();
      await runSearch(false);
    } else {
      $("msg").textContent = `Sync error: ${r.data.error}`;
    }
  } finally {
    $("syncBtn").disabled = false;
    $("syncBtn").textContent = "Sync Now";
  }
});

$("tiles").addEventListener("click", (ev) => {
  const btn = ev.target.closest(".tile[data-tile]");
  if (!btn) return;
  activeTile = btn.dataset.tile;
  runSearch(true);
});

$("pageSize").addEventListener("change", () => {
  localStorage.setItem("ov_page_size", $("pageSize").value);
  runSearch(true);
});

["prevBtn", "prevBtnBottom"].forEach(id => $(id).addEventListener("click", () => {
  if (currentPage > 1) { currentPage--; runSearch(false); window.scrollTo({ top: 0, behavior: "smooth" }); }
}));
["nextBtn", "nextBtnBottom"].forEach(id => $(id).addEventListener("click", () => {
  if (currentPage < totalPages) { currentPage++; runSearch(false); window.scrollTo({ top: 0, behavior: "smooth" }); }
}));

$("results").addEventListener("click", async (ev) => {
  const btn = ev.target.closest("[data-act]");
  if (!btn) return;
  const act = btn.dataset.act;
  if (act === "copy") {
    const text = btn.dataset.path || "";
    try {
      await navigator.clipboard.writeText(text);
      const prev = btn.textContent;
      btn.textContent = "Copied!";
      setTimeout(() => { btn.textContent = prev; }, 1200);
    } catch {
      $("msg").textContent = `Path: ${text}`;
    }
    return;
  }
  const id = Number(btn.dataset.id);
  if (act === "open" || act === "reveal") {
    const r = await postJson(`/api/${act}`, { file_id: id });
    $("msg").textContent = r.ok ? `${act}: ${r.data.path}` : `Error: ${r.data.error} (use View to open in browser)`;
  } else if (act === "tag") {
    const tag = prompt("Add tag:");
    if (!tag) return;
    const r = await postJson("/api/tag", { file_id: id, tag, action: "add" });
    if (r.ok) runSearch(false); else $("msg").textContent = `Error: ${r.data.error}`;
  } else if (act === "untag") {
    const tag = btn.dataset.tag;
    const r = await postJson("/api/tag", { file_id: id, tag, action: "remove" });
    if (r.ok) runSearch(false); else $("msg").textContent = `Error: ${r.data.error}`;
  } else if (act === "quarantine") {
    const preview = await postJson("/api/quarantine", { file_id: id, confirm: false });
    if (!preview.ok) { $("msg").textContent = `Error: ${preview.data.error}`; return; }
    if (!confirm(`Move file to quarantine?\\n${preview.data.source_path}\\n-> ${preview.data.destination_path}`)) return;
    const applied = await postJson("/api/quarantine", { file_id: id, confirm: true });
    $("msg").textContent = applied.ok ? `Quarantined -> ${applied.data.destination_path}` : `Error: ${applied.data.error}`;
    if (applied.ok) { loadStats(); runSearch(false); }
  }
});

$("searchForm").addEventListener("submit", (e) => { e.preventDefault(); runSearch(true); });
["category", "source"].forEach(id => $(id).addEventListener("change", () => runSearch(true)));
document.addEventListener("keydown", (e) => {
  const tagName = (e.target && e.target.tagName) ? e.target.tagName.toLowerCase() : "";
  const typing = tagName === "input" || tagName === "textarea" || tagName === "select";
  if (e.key === "/" && !typing) {
    e.preventDefault();
    $("q").focus();
    $("q").select();
  } else if (e.key === "Escape" && document.activeElement === $("q") && $("q").value) {
    $("q").value = "";
    runSearch(true);
  } else if (e.key.toLowerCase() === "t" && !typing) {
    applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
  }
});

/* Auto-refresh stats + results cleanly whenever backend DB revision changes */
setInterval(async () => {
  if (document.visibilityState !== "visible") return;
  const activeEl = document.activeElement;
  if (activeEl && activeEl.id === "tokenInput") return;
  const st = await loadStats();
  if (st && st.changed) {
    runSearch(false);
  }
}, 8000);

/* === Unified Search-Driven Side Topic Graph & Spanning Tree UI === */
let topicData = null;
let selectedCompId = null;
let lastTopicKey = "";
let svgViewBox = { x: -420, y: -310, w: 840, h: 620 };
let dragPan = null;
const TOPIC_COLORS = ["#60a5fa", "#34d399", "#f472b6", "#fbbf24", "#c084fc", "#38bdf8", "#fb7185", "#4ade80"];

const layouts = ["split", "graph", "list"];
const layoutLabels = { split: "Graph: Side", graph: "Graph: Expand", list: "Graph: Hidden" };
let layoutMode = localStorage.getItem("ov_layout") || "split";
if (!layouts.includes(layoutMode)) layoutMode = "split";

function applyLayout(mode) {
  layoutMode = layouts.includes(mode) ? mode : "split";
  const el = $("workspaceSplit");
  el.classList.remove("layout-list", "layout-graph");
  if (layoutMode === "list") el.classList.add("layout-list");
  if (layoutMode === "graph") el.classList.add("layout-graph");
  $("layoutBtn").textContent = layoutLabels[layoutMode];
  localStorage.setItem("ov_layout", layoutMode);
  if (layoutMode !== "list" && !topicData) loadTopicsGraph(true);
}
applyLayout(layoutMode);

$("layoutBtn").addEventListener("click", () => {
  applyLayout(layouts[(layouts.indexOf(layoutMode) + 1) % layouts.length]);
});
$("topicThr").addEventListener("input", () => { $("topicThrVal").textContent = Number($("topicThr").value).toFixed(2); });
$("topicThr").addEventListener("change", () => loadTopicsGraph(true));
$("topicMinSize").addEventListener("change", () => loadTopicsGraph(true));
$("topicFilter").addEventListener("input", () => { renderTopicTree(); renderTopicSvg(); });
$("graphOverviewBtn").addEventListener("click", () => { selectedCompId = null; resetSvgZoom(); renderTopicTree(); renderTopicSvg(); });

function applySvgViewBox() {
  $("topicSvg").setAttribute("viewBox", `${svgViewBox.x} ${svgViewBox.y} ${svgViewBox.w} ${svgViewBox.h}`);
}
function resetSvgZoom() {
  svgViewBox = { x: -420, y: -310, w: 840, h: 620 };
  applySvgViewBox();
}
function zoomSvg(factor) {
  const cx = svgViewBox.x + svgViewBox.w / 2;
  const cy = svgViewBox.y + svgViewBox.h / 2;
  svgViewBox.w = Math.max(180, Math.min(2400, svgViewBox.w * factor));
  svgViewBox.h = Math.max(130, Math.min(1800, svgViewBox.h * factor));
  svgViewBox.x = cx - svgViewBox.w / 2;
  svgViewBox.y = cy - svgViewBox.h / 2;
  applySvgViewBox();
}
$("zoomInBtn").addEventListener("click", () => zoomSvg(0.78));
$("zoomOutBtn").addEventListener("click", () => zoomSvg(1.28));
$("zoomResetBtn").addEventListener("click", resetSvgZoom);

$("topicSvg").addEventListener("wheel", (e) => {
  e.preventDefault();
  zoomSvg(e.deltaY > 0 ? 1.15 : 0.87);
}, { passive: false });
$("topicSvg").addEventListener("pointerdown", (e) => {
  if (e.target.closest("[data-node-click]")) return;
  dragPan = { px: e.clientX, py: e.clientY, vx: svgViewBox.x, vy: svgViewBox.y };
});
window.addEventListener("pointermove", (e) => {
  if (!dragPan) return;
  const rect = $("topicSvg").getBoundingClientRect();
  if (!rect.width) return;
  const dx = (e.clientX - dragPan.px) * (svgViewBox.w / rect.width);
  const dy = (e.clientY - dragPan.py) * (svgViewBox.h / rect.height);
  svgViewBox.x = dragPan.vx - dx;
  svgViewBox.y = dragPan.vy - dy;
  applySvgViewBox();
});
window.addEventListener("pointerup", () => { dragPan = null; });

async function loadTopicsGraph(force = false) {
  const qVal = $("q").value.trim();
  const params = new URLSearchParams({
    q: qVal,
    regex: regexMode ? "1" : "0",
    threshold: $("topicThr").value,
    min_size: $("topicMinSize").value,
    category: $("category").value,
    source: $("source").value,
    tag: $("tag").value.trim(),
  });
  const reqKey = params.toString() + "|" + uiState.revision;
  if (!force && reqKey === lastTopicKey && topicData) return;
  lastTopicKey = reqKey;

  $("topicMsg").textContent = qVal
    ? `Building sub-topics for "${qVal}"...`
    : "Building vault topic overview...";
  const res = await apiFetch("/api/topics?" + params.toString());
  if (!res.ok) {
    $("topicMsg").textContent = `Error loading topics (HTTP ${res.status})`;
    return;
  }
  topicData = await res.json();
  // Auto-open the first component when searching a specific query with <= 3 sub-topics
  selectedCompId = (qVal && topicData.components && topicData.components.length === 1)
    ? topicData.components[0].component_id
    : null;
  resetSvgZoom();
  $("topicSummaryMeta").textContent = `${topicData.component_count} topics · ${topicData.clustered_files}/${topicData.total_embedded} linked`;
  $("topicMsg").textContent = qVal
    ? `Query "${qVal}" -> ${topicData.component_count} sub-topic(s), ${topicData.clustered_files} clustered, ${topicData.singletons_count} standalone.`
    : `Vault overview (sim >= ${Number(topicData.threshold).toFixed(2)}): ${topicData.component_count} topics, ${topicData.clustered_files} clustered.`;
  renderTopicTree();
  renderTopicSvg();
}

function _renderTreeBranch(node, compColor, depth = 0) {
  const simBadge = node.edge_weight !== null ? `<span class="tree-sim">${Math.round(node.edge_weight * 100)}%</span>` : `<span class="badge">Hub Root</span>`;
  const children = (node.children || []).slice(0, depth < 3 ? 40 : 15);
  const more = (node.children || []).length - children.length;
  const childHtml = children.length
    ? `<ul>${children.map(ch => _renderTreeBranch(ch, compColor, depth + 1)).join("")}${more > 0 ? `<li class="comp-meta">... +${more} more leaf file(s)</li>` : ""}</ul>`
    : "";
  return `<li>
    <div class="tree-item">
      ${simBadge}
      <span style="font-weight:${depth === 0 ? 700 : 500};overflow-wrap:anywhere;">${esc(node.filename)}</span>
      <a class="tree-link" href="${viewUrl(node.id, false)}" target="_blank" rel="noopener">View</a>
      ${uiState.read_only ? "" : `<button type="button" class="tree-link" data-topic-open="${node.id}">Open</button>`}
    </div>
    ${childHtml}
  </li>`;
}

function getFilteredComponents() {
  if (!topicData || !topicData.components) return [];
  const flt = ($("topicFilter").value || "").trim().toLowerCase();
  if (!flt) return topicData.components;
  return topicData.components.filter(c =>
    c.label.toLowerCase().includes(flt)
    || (c.keywords || []).some(k => k.includes(flt))
    || (c.nodes || []).some(n => n.filename.toLowerCase().includes(flt))
  );
}

function renderTopicTree() {
  const box = $("topicTreeContainer");
  const comps = getFilteredComponents();
  if (!comps.length) {
    box.innerHTML = `<div class="empty-state">No topic clusters match this threshold/filter yet. Try lowering Similarity to 0.76 or embedding more files via <code>ov ai sync</code>.</div>`;
    return;
  }
  box.innerHTML = comps.map((c, idx) => {
    const color = TOPIC_COLORS[idx % TOPIC_COLORS.length];
    const isSel = selectedCompId === c.component_id;
    const openAttr = isSel || comps.length <= 3 ? "open" : "";
    return `<details class="comp-box ${isSel ? "selected" : ""}" data-comp-id="${c.component_id}" ${openAttr}>
      <summary>
        <span><span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:${color};margin-right:8px;"></span>#${c.component_id} ${esc(c.label)}</span>
        <span class="comp-meta">${c.size} files · ${Math.round(c.avg_similarity * 100)}%</span>
      </summary>
      <ul class="tree-node-list">${_renderTreeBranch(c.tree, color, 0)}</ul>
    </details>`;
  }).join("");
}

$("topicTreeContainer").addEventListener("click", async (ev) => {
  const openBtn = ev.target.closest("[data-topic-open]");
  if (openBtn) {
    ev.stopPropagation();
    const fid = Number(openBtn.dataset.topicOpen);
    const r = await postJson("/api/open", { file_id: fid });
    $("topicMsg").textContent = r.ok ? `Opened on host: ${r.data.path}` : `Error: ${r.data.error} (use View in browser)`;
    return;
  }
  const sum = ev.target.closest("details.comp-box > summary");
  if (sum) {
    const cid = Number(sum.parentElement.dataset.compId);
    selectedCompId = cid;
    resetSvgZoom();
    renderTopicSvg();
    $("topicTreeContainer").querySelectorAll("details.comp-box").forEach(el => {
      el.classList.toggle("selected", Number(el.dataset.compId) === cid);
    });
  }
});

function renderTopicSvg() {
  const svg = $("topicSvg");
  const comps = getFilteredComponents();
  if (!comps.length) {
    svg.innerHTML = "";
    $("graphTitle").textContent = "No Topic Clusters";
    return;
  }

  const sel = selectedCompId ? comps.find(c => c.component_id === selectedCompId) : null;
  const qLabel = ($("q").value || "").trim();
  if (!sel) {
    $("graphOverviewBtn").style.display = "none";
    $("graphTitle").textContent = qLabel
      ? `Search Sub-Topics: "${qLabel}" (${comps.length})`
      : `Vault Topic Overview (${comps.length})`;
    const out = [];
    const total = comps.length;
    const cols = Math.max(2, Math.ceil(Math.sqrt(total * 1.4)));
    const rows = Math.ceil(total / cols);
    const stepX = 760 / cols;
    const stepY = 540 / Math.max(1, rows);
    comps.forEach((c, idx) => {
      const col = idx % cols;
      const row = Math.floor(idx / cols);
      const x = -380 + stepX * (col + 0.5);
      const y = -270 + stepY * (row + 0.5);
      const r = Math.max(16, Math.min(46, 10 + Math.sqrt(c.size) * 2.2));
      const color = TOPIC_COLORS[idx % TOPIC_COLORS.length];
      out.push(
        `<g data-node-click="comp" data-comp-id="${c.component_id}" style="cursor:pointer;">`
        + `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${r.toFixed(1)}" fill="${color}" fill-opacity="0.22" stroke="${color}" stroke-width="2.2"/>`
        + `<text x="${x.toFixed(1)}" y="${(y + 4).toFixed(1)}" text-anchor="middle" fill="var(--text)" font-size="11" font-weight="700" font-family="var(--font-mono)">${c.size}</text>`
        + `<text x="${x.toFixed(1)}" y="${(y + r + 14).toFixed(1)}" text-anchor="middle" fill="var(--text-soft)" font-size="10.5">${esc(c.label.slice(0, 24))}</text>`
        + `</g>`
      );
    });
    svg.innerHTML = out.join("");
    return;
  }

  // Render Spanning Tree + Cross-links for selected connected component
  $("graphOverviewBtn").style.display = "inline-flex";
  const colorIdx = comps.indexOf(sel);
  const color = TOPIC_COLORS[(colorIdx >= 0 ? colorIdx : 0) % TOPIC_COLORS.length];
  $("graphTitle").textContent = `Topic #${sel.component_id}: ${sel.label} (${sel.size} files)`;

  // Radial BFS placement around Hub Root (cap SVG render at 120 nodes for fluid mobile/4K FPS)
  const pos = {};
  const drawnIds = new Set();
  const bfsQueue = [{ node: sel.tree, depth: 0, a0: 0, a1: Math.PI * 2 }];
  while (bfsQueue.length && drawnIds.size < 120) {
    const { node, depth, a0, a1 } = bfsQueue.shift();
    if (drawnIds.has(node.id)) continue;
    drawnIds.add(node.id);
    const angle = (a0 + a1) / 2;
    const radius = depth === 0 ? 0 : (75 + depth * 82);
    pos[node.id] = { x: Math.cos(angle) * radius, y: Math.sin(angle) * radius * 0.85, depth, node };
    const kids = (node.children || []).filter(ch => !drawnIds.has(ch.id));
    if (kids.length) {
      const span = a1 - a0;
      kids.forEach((ch, idx) => {
        bfsQueue.push({
          node: ch,
          depth: depth + 1,
          a0: a0 + (span * idx) / kids.length,
          a1: a0 + (span * (idx + 1)) / kids.length,
        });
      });
    }
  }

  const lines = [];
  for (const e of sel.edges || []) {
    const pa = pos[e.source];
    const pb = pos[e.target];
    if (!pa || !pb) continue;
    const stroke = e.tree ? color : "var(--border-strong)";
    const dash = e.tree ? "" : `stroke-dasharray="4 4"`;
    const op = e.tree ? "0.78" : "0.45";
    const sw = e.tree ? "2" : "1.1";
    lines.push(`<line x1="${pa.x.toFixed(1)}" y1="${pa.y.toFixed(1)}" x2="${pb.x.toFixed(1)}" y2="${pb.y.toFixed(1)}" stroke="${stroke}" stroke-opacity="${op}" stroke-width="${sw}" ${dash}/>`);
  }

  const circles = [];
  for (const fidStr of Object.keys(pos)) {
    const pt = pos[fidStr];
    const nd = pt.node;
    const isRoot = pt.depth === 0;
    const rad = isRoot ? 15 : 8.5;
    const shortName = nd.filename.length > 26 ? nd.filename.slice(0, 23) + "..." : nd.filename;
    circles.push(
      `<g data-node-click="file" data-file-id="${nd.id}" data-comp-id="${sel.component_id}" style="cursor:pointer;">`
      + `<title>${esc(nd.filename)} (${esc(nd.category)})</title>`
      + `<circle cx="${pt.x.toFixed(1)}" cy="${pt.y.toFixed(1)}" r="${rad}" fill="${isRoot ? color : "var(--panel)"}" stroke="${color}" stroke-width="${isRoot ? 2.5 : 1.8}"/>`
      + `<text x="${pt.x.toFixed(1)}" y="${(pt.y + rad + 12).toFixed(1)}" text-anchor="middle" fill="${isRoot ? "var(--text)" : "var(--text-soft)"}" font-size="${isRoot ? 11 : 9.5}" font-weight="${isRoot ? 700 : 500}">${esc(shortName)}</text>`
      + `</g>`
    );
  }
  svg.innerHTML = lines.join("") + circles.join("");
}

$("topicSvg").addEventListener("click", (ev) => {
  const target = ev.target.closest("[data-node-click]");
  if (!target) return;
  const kind = target.dataset.nodeClick;
  if (kind === "comp") {
    selectedCompId = Number(target.dataset.compId);
    resetSvgZoom();
    renderTopicTree();
    renderTopicSvg();
    return;
  }
  if (kind === "file") {
    const fid = Number(target.dataset.fileId);
    const comp = (topicData.components || []).find(c => c.component_id === Number(target.dataset.compId));
    const nd = comp ? (comp.nodes || []).find(n => n.id === fid) : null;
    if (!nd) return;
    $("graphInspector").innerHTML = `
      <div>
        <strong>${esc(nd.filename)}</strong>
        <span class="comp-meta"> · ${esc(nd.category)} · ${fmtBytes(nd.size_bytes)}</span><br/>
        <code style="font-family:var(--font-mono);font-size:0.78rem;color:var(--muted);overflow-wrap:anywhere;">${esc(nd.current_path)}</code>
      </div>
      <div class="actions">
        <a class="btn-link" href="${viewUrl(nd.id, false)}" target="_blank" rel="noopener">View</a>
        ${uiState.read_only ? "" : `<button type="button" class="sm" id="inspOpenBtn" data-fid="${nd.id}">Open (Host)</button>`}
      </div>
    `;
    const inspBtn = $("inspOpenBtn");
    if (inspBtn) {
      inspBtn.addEventListener("click", async () => {
        const r = await postJson("/api/open", { file_id: Number(inspBtn.dataset.fid) });
        $("topicMsg").textContent = r.ok ? `Opened on host: ${r.data.path}` : `Error: ${r.data.error} (use View)`;
      });
    }
  }
});

loadStats().then(() => runSearch(true));
</script>
</body>
</html>
"""


_UI_CACHE_LOCK = threading.Lock()
_TOPIC_GRAPH_CACHE: dict[tuple, dict] = {}
_SEARCH_POOL_CACHE: dict[tuple, dict] = {}


def _db_revision_key(conn) -> tuple[int, int, int]:
    emb_cnt = int(conn.execute("SELECT COUNT(*) FROM file_embeddings").fetchone()[0])
    act_cnt = int(conn.execute("SELECT COUNT(*) FROM files WHERE status = 'active'").fetchone()[0])
    max_ev = int(conn.execute("SELECT COALESCE(MAX(id), 0) FROM events").fetchone()[0])
    return (act_cnt, emb_cnt, max_ev)


def _resolve_gui_env() -> dict[str, str]:
    """Build environment with active DISPLAY/WAYLAND_DISPLAY/XAUTHORITY even inside systemd --user."""
    env = dict(os.environ)
    needed = ("DISPLAY", "WAYLAND_DISPLAY", "XAUTHORITY", "DBUS_SESSION_BUS_ADDRESS")
    if not all(k in env for k in ("DISPLAY", "XAUTHORITY")):
        try:
            out = subprocess.run(
                ["systemctl", "--user", "show-environment"],
                capture_output=True,
                text=True,
                timeout=1.0,
                check=False,
            )
            if out.returncode == 0:
                for line in out.stdout.splitlines():
                    if "=" in line:
                        k, v = line.split("=", 1)
                        if k in needed and k not in env and v:
                            env[k] = v
        except (OSError, subprocess.SubprocessError):
            pass

    uid = os.getuid()
    runtime_dir = Path(env.get("XDG_RUNTIME_DIR") or f"/run/user/{uid}")
    if "DBUS_SESSION_BUS_ADDRESS" not in env and (runtime_dir / "bus").exists():
        env["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path={runtime_dir / 'bus'}"
    if "WAYLAND_DISPLAY" not in env and (runtime_dir / "wayland-0").exists():
        env["WAYLAND_DISPLAY"] = "wayland-0"
    if "XAUTHORITY" not in env and (runtime_dir / "gdm" / "Xauthority").exists():
        env["XAUTHORITY"] = str(runtime_dir / "gdm" / "Xauthority")
    if "DISPLAY" not in env and "WAYLAND_DISPLAY" not in env:
        env["DISPLAY"] = ":0"
    return env


def _default_launcher(target: Path) -> None:
    env = _resolve_gui_env()
    last_err = ""
    for tool in ("xdg-open", "gio"):
        if not shutil.which(tool):
            continue
        cmd = [tool, "open", str(target)] if tool == "gio" else [tool, str(target)]
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            start_new_session=True,
            env=env,
        )
        try:
            rc = proc.wait(timeout=0.35)
        except subprocess.TimeoutExpired:
            # Launched desktop app is running asynchronously in foreground — success.
            return
        if rc == 0:
            return
        err_bytes = proc.stderr.read() if proc.stderr else b""
        last_err = err_bytes.decode("utf-8", errors="replace").strip() or f"{tool} exited with code {rc}"
    raise RuntimeError(last_err or "No GUI opener (xdg-open / gio) succeeded on host")


def discover_lan_ips() -> list[str]:
    """Best-effort local non-loopback IPv4 addresses for printing shareable LAN URLs."""
    ips: list[str] = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            primary = s.getsockname()[0]
            if primary and not ipaddress.ip_address(primary).is_loopback:
                ips.append(primary)
    except OSError:
        pass
    try:
        for res in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = res[4][0]
            if ip and ip not in ips and not ipaddress.ip_address(ip).is_loopback:
                ips.append(ip)
    except OSError:
        pass
    return ips


def _row_to_item(row, *, keys: list[str] | None = None, match_types: list[str] | None = None) -> dict:
    key_names = row.keys()
    raw_tags = row["tags"] if "tags" in key_names else ""
    tags = [t for t in str(raw_tags).split(",") if t]
    snippet = row["snippet"] if "snippet" in key_names else ""
    preview = row["_preview"] if "_preview" in key_names else ""
    pre_mkeys = row["_matched_keys"] if "_matched_keys" in key_names else None
    if pre_mkeys is not None:
        mkeys = list(pre_mkeys)
    elif keys:
        mkeys = matched_keys_in_texts(
            keys,
            row["original_filename"],
            row["current_path"],
            row["category"],
            row["source_label"],
            raw_tags,
            snippet,
            preview,
        )
    else:
        mkeys = []
    return {
        "id": int(row["id"]),
        "filename": row["original_filename"],
        "current_path": row["current_path"],
        "category": row["category"],
        "source_label": row["source_label"],
        "size_bytes": int(row["size_bytes"]),
        "mtime": float(row["mtime"] or 0.0) if "mtime" in key_names else 0.0,
        "status": row["status"],
        "sha256": row["sha256"],
        "first_seen": row["first_seen"],
        "tags": tags,
        "snippet": snippet,
        "match_types": list(match_types or []),
        "matched_keys": mkeys,
        "total_keys": len(keys) if keys else 0,
        "bm25": float(row["_bm25"]) if ("_bm25" in key_names and row["_bm25"] is not None) else None,
        "regex_score": float(row["_regex_score"]) if ("_regex_score" in key_names and row["_regex_score"] is not None) else 0.0,
        "similarity": None,
    }


def _filter_existing_rows(conn, rows: list) -> list:
    """Ensure every active row still exists on disk; purge deleted_missing entries on the spot."""
    valid = []
    dirty = False
    for r in rows:
        p = Path(r["current_path"])
        if p.exists():
            valid.append(r)
        else:
            fid = int(r["id"])
            conn.execute("UPDATE files SET status='deleted_missing' WHERE id=? AND status='active'", (fid,))
            remove_file_from_indexes(conn, fid)
            dirty = True
    if dirty:
        conn.commit()
    return valid


class ExplorerHandler(BaseHTTPRequestHandler):
    """HTTP request handler for the OmniVault Explorer."""

    def __init__(
        self,
        *args,
        db_path: Path,
        config: dict,
        launcher: Callable[[Path], None] | None = None,
        allow_lan: bool = False,
        read_only: bool = False,
        auth_token: str | None = None,
        **kwargs,
    ) -> None:
        self.db_path = db_path
        self.config = config
        self.launcher = launcher or _default_launcher
        self.allow_lan = allow_lan
        self.read_only = read_only
        self.auth_token = auth_token or None
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def _is_local_client(self) -> bool:
        """True when request originates from loopback or this server's own IP."""
        raw_ip = (self.client_address[0] or "").split("%")[0]
        if raw_ip.startswith("::ffff:"):
            raw_ip = raw_ip[len("::ffff:"):]
        try:
            if ipaddress.ip_address(raw_ip).is_loopback:
                return True
        except ValueError:
            if raw_ip in LOOPBACK_HOSTS:
                return True
        return raw_ip in set(discover_lan_ips())

    def _is_authorized(self, query_params: dict[str, list[str]]) -> bool:
        if not self.auth_token:
            return True
        hdr = self.headers.get("X-OmniVault-Token", "")
        if hdr and hmac.compare_digest(hdr, self.auth_token):
            return True
        qtok = (query_params.get("token") or [""])[0]
        if qtok and hmac.compare_digest(qtok, self.auth_token):
            return True
        raw_cookie = self.headers.get("Cookie", "")
        if raw_cookie:
            cookie = SimpleCookie()
            cookie.load(raw_cookie)
            morsel = cookie.get("ov_token")
            if morsel and hmac.compare_digest(morsel.value, self.auth_token):
                return True
        return False

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        accept_enc = (self.headers.get("Accept-Encoding") or "").lower()
        use_gzip = "gzip" in accept_enc and len(body) > 2048
        if use_gzip:
            body = gzip.compress(body, compresslevel=5)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        if use_gzip:
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)

        if parsed.path == "/":
            body = INDEX_HTML.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if not self._is_authorized(qs):
            self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Invalid or missing access token"})
            return

        if parsed.path == "/api/stats":
            conn = connect_db(self.db_path)
            try:
                summary = get_status_summary(conn)
                active_row = next(
                    (r for r in summary["by_status"] if r["status"] == "active"), None
                )
                active_cnt = int(active_row["cnt"]) if active_row else 0
                active_bytes = int(active_row["bytes"]) if active_row else 0
                cats = [r["category"] for r in summary["by_category"]]
                srcs = sorted({str(r["source_label"]) for r in summary["by_source"] if r["source_label"]})
                emb_cnt = int(summary.get("embeddings_count", 0))
                rev = f"{active_cnt}:{summary.get('max_event_id', 0)}:{summary['fts_indexed']}:{emb_cnt}"
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "active_count": active_cnt,
                        "active_bytes": active_bytes,
                        "fts_indexed": summary["fts_indexed"],
                        "embeddings_count": emb_cnt,
                        "cache_entries": summary["cache_entries"],
                        "categories": cats,
                        "sources": srcs,
                        "lan_enabled": self.allow_lan,
                        "read_only": self.read_only,
                        "is_local_client": self._is_local_client(),
                        "auth_required": bool(self.auth_token),
                        "revision": rev,
                    },
                )
            finally:
                conn.close()
            return

        if parsed.path == "/api/search":
            q = (qs.get("q") or [""])[0].strip()
            mode = (qs.get("mode") or ["all"])[0].strip()
            tile = (qs.get("tile") or ["all"])[0].strip()
            regex_flag = (qs.get("regex") or ["0"])[0].strip().lower() in ("1", "true", "yes")
            category = (qs.get("category") or [None])[0] or None
            source = (qs.get("source") or [None])[0] or None
            tag = (qs.get("tag") or [None])[0] or None
            try:
                raw_ps = int((qs.get("page_size") or qs.get("limit") or ["50"])[0])
            except ValueError:
                raw_ps = 50
            page_size = raw_ps if raw_ps in ALLOWED_PAGE_SIZES else min(max(raw_ps, 1), 200)
            try:
                page = max(1, int((qs.get("page") or ["1"])[0]))
            except ValueError:
                page = 1

            rx_pat, rx_flags = parse_regex_query(q, force_regex=regex_flag)
            keys = [rx_pat] if rx_pat else parse_search_keys(q)
            conn = connect_db(self.db_path)
            try:
                # Preserve direct single-mode queries for API compatibility
                if mode == "semantic":
                    if not q:
                        self._send_json(HTTPStatus.OK, {"mode_used": "semantic", "items": [], "total": 0})
                        return
                    sem = semantic_search(
                        conn, q, category=category, source_label=source, tag=tag, limit=page_size
                    )
                    if not sem["available"]:
                        self._send_json(
                            HTTPStatus.OK,
                            {"mode_used": "semantic-unavailable", "items": [], "error": sem.get("error")},
                        )
                        return
                    self._send_json(
                        HTTPStatus.OK,
                        {"mode_used": "semantic-ai-suggestion", "items": sem["items"], "total": len(sem["items"])},
                    )
                    return

                if mode == "fts":
                    if q:
                        rows = _filter_existing_rows(
                            conn,
                            search_fts(conn, q, category=category, source_label=source, tag=tag, limit=page_size),
                        )
                        mode_used = "fts5"
                    else:
                        rows = _filter_existing_rows(
                            conn,
                            search_files(conn, query=None, category=category, source_label=source, tag=tag, limit=page_size),
                        )
                        mode_used = "metadata"
                    items = [_row_to_item(r, keys=keys, match_types=[mode]) for r in rows]
                    self._send_json(HTTPStatus.OK, {"mode_used": mode_used, "items": items, "total": len(items)})
                    return

                if mode == "meta":
                    rows = _filter_existing_rows(
                        conn,
                        search_files(conn, query=q or None, category=category, source_label=source, tag=tag, limit=page_size),
                    )
                    items = [_row_to_item(r, keys=keys, match_types=["meta"]) for r in rows]
                    self._send_json(HTTPStatus.OK, {"mode_used": "metadata", "items": items, "total": len(items)})
                    return

                # Unified 3-engine + regex search (`mode=all`) with pool cache, RRF relevance & lazy snippets
                rev_key = _db_revision_key(conn)
                pool_ckey = (str(self.db_path), rev_key, q, bool(rx_pat), rx_flags, category, source, tag)
                with _UI_CACHE_LOCK:
                    pool_entry = _SEARCH_POOL_CACHE.get(pool_ckey)

                if pool_entry is None:
                    pool_limit = 300
                    merged: dict[int, dict] = {}
                    fts_ids: set[int] = set()
                    meta_ids: set[int] = set()
                    sem_ids: set[int] = set()
                    fts_ranks: dict[int, int] = {}
                    meta_ranks: dict[int, int] = {}
                    sem_ranks: dict[int, int] = {}
                    regex_ranks: dict[int, int] = {}
                    sem_available = True
                    sem_error = None
                    regex_error = None

                    def _merge_item(it: dict, engine: str) -> None:
                        fid = int(it["id"])
                        if fid not in merged:
                            merged[fid] = dict(it)
                            merged[fid]["match_types"] = [engine]
                        else:
                            cur = merged[fid]
                            if engine not in cur["match_types"]:
                                cur["match_types"].append(engine)
                            if it.get("snippet") and (not cur.get("snippet") or engine == "fts"):
                                cur["snippet"] = it["snippet"]
                            if it.get("similarity") is not None:
                                cur["similarity"] = it["similarity"]
                            if it.get("bm25") is not None and cur.get("bm25") is None:
                                cur["bm25"] = it["bm25"]
                            cur["regex_score"] = max(
                                float(cur.get("regex_score") or 0.0),
                                float(it.get("regex_score") or 0.0),
                            )
                            existing_mk = set(cur.get("matched_keys") or [])
                            for mk in it.get("matched_keys") or []:
                                if mk not in existing_mk:
                                    existing_mk.add(mk)
                                    cur.setdefault("matched_keys", []).append(mk)

                    if rx_pat:
                        rx_res = search_regex(
                            conn,
                            rx_pat,
                            flags=rx_flags,
                            category=category,
                            source_label=source,
                            tag=tag,
                            limit=pool_limit,
                        )
                        regex_error = rx_res.get("error")
                        rx_fts = _filter_existing_rows(conn, rx_res.get("fts_items", []))
                        rx_meta = _filter_existing_rows(conn, rx_res.get("meta_items", []))
                        for idx, r in enumerate(rx_fts):
                            fid = int(r["id"])
                            fts_ids.add(fid)
                            fts_ranks.setdefault(fid, idx)
                            regex_ranks.setdefault(fid, idx)
                            _merge_item(_row_to_item(r, keys=keys, match_types=["fts"]), "fts")
                            _merge_item(merged[fid], "regex")
                        for idx, r in enumerate(rx_meta):
                            fid = int(r["id"])
                            meta_ids.add(fid)
                            meta_ranks.setdefault(fid, idx)
                            regex_ranks.setdefault(fid, len(rx_fts) + idx)
                            _merge_item(_row_to_item(r, keys=keys, match_types=["meta"]), "meta")
                            _merge_item(merged[fid], "regex")
                    else:
                        if q:
                            fts_rows = _filter_existing_rows(
                                conn,
                                search_fts(
                                    conn,
                                    q,
                                    category=category,
                                    source_label=source,
                                    tag=tag,
                                    limit=pool_limit,
                                    include_snippet=False,
                                ),
                            )
                            for idx, r in enumerate(fts_rows):
                                fid = int(r["id"])
                                fts_ids.add(fid)
                                fts_ranks.setdefault(fid, idx)
                                _merge_item(_row_to_item(r, keys=keys, match_types=["fts"]), "fts")

                        meta_rows = _filter_existing_rows(
                            conn,
                            search_files(conn, query=q or None, category=category, source_label=source, tag=tag, limit=pool_limit),
                        )
                        for idx, r in enumerate(meta_rows):
                            fid = int(r["id"])
                            meta_ids.add(fid)
                            meta_ranks.setdefault(fid, idx)
                            _merge_item(_row_to_item(r, keys=keys, match_types=["meta"]), "meta")

                        if q:
                            sem = semantic_search(
                                conn, q, category=category, source_label=source, tag=tag, limit=150
                            )
                            sem_available = bool(sem.get("available", True))
                            sem_error = sem.get("error")
                            for idx, it in enumerate(sem.get("items", [])):
                                if Path(it["current_path"]).exists():
                                    fid = int(it["id"])
                                    sem_ids.add(fid)
                                    sem_ranks.setdefault(fid, idx)
                                    _merge_item(it, "semantic")

                    all_items = rank_search_items(
                        merged.values(),
                        keys=keys,
                        raw_query=q,
                        fts_ranks=fts_ranks,
                        meta_ranks=meta_ranks,
                        sem_ranks=sem_ranks,
                        regex_ranks=regex_ranks,
                    )
                    pool_entry = {
                        "all_items": all_items,
                        "tile_counts": {
                            "all": len(all_items),
                            "fts": len(fts_ids),
                            "meta": len(meta_ids),
                            "semantic": len(sem_ids),
                        },
                        "semantic_available": sem_available,
                        "semantic_error": sem_error,
                        "regex": bool(rx_pat),
                        "regex_pattern": rx_pat or "",
                        "regex_error": regex_error,
                    }
                    # Re-check revision in case _filter_existing_rows purged missing rows
                    post_rev = _db_revision_key(conn)
                    with _UI_CACHE_LOCK:
                        if len(_SEARCH_POOL_CACHE) >= 32:
                            _SEARCH_POOL_CACHE.clear()
                        _SEARCH_POOL_CACHE[(str(self.db_path), post_rev, q, bool(rx_pat), rx_flags, category, source, tag)] = pool_entry

                all_items = pool_entry["all_items"]
                if tile in ("fts", "meta", "semantic"):
                    filtered = [it for it in all_items if tile in it.get("match_types", [])]
                else:
                    filtered = all_items

                total = len(filtered)
                total_pages = max(1, (total + page_size - 1) // page_size)
                page = min(page, total_pages)
                start = (page - 1) * page_size
                paged_items = [dict(it) for it in filtered[start : start + page_size]]

                if q and not rx_pat and paged_items:
                    page_fts_ids = [
                        int(it["id"])
                        for it in paged_items
                        if "fts" in (it.get("match_types") or [])
                    ]
                    if page_fts_ids:
                        snips = fetch_fts_snippets(conn, q, page_fts_ids)
                        for it in paged_items:
                            sn = snips.get(int(it["id"]))
                            if sn:
                                it["snippet"] = sn

                self._send_json(
                    HTTPStatus.OK,
                    {
                        "mode_used": "regex" if pool_entry.get("regex") else "all",
                        "tile": tile,
                        "keys": keys,
                        "regex": bool(pool_entry.get("regex")),
                        "regex_pattern": pool_entry.get("regex_pattern", ""),
                        "regex_error": pool_entry.get("regex_error"),
                        "tile_counts": pool_entry["tile_counts"],
                        "semantic_available": pool_entry["semantic_available"],
                        "semantic_error": pool_entry["semantic_error"],
                        "total": total,
                        "page": page,
                        "page_size": page_size,
                        "total_pages": total_pages,
                        "items": paged_items,
                    },
                )
            finally:
                conn.close()
            return

        if parsed.path == "/api/topics":
            q = (qs.get("q") or [""])[0].strip()
            regex_flag = (qs.get("regex") or ["0"])[0].strip().lower() in ("1", "true", "yes")
            try:
                threshold = min(0.98, max(0.50, float((qs.get("threshold") or ["0.82"])[0])))
            except ValueError:
                threshold = 0.82
            try:
                min_size = max(2, min(50, int((qs.get("min_size") or ["2"])[0])))
            except ValueError:
                min_size = 2
            category = (qs.get("category") or [None])[0] or None
            source = (qs.get("source") or [None])[0] or None
            tag = (qs.get("tag") or [None])[0] or None
            try:
                max_comps = max(5, min(120, int((qs.get("max_components") or ["50"])[0])))
            except ValueError:
                max_comps = 50

            rx_pat, rx_flags = parse_regex_query(q, force_regex=regex_flag)
            conn = connect_db(self.db_path)
            try:
                rev_key = _db_revision_key(conn)
                ckey = (str(self.db_path), rev_key, q, bool(rx_pat), round(threshold, 3), min_size, category, source, tag, max_comps)
                with _UI_CACHE_LOCK:
                    cached = _TOPIC_GRAPH_CACHE.get(ckey)
                    pool_entry = (
                        _SEARCH_POOL_CACHE.get((str(self.db_path), rev_key, q, bool(rx_pat), rx_flags, category, source, tag))
                        if q
                        else None
                    )
                if cached is None:
                    cached = build_topic_graph(
                        conn,
                        query=q or None,
                        threshold=threshold,
                        min_cluster_size=min_size,
                        category=category,
                        source_label=source,
                        tag=tag,
                        max_components=max_comps,
                        precomputed_items=pool_entry["all_items"] if pool_entry else None,
                        regex=regex_flag,
                    )
                    with _UI_CACHE_LOCK:
                        if len(_TOPIC_GRAPH_CACHE) >= 32:
                            _TOPIC_GRAPH_CACHE.clear()
                        _TOPIC_GRAPH_CACHE[ckey] = cached
                self._send_json(HTTPStatus.OK, cached)
            finally:
                conn.close()
            return

        if parsed.path == "/api/view":
            raw_id = (qs.get("file_id") or [""])[0]
            try:
                file_id = int(raw_id)
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Numeric file_id is required"})
                return
            download = (qs.get("download") or ["0"])[0] == "1"
            if download and self._is_local_client():
                self._send_json(
                    HTTPStatus.FORBIDDEN,
                    {"error": "Save is disabled on localhost/server host to avoid creating duplicate files"},
                )
                return

            conn = connect_db(self.db_path)
            try:
                row = get_file_by_id(conn, file_id)
            finally:
                conn.close()

            if not row or row["status"] != "active":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Active file_id {file_id} not found"})
                return
            target = Path(row["current_path"])
            if not target.exists() or not target.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Missing on disk: {target}"})
                return

            ctype, _ = mimetypes.guess_type(target.name)
            disp = "attachment" if download else "inline"
            st = target.stat()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype or "application/octet-stream")
            self.send_header("Content-Length", str(st.st_size))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Disposition",
                f"{disp}; filename*=UTF-8''{quote(target.name)}",
            )
            self.end_headers()
            with target.open("rb") as fh:
                shutil.copyfileobj(fh, self.wfile, length=1024 * 1024)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if not self._is_authorized(parse_qs(parsed.query)):
            self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Invalid or missing access token"})
            return

        if parsed.path == "/api/refresh":
            conn = connect_db(self.db_path)
            try:
                missing = reconcile_missing_active_files(conn)
                cleaned = cleanup_inactive_indexes(conn)
                fts_res = index_active_files(conn)
                conn.commit()
                if missing > 0 or cleaned.get("embeddings_removed", 0) > 0:
                    rebuild_knn_index(conn)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "missing_removed": missing,
                        "fts_indexed_new": fts_res["indexed"],
                    },
                )
            finally:
                conn.close()
            return

        if self.read_only:
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Explorer is running in read-only mode"})
            return

        try:
            payload = self._read_json()
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
            return

        file_id = payload.get("file_id")
        if not isinstance(file_id, int):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "file_id (int) is required"})
            return

        conn = connect_db(self.db_path)
        try:
            if parsed.path in ("/api/open", "/api/reveal"):
                row = get_file_by_id(conn, file_id)
                if not row:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown file_id {file_id}"})
                    return
                target = Path(row["current_path"])
                if not target.exists():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Missing on disk: {target}"})
                    return
                launch_target = target if parsed.path == "/api/open" else target.parent
                try:
                    self.launcher(launch_target)
                except Exception as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.OK, {"ok": True, "path": str(launch_target)})
                return

            if parsed.path == "/api/tag":
                tag = str(payload.get("tag", "")).strip()
                action = payload.get("action", "add")
                try:
                    if action == "remove":
                        tags = remove_file_tag(conn, file_id, tag)
                    else:
                        tags = add_file_tag(conn, file_id, tag)
                    self._send_json(HTTPStatus.OK, {"file_id": file_id, "tags": tags})
                except LookupError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if parsed.path == "/api/quarantine":
                confirm = bool(payload.get("confirm", False))
                try:
                    result = quarantine_active_file(
                        conn, self.config, file_id, apply=confirm
                    )
                    self._send_json(HTTPStatus.OK, result)
                except LookupError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                except (FileNotFoundError, ValueError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
        finally:
            conn.close()


def create_server(
    db_path: Path,
    config: dict,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    launcher: Callable[[Path], None] | None = None,
    allow_lan: bool = False,
    read_only: bool = False,
    auth_token: str | None = None,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer (loopback by default, or LAN when allow_lan=True)."""
    if host not in LOOPBACK_HOSTS and not allow_lan:
        raise ValueError(
            f"Refusing non-loopback host {host!r} without --lan; pass allow_lan=True to bind LAN"
        )
    handler_cls = partial(
        ExplorerHandler,
        db_path=db_path,
        config=config,
        launcher=launcher,
        allow_lan=allow_lan or host not in LOOPBACK_HOSTS,
        read_only=read_only,
        auth_token=auth_token,
    )
    return ThreadingHTTPServer((host, port), handler_cls)


def serve_ui(
    db_path: Path,
    config: dict,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
    allow_lan: bool = False,
    read_only: bool = False,
    auth_token: str | None = None,
) -> None:
    """Run the OmniVault web explorer until interrupted."""
    bind_host = "0.0.0.0" if (allow_lan and host in LOOPBACK_HOSTS) else host
    server = create_server(
        db_path,
        config,
        host=bind_host,
        port=port,
        allow_lan=allow_lan,
        read_only=read_only,
        auth_token=auth_token,
    )
    actual_port = server.server_address[1]
    local_url = f"http://127.0.0.1:{actual_port}/"
    if bind_host in LOOPBACK_HOSTS:
        print(f"OmniVault Explorer listening on {local_url} (Ctrl+C to stop)")
    else:
        lan_ips = [bind_host] if bind_host not in ("0.0.0.0", "::") else discover_lan_ips()
        mode_str = "LAN Read-Only" if read_only else "LAN Read/Write"
        print(f"OmniVault Explorer [{mode_str}] listening on:")
        print(f"  Local : {local_url}")
        for ip in lan_ips:
            print(f"  LAN   : http://{ip}:{actual_port}/")
        if auth_token:
            print("  Auth  : Access token required (--token enabled)")
        print("(Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(local_url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping OmniVault Explorer.")
    finally:
        server.server_close()
