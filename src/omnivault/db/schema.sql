CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sha256 TEXT NOT NULL,
    original_path TEXT NOT NULL,
    current_path TEXT NOT NULL UNIQUE,
    original_filename TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    mtime REAL NOT NULL,
    mime_type TEXT,
    category TEXT NOT NULL,
    source_label TEXT,
    status TEXT NOT NULL DEFAULT 'active',
    duplicate_of INTEGER,
    first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL,
    FOREIGN KEY(duplicate_of) REFERENCES files(id)
);

CREATE INDEX IF NOT EXISTS idx_files_sha256 ON files(sha256);
CREATE INDEX IF NOT EXISTS idx_files_category ON files(category);
CREATE INDEX IF NOT EXISTS idx_files_name ON files(original_filename);
CREATE INDEX IF NOT EXISTS idx_files_status ON files(status);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_time TEXT NOT NULL,
    event_type TEXT NOT NULL,
    source_path TEXT,
    destination_path TEXT,
    sha256 TEXT,
    details TEXT
);

CREATE INDEX IF NOT EXISTS idx_events_time ON events(event_time);
CREATE INDEX IF NOT EXISTS idx_events_type ON events(event_type);

CREATE TABLE IF NOT EXISTS hash_cache (
    path TEXT PRIMARY KEY,
    size_bytes INTEGER NOT NULL,
    mtime REAL NOT NULL,
    sha256 TEXT NOT NULL,
    cached_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_hash_cache_sha256 ON hash_cache(sha256);

CREATE TABLE IF NOT EXISTS file_content_meta (
    file_id INTEGER PRIMARY KEY,
    size_bytes INTEGER NOT NULL,
    mtime REAL NOT NULL,
    extractor TEXT NOT NULL,
    char_count INTEGER NOT NULL,
    indexed_at TEXT NOT NULL,
    FOREIGN KEY(file_id) REFERENCES files(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS file_tags (
    file_id INTEGER NOT NULL,
    tag TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY(file_id, tag),
    FOREIGN KEY(file_id) REFERENCES files(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_file_tags_tag ON file_tags(tag);

CREATE VIRTUAL TABLE IF NOT EXISTS file_fts USING fts5(
    file_id UNINDEXED,
    filename,
    category,
    tags,
    content,
    tokenize='unicode61'
);

CREATE TABLE IF NOT EXISTS file_provenance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_id INTEGER,
    target_path TEXT NOT NULL,
    origin_url TEXT,
    referrer TEXT,
    tab_title TEXT,
    mime_type TEXT,
    file_size INTEGER,
    source_app TEXT,
    cmdline TEXT,
    captured_at TEXT NOT NULL,
    FOREIGN KEY(file_id) REFERENCES files(id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_prov_file_id ON file_provenance(file_id);
CREATE INDEX IF NOT EXISTS idx_prov_origin_url ON file_provenance(origin_url);
CREATE INDEX IF NOT EXISTS idx_prov_target_path ON file_provenance(target_path);

CREATE TABLE IF NOT EXISTS archive_members (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    archive_file_id INTEGER NOT NULL,
    member_path TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    crc32 INTEGER,
    matched_file_id INTEGER,
    matched_path TEXT,
    match_status TEXT NOT NULL,
    checked_at TEXT NOT NULL,
    UNIQUE(archive_file_id, member_path),
    FOREIGN KEY(archive_file_id) REFERENCES files(id) ON DELETE CASCADE,
    FOREIGN KEY(matched_file_id) REFERENCES files(id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_archive_members_archive ON archive_members(archive_file_id);
CREATE INDEX IF NOT EXISTS idx_archive_members_matched ON archive_members(matched_file_id);

CREATE TABLE IF NOT EXISTS archive_audit (
    archive_file_id INTEGER PRIMARY KEY,
    classification TEXT NOT NULL,
    extracted_dir TEXT,
    total_members INTEGER NOT NULL,
    matched_members INTEGER NOT NULL,
    modified_members INTEGER NOT NULL,
    missing_members INTEGER NOT NULL,
    checked_at TEXT NOT NULL,
    FOREIGN KEY(archive_file_id) REFERENCES files(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS lifecycle_artifacts (
    file_id INTEGER PRIMARY KEY,
    artifact_kind TEXT NOT NULL,
    ttl_days INTEGER NOT NULL,
    age_days REAL NOT NULL,
    classification TEXT NOT NULL,
    runbook_path TEXT,
    quarantine_path TEXT,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(file_id) REFERENCES files(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS file_embeddings (
    file_id INTEGER PRIMARY KEY,
    model TEXT NOT NULL,
    dims INTEGER NOT NULL,
    size_bytes INTEGER NOT NULL,
    mtime REAL NOT NULL,
    vector_blob BLOB NOT NULL,
    embedded_at TEXT NOT NULL,
    FOREIGN KEY(file_id) REFERENCES files(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS ai_suggestions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_id INTEGER NOT NULL,
    suggestion_type TEXT NOT NULL,
    value TEXT NOT NULL,
    confidence REAL,
    model TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'suggested',
    created_at TEXT NOT NULL,
    UNIQUE(file_id, suggestion_type, value),
    FOREIGN KEY(file_id) REFERENCES files(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_ai_sugg_file ON ai_suggestions(file_id);

CREATE TABLE IF NOT EXISTS file_knn_edges (
    src_file_id INTEGER NOT NULL,
    dst_file_id INTEGER NOT NULL,
    similarity REAL NOT NULL,
    dims INTEGER NOT NULL,
    PRIMARY KEY (src_file_id, dst_file_id),
    FOREIGN KEY(src_file_id) REFERENCES files(id) ON DELETE CASCADE,
    FOREIGN KEY(dst_file_id) REFERENCES files(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_knn_edges_sim ON file_knn_edges(similarity DESC);
CREATE INDEX IF NOT EXISTS idx_knn_edges_dst ON file_knn_edges(dst_file_id);

CREATE TABLE IF NOT EXISTS knn_index_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);


