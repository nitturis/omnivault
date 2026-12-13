"""Chrome/Firefox Native Messaging JSON stdio host for OmniVault."""
from __future__ import annotations

import json
import sqlite3
import struct
import sys
from pathlib import Path
from typing import BinaryIO

from omnivault import __version__
from omnivault.config import APP_DIR
from omnivault.core.provenance import capture_provenance
from omnivault.db.repository import check_preflight_duplicate, connect_db

HOST_NAME = "com.omnivault.bridge"
MAX_MESSAGE_BYTES = 1024 * 1024


def read_native_message(stream: BinaryIO) -> dict | None:
    """Read one 4-byte length-prefixed JSON message from a binary stream."""
    raw_len = stream.read(4)
    if not raw_len:
        return None
    if len(raw_len) < 4:
        raise EOFError("Truncated Native Messaging length prefix")
    (msg_len,) = struct.unpack("=I", raw_len)
    if msg_len > MAX_MESSAGE_BYTES:
        raise ValueError(f"Native Messaging payload too large: {msg_len}")
    raw_body = stream.read(msg_len)
    if len(raw_body) < msg_len:
        raise EOFError("Truncated Native Messaging payload")
    return json.loads(raw_body.decode("utf-8"))


def write_native_message(stream: BinaryIO, payload: dict) -> None:
    """Write one 4-byte length-prefixed JSON message to a binary stream."""
    encoded = json.dumps(payload).encode("utf-8")
    stream.write(struct.pack("=I", len(encoded)))
    stream.write(encoded)
    stream.flush()


def handle_message(msg: dict, conn: sqlite3.Connection) -> dict:
    """Dispatch a single Native Messaging request from the browser extension."""
    action = msg.get("action", "")
    if action == "ping":
        return {"ok": True, "version": __version__, "host": HOST_NAME}

    if action == "preflight_check":
        url = msg.get("finalUrl") or msg.get("url")
        return check_preflight_duplicate(
            conn,
            origin_url=url,
            filename=msg.get("filename"),
            file_size=msg.get("fileSize"),
        )

    if action == "record_download":
        raw_path = msg.get("path")
        if not raw_path:
            return {"ok": False, "error": "path is required"}
        target = Path(str(raw_path)).expanduser()
        res = capture_provenance(
            conn,
            target,
            origin_url=msg.get("finalUrl") or msg.get("url"),
            referrer=msg.get("referrer"),
            tab_title=msg.get("tabTitle"),
            mime_type=msg.get("mime"),
            file_size=msg.get("fileSize"),
            source_app=msg.get("sourceApp", "browser"),
            write_xattr=True,
        )
        return {"ok": True, **res}

    return {"ok": False, "error": f"Unknown action: {action!r}"}


def serve_stdio(
    db_path: Path | None = None,
    *,
    stdin: BinaryIO | None = None,
    stdout: BinaryIO | None = None,
) -> int:
    """Run the Native Messaging JSON stdio loop until stdin reaches EOF."""
    target_db = db_path or (APP_DIR / "omnivault.db")
    in_stream = stdin or sys.stdin.buffer
    out_stream = stdout or sys.stdout.buffer

    conn = connect_db(target_db)
    try:
        while True:
            msg = read_native_message(in_stream)
            if msg is None:
                break
            try:
                reply = handle_message(msg, conn)
            except Exception as exc:
                reply = {"ok": False, "error": repr(exc)}
            write_native_message(out_stream, reply)
    finally:
        conn.close()
    return 0

