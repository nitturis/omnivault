"""Linux extended attributes (`user.omnivault.*`) persistence with graceful fallback."""
from __future__ import annotations

import os
from pathlib import Path

XATTR_PREFIX = "user.omnivault."
XATTR_KEYS = (
    "sha256",
    "origin_url",
    "referrer",
    "tab_title",
    "source_app",
    "file_id",
)


def set_xattr_tag(path: Path, key: str, value: str) -> bool:
    """Write a single `user.omnivault.<key>` extended attribute, returning False if unsupported."""
    if not value:
        return False
    attr = key if key.startswith(XATTR_PREFIX) else f"{XATTR_PREFIX}{key}"
    try:
        os.setxattr(path, attr, value.encode("utf-8", errors="ignore"))
        return True
    except (AttributeError, OSError):
        return False


def get_xattr_tag(path: Path, key: str) -> str | None:
    """Read a single `user.omnivault.<key>` extended attribute, or None if missing/unsupported."""
    attr = key if key.startswith(XATTR_PREFIX) else f"{XATTR_PREFIX}{key}"
    try:
        raw = os.getxattr(path, attr)
        return raw.decode("utf-8", errors="replace")
    except (AttributeError, OSError):
        return None


def write_provenance_xattrs(
    path: Path,
    *,
    sha256: str | None = None,
    origin_url: str | None = None,
    referrer: str | None = None,
    tab_title: str | None = None,
    source_app: str | None = None,
    file_id: int | None = None,
) -> dict[str, bool]:
    """Mirror core provenance fields onto Linux xattrs on `path`."""
    mapping = {
        "sha256": sha256 or "",
        "origin_url": origin_url or "",
        "referrer": referrer or "",
        "tab_title": tab_title or "",
        "source_app": source_app or "",
        "file_id": str(file_id) if file_id is not None else "",
    }
    return {k: set_xattr_tag(path, k, v) for k, v in mapping.items() if v}


def read_provenance_xattrs(path: Path) -> dict[str, str]:
    """Read all `user.omnivault.*` attributes present on `path`."""
    result: dict[str, str] = {}
    try:
        attrs = os.listxattr(path)
    except (AttributeError, OSError):
        return result

    for attr in attrs:
        if attr.startswith(XATTR_PREFIX):
            short = attr[len(XATTR_PREFIX):]
            val = get_xattr_tag(path, attr)
            if val is not None:
                result[short] = val
    return result

