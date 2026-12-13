"""Extension-based file classification with config override support."""
from __future__ import annotations

from pathlib import Path

CATEGORY_BY_EXT: dict[str, set[str]] = {
    "Documents": {".pdf", ".doc", ".docx", ".odt", ".rtf", ".txt", ".md", ".epub", ".eml", ".msg", ".mbox"},
    "Spreadsheets": {".csv", ".xls", ".xlsx", ".ods", ".tsv", ".twb", ".twbx", ".pbix"},
    "Presentations": {".ppt", ".pptx", ".odp", ".key"},
    "Diagrams": {".drawio", ".eddx", ".xmind", ".vsdx", ".excalidraw"},
    "Datasets": {".parquet", ".feather", ".arrow", ".orc", ".avro", ".h5", ".hdf5", ".pkl", ".pickle", ".joblib"},
    "Models": {".onnx", ".safetensors", ".gguf", ".pt", ".pth", ".ckpt", ".tflite"},
    "Images": {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tif", ".tiff", ".svg", ".heic", ".avif", ".xcf", ".psd", ".ico"},
    "Videos": {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v"},
    "Audio": {".mp3", ".wav", ".flac", ".aac", ".m4a", ".ogg"},
    "Archives": {".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".rar", ".iso"},
    "Installers": {".deb", ".rpm", ".appimage", ".whl", ".msi", ".exe", ".run"},
    "Development": {
        ".py", ".ipynb", ".js", ".ts", ".html", ".css", ".java", ".c", ".cpp", ".h",
        ".hpp", ".go", ".rs", ".php", ".rb", ".sh", ".sql", ".json", ".yaml", ".yml",
        ".xml", ".toml", ".ini", ".cfg", ".geojson", ".kml", ".kmz",
    },
    "Databases": {".db", ".sqlite", ".sqlite3"},
    "Fonts": {".ttf", ".otf", ".woff", ".woff2"},
}


def category_for(path: Path, config: dict | None = None) -> str:
    """Resolve PARA resource category from file extension and optional config overrides."""
    ext = path.suffix.lower()
    if config:
        for category, extensions in config.get("category_extensions", {}).items():
            if ext in {e.lower() for e in extensions}:
                return category
    for category, extensions in CATEGORY_BY_EXT.items():
        if ext in extensions:
            return category
    return "Unclassified"


def suggest_para_category_ai(
    path: Path,
    text_preview: str = "",
    *,
    model: str = "llama3.2",
    host: str = "http://127.0.0.1:11434",
) -> dict | None:
    """Optionally ask local Ollama for an advisory PARA bucket + tags; returns None if offline."""
    from omnivault.core.semantic import OllamaUnavailableError, generate_json

    prompt = (
        "Suggest PARA placement and 2-4 topic tags as JSON: "
        '{"suggested_para": "01_Projects|02_Areas|03_Resources|04_Archives", "tags": ["tag1"]}\n'
        f"File: {path.name}\n"
        f"Preview: {text_preview[:1200]}"
    )
    try:
        data = generate_json(prompt, model=model, host=host, timeout=15.0)
    except OllamaUnavailableError:
        return None
    return {
        "suggested_para": data.get("suggested_para"),
        "tags": data.get("tags", []),
        "is_suggestion": True,
    }

