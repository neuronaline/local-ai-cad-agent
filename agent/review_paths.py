"""Path scheme and evidence checks for per-model review artifacts.

Centralises the ``<project>/.cad-agent/reviews/<model_sha256>/`` layout so
callers no longer reconstruct the path inline. Tests, the screenshot tool,
the review tool, the build tool, and the Flask endpoints all delegate
here; a single change to the layout now requires editing one function
instead of grep-and-replace.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from PIL import Image, UnidentifiedImageError


def review_dir(project_dir: Path, model_sha256: str) -> Path:
    """Return the per-model review directory.

    ``model_sha256`` is the content-addressed digest of ``model.scad``. The
    directory is content-addressed too: a different model always lands
    under a different leaf and never overwrites a prior review.
    """
    return project_dir / ".cad-agent" / "reviews" / model_sha256


def is_png(path: Path, expected_sha256: str | None = None) -> bool:
    """Fully decode PNG evidence and verify its manifest hash when available."""
    try:
        raw = path.read_bytes()
        if expected_sha256 and hashlib.sha256(raw).hexdigest() != expected_sha256:
            return False
        with Image.open(path, formats=["PNG"]) as image:
            image.verify()
            return image.format == "PNG" and image.width > 0 and image.height > 0
    except (OSError, UnidentifiedImageError, SyntaxError):
        return False


def view_hash(manifest: dict, view_id: str) -> str | None:
    """Return ``image_sha256`` for ``view_id`` from a review manifest dict."""
    entries = manifest.get("views") if isinstance(manifest, dict) else None
    if not isinstance(entries, list):
        return None
    for entry in entries:
        if isinstance(entry, dict) and entry.get("view_id") == view_id:
            value = entry.get("image_sha256")
            if isinstance(value, str) and len(value) == 64:
                return value
            return None
    return None
