"""Bounded storage for build results: recent ones as folders, older ones zipped.

A build is everything stored for one model digest. Model source and revision
history are never touched, so a deleted build only costs a new compilation.
"""

import os
import re
import shutil
import tempfile
import zipfile
from pathlib import Path

KEEP_PLAIN = 10
KEEP_ARCHIVED = 10
_DIGEST = re.compile(r"[0-9a-f]{64}")


def _paths(root: Path, digest: str) -> list[Path]:
    return [
        root / "cache" / digest,
        root / "reviews" / digest,
        root / "archive" / f"{digest}.zip",
    ]


def _delete(root: Path, digest: str) -> None:
    *folders, archive = _paths(root, digest)
    for folder in folders:
        shutil.rmtree(folder, ignore_errors=True)
    archive.unlink(missing_ok=True)


def _archive(root: Path, digest: str, last_use: float) -> None:
    *folders, archive = _paths(root, digest)
    archive.parent.mkdir(exist_ok=True)
    temporary = archive.with_suffix(".tmp")
    try:
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as target:
            for folder in folders:
                for file in sorted(folder.rglob("*")):
                    if file.is_file():
                        target.write(file, file.relative_to(root))
        with zipfile.ZipFile(temporary) as check:
            if check.testzip() is not None:
                raise OSError(f"Build archive {digest[:8]} is damaged.")
        os.utime(temporary, (last_use, last_use))
        os.replace(temporary, archive)
    finally:
        temporary.unlink(missing_ok=True)
    for folder in folders:
        shutil.rmtree(folder, ignore_errors=True)


def has_build(project_dir: Path, digest: str) -> bool:
    """Return True when a compiled result is stored for this model, plain or zipped."""
    cache, _, archive = _paths(project_dir / ".cad-agent", digest)
    return (cache / "preview.stl").is_file() or archive.is_file()


def open_build(project_dir: Path, digest: str) -> None:
    """Mark a build as used and unpack it when it was archived."""
    root = project_dir / ".cad-agent"
    cache, reviews, archive = _paths(root, digest)
    if not cache.is_dir() and archive.is_file():
        with tempfile.TemporaryDirectory(dir=root, prefix=".unpack-") as temporary:
            try:
                with zipfile.ZipFile(archive) as source:
                    source.extractall(temporary)
            except Exception:  # noqa: BLE001 - whatever is wrong with it, a rebuild fixes it
                archive.unlink(missing_ok=True)
                return
            for part, folder in (("reviews", reviews), ("cache", cache)):
                unpacked = Path(temporary) / part / digest
                if unpacked.is_dir():
                    shutil.rmtree(folder, ignore_errors=True)
                    folder.parent.mkdir(exist_ok=True)
                    os.replace(unpacked, folder)
        archive.unlink(missing_ok=True)
    if cache.is_dir():
        os.utime(cache)


def prune_builds(project_dir: Path, *, protected: set[str], referenced: set[str]) -> None:
    """Keep 10 builds as folders and 10 as archives. Delete the rest and builds without a revision."""
    root = project_dir / ".cad-agent"
    last_use: dict[str, float] = {}
    for path in [*root.glob("cache/*"), *root.glob("reviews/*"), *root.glob("archive/*.zip")]:
        digest = path.name.removesuffix(".zip")
        if _DIGEST.fullmatch(digest):
            last_use[digest] = max(last_use.get(digest, 0.0), path.stat().st_mtime)
    order = sorted(last_use, key=lambda digest: (digest in protected, last_use[digest]), reverse=True)
    kept = 0
    for digest in order:
        if digest not in protected and (digest not in referenced or kept >= KEEP_PLAIN + KEEP_ARCHIVED):
            _delete(root, digest)
            continue
        if kept >= KEEP_PLAIN and any(folder.is_dir() for folder in _paths(root, digest)[:2]):
            _archive(root, digest, last_use[digest])
        kept += 1
