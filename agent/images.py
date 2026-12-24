"""Safe normalization of user-provided visual references."""
from __future__ import annotations

import base64
import io
from pathlib import Path
from uuid import uuid4

from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.datastructures import FileStorage

ALLOWED_MIME_TYPES = {"image/png", "image/jpeg", "image/webp"}
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_DIMENSION = 1600
# Hard ceiling on decoded pixels, against decompression bombs: a small file can
# decode to gigabytes. 50 MP lets phone photos through. Images are processed one
# after the other, so the peak is one image (about 250 MB at 48 MP), not five.
MAX_IMAGE_PIXELS = 50_000_000
# Reject image bombs at decode time across the process.
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


def store_images(files: list[FileStorage], project_dir: Path) -> list[Path]:
    if len(files) > 5:
        raise ValueError("Upload at most five reference images per message.")
    stored: list[Path] = []
    try:
        (project_dir / "inputs").mkdir(exist_ok=True)
        for upload in files:
            if not upload.filename:
                continue
            if upload.mimetype not in ALLOWED_MIME_TYPES:
                raise ValueError("Only PNG, JPEG, and WebP images are accepted.")
            raw = upload.read(MAX_IMAGE_BYTES + 1)
            if len(raw) > MAX_IMAGE_BYTES:
                raise ValueError("Each image must be 10 MB or smaller.")
            try:
                image = Image.open(io.BytesIO(raw), formats=["PNG", "JPEG", "WEBP"])
                # The header is parsed but pixels are not decoded yet:
                # reject any image whose declared dimensions would blow
                # past the per-image pixel cap before we even call
                # ``load()``. ``DecompressionBombError`` raised inside
                # ``load()`` covers the rarer case where header
                # dimensions undersell the actual decoded size.
                if image.width * image.height > MAX_IMAGE_PIXELS:
                    raise ValueError(
                        f"Image dimensions exceed {MAX_IMAGE_PIXELS // 1_000_000} megapixels."
                    )
                source_format = image.format  # lost by the transpose below
                # JPEG only (no-op for PNG/WebP): decode at a reduced size.
                image.draft(None, (MAX_IMAGE_DIMENSION, MAX_IMAGE_DIMENSION))
                image.load()
                image = _upright(image)
                # Real downsize — works for every supported format and
                # shrinks in place to fit inside the
                # ``MAX_IMAGE_DIMENSION`` square before we hand the
                # buffer to the encoder.
                image.thumbnail((MAX_IMAGE_DIMENSION, MAX_IMAGE_DIMENSION))
            except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as error:
                raise ValueError(f"Invalid image: {upload.filename}") from error
            # Preserve JPEG when the user uploaded JPEG, PNG only when
            # the source is PNG. ``Pillow`` already detected the format
            # from the file header; ``source_format`` reflects that.
            # ``LA``/``RGBA`` are flattened to RGB for JPEG output.
            output_format = (source_format or "PNG").upper()
            if output_format == "JPEG" and image.mode not in {"RGB", "L"}:
                image = image.convert("RGB")
            target = project_dir / "inputs" / f"{uuid4().hex}.{output_format.lower()}"
            save_kwargs: dict[str, object] = {}
            if output_format == "PNG":
                save_kwargs["optimize"] = True
            elif output_format == "JPEG":
                # Web-quality JPEG: 5 reference photos at 1600px stay
                # comfortably under the 20 MB payload ceiling that the
                # OpenAI / OpenRouter endpoints enforce, while still
                # preserving enough fidelity for the model to see the
                # relevant geometry / colour cues.
                save_kwargs["quality"] = 82
                save_kwargs["optimize"] = True
            elif output_format == "WEBP":
                save_kwargs["quality"] = 82
                save_kwargs["method"] = 6
            image.save(target, format=output_format, **save_kwargs)
            stored.append(target)
    except Exception:
        for path in stored:
            path.unlink(missing_ok=True)
        raise
    return stored


def _upright(image: Image.Image) -> Image.Image:
    """Turn the pixels as EXIF says: phone cameras store them sideways, and
    EXIF is not kept when saving. A photo with damaged EXIF stays as it is."""
    try:
        return ImageOps.exif_transpose(image)
    except Exception:  # noqa: BLE001 - Pillow raises many types for broken EXIF
        return image


def as_chat_image(path: Path) -> dict[str, object]:
    """Encode an image as an OpenAI-compatible ``image_url`` chat content part.

    Both OpenRouter and OpenAI Chat Completions accept the same
    ``{"type": "image_url", "image_url": {"url": "data:image/png;base64,...", "detail": "high"}}``
    shape, so a single helper serves both providers. The MIME type in the
    data URL is derived from the on-disk file extension so JPEG /
    WebP inputs round-trip without a wasteful PNG re-encode.
    """
    suffix = path.suffix.lower()
    mime_type = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }.get(suffix, "image/png")
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return {
        "type": "image_url",
        "image_url": {
            "url": f"data:{mime_type};base64,{encoded}",
            "detail": "high",
        },
    }
