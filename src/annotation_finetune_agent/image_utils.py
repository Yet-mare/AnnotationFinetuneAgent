"""Image helpers: base64 encode, crop, in-memory round-trips."""
from __future__ import annotations

import base64
import io
from typing import Sequence, Tuple

from PIL import Image


def load_image(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


def pil_to_base64(img: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def base64_to_pil(b64: str) -> Image.Image:
    raw = base64.b64decode(b64)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def image_path_to_base64(path: str) -> Tuple[str, int, int]:
    """Return (base64_png, width, height)."""
    img = load_image(path)
    return pil_to_base64(img), img.width, img.height


def crop_bbox(img: Image.Image, box: Sequence[float], pad: int = 2) -> Image.Image:
    """Crop ``[x, y, w, h]`` from ``img`` with a small padding, clamped to bounds."""
    x, y, w, h = box
    x1 = max(0, int(x) - pad)
    y1 = max(0, int(y) - pad)
    x2 = min(img.width, int(x + w) + pad)
    y2 = min(img.height, int(y + h) + pad)
    if x2 <= x1 or y2 <= y1:
        # Degenerate box: return a 1x1 pixel to avoid crashes downstream.
        return img.crop((0, 0, 1, 1))
    return img.crop((x1, y1, x2, y2))
