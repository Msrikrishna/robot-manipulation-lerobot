"""On-frame text detection for the Agent Harness.

Uses RapidOCR (ONNXRuntime, CPU) — pip-only and cross-platform (Windows/Mac/
Linux), with no PyTorch or system Tesseract binary, so it runs in near real time
on modest machines. The model is loaded lazily on first use and reused (the
ONNX session is the expensive part to construct).
"""

from __future__ import annotations

import threading
from typing import Any

import cv2
import numpy as np

_ocr: Any = None
_ocr_lock = threading.Lock()


def _get_ocr() -> Any:
    """Lazily construct and cache the RapidOCR engine (thread-safe)."""
    global _ocr
    if _ocr is None:
        with _ocr_lock:
            if _ocr is None:
                from rapidocr_onnxruntime import RapidOCR

                _ocr = RapidOCR()
    return _ocr


def read_text_from_image(img, min_score: float = 0.5) -> list[dict]:
    """Detect text in a decoded BGR image (numpy array).

    Returns a list of {text, score, box} kept at or above ``min_score``, where
    ``box`` is four [x, y] corner points in this image's pixel space. Used both
    by the JPEG entry point below and by the library's local detector (which
    OCRs rotated copies of a shelf photo).
    """
    result, _ = _get_ocr()(img)
    items: list[dict] = []
    for box, text, score in result or []:
        s = float(score) if score is not None else None
        if s is not None and s < min_score:
            continue
        items.append(
            {
                "text": text,
                "score": s,
                "box": [[float(x), float(y)] for x, y in box],
            }
        )
    return items


def read_text_from_jpeg(
    jpeg_bytes: bytes, min_score: float = 0.5
) -> tuple[list[dict], int, int]:
    """Detect text in a JPEG-encoded frame.

    Returns ``(items, width, height)`` where ``items`` is a list of
    {text, score, box} sorted top-to-bottom, keeping only detections at or above
    ``min_score``. ``box`` is four [x, y] corner points in the frame's pixel
    space; ``width``/``height`` are the frame dimensions so callers can map boxes
    onto a scaled display. On a decode failure, returns ``([], 0, 0)``.
    """
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return [], 0, 0

    height, width = img.shape[:2]
    items = read_text_from_image(img, min_score)
    # Order by vertical position so the card reads like the scene (top to bottom).
    items.sort(key=lambda it: min(p[1] for p in it["box"]) if it["box"] else 0.0)
    return items, int(width), int(height)
