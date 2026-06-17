"""Offline book detection — RapidOCR + match against the library's known titles.

This is the free, no-API-key alternative to ``library_vision`` (Claude). It does
NOT discover unknown books; instead it reads the shelf photo and locates books
the catalog already contains (bulk-imported beforehand), then hands their
positions to the shelf segmenter. This fits the "I already have the list" use
case and runs entirely on CPU.

Spine text is usually printed vertically, so we OCR the image at three
orientations (upright, 90° CW, 90° CCW), map every detected text box back to the
original image's normalized coordinates, and fuzzy-match each known title against
the detected text. A matched book's position comes from the box of the text that
matched it, which is enough to order it left-to-right within its shelf.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Optional

import cv2
import numpy as np

from backend.services.ocr_service import read_text_from_image

# OCR detections below this confidence are ignored.
MIN_OCR_SCORE = 0.4
# A known title is considered "seen" when its similarity to some OCR text (or a
# title token is contained in it) reaches this ratio. Tuned for noisy spine OCR.
MATCH_THRESHOLD = 0.6


def _norm(s: str) -> str:
    """Lowercase, drop punctuation, collapse whitespace (for fuzzy comparison)."""
    s = (s or "").lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _map_corner(kind: str, nx: float, ny: float) -> tuple[float, float]:
    """Map a normalized point from a rotated image back to the original.

    ``kind`` is how the image we OCR'd was produced from the original:
    ``none`` (unrotated), ``cw`` (cv2 ROTATE_90_CLOCKWISE), ``ccw``
    (ROTATE_90_COUNTERCLOCKWISE). Derived from cv2's pixel mapping.
    """
    if kind == "cw":
        return ny, 1.0 - nx
    if kind == "ccw":
        return 1.0 - ny, nx
    return nx, ny


def _ocr_tokens(jpeg_bytes: bytes) -> list[dict]:
    """OCR the image at 3 orientations; return tokens in original-normalized coords.

    Each token: ``{"text", "norm", "box": [x1, y1, x2, y2]}`` with the box in the
    original image's 0..1 coordinates.
    """
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return []

    variants = [
        ("none", img),
        ("cw", cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)),
        ("ccw", cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)),
    ]

    tokens: list[dict] = []
    for kind, vimg in variants:
        vh, vw = vimg.shape[:2]
        for item in read_text_from_image(vimg, MIN_OCR_SCORE):
            text = item["text"]
            norm = _norm(text)
            if not norm:
                continue
            xs, ys = [], []
            for px, py in item["box"]:
                ox, oy = _map_corner(kind, px / vw, py / vh)
                xs.append(ox)
                ys.append(oy)
            tokens.append(
                {
                    "text": text,
                    "norm": norm,
                    "box": [min(xs), min(ys), max(xs), max(ys)],
                }
            )
    return tokens


def _similarity(title_norm: str, token_norm: str) -> float:
    """Fuzzy score between a known title and an OCR token.

    Combines a whole-string ratio with containment (titles often appear as a
    substring of a longer OCR line, or vice-versa), which is robust to extra
    spine text like the publisher or edition.
    """
    if not title_norm or not token_norm:
        return 0.0
    ratio = SequenceMatcher(None, title_norm, token_norm).ratio()
    if title_norm in token_norm or token_norm in title_norm:
        ratio = max(ratio, 0.85)
    return ratio


def detect_books_local(jpeg_bytes: bytes, known_books: list[dict]) -> list[dict]:
    """Locate known catalog books in a shelf photo via OCR.

    ``known_books`` are catalog rows (need ``title`` and optional ``author``).
    Returns matched books as ``{"title", "author", "box"}`` (box normalized
    ``[x1, y1, x2, y2]``), ready for ``segment_runs``. A title not found in the
    OCR text is simply omitted.
    """
    tokens = _ocr_tokens(jpeg_bytes)
    if not tokens:
        return []

    matched: list[dict] = []
    used_tokens: set[int] = set()
    for book in known_books:
        title_norm = _norm(book["title"])
        if not title_norm:
            continue
        best_i: Optional[int] = None
        best_score = 0.0
        for i, tok in enumerate(tokens):
            if i in used_tokens:
                continue
            score = _similarity(title_norm, tok["norm"])
            if score > best_score:
                best_score = score
                best_i = i
        if best_i is not None and best_score >= MATCH_THRESHOLD:
            used_tokens.add(best_i)
            matched.append(
                {
                    "title": book["title"],
                    "author": book.get("author"),
                    "box": tokens[best_i]["box"],
                }
            )
    return matched
