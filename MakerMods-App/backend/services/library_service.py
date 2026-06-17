"""Turn detected book spines into persisted shelves.

This is the deterministic half of the pipeline (the perception half lives in
``library_vision``). Given the model's left-to-right list of spines with
normalized boxes, we:

1. **Segment into runs** — split the spines into continuous runs wherever the
   horizontal gap between adjacent spines exceeds a threshold. The threshold is
   the "any proper separation counts" knob, expressed relative to the typical
   spine width so it scales with how close the camera is.
2. **Match each run to a shelf** — a run is the same physical shelf as an
   existing one if they share enough book titles (Jaccard overlap). Otherwise it
   becomes a new shelf. This keeps a shelf's identity stable across scans even
   as the camera shifts.
3. **Persist** — upsert each book with its shelf and left-to-right
   ``shelf_index``.

The ``segment_runs`` and ``match_shelf`` helpers are pure so they can be
unit-tested without a camera or the model.
"""

from __future__ import annotations

import os
import statistics
from typing import Optional

from backend.models.library import DetectedBook, ScanResult
from backend.services import library_db
from backend.services.library_db import normalize_title
from backend.services.library_local import detect_books_local
from backend.services.library_vision import detect_books_from_jpeg

# Which detector the scan uses. "local" = free, offline RapidOCR matched against
# the library's known titles (no API key). "claude" = Claude vision (can discover
# unknown books, costs per call). Override via the LIBRARY_DETECTION_BACKEND env.
DEFAULT_BACKEND = "local"


def _detect(jpeg_bytes: bytes, library_id: int) -> list[dict]:
    """Run the configured detector, returning [{title, author, box}, ...]."""
    backend = os.environ.get("LIBRARY_DETECTION_BACKEND", DEFAULT_BACKEND).lower()
    if backend == "claude":
        return detect_books_from_jpeg(jpeg_bytes)
    # Local detection matches against books already in this library's catalog.
    known = library_db.get_catalog(library_id)
    return detect_books_local(jpeg_bytes, known)

# Segmentation knobs (the "given distance" that separates shelves), in
# normalized 0..1 image units.
#
# ROW_GAP: a new physical shelf (row) starts when the vertical-center gap to the
# next book exceeds this — i.e. the empty band of a shelf divider. Clusters books
# into rows robustly even when their detected boxes have very different heights
# (which happens with OCR title boxes).
ROW_GAP = 0.13
# Within a row, a new shelf starts when the horizontal gap between adjacent books
# exceeds GAP_FACTOR × the median book width, but never less than MIN_GAP. The
# floor is set so normal spine-to-spine spacing (and OCR position jitter) doesn't
# fragment a continuous row; a genuine empty section still exceeds it.
GAP_FACTOR = 0.6
MIN_GAP = 0.10

# A detected run is considered the same shelf as an existing one when their
# title sets overlap by at least this Jaccard score.
OVERLAP_THRESHOLD = 0.34


def _y_center(box: list[float]) -> float:
    return (box[1] + box[3]) / 2.0


def _cluster_rows(books: list[dict]) -> list[list[dict]]:
    """Group books into rows (physical shelves) by vertical-center gap.

    A photo may show several shelves stacked vertically, separated by an empty
    band. Sorting by vertical center and breaking wherever the gap to the next
    book exceeds ``ROW_GAP`` cleanly separates those bands. Returns rows ordered
    top-to-bottom.
    """
    ordered = sorted(books, key=lambda b: _y_center(b["box"]))
    rows: list[list[dict]] = [[ordered[0]]]
    prev_c = _y_center(ordered[0]["box"])
    for bk in ordered[1:]:
        c = _y_center(bk["box"])
        if c - prev_c > ROW_GAP:
            rows.append([bk])
        else:
            rows[-1].append(bk)
        prev_c = c
    return rows


def _segment_row_by_gap(row: list[dict]) -> list[list[dict]]:
    """Split one row of books into runs wherever the horizontal gap is large."""
    ordered = sorted(row, key=lambda b: b["box"][0])
    widths = [max(0.0, b["box"][2] - b["box"][0]) for b in ordered]
    median_w = statistics.median(widths) if widths else 0.0
    threshold = max(MIN_GAP, GAP_FACTOR * median_w)

    runs: list[list[dict]] = [[ordered[0]]]
    for prev, cur in zip(ordered, ordered[1:]):
        gap = cur["box"][0] - prev["box"][2]  # left edge of cur minus right of prev
        if gap > threshold:
            runs.append([cur])
        else:
            runs[-1].append(cur)
    return runs


def segment_runs(books: list[dict]) -> list[list[dict]]:
    """Split spines into shelves: cluster into rows, then split each row by gap.

    ``books`` are dicts with a normalized ``box`` ``[x1, y1, x2, y2]``. Returns a
    list of runs (shelves) ordered top-to-bottom, each a list of books in
    left-to-right order. A single-row image yields the same result as a plain
    horizontal-gap split.
    """
    if not books:
        return []

    runs: list[list[dict]] = []
    for row in _cluster_rows(books):
        runs.extend(_segment_row_by_gap(row))
    return runs


def match_shelf(
    run_titles: set[str],
    existing: dict[int, set[str]],
    used: set[int],
) -> Optional[int]:
    """Return the existing shelf id that best overlaps the run, or None.

    Scores each unused shelf by Jaccard overlap of normalized titles and returns
    the best if it clears ``OVERLAP_THRESHOLD``. ``used`` prevents two runs in
    the same scan from claiming the same shelf.
    """
    if not run_titles:
        return None

    best_id: Optional[int] = None
    best_score = 0.0
    for shelf_id, titles in existing.items():
        if shelf_id in used or not titles:
            continue
        inter = len(run_titles & titles)
        if inter == 0:
            continue
        union = len(run_titles | titles)
        score = inter / union
        if score > best_score:
            best_score = score
            best_id = shelf_id

    return best_id if best_score >= OVERLAP_THRESHOLD else None


def ingest_frame(
    jpeg_bytes: bytes, library_id: int, location: Optional[str] = None
) -> ScanResult:
    """Detect books in an image and update a library's catalog.

    Returns a ScanResult. All shelf matching and persistence is scoped to
    ``library_id``.
    """
    detected = _detect(jpeg_bytes, library_id)
    runs = segment_runs(detected)

    existing = library_db.list_shelf_titles(library_id)
    used: set[int] = set()

    items: list[DetectedBook] = []
    shelf_ids: list[int] = []

    for run in runs:
        run_titles = {normalize_title(b["title"]) for b in run}
        shelf_id = match_shelf(run_titles, existing, used)
        if shelf_id is None:
            shelf_id = library_db.create_shelf(library_id, location=location)
            existing[shelf_id] = run_titles
        else:
            library_db.touch_shelf(shelf_id, location=location)
        used.add(shelf_id)
        shelf_ids.append(shelf_id)

        for index, book in enumerate(run):
            library_db.upsert_book(
                library_id,
                title=book["title"],
                author=book.get("author"),
                shelf_id=shelf_id,
                shelf_index=index,
                last_seen_location=location,
            )
            items.append(
                DetectedBook(
                    title=book["title"],
                    author=book.get("author"),
                    box=book["box"],
                    shelf_id=shelf_id,
                    shelf_index=index,
                )
            )

    return ScanResult(
        available=True,
        detected_count=len(items),
        shelf_ids=shelf_ids,
        items=items,
    )
