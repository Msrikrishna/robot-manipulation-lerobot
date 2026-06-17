"""Agent Harness *library* API — catalog books seen by the robot's cameras.

A **library** is a named collection with its own catalog and shelves; every
catalog/scan/book operation is scoped to a ``library_id``. A scan takes one image
(a screenshot captured in the Harness, or the latest buffered camera frame), runs
Claude vision to detect every book spine, segments the spines into shelves by
gap, matches each run to an existing shelf in that library by title overlap, and
persists the ordering. State lives in a local SQLite catalog.
"""

import asyncio
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile

from backend.api.setup import get_latest_frame
from backend.models.library import (
    Book,
    BookInput,
    Library,
    LibraryInput,
    ScanResult,
    Shelf,
)
from backend.services import library_db, library_service
from backend.services.library_vision import MissingApiKeyError

router = APIRouter()


# ---------------------------------------------------------------------------
# Libraries
# ---------------------------------------------------------------------------


@router.get("/libraries", response_model=list[Library])
async def list_libraries():
    """Return all libraries."""
    return await asyncio.to_thread(library_db.list_libraries)


@router.post("/libraries", response_model=Library)
async def create_library(payload: LibraryInput):
    """Create a library (or return the existing one with that name)."""
    name = payload.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Library name is required")
    return await asyncio.to_thread(library_db.create_library, name)


@router.patch("/libraries/{library_id}", response_model=Library)
async def rename_library(library_id: int, payload: LibraryInput):
    """Rename a library."""
    name = payload.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Library name is required")
    row = await asyncio.to_thread(library_db.rename_library, library_id, name)
    if row is None:
        raise HTTPException(status_code=404, detail="Library not found")
    return row


@router.delete("/libraries/{library_id}")
async def delete_library(library_id: int):
    """Delete a library and all of its books and shelves."""
    await asyncio.to_thread(library_db.delete_library, library_id)
    return {"message": "Library deleted"}


# ---------------------------------------------------------------------------
# Scanning
# ---------------------------------------------------------------------------


async def _ingest(jpeg_bytes: bytes, library_id: int, location: Optional[str]):
    """Run ingest off the event loop, turning failures into clear HTTP errors."""
    try:
        # Vision + SQLite are blocking — keep them off the event loop.
        return await asyncio.to_thread(
            library_service.ingest_frame, jpeg_bytes, library_id, location
        )
    except MissingApiKeyError as e:
        # Config problem, not a bad request — surface the fix to the UI.
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=502, detail=f"Book detection failed: {e}"
        )


@router.post("/scan", response_model=ScanResult)
async def scan_image(
    file: UploadFile = File(...),
    library_id: int = Form(...),
    location: Optional[str] = Form(None),
):
    """Ingest an uploaded screenshot (the primary path from the Harness UI)."""
    jpeg_bytes = await file.read()
    if not jpeg_bytes:
        return ScanResult(available=False)
    return await _ingest(jpeg_bytes, library_id, location)


@router.post("/scan/{camera_index}", response_model=ScanResult)
async def scan_camera(
    camera_index: int,
    library_id: int = Query(...),
    location: Optional[str] = None,
):
    """Ingest the latest buffered frame of a camera's live feed.

    The camera's MJPEG feed must be open (the Harness opens it) so a frame is
    buffered; otherwise ``available`` is False and nothing is done.
    """
    frame = get_latest_frame(camera_index)
    if frame is None:
        return ScanResult(available=False)
    return await _ingest(frame, library_id, location)


# ---------------------------------------------------------------------------
# Catalog / books
# ---------------------------------------------------------------------------


@router.get("/catalog", response_model=list[Book])
async def get_catalog(library_id: int = Query(...)):
    """Return every catalogued book in a library."""
    return await asyncio.to_thread(library_db.get_catalog, library_id)


@router.get("/shelves", response_model=list[Shelf])
async def get_shelves(library_id: int = Query(...)):
    """Return a library's shelves, each with its books in left-to-right order."""
    return await asyncio.to_thread(library_db.get_shelves_with_books, library_id)


@router.post("/books", response_model=list[Book])
async def add_books(books: list[BookInput], library_id: int = Query(...)):
    """Add books to a library by hand (title + optional author, no shelf).

    Returns the updated catalog. Blank titles are ignored; a book that already
    exists keeps its current shelf placement.
    """

    def _add() -> list:
        for b in books:
            title = (b.title or "").strip()
            if not title:
                continue
            author = (b.author or "").strip() or None
            library_db.add_book(library_id, title, author)
        return library_db.get_catalog(library_id)

    return await asyncio.to_thread(_add)


@router.patch("/books/{book_id}", response_model=Book)
async def update_book(book_id: int, payload: BookInput):
    """Edit a single book's title/author."""
    title = (payload.title or "").strip()
    if not title:
        raise HTTPException(status_code=400, detail="Title is required")
    author = (payload.author or "").strip() or None
    row = await asyncio.to_thread(library_db.update_book, book_id, title, author)
    if row is None:
        raise HTTPException(status_code=404, detail="Book not found")
    return row


@router.delete("/books/{book_id}")
async def delete_book(book_id: int):
    """Remove a single book from the catalog."""
    await asyncio.to_thread(library_db.delete_book, book_id)
    return {"message": "Book deleted"}


@router.delete("/catalog")
async def clear_catalog(library_id: int = Query(...)):
    """Wipe a library's catalog (dev/reset helper)."""
    await asyncio.to_thread(library_db.clear_all, library_id)
    return {"message": "Catalog cleared"}
