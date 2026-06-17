"""Pydantic models for the Agent Harness library endpoints."""

from typing import List, Optional

from pydantic import BaseModel


class Library(BaseModel):
    """A named collection with its own catalog of books and shelves."""

    id: int
    name: str
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


class LibraryInput(BaseModel):
    """Create/rename payload for a library."""

    name: str


class Book(BaseModel):
    """A single catalogued book."""

    id: Optional[int] = None
    title: str
    author: Optional[str] = None
    shelf_id: Optional[int] = None
    shelf_index: Optional[int] = None
    last_seen_location: Optional[str] = None
    last_seen_at: Optional[str] = None


class BookInput(BaseModel):
    """A book added to the catalog by hand (no shelf assignment yet)."""

    title: str
    author: Optional[str] = None


class Shelf(BaseModel):
    """A continuous row of books, with its books in left-to-right order."""

    id: int
    label: Optional[str] = None
    location: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    books: List[Book] = []


class DetectedBook(BaseModel):
    """A book as the vision model returned it for a single scan."""

    title: str
    author: Optional[str] = None
    # Normalized [x1, y1, x2, y2] in 0..1 image coordinates.
    box: List[float]
    shelf_id: int
    shelf_index: int


class ScanResult(BaseModel):
    """Outcome of ingesting one image."""

    available: bool = True
    detected_count: int = 0
    shelf_ids: List[int] = []
    items: List[DetectedBook] = []
