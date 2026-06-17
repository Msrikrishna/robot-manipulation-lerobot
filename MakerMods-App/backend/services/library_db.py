"""SQLite persistence for the Agent Harness *libraries*.

A **library** is a named collection — its own catalog of books and shelves. Each
book carries a title, optional author, the shelf it belongs to, and its
left-to-right ``shelf_index`` within that shelf. A shelf is one continuous run of
books (see ``library_service`` for how runs are detected and matched). Both books
and shelves are scoped to a library, so book uniqueness and shelf matching never
cross library boundaries.

Storage is a single local SQLite file (stdlib ``sqlite3``) — no server to run,
which fits this single-user desktop app. All access goes through a module-level
lock because the FastAPI handlers touch the DB from worker threads
(``asyncio.to_thread``) and SQLite connections are not safe to share across
threads otherwise. Each call opens a short-lived connection.
"""

from __future__ import annotations

import re
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

# The DB lives under MakerMods-App/data/ (this file is backend/services/...).
_APP_ROOT = Path(__file__).resolve().parents[2]
_DB_PATH = _APP_ROOT / "data" / "library.db"

_lock = threading.Lock()


def _now() -> str:
    """UTC timestamp in ISO-8601 (what we store in *_at columns)."""
    return datetime.now(timezone.utc).isoformat()


def normalize_title(title: str) -> str:
    """Collapse a title to a stable key for upserts and overlap matching.

    Lowercased, punctuation stripped, whitespace collapsed — so "The Hobbit",
    "the hobbit!" and "The  Hobbit" all map to the same key.
    """
    t = (title or "").lower()
    t = re.sub(r"[^\w\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


@contextmanager
def _session() -> Iterator[sqlite3.Connection]:
    """Open a connection, commit on success, and always close it.

    Note: ``with sqlite3.connect(...) as conn`` only manages the *transaction* —
    it does not close the connection — so we close explicitly here to avoid
    leaking file handles (which also keeps the DB file unlocked on Windows).
    """
    _DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(_DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def _ensure_column(conn: sqlite3.Connection, table: str, col: str, decl: str) -> None:
    """Add a column to an existing table if it isn't there yet (migration)."""
    cols = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
    if col not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")


def init_db() -> None:
    """Create/upgrade tables. Idempotent; safe to call on every startup.

    Handles the migration from the original single-library schema: adds the
    ``libraries`` table and a ``library_id`` to ``shelves``/``books``, re-keys
    book uniqueness per library, and backfills any orphaned rows into a default
    library.
    """
    with _lock, _session() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS libraries (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                name       TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS shelves (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                library_id INTEGER,
                label      TEXT,
                location   TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS books (
                id                 INTEGER PRIMARY KEY AUTOINCREMENT,
                library_id         INTEGER,
                title              TEXT NOT NULL,
                author             TEXT,
                norm_title         TEXT NOT NULL,
                shelf_id           INTEGER REFERENCES shelves(id) ON DELETE SET NULL,
                shelf_index        INTEGER,
                last_seen_location TEXT,
                last_seen_at       TEXT,
                created_at         TEXT NOT NULL
            );
            """
        )

        # Migrate pre-existing tables that predate the library_id column.
        _ensure_column(conn, "shelves", "library_id", "INTEGER")
        _ensure_column(conn, "books", "library_id", "INTEGER")

        # Book uniqueness is per-library (the old index dropped library_id).
        conn.executescript(
            """
            DROP INDEX IF EXISTS idx_books_key;
            CREATE UNIQUE INDEX IF NOT EXISTS idx_books_key
                ON books (library_id, norm_title, IFNULL(author, ''));
            CREATE INDEX IF NOT EXISTS idx_books_shelf   ON books (shelf_id);
            CREATE INDEX IF NOT EXISTS idx_books_library ON books (library_id);
            CREATE INDEX IF NOT EXISTS idx_shelves_library ON shelves (library_id);
            """
        )

        # Backfill rows left over from the single-library schema.
        orphan = conn.execute(
            "SELECT (SELECT COUNT(*) FROM books WHERE library_id IS NULL) "
            "     + (SELECT COUNT(*) FROM shelves WHERE library_id IS NULL)"
        ).fetchone()[0]
        if orphan:
            ts = _now()
            row = conn.execute(
                "SELECT id FROM libraries WHERE name = ?", ("My Library",)
            ).fetchone()
            if row:
                default_id = int(row["id"])
            else:
                default_id = int(
                    conn.execute(
                        "INSERT INTO libraries (name, created_at, updated_at) "
                        "VALUES (?, ?, ?)",
                        ("My Library", ts, ts),
                    ).lastrowid
                )
            conn.execute(
                "UPDATE books SET library_id = ? WHERE library_id IS NULL",
                (default_id,),
            )
            conn.execute(
                "UPDATE shelves SET library_id = ? WHERE library_id IS NULL",
                (default_id,),
            )


# ---------------------------------------------------------------------------
# Libraries
# ---------------------------------------------------------------------------


def list_libraries() -> list[dict[str, Any]]:
    """Return all libraries (name-ordered)."""
    with _lock, _session() as conn:
        rows = conn.execute(
            "SELECT * FROM libraries ORDER BY name COLLATE NOCASE"
        ).fetchall()
    return [dict(r) for r in rows]


def create_library(name: str) -> dict[str, Any]:
    """Create a library by name (or return the existing one with that name)."""
    ts = _now()
    with _lock, _session() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO libraries (name, created_at, updated_at) "
            "VALUES (?, ?, ?)",
            (name, ts, ts),
        )
        row = conn.execute(
            "SELECT * FROM libraries WHERE name = ?", (name,)
        ).fetchone()
    return dict(row)


def rename_library(library_id: int, name: str) -> Optional[dict[str, Any]]:
    """Rename a library; returns the updated row, or None if it doesn't exist."""
    with _lock, _session() as conn:
        conn.execute(
            "UPDATE libraries SET name = ?, updated_at = ? WHERE id = ?",
            (name, _now(), library_id),
        )
        row = conn.execute(
            "SELECT * FROM libraries WHERE id = ?", (library_id,)
        ).fetchone()
    return dict(row) if row else None


def delete_library(library_id: int) -> None:
    """Delete a library and all of its books and shelves."""
    with _lock, _session() as conn:
        conn.execute("DELETE FROM books WHERE library_id = ?", (library_id,))
        conn.execute("DELETE FROM shelves WHERE library_id = ?", (library_id,))
        conn.execute("DELETE FROM libraries WHERE id = ?", (library_id,))


# ---------------------------------------------------------------------------
# Shelves
# ---------------------------------------------------------------------------


def create_shelf(
    library_id: int, location: Optional[str] = None, label: Optional[str] = None
) -> int:
    """Insert a new shelf in a library, returning its id."""
    ts = _now()
    with _lock, _session() as conn:
        cur = conn.execute(
            "INSERT INTO shelves (library_id, label, location, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (library_id, label, location, ts, ts),
        )
        return int(cur.lastrowid)


def touch_shelf(shelf_id: int, location: Optional[str] = None) -> None:
    """Bump a shelf's updated_at (and location if given) after a fresh scan."""
    with _lock, _session() as conn:
        if location is not None:
            conn.execute(
                "UPDATE shelves SET updated_at = ?, location = ? WHERE id = ?",
                (_now(), location, shelf_id),
            )
        else:
            conn.execute(
                "UPDATE shelves SET updated_at = ? WHERE id = ?",
                (_now(), shelf_id),
            )


def list_shelf_titles(library_id: int) -> dict[int, set[str]]:
    """Return {shelf_id: {norm_title, ...}} for shelves in one library.

    Used by the overlap matcher to map a freshly-detected run to an existing
    shelf by how many book titles they share — scoped to the active library.
    """
    out: dict[int, set[str]] = {}
    with _lock, _session() as conn:
        rows = conn.execute(
            "SELECT shelf_id, norm_title FROM books "
            "WHERE shelf_id IS NOT NULL AND library_id = ?",
            (library_id,),
        ).fetchall()
    for row in rows:
        out.setdefault(int(row["shelf_id"]), set()).add(row["norm_title"])
    return out


# ---------------------------------------------------------------------------
# Books
# ---------------------------------------------------------------------------


def upsert_book(
    library_id: int,
    title: str,
    author: Optional[str],
    shelf_id: int,
    shelf_index: int,
    last_seen_location: Optional[str],
) -> None:
    """Insert or update a book keyed by (library_id, norm_title, author).

    On a repeat sighting we refresh shelf placement, ordering, and the
    last-seen fields rather than creating a duplicate row.
    """
    norm = normalize_title(title)
    ts = _now()
    with _lock, _session() as conn:
        conn.execute(
            """
            INSERT INTO books (
                library_id, title, author, norm_title, shelf_id, shelf_index,
                last_seen_location, last_seen_at, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (library_id, norm_title, IFNULL(author, '')) DO UPDATE SET
                title              = excluded.title,
                shelf_id           = excluded.shelf_id,
                shelf_index        = excluded.shelf_index,
                last_seen_location = excluded.last_seen_location,
                last_seen_at       = excluded.last_seen_at
            """,
            (library_id, title, author, norm, shelf_id, shelf_index,
             last_seen_location, ts, ts),
        )


def add_book(library_id: int, title: str, author: Optional[str] = None) -> None:
    """Add a book to a library's catalog by hand, with no shelf assignment.

    Keyed by (library_id, norm_title, author) like ``upsert_book``, but on
    conflict it only refreshes the display title — it deliberately does NOT touch
    an existing book's shelf placement, so manually adding a title that's already
    shelved won't wipe its shelf/ordering.
    """
    norm = normalize_title(title)
    ts = _now()
    with _lock, _session() as conn:
        conn.execute(
            """
            INSERT INTO books (
                library_id, title, author, norm_title, shelf_id, shelf_index,
                last_seen_location, last_seen_at, created_at
            ) VALUES (?, ?, ?, ?, NULL, NULL, NULL, NULL, ?)
            ON CONFLICT (library_id, norm_title, IFNULL(author, '')) DO UPDATE SET
                title = excluded.title
            """,
            (library_id, title, author, norm, ts),
        )


def update_book(book_id: int, title: str, author: Optional[str]) -> Optional[dict[str, Any]]:
    """Edit a book's title/author in place; returns the updated row or None."""
    with _lock, _session() as conn:
        conn.execute(
            "UPDATE books SET title = ?, author = ?, norm_title = ? WHERE id = ?",
            (title, author, normalize_title(title), book_id),
        )
        row = conn.execute("SELECT * FROM books WHERE id = ?", (book_id,)).fetchone()
    return dict(row) if row else None


def delete_book(book_id: int) -> None:
    """Remove a single book from the catalog."""
    with _lock, _session() as conn:
        conn.execute("DELETE FROM books WHERE id = ?", (book_id,))


def get_catalog(library_id: int) -> list[dict[str, Any]]:
    """Return every book in a library, ordered by shelf then position."""
    with _lock, _session() as conn:
        rows = conn.execute(
            "SELECT * FROM books WHERE library_id = ? "
            "ORDER BY (shelf_id IS NULL), shelf_id, shelf_index, title",
            (library_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_shelves_with_books(library_id: int) -> list[dict[str, Any]]:
    """Return a library's shelves, each with its books ordered by shelf_index."""
    with _lock, _session() as conn:
        shelves = conn.execute(
            "SELECT * FROM shelves WHERE library_id = ? ORDER BY id",
            (library_id,),
        ).fetchall()
        books = conn.execute(
            "SELECT * FROM books WHERE library_id = ? AND shelf_id IS NOT NULL "
            "ORDER BY shelf_id, shelf_index, title",
            (library_id,),
        ).fetchall()

    by_shelf: dict[int, list[dict[str, Any]]] = {}
    for b in books:
        by_shelf.setdefault(int(b["shelf_id"]), []).append(dict(b))

    return [
        {**dict(s), "books": by_shelf.get(int(s["id"]), [])}
        for s in shelves
    ]


def clear_all(library_id: int) -> None:
    """Wipe a library's books and shelves (dev/reset helper)."""
    with _lock, _session() as conn:
        conn.execute("DELETE FROM books WHERE library_id = ?", (library_id,))
        conn.execute("DELETE FROM shelves WHERE library_id = ?", (library_id,))
