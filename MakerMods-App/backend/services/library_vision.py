"""Book-spine detection for the Agent Harness library, via Claude vision.

One Claude (``claude-opus-4-8``) call per image does the whole perception step:
detect every book spine, read its title and author, and return a left-to-right
ordered list with a normalized bounding box per spine. We constrain the reply
with a JSON schema (structured outputs) so the result is always parseable.

Downstream, ``library_service`` turns these boxes into shelves (segment by gap)
and matches them to existing shelves — the deterministic part stays in our code;
only this perception step is delegated to the model.

Requires ``ANTHROPIC_API_KEY`` in the environment. The client is constructed
lazily and cached (cheap, but no need to build it until the first scan).
"""

from __future__ import annotations

import base64
import json
import threading
from typing import Any, Optional

_MODEL = "claude-opus-4-8"

_client: Any = None
_client_lock = threading.Lock()

# Structured-output schema: a flat list of spines with object-form boxes (we
# avoid array-length constraints, which structured outputs don't enforce).
_BOOK_SCHEMA = {
    "type": "object",
    "properties": {
        "books": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "author": {
                        "anyOf": [{"type": "string"}, {"type": "null"}]
                    },
                    "box": {
                        "type": "object",
                        "properties": {
                            "x1": {"type": "number"},
                            "y1": {"type": "number"},
                            "x2": {"type": "number"},
                            "y2": {"type": "number"},
                        },
                        "required": ["x1", "y1", "x2", "y2"],
                        "additionalProperties": False,
                    },
                },
                "required": ["title", "author", "box"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["books"],
    "additionalProperties": False,
}

_PROMPT = (
    "This is a photo of books, most likely standing on a shelf with their "
    "spines facing the camera. Identify EVERY book you can see. For each book "
    "return its title, its author (use null if the author is not legible), and "
    "a bounding box around that book's spine.\n\n"
    "Box coordinates must be NORMALIZED to the image size: x1, y1 is the "
    "top-left corner and x2, y2 the bottom-right corner, each a number from 0.0 "
    "(left/top edge) to 1.0 (right/bottom edge). Order the books left to right "
    "by their position in the image. If you see no books, return an empty list."
)


class MissingApiKeyError(RuntimeError):
    """Raised when no Anthropic credentials are configured."""


def _get_client() -> Any:
    global _client
    if _client is None:
        with _client_lock:
            if _client is None:
                import os

                if not (
                    os.environ.get("ANTHROPIC_API_KEY")
                    or os.environ.get("ANTHROPIC_AUTH_TOKEN")
                ):
                    raise MissingApiKeyError(
                        "ANTHROPIC_API_KEY is not set in the backend environment. "
                        "Set it (e.g. export ANTHROPIC_API_KEY=sk-ant-...) and "
                        "restart the backend to enable book detection."
                    )

                import anthropic

                _client = anthropic.Anthropic()
    return _client


def detect_books_from_jpeg(jpeg_bytes: bytes) -> list[dict]:
    """Detect book spines in a JPEG-encoded image.

    Returns a list of ``{"title", "author", "box"}`` where ``box`` is
    ``[x1, y1, x2, y2]`` in normalized (0..1) image coordinates, ordered
    left-to-right. Raises on API/parse errors (the caller surfaces them).
    """
    b64 = base64.standard_b64encode(jpeg_bytes).decode("utf-8")

    response = _get_client().messages.create(
        model=_MODEL,
        max_tokens=8000,
        output_config={"format": {"type": "json_schema", "schema": _BOOK_SCHEMA}},
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": b64,
                        },
                    },
                    {"type": "text", "text": _PROMPT},
                ],
            }
        ],
    )

    text = next((b.text for b in response.content if b.type == "text"), "")
    data = json.loads(text) if text else {"books": []}

    books: list[dict] = []
    for item in data.get("books", []):
        box = item.get("box") or {}
        title = (item.get("title") or "").strip()
        if not title:
            continue
        author: Optional[str] = item.get("author")
        if author is not None:
            author = author.strip() or None
        books.append(
            {
                "title": title,
                "author": author,
                "box": [
                    float(box.get("x1", 0.0)),
                    float(box.get("y1", 0.0)),
                    float(box.get("x2", 0.0)),
                    float(box.get("y2", 0.0)),
                ],
            }
        )
    return books
