"""Agent Harness API — live visual analysis on top of the robot's cameras.

Phase 1 capability: detect text in whatever the live camera feed is currently
showing. The OCR endpoint reads the latest buffered frame from the existing
shared MJPEG stream (see ``backend/api/setup.py``) rather than opening its own
capture, so it never conflicts with the live feed or with recording/teleop.

Future phases (book-title recognition, object detection) extend this router.
"""

import asyncio

from fastapi import APIRouter

from backend.api.setup import get_latest_frame
from backend.services.ocr_service import read_text_from_jpeg

router = APIRouter()


@router.get("/ocr/{camera_index}")
async def ocr_camera(camera_index: int, min_score: float = 0.5):
    """Run OCR on the latest frame of a camera's live feed.

    The camera's MJPEG feed must be open (the Harness UI opens it) so a frame is
    buffered. If it isn't, ``available`` is False and no work is done.
    """
    frame = get_latest_frame(camera_index)
    if frame is None:
        return {
            "camera_index": camera_index,
            "available": False,
            "width": 0,
            "height": 0,
            "items": [],
            "text": "",
        }

    # OCR is CPU-bound — keep it off the event loop.
    items, width, height = await asyncio.to_thread(
        read_text_from_jpeg, frame, min_score
    )
    return {
        "camera_index": camera_index,
        "available": True,
        "width": width,
        "height": height,
        "items": items,
        "text": "\n".join(it["text"] for it in items),
    }
