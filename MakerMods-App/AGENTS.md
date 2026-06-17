# MakerMods-App — Agent Notes

Web UI for LeRobot SO101 robot arms. Backend: FastAPI (`backend/`, port 8000). Frontend: Next.js 16 / React 19 / Tailwind v4 (`frontend/`, port 3000). The frontend proxies `/api/*` and `/ws/*` to the backend.

---

## Running the backend (dev) — avoid stale processes

The backend is launched from the repo's `.venv` (which has all deps, incl. the
Agent Harness OCR stack). From `MakerMods-App/`:

```bash
# Windows (this repo lives under Documents/OneDrive — see polling note below)
WATCHFILES_FORCE_POLLING=true ../.venv/Scripts/python.exe -m backend.main
# Mac/Linux
# ../.venv/bin/python -m backend.main
```

**`run_server()` runs uvicorn with `reload=True` (watching `backend/` only).** So
after editing backend code, uvicorn auto-reloads and you do **not** need to
restart manually.

- **Windows/OneDrive reload caveat — set `WATCHFILES_FORCE_POLLING=true`.** This
  project lives under `C:\Users\...\Documents\...`, which is OneDrive-backed.
  WatchFiles' native filesystem events do **not** fire there, so reload silently
  never triggers (the reloader runs but is blind — you'll keep serving old code
  after an edit). Forcing polling mode makes reload reliable. Symptom if you
  forget: backend edits don't take effect until a manual restart. Two consequences worth remembering:

- **A code change that adds/changes a route only takes effect after reload.** If
  the frontend hits a new endpoint and gets `404`/`Not Found`, the server is
  running **old code** — confirm reload happened (check the server log) or
  restart. Symptom we hit: a brand-new `/api/harness/*` route 404'd because the
  long-running process predated the route.
- **Never leave the old process bound to port 8000.** If a restart is ever
  needed, free the port first, e.g. stop whatever listens on 8000:
  - Windows (PowerShell): `Get-NetTCPConnection -LocalPort 8000 -State Listen | %{ Stop-Process -Id $_.OwningProcess -Force }`
  - Mac/Linux: `lsof -ti tcp:8000 | xargs kill -9`
- **Prefer Ctrl+C (graceful) over force-kill.** The shutdown handler in
  `main.py` cleans up camera capture subprocesses. A force-kill (`Stop-Process
  -Force` / `kill -9`) skips it and **orphans the camera workers**, which keep
  holding the device — so the next backend's camera scan returns fewer/no
  cameras. If you force-kill, also kill the orphaned `multiprocessing`
  workers (children of the dead PID):
  - Windows: `Get-CimInstance Win32_Process -Filter "Name='python.exe'" | ? { $_.CommandLine -like '*multiprocessing*' }` → `Stop-Process -Id <pid> -Force`
  - Mac/Linux: `pkill -9 -f multiprocessing.spawn`
  - Symptom we hit: a previously-working camera stopped being detected after a
    force-restart because an orphaned worker from the old process held it.
- Reload watches only `backend/` (`reload_dirs`), so camera previews written to
  `outputs/` don't trigger reload loops.

Quick check that the server is current: `curl -s http://localhost:8000/api/harness/ocr/0`
should return JSON (HTTP 200), not `{"detail":"Not Found"}`.

---

## Agent Harness

A workspace for live visual perception on top of the robot's cameras — camera feed plus on-screen analysis (text detection now, book/object recognition later). Opened from a **"Harness"** button in the top-right of the UI as a large, draggable, resizable window.

### Status & capabilities

| Capability | Status | Notes |
|---|---|---|
| Harness button + movable/resizable window | ✅ Done | "Harness" button in `wizard-topbar.tsx`; opens ≈90vw×90vh centered, drag by title bar, resize from edges, maximize/restore toggle (`react-rnd`) |
| Live camera feed | ✅ Done | Camera selector + MJPEG feed reusing `/api/setup/cameras/stream/{index}`; stops its stream on camera-switch / close |
| On-screen text detection card | ✅ Done | Backend OCR (**RapidOCR / ONNXRuntime**) over the latest frame; card right of the camera, polled every ~1.2s, shows text + confidence |
| Bounding-box overlay on the feed | ✅ Done | SVG polygons drawn over the camera for each detected text box; toggle via the dashed-square button. Boxes come from the OCR endpoint (`box` + frame `width`/`height`); aligned with an SVG `viewBox` + `preserveAspectRatio="xMidYMid meet"` to match `object-contain` |
| Book-title recognition | ⬜ Future | OCR text → fuzzy match against a book catalog (OpenLibrary/Google Books) or DINO features |

Update this table as features land.

**Design decision — floating, non-blocking window (not a blocking modal):** the window
floats on a `pointer-events-none` layer so the app behind stays usable while it's
open. This resolves the "full-screen yet movable" tension: it opens large and
centered, drags by its title bar, resizes from the edges, and has a maximize
toggle for true full-screen.

### Where it's developed

- **Frontend**
  - `frontend/components/harness/harness-window.tsx` — the window: camera pane + detected-text card, OCR polling, drag/resize/maximize
  - `frontend/components/wizard/wizard-topbar.tsx` — "Harness" button + open/close state
  - `frontend/lib/services.ts` — `ocrCamera(index)` client call; camera list via existing `listCameras()`
- **Backend**
  - `backend/api/setup.py` — existing MJPEG camera streaming (reused as-is); added `get_latest_frame(index)` to read the latest buffered frame without a second capture
  - `backend/api/harness.py` — router: `GET /api/harness/ocr/{camera_index}` (registered in `backend/main.py`)
  - `backend/services/ocr_service.py` — RapidOCR wrapper (lazy-loaded engine, `read_text_from_jpeg`)
- **Window/drag/resize**: `react-rnd` (frontend dep). **OCR engine**: `rapidocr-onnxruntime` (pip; chosen for pip-only, cross-platform Win/Mac/Linux, CPU-real-time on weak machines, no PyTorch/system binary). Backend deps recorded in `requirements.txt` — install RapidOCR with `--no-deps` so it doesn't replace `opencv-python-headless` with full `opencv-python`.

### Design constraints (learned from the codebase)

- The camera streaming system (`_CameraStream` in `setup.py`) is **refcounted and shared**, and must be released before recording/teleop can grab the device (`_stop_all_streams`). The Harness feed must stop its stream on close/unmount — mirror the cleanup pattern in `components/wizard/steps/cameras-step.tsx`.
- **Do not** run OCR on every MJPEG frame. Grab the latest frame from the shared stream on a timer / on demand.
- Prefer a pip-only OCR engine (no system Tesseract binary) given the Windows dev target. Must run on Windows/Mac/Linux — `rapidocr-onnxruntime` chosen (ONNXRuntime CPU wheels, no PyTorch).
- "Real-time" = camera feed stays smooth (MJPEG, untouched); the text card OCRs the *latest* frame on a ~1s timer rather than per-frame, to stay light on weak CPUs.
- OCR returns `available: false` until the camera feed is open (a frame must be buffered). The Harness UI opens the feed, so this self-resolves; a bare `curl` to the endpoint with no feed open will show `available: false`.
- **RapidOCR is an image OCR engine, not a video model.** "Video" = run it per sampled frame. It has no temporal tracking, so detections flicker frame-to-frame and it's CPU-cost ~0.3–1s/frame (fine for the ~1Hz poll; not 30fps real-time on CPU). It also degrades on motion blur. For the book-title goal, sample a *stable* frame → OCR → match, rather than OCR every frame. Levers for faster/video: `onnxruntime-gpu`, lower resolution, detection-only passes, or temporal smoothing across frames.

### Plan (phased)

1. ✅ **Window shell** — `react-rnd` window + "Harness" button; open/close, drag, resize, maximize.
2. ✅ **Camera pane** — camera selector + MJPEG feed reusing `setup.py` streaming; stop stream on close.
3. ✅ **Text card** — `backend/api/harness.py` OCR endpoint over the current frame; card polls and lists detected text.
4. ⬜ **Book recognition (future)** — match OCR text to a book title via catalog lookup / DINO.

To verify locally: ensure the backend is running current code (see *Running the
backend* above), start the frontend, click **Harness**, pick a camera, and point
it at text.
