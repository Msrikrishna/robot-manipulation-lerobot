"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Rnd } from "react-rnd";
import {
  Aperture,
  BookOpen,
  Camera,
  Check,
  Library as LibraryIcon,
  Loader2,
  Maximize2,
  Minimize2,
  Pencil,
  Plus,
  ScanText,
  SquareDashed,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Textarea } from "@/components/ui/textarea";
import { services } from "@/lib/services";

interface CameraOption {
  opencvIndex: number;
  label: string;
}

interface TextItem {
  text: string;
  score: number | null;
  box: Array<[number, number]>;
}

interface ScanItem {
  title: string;
  author: string | null;
  // Normalized [x1, y1, x2, y2] in 0..1 image coordinates.
  box: number[];
  shelf_id: number;
  shelf_index: number;
}

interface ShelfBook {
  id: number;
  title: string;
  author: string | null;
  shelf_index: number;
  last_seen_location: string | null;
  last_seen_at: string | null;
}

interface ShelfData {
  id: number;
  location: string | null;
  updated_at: string | null;
  books: ShelfBook[];
}

interface CatalogBook {
  id: number;
  title: string;
  author: string | null;
  shelf_id: number | null;
  shelf_index: number | null;
}

interface LibraryInfo {
  id: number;
  name: string;
}

/** How often the text card re-scans the latest frame (ms). */
const OCR_INTERVAL_MS = 1200;

function stopStream(index: number) {
  fetch(`/api/setup/cameras/stream/${index}/stop`, { method: "POST" }).catch(
    () => {},
  );
}

/**
 * Parse a list of (title, author) tuples pasted into the bulk importer. Accepts
 * Python-style input — an optional `name = ( ... )` wrapper, parens or brackets,
 * single or double quotes, trailing commas — and returns {title, author} pairs.
 * Each entry is two quoted strings: ("Title", "Author").
 */
function parseBookTuples(
  text: string,
): Array<{ title: string; author: string | null }> {
  const out: Array<{ title: string; author: string | null }> = [];
  const re =
    /\(\s*(["'])((?:\\.|(?!\1).)*)\1\s*,\s*(["'])((?:\\.|(?!\3).)*)\3\s*\)/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(text)) !== null) {
    const title = m[2].replace(/\\(["'\\])/g, "$1").trim();
    const author = m[4].replace(/\\(["'\\])/g, "$1").trim();
    if (title) out.push({ title, author: author || null });
  }
  return out;
}

/** A catalog row with inline edit + delete. Used in both shelf and unshelved lists. */
function BookRow({
  book,
  index,
  onChanged,
}: {
  book: { id: number; title: string; author: string | null };
  index?: number;
  onChanged: () => void;
}) {
  const [editing, setEditing] = useState(false);
  const [title, setTitle] = useState(book.title);
  const [author, setAuthor] = useState(book.author ?? "");
  const [busy, setBusy] = useState(false);

  async function save() {
    if (!title.trim()) return;
    setBusy(true);
    try {
      await services.updateLibraryBook(
        book.id,
        title.trim(),
        author.trim() || null,
      );
      setEditing(false);
      onChanged();
    } catch (err) {
      console.error("Harness: failed to update book", err);
    } finally {
      setBusy(false);
    }
  }

  async function remove() {
    setBusy(true);
    try {
      await services.deleteLibraryBook(book.id);
      onChanged();
    } catch (err) {
      console.error("Harness: failed to delete book", err);
    } finally {
      setBusy(false);
    }
  }

  if (editing) {
    return (
      <li className="flex items-center gap-1.5 rounded-md bg-muted/40 px-2 py-1">
        <Input
          value={title}
          onChange={(e) => setTitle(e.target.value)}
          placeholder="Title"
          className="h-7"
        />
        <Input
          value={author}
          onChange={(e) => setAuthor(e.target.value)}
          placeholder="Author"
          className="h-7"
        />
        <Button
          size="sm"
          variant="ghost"
          className="h-7 w-7 shrink-0 p-0"
          onClick={save}
          disabled={busy}
          title="Save"
        >
          {busy ? (
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
          ) : (
            <Check className="h-3.5 w-3.5" />
          )}
        </Button>
        <Button
          size="sm"
          variant="ghost"
          className="h-7 w-7 shrink-0 p-0"
          onClick={() => {
            setEditing(false);
            setTitle(book.title);
            setAuthor(book.author ?? "");
          }}
          title="Cancel"
        >
          <X className="h-3.5 w-3.5" />
        </Button>
      </li>
    );
  }

  return (
    <li className="group flex items-baseline gap-2 rounded-md bg-muted/40 px-2 py-1">
      {index !== undefined && (
        <span className="shrink-0 text-xs tabular-nums text-muted-foreground">
          {index + 1}.
        </span>
      )}
      <span className="min-w-0 flex-1 break-words text-sm">
        {book.title}
        {book.author && (
          <span className="text-muted-foreground"> — {book.author}</span>
        )}
      </span>
      <button
        className="shrink-0 text-muted-foreground opacity-0 transition-opacity hover:text-foreground group-hover:opacity-100"
        onClick={() => setEditing(true)}
        title="Edit"
      >
        <Pencil className="h-3.5 w-3.5" />
      </button>
      <button
        className="shrink-0 text-muted-foreground opacity-0 transition-opacity hover:text-destructive group-hover:opacity-100 disabled:opacity-40"
        onClick={remove}
        disabled={busy}
        title="Delete"
      >
        <Trash2 className="h-3.5 w-3.5" />
      </button>
    </li>
  );
}

/**
 * Agent Harness window — a floating, draggable, resizable tool window that shows
 * a live camera feed and, beside it, any text detected in the current frame.
 *
 * The camera feed reuses the existing MJPEG stream; OCR runs on the backend over
 * the latest buffered frame (polled, not per-frame) to stay light on weak CPUs.
 */
export function HarnessWindow({ onClose }: { onClose: () => void }) {
  const [cameras, setCameras] = useState<CameraOption[]>([]);
  const [selectedIndex, setSelectedIndex] = useState<number | null>(null);
  const [streamTs, setStreamTs] = useState(() => Date.now());
  const [detecting, setDetecting] = useState(false);

  const [items, setItems] = useState<TextItem[]>([]);
  const [available, setAvailable] = useState(false);
  const [scanning, setScanning] = useState(false);
  // Native frame dimensions of the analyzed image, so box coordinates map onto
  // the (scaled, letterboxed) displayed feed via the SVG viewBox.
  const [frame, setFrame] = useState({ width: 0, height: 0 });
  const [showBoxes, setShowBoxes] = useState(true);

  // Library: captured screenshot + analysis results.
  const imgRef = useRef<HTMLImageElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [shotUrl, setShotUrl] = useState<string | null>(null);
  const [shotBlob, setShotBlob] = useState<Blob | null>(null);
  const [scanItems, setScanItems] = useState<ScanItem[]>([]);
  const [analyzing, setAnalyzing] = useState(false);
  const [scanError, setScanError] = useState<string | null>(null);
  const [shelves, setShelves] = useState<ShelfData[]>([]);
  const [unshelved, setUnshelved] = useState<CatalogBook[]>([]);
  const [newTitle, setNewTitle] = useState("");
  const [newAuthor, setNewAuthor] = useState("");
  const [addingBook, setAddingBook] = useState(false);

  // Libraries: which named collection is active, plus the manager dialog.
  const [libraries, setLibraries] = useState<LibraryInfo[]>([]);
  const [currentLibraryId, setCurrentLibraryId] = useState<number | null>(null);
  const [managerOpen, setManagerOpen] = useState(false);
  const [newLibName, setNewLibName] = useState("");
  const [renameValue, setRenameValue] = useState("");
  const [bulkText, setBulkText] = useState("");
  const [libBusy, setLibBusy] = useState(false);
  const [libError, setLibError] = useState<string | null>(null);

  const currentLibrary =
    libraries.find((l) => l.id === currentLibraryId) ?? null;

  // Track which camera index currently has an open stream so we can stop it
  // when switching cameras or closing — mirrors cameras-step.tsx cleanup.
  const streamedIndexRef = useRef<number | null>(null);

  // Controlled geometry so the maximize toggle can override drag/resize.
  const [rect, setRect] = useState(() => {
    const w = typeof window !== "undefined" ? window.innerWidth : 1280;
    const h = typeof window !== "undefined" ? window.innerHeight : 800;
    const width = Math.round(w * 0.9);
    const height = Math.round(h * 0.9);
    return { x: Math.round((w - width) / 2), y: Math.round((h - height) / 2), width, height };
  });
  const [maximized, setMaximized] = useState(false);
  const prevRectRef = useRef(rect);

  const detectCameras = useCallback(async (autoSelect: boolean) => {
    setDetecting(true);
    try {
      const found = await services.listCameras();
      setCameras(found);
      if (autoSelect && found.length > 0) {
        setSelectedIndex((cur) => (cur === null ? found[0].opencvIndex : cur));
      }
    } catch (err) {
      console.error("Harness: failed to list cameras", err);
    } finally {
      setDetecting(false);
    }
  }, []);

  // Detect cameras once on open.
  useEffect(() => {
    detectCameras(true);
  }, [detectCameras]);

  // When the selected camera changes, stop the previous stream and refresh the
  // MJPEG connection. Also stop the active stream on unmount.
  useEffect(() => {
    const prev = streamedIndexRef.current;
    if (prev !== null && prev !== selectedIndex) {
      stopStream(prev);
    }
    streamedIndexRef.current = selectedIndex;
    setStreamTs(Date.now());
    setItems([]);
    setAvailable(false);
    return () => {
      if (streamedIndexRef.current !== null) {
        stopStream(streamedIndexRef.current);
        streamedIndexRef.current = null;
      }
    };
  }, [selectedIndex]);

  // Poll OCR on a timer while a camera is selected.
  useEffect(() => {
    if (selectedIndex === null) return;
    let cancelled = false;

    async function scan() {
      try {
        const res = await services.ocrCamera(selectedIndex as number);
        if (cancelled) return;
        setAvailable(res.available);
        setItems(res.items);
        if (res.width > 0 && res.height > 0) {
          setFrame({ width: res.width, height: res.height });
        }
      } catch {
        // Transient (e.g. frame not ready yet) — keep prior results.
      } finally {
        if (!cancelled) setScanning(false);
      }
    }

    setScanning(true);
    scan();
    const id = setInterval(() => {
      setScanning(true);
      scan();
    }, OCR_INTERVAL_MS);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, [selectedIndex]);

  const loadLibraries = useCallback(async () => {
    try {
      setLibraries(await services.listLibraries());
    } catch (err) {
      console.error("Harness: failed to load libraries", err);
    }
  }, []);

  const refreshLibrary = useCallback(
    async (libId: number | null = currentLibraryId) => {
      if (libId === null) {
        setShelves([]);
        setUnshelved([]);
        return;
      }
      try {
        const [shelfData, catalog] = await Promise.all([
          services.getLibraryShelves(libId),
          services.getLibraryCatalog(libId),
        ]);
        setShelves(shelfData);
        setUnshelved(catalog.filter((b) => b.shelf_id === null));
      } catch (err) {
        console.error("Harness: failed to load library", err);
      }
    },
    [currentLibraryId],
  );

  // Load libraries once on open.
  useEffect(() => {
    loadLibraries();
  }, [loadLibraries]);

  // Reload the catalog whenever the active library changes.
  useEffect(() => {
    refreshLibrary();
  }, [refreshLibrary]);

  // Keep the rename field showing the active library's current name.
  useEffect(() => {
    setRenameValue(currentLibrary?.name ?? "");
  }, [currentLibrary?.name]);

  useEffect(() => {
    return () => {
      if (shotUrl) URL.revokeObjectURL(shotUrl);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Capture the current camera frame to a JPEG blob (a screenshot of the feed).
  function captureScreenshot() {
    const img = imgRef.current;
    if (!img || !img.naturalWidth) return;
    const canvas = document.createElement("canvas");
    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(img, 0, 0);
    canvas.toBlob(
      (blob) => {
        if (!blob) return;
        setShotBlob(blob);
        setScanItems([]);
        setShotUrl((prev) => {
          if (prev) URL.revokeObjectURL(prev);
          return URL.createObjectURL(blob);
        });
      },
      "image/jpeg",
      0.92,
    );
  }

  // Stage an uploaded image file for analysis (alternative to a live screenshot).
  function onUploadFile(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    e.target.value = ""; // allow re-selecting the same file later
    if (!file) return;
    setShotBlob(file);
    setScanItems([]);
    setShotUrl((prev) => {
      if (prev) URL.revokeObjectURL(prev);
      return URL.createObjectURL(file);
    });
  }

  async function analyzeScreenshot() {
    if (!shotBlob || currentLibraryId === null) return;
    setAnalyzing(true);
    setScanError(null);
    try {
      const res = await services.scanLibraryImage(currentLibraryId, shotBlob);
      setScanItems(res.items);
      if (!res.available) {
        setScanError("No image was analyzed — try capturing or uploading again.");
      } else if (res.detected_count === 0) {
        setScanError(
          "No matching books found. Add this library's book list first " +
            "(Manage libraries → Bulk add), then Analyze locates them on the shelf.",
        );
      }
      await refreshLibrary();
    } catch (err) {
      console.error("Harness: library scan failed", err);
      setScanError(
        err instanceof Error ? err.message : "Scan failed — see the console.",
      );
    } finally {
      setAnalyzing(false);
    }
  }

  async function addBook() {
    const title = newTitle.trim();
    if (!title || currentLibraryId === null) return;
    setAddingBook(true);
    try {
      await services.addLibraryBooks(currentLibraryId, [
        { title, author: newAuthor.trim() || null },
      ]);
      setNewTitle("");
      setNewAuthor("");
      await refreshLibrary();
    } catch (err) {
      console.error("Harness: failed to add book", err);
    } finally {
      setAddingBook(false);
    }
  }

  async function createLibrary() {
    const name = newLibName.trim();
    if (!name) return;
    setLibBusy(true);
    setLibError(null);
    try {
      const lib = await services.createLibrary(name);
      setNewLibName("");
      await loadLibraries();
      setCurrentLibraryId(lib.id); // make the new library active
    } catch (err) {
      console.error("Harness: failed to create library", err);
      setLibError(
        err instanceof Error ? err.message : "Failed to create library",
      );
    } finally {
      setLibBusy(false);
    }
  }

  async function renameLibrary() {
    const name = renameValue.trim();
    if (!name || currentLibraryId === null) return;
    setLibBusy(true);
    try {
      await services.renameLibrary(currentLibraryId, name);
      await loadLibraries();
    } catch (err) {
      console.error("Harness: failed to rename library", err);
    } finally {
      setLibBusy(false);
    }
  }

  async function deleteLibrary() {
    if (currentLibraryId === null) return;
    if (
      !window.confirm(
        `Delete library "${currentLibrary?.name}" and all its books? This cannot be undone.`,
      )
    )
      return;
    setLibBusy(true);
    try {
      await services.deleteLibrary(currentLibraryId);
      setCurrentLibraryId(null);
      await loadLibraries();
    } catch (err) {
      console.error("Harness: failed to delete library", err);
    } finally {
      setLibBusy(false);
    }
  }

  async function importBulk() {
    const parsed = parseBookTuples(bulkText);
    if (parsed.length === 0) return;
    const name = newLibName.trim();
    // Need a target library: the active one, or create one from the name field.
    if (currentLibraryId === null && !name) return;
    setLibBusy(true);
    setLibError(null);
    try {
      let libId = currentLibraryId;
      if (libId === null) {
        const lib = await services.createLibrary(name);
        setNewLibName("");
        await loadLibraries();
        setCurrentLibraryId(lib.id);
        libId = lib.id;
      }
      await services.addLibraryBooks(libId, parsed);
      setBulkText("");
      await refreshLibrary(libId);
    } catch (err) {
      console.error("Harness: bulk import failed", err);
      setLibError(err instanceof Error ? err.message : "Bulk import failed");
    } finally {
      setLibBusy(false);
    }
  }

  function toggleMaximize() {
    if (maximized) {
      setRect(prevRectRef.current);
      setMaximized(false);
    } else {
      prevRectRef.current = rect;
      setRect({ x: 0, y: 0, width: window.innerWidth, height: window.innerHeight });
      setMaximized(true);
    }
  }

  return (
    // Non-blocking layer: only the window itself catches pointer events, so the
    // app behind stays usable while the Harness floats on top.
    <div className="pointer-events-none fixed inset-0 z-50">
      <Rnd
        className="pointer-events-auto"
        bounds="parent"
        size={{ width: rect.width, height: rect.height }}
        position={{ x: rect.x, y: rect.y }}
        minWidth={520}
        minHeight={360}
        dragHandleClassName="harness-titlebar"
        onDragStop={(_e, d) => setRect((r) => ({ ...r, x: d.x, y: d.y }))}
        onResizeStop={(_e, _dir, ref, _delta, pos) =>
          setRect({
            width: ref.offsetWidth,
            height: ref.offsetHeight,
            x: pos.x,
            y: pos.y,
          })
        }
      >
        <div className="flex h-full w-full flex-col overflow-hidden rounded-xl border bg-card shadow-2xl">
          {/* Title bar (drag handle) */}
          <div className="harness-titlebar flex cursor-move items-center gap-2 border-b bg-muted/40 px-3 py-2">
            <ScanText className="h-4 w-4 text-muted-foreground" />
            <span className="text-sm font-semibold">Agent Harness</span>
            <div className="ml-auto flex items-center gap-1">
              <Button
                variant="outline"
                size="sm"
                className="h-7 max-w-48 gap-1.5"
                onClick={() => setManagerOpen(true)}
                title="Manage libraries"
              >
                <LibraryIcon className="h-3.5 w-3.5 shrink-0" />
                <span className="truncate">
                  {currentLibrary ? currentLibrary.name : "Select library"}
                </span>
              </Button>
              <Button
                variant="ghost"
                size="sm"
                className="h-7 w-7 p-0"
                onClick={toggleMaximize}
                title={maximized ? "Restore" : "Maximize"}
              >
                {maximized ? (
                  <Minimize2 className="h-4 w-4" />
                ) : (
                  <Maximize2 className="h-4 w-4" />
                )}
              </Button>
              <Button
                variant="ghost"
                size="sm"
                className="h-7 w-7 p-0"
                onClick={onClose}
                title="Close"
              >
                <X className="h-4 w-4" />
              </Button>
            </div>
          </div>

          {/* Body: camera feed | detected-text card */}
          <div className="flex min-h-0 flex-1 gap-3 p-3">
            {/* Camera pane */}
            <div className="flex min-w-0 flex-[3] flex-col gap-2">
              <div className="flex items-center gap-2">
                <Select
                  value={selectedIndex !== null ? String(selectedIndex) : ""}
                  onValueChange={(v) => setSelectedIndex(Number(v))}
                >
                  <SelectTrigger className="h-8 w-56">
                    <SelectValue placeholder="Select camera..." />
                  </SelectTrigger>
                  <SelectContent>
                    {cameras.map((cam) => (
                      <SelectItem
                        key={cam.opencvIndex}
                        value={String(cam.opencvIndex)}
                      >
                        {cam.label}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
                <Button
                  variant="outline"
                  size="sm"
                  className="h-8"
                  onClick={() => detectCameras(true)}
                  disabled={detecting}
                >
                  {detecting ? (
                    <Loader2 className="h-4 w-4 animate-spin" />
                  ) : (
                    <Camera className="h-4 w-4" />
                  )}
                </Button>
                <Button
                  variant={showBoxes ? "default" : "outline"}
                  size="sm"
                  className="h-8"
                  onClick={() => setShowBoxes((v) => !v)}
                  title="Toggle detected-text boxes"
                >
                  <SquareDashed className="h-4 w-4" />
                </Button>
                <Button
                  variant="outline"
                  size="sm"
                  className="ml-auto h-8 gap-1.5"
                  onClick={captureScreenshot}
                  disabled={selectedIndex === null}
                  title="Capture a screenshot of the current frame for the library"
                >
                  <Aperture className="h-4 w-4" />
                  Screenshot
                </Button>
              </div>

              <div className="relative flex min-h-0 flex-1 items-center justify-center overflow-hidden rounded-lg border bg-black/90">
                {selectedIndex !== null ? (
                  <>
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                      key={streamTs}
                      ref={imgRef}
                      src={`/api/setup/cameras/stream/${selectedIndex}?t=${streamTs}`}
                      alt={`Camera ${selectedIndex}`}
                      className="h-full w-full object-contain"
                      onError={() => {
                        // MJPEG connections don't auto-reconnect (e.g. after a
                        // backend restart the stream breaks). Re-establish by
                        // bumping the cache-buster after a short backoff.
                        setTimeout(() => setStreamTs(Date.now()), 1500);
                      }}
                    />
                    {/* Box overlay. The SVG fills the same area as the image and
                        its viewBox is the native frame size with the same
                        letterboxing (meet) as object-contain, so polygons in
                        frame-pixel coordinates land exactly on the video. */}
                    {showBoxes && frame.width > 0 && items.length > 0 && (
                      <svg
                        className="pointer-events-none absolute inset-0 h-full w-full"
                        viewBox={`0 0 ${frame.width} ${frame.height}`}
                        preserveAspectRatio="xMidYMid meet"
                      >
                        {items.map((it, i) => (
                          <polygon
                            key={`${i}-${it.text}`}
                            points={it.box.map((p) => p.join(",")).join(" ")}
                            className="fill-emerald-400/10 stroke-emerald-400"
                            strokeWidth={2}
                            vectorEffect="non-scaling-stroke"
                          />
                        ))}
                      </svg>
                    )}
                  </>
                ) : (
                  <p className="text-sm text-muted-foreground">
                    {detecting ? "Detecting cameras..." : "No camera selected"}
                  </p>
                )}
              </div>
            </div>

            {/* Detected-text card */}
            <div className="flex min-w-0 flex-[2] flex-col rounded-lg border">
              <div className="flex items-center gap-2 border-b bg-muted/40 px-3 py-2">
                <ScanText className="h-4 w-4 text-muted-foreground" />
                <span className="text-sm font-medium">Detected Text</span>
                {scanning && (
                  <Loader2 className="ml-auto h-3.5 w-3.5 animate-spin text-muted-foreground" />
                )}
              </div>
              <ScrollArea className="min-h-0 flex-1">
                <div className="space-y-1.5 p-3">
                  {!available && (
                    <p className="text-sm text-muted-foreground">
                      Waiting for camera frames…
                    </p>
                  )}
                  {available && items.length === 0 && (
                    <p className="text-sm text-muted-foreground">
                      No text detected.
                    </p>
                  )}
                  {items.map((it, i) => (
                    <div
                      key={`${i}-${it.text}`}
                      className="flex items-baseline justify-between gap-2 rounded-md bg-muted/40 px-2 py-1"
                    >
                      <span className="break-words text-sm">{it.text}</span>
                      {it.score !== null && (
                        <span className="shrink-0 text-xs tabular-nums text-muted-foreground">
                          {Math.round(it.score * 100)}%
                        </span>
                      )}
                    </div>
                  ))}
                </div>
              </ScrollArea>
            </div>

            {/* Library card */}
            <div className="flex min-w-0 flex-[3] flex-col rounded-lg border">
              <div className="flex items-center gap-2 border-b bg-muted/40 px-3 py-2">
                <BookOpen className="h-4 w-4 text-muted-foreground" />
                <span className="text-sm font-medium">Library</span>
                {currentLibrary && (
                  <span className="truncate text-xs text-muted-foreground">
                    {currentLibrary.name}
                  </span>
                )}
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={onUploadFile}
                />
                <Button
                  variant="outline"
                  size="sm"
                  className="ml-auto h-7 gap-1.5"
                  onClick={() => fileInputRef.current?.click()}
                  title="Upload an image to analyze"
                >
                  <Upload className="h-3.5 w-3.5" />
                  Upload
                </Button>
                <Button
                  variant="default"
                  size="sm"
                  className="h-7 gap-1.5"
                  onClick={analyzeScreenshot}
                  disabled={!shotBlob || analyzing || currentLibraryId === null}
                  title="Detect books in the captured screenshot"
                >
                  {analyzing ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <BookOpen className="h-3.5 w-3.5" />
                  )}
                  Analyze
                </Button>
              </div>
              <ScrollArea className="min-h-0 flex-1">
                <div className="space-y-3 p-3">
                  {currentLibraryId === null ? (
                    <div className="flex flex-col items-start gap-2">
                      <p className="text-sm text-muted-foreground">
                        Select or create a library to start cataloguing books.
                      </p>
                      <Button
                        size="sm"
                        className="h-8 gap-1.5"
                        onClick={() => setManagerOpen(true)}
                      >
                        <LibraryIcon className="h-4 w-4" />
                        Manage libraries
                      </Button>
                    </div>
                  ) : (
                    <>
                      {/* Add a book to the catalog by hand */}
                      <form
                        className="flex items-center gap-2"
                        onSubmit={(e) => {
                          e.preventDefault();
                          addBook();
                        }}
                      >
                        <Input
                          value={newTitle}
                          onChange={(e) => setNewTitle(e.target.value)}
                          placeholder="Title"
                          className="h-8"
                        />
                        <Input
                          value={newAuthor}
                          onChange={(e) => setNewAuthor(e.target.value)}
                          placeholder="Author (optional)"
                          className="h-8"
                        />
                        <Button
                          type="submit"
                          size="sm"
                          className="h-8 shrink-0"
                          disabled={!newTitle.trim() || addingBook}
                        >
                          {addingBook ? (
                            <Loader2 className="h-4 w-4 animate-spin" />
                          ) : (
                            "Add"
                          )}
                        </Button>
                      </form>

                      {/* Captured screenshot with detected-spine overlay */}
                      {shotUrl ? (
                        <div className="relative overflow-hidden rounded-md border bg-black/90">
                          {/* eslint-disable-next-line @next/next/no-img-element */}
                          <img
                            src={shotUrl}
                            alt="Captured screenshot"
                            className="h-auto max-h-48 w-full object-contain"
                          />
                          {scanItems.length > 0 && (
                            <svg
                              className="pointer-events-none absolute inset-0 h-full w-full"
                              viewBox="0 0 1 1"
                              preserveAspectRatio="xMidYMid meet"
                            >
                              {scanItems.map((it, i) => (
                                <rect
                                  key={`${i}-${it.title}`}
                                  x={it.box[0]}
                                  y={it.box[1]}
                                  width={Math.max(0, it.box[2] - it.box[0])}
                                  height={Math.max(0, it.box[3] - it.box[1])}
                                  className="fill-sky-400/10 stroke-sky-400"
                                  strokeWidth={0.004}
                                />
                              ))}
                            </svg>
                          )}
                        </div>
                      ) : (
                        <p className="text-sm text-muted-foreground">
                          Capture or upload a shelf photo, then Analyze to find
                          this library&apos;s books in it and order them onto
                          shelves.
                        </p>
                      )}

                      {scanError && (
                        <p className="rounded-md border border-destructive/40 bg-destructive/10 px-3 py-2 text-xs text-destructive">
                          {scanError}
                          {/Not Found/.test(scanError) &&
                            " The backend needs a restart to load the library routes."}
                        </p>
                      )}

                      {/* Catalog grouped by shelf, in left-to-right order */}
                      {shelves.length === 0 && unshelved.length === 0 ? (
                        <p className="text-sm text-muted-foreground">
                          No books catalogued yet.
                        </p>
                      ) : (
                        <>
                          {shelves.map((shelf) => (
                            <div key={shelf.id} className="space-y-1">
                              <div className="flex items-baseline gap-2">
                                <span className="text-xs font-semibold uppercase text-muted-foreground">
                                  Shelf {shelf.id}
                                </span>
                                {shelf.location && (
                                  <span className="text-xs text-muted-foreground">
                                    {shelf.location}
                                  </span>
                                )}
                              </div>
                              <ol className="space-y-1">
                                {shelf.books.map((book) => (
                                  <BookRow
                                    key={book.id}
                                    book={book}
                                    index={book.shelf_index}
                                    onChanged={refreshLibrary}
                                  />
                                ))}
                              </ol>
                            </div>
                          ))}

                          {unshelved.length > 0 && (
                            <div className="space-y-1">
                              <span className="text-xs font-semibold uppercase text-muted-foreground">
                                Unshelved
                              </span>
                              <ul className="space-y-1">
                                {unshelved.map((book) => (
                                  <BookRow
                                    key={book.id}
                                    book={book}
                                    onChanged={refreshLibrary}
                                  />
                                ))}
                              </ul>
                            </div>
                          )}
                        </>
                      )}
                    </>
                  )}
                </div>
              </ScrollArea>
            </div>
          </div>

          {/* Library manager */}
          <Dialog open={managerOpen} onOpenChange={setManagerOpen}>
            <DialogContent className="max-w-lg">
              <DialogHeader>
                <DialogTitle>Libraries</DialogTitle>
                <DialogDescription>
                  Pick a library to work in, create a new one, rename it, or
                  bulk-import a list of books.
                </DialogDescription>
              </DialogHeader>

              <div className="space-y-4">
                {libError && (
                  <p className="rounded-md border border-destructive/40 bg-destructive/10 px-3 py-2 text-xs text-destructive">
                    {libError}. If this says “Not Found”, the backend needs a
                    restart to load the library routes.
                  </p>
                )}

                {/* Select the active library */}
                <div className="space-y-1.5">
                  <label className="text-xs font-medium text-muted-foreground">
                    Active library
                  </label>
                  <Select
                    value={
                      currentLibraryId !== null ? String(currentLibraryId) : ""
                    }
                    onValueChange={(v) => setCurrentLibraryId(Number(v))}
                  >
                    <SelectTrigger className="h-9">
                      <SelectValue placeholder="Select a library…" />
                    </SelectTrigger>
                    <SelectContent>
                      {libraries.map((lib) => (
                        <SelectItem key={lib.id} value={String(lib.id)}>
                          {lib.name}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </div>

                {/* Rename / delete the active library */}
                {currentLibraryId !== null && (
                  <div className="flex items-end gap-2">
                    <div className="flex-1 space-y-1.5">
                      <label className="text-xs font-medium text-muted-foreground">
                        Rename
                      </label>
                      <Input
                        value={renameValue}
                        onChange={(e) => setRenameValue(e.target.value)}
                        className="h-9"
                      />
                    </div>
                    <Button
                      variant="outline"
                      className="h-9"
                      onClick={renameLibrary}
                      disabled={libBusy || !renameValue.trim()}
                    >
                      Save
                    </Button>
                    <Button
                      variant="outline"
                      className="h-9 px-2 text-destructive"
                      onClick={deleteLibrary}
                      disabled={libBusy}
                      title="Delete library"
                    >
                      <Trash2 className="h-4 w-4" />
                    </Button>
                  </div>
                )}

                {/* Create a new library */}
                <div className="space-y-1.5">
                  <label className="text-xs font-medium text-muted-foreground">
                    New library
                  </label>
                  <form
                    className="flex items-center gap-2"
                    onSubmit={(e) => {
                      e.preventDefault();
                      createLibrary();
                    }}
                  >
                    <Input
                      value={newLibName}
                      onChange={(e) => setNewLibName(e.target.value)}
                      placeholder="e.g. Travel"
                      className="h-9"
                    />
                    <Button
                      type="submit"
                      className="h-9 shrink-0 gap-1.5"
                      disabled={libBusy || !newLibName.trim()}
                    >
                      <Plus className="h-4 w-4" />
                      Create
                    </Button>
                  </form>
                </div>

                {/* Bulk import from a list of (title, author) tuples */}
                <div className="space-y-1.5">
                  <label className="text-xs font-medium text-muted-foreground">
                    Bulk add — paste a list of (title, author) tuples
                  </label>
                  <Textarea
                    value={bulkText}
                    onChange={(e) => setBulkText(e.target.value)}
                    placeholder={
                      '("The Hobbit", "Tolkien"),\n("Dune", "Herbert"),'
                    }
                    className="h-40 font-mono text-xs"
                  />
                  <div className="flex items-center justify-between">
                    <span className="text-xs text-muted-foreground">
                      {currentLibraryId === null && !newLibName.trim()
                        ? "Select a library, or name a new one above, then Import."
                        : `${parseBookTuples(bulkText).length} book(s) detected`}
                    </span>
                    <Button
                      size="sm"
                      className="h-8 gap-1.5"
                      onClick={importBulk}
                      disabled={
                        libBusy ||
                        parseBookTuples(bulkText).length === 0 ||
                        (currentLibraryId === null && !newLibName.trim())
                      }
                    >
                      {libBusy ? (
                        <Loader2 className="h-4 w-4 animate-spin" />
                      ) : (
                        <Plus className="h-4 w-4" />
                      )}
                      Import
                    </Button>
                  </div>
                </div>
              </div>
            </DialogContent>
          </Dialog>
        </div>
      </Rnd>
    </div>
  );
}
