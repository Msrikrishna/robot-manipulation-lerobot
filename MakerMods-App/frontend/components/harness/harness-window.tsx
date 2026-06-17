"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Rnd } from "react-rnd";
import {
  Camera,
  Loader2,
  Maximize2,
  Minimize2,
  ScanText,
  SquareDashed,
  X,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { ScrollArea } from "@/components/ui/scroll-area";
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

/** How often the text card re-scans the latest frame (ms). */
const OCR_INTERVAL_MS = 1200;

function stopStream(index: number) {
  fetch(`/api/setup/cameras/stream/${index}/stop`, { method: "POST" }).catch(
    () => {},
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
              </div>

              <div className="relative flex min-h-0 flex-1 items-center justify-center overflow-hidden rounded-lg border bg-black/90">
                {selectedIndex !== null ? (
                  <>
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                      key={streamTs}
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
          </div>
        </div>
      </Rnd>
    </div>
  );
}
