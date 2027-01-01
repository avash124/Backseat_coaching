"use client";

import { Loader2 } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useRef, useState, type RefObject } from "react";

import { CourtDiagram } from "@/components/court-diagram";
import { Button } from "@/components/ui/button";
import { LEVELS, courtToSvg, courtViewBox } from "@/lib/court";
import { trackColor } from "@/lib/overlay";
import {
  positionsAt,
  type Dot,
  type Positions,
  type Topdown,
  type TopdownWorkerMessage,
} from "@/lib/topdown";
import { cn } from "@/lib/utils";
import type { VideoClock } from "@/lib/video-clock";

export type TopdownState =
  | { status: "loading" }
  | { status: "ready"; topdown: Topdown }
  | { status: "error" };

/** Fetch and parse the positions in a worker, so a full game doesn't freeze the page. */
export function useTopdown(url: string | null): TopdownState | null {
  const [state, setState] = useState<{ url: string; value: TopdownState } | null>(null);

  useEffect(() => {
    if (!url) return;
    const worker = new Worker(new URL("../lib/topdown.worker.ts", import.meta.url));
    const fail = (message: string) => {
      console.warn("Court positions failed to load:", message);
      setState({ url, value: { status: "error" } });
    };
    worker.onmessage = ({ data }: MessageEvent<TopdownWorkerMessage>) => {
      worker.terminate();
      if (data.type === "error") fail(data.message);
      else setState({ url, value: { status: "ready", topdown: data.topdown } });
    };
    worker.onerror = (event) => {
      worker.terminate();
      fail(event.message);
    };
    worker.postMessage({ url });
    return () => worker.terminate();
  }, [url]);

  if (!url) return null;
  return state?.url === url ? state.value : { status: "loading" };
}

/** The color of everybody who isn't a player, for boxes and dots. */
export const NEUTRAL = "rgb(226 232 240)";

/** A dot is about as wide as a player's shoulders, but never too small to see or to hold its ID. */
const DOT_RADIUS_FT = 1.2;
const MIN_RADIUS = 5;
const MIN_RADIUS_WITH_ID = 8;
const ID_FONT = "600 10px ui-sans-serif, system-ui, sans-serif";

function drawDots(
  context: CanvasRenderingContext2D,
  dots: Dot[],
  /** Court feet to pixels on the canvas. */
  place: (x: number, y: number) => [number, number],
  pixelsPerFoot: number,
  showIds: boolean,
) {
  context.font = ID_FONT;
  context.textAlign = "center";
  context.textBaseline = "middle";
  context.lineWidth = 1.5;
  context.strokeStyle = "rgb(0 0 0 / 0.75)";
  const radius = Math.max(DOT_RADIUS_FT * pixelsPerFoot, showIds ? MIN_RADIUS_WITH_ID : MIN_RADIUS);
  for (const dot of dots) {
    const [x, y] = place(dot.x, dot.y);
    const id = String(dot.trackId);
    // Wide enough for a long ID, and a circle otherwise.
    const half = showIds ? Math.max(radius, context.measureText(id).width / 2 + 4) : radius;

    // As for the boxes: a guess between sightings is dashed and faded.
    context.globalAlpha = dot.observed ? 1 : 0.6;
    context.setLineDash(dot.observed ? [] : [3, 2]);
    context.fillStyle = dot.role === "player" ? trackColor(dot.trackId) : NEUTRAL;
    context.beginPath();
    context.roundRect(x - half, y - radius, 2 * half, 2 * radius, radius);
    context.fill();
    context.stroke();
    if (showIds) {
      context.fillStyle = "black";
      context.fillText(id, x, y + 0.5);
    }
  }
  context.globalAlpha = 1;
  context.setLineDash([]);
}

/** Keeps the dots drawn for the picture on screen, and returns why there are none, if so. */
function useDotCanvas(
  canvasRef: RefObject<HTMLCanvasElement | null>,
  topdown: Topdown,
  clock: VideoClock,
  showIds: boolean,
  showReferees: boolean,
): Positions["missing"] {
  const [missing, setMissing] = useState<Positions["missing"]>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    const context = canvas?.getContext("2d");
    if (!canvas || !context) return;
    const view = courtViewBox(topdown.court);

    const draw = (time: number) => {
      const ratio = window.devicePixelRatio || 1;
      const width = Math.round(canvas.clientWidth * ratio);
      const height = Math.round(canvas.clientHeight * ratio);
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
      }
      context.setTransform(1, 0, 0, 1, 0, 0);
      context.clearRect(0, 0, width, height);
      const positions = positionsAt(topdown, time, showReferees);
      setMissing(positions.missing); // no render while it stays the same
      if (!positions.dots) return;
      context.setTransform(ratio, 0, 0, ratio, 0, 0);
      const scale = canvas.clientWidth / view.width;
      const place = (x: number, y: number): [number, number] => {
        const [svgX, svgY] = courtToSvg(x, y);
        return [(svgX - view.x) * scale, (svgY - view.y) * scale];
      };
      drawDots(context, positions.dots, place, scale, showIds);
    };

    const unsubscribe = clock.subscribe(draw);
    const resize = new ResizeObserver(() => draw(clock.time()));
    resize.observe(canvas);
    return () => {
      unsubscribe();
      resize.disconnect();
    };
  }, [canvasRef, topdown, clock, showIds, showReferees]);

  return missing;
}

const MISSING_TEXT: Record<NonNullable<Positions["missing"]>, string> = {
  no_court_in_view: "Court not in view",
  other_view: "Shown from another camera",
  drifted: "We lost track of the court here",
  none: "No positions for this moment",
};

function lengthText({ court, lengthSource }: Topdown): string {
  // No more digits than a measurement is good for, but the coach's own number as it is.
  const decimals = lengthSource === "given" ? 2 : 1;
  const length = `${Number(court.length_ft.toFixed(decimals))} ft`;
  switch (lengthSource) {
    case "measured":
      return `This court is ${length} long, measured from its painted lines.`;
    case "given":
      return `This court is ${length} long, as you entered it.`;
    case "standard":
      return `We couldn't measure how long this court is, so we used the standard length: ${length} (${LEVELS[court.level].label}).`;
  }
}

/** The court from above, with a dot for everybody on it, in sync with the video. */
export function CourtView({
  topdown,
  clock,
  videoId,
  showIds,
  showReferees,
  bare,
}: {
  topdown: Topdown;
  clock: VideoClock;
  videoId: string;
  showIds: boolean;
  showReferees: boolean;
  /** Only the court, without the text under it. */
  bare: boolean;
}) {
  const router = useRouter();
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const missing = useDotCanvas(canvasRef, topdown, clock, showIds, showReferees);
  const setupPage = `/videos/${videoId}/court`;

  return (
    <div className="flex w-full flex-col gap-3">
      {/* On a low screen, small enough to be in view together with the video, which is as wide as the
          container and 16:9. Not smaller than 60%, where the dots would run into each other. */}
      <div
        className={cn(
          "relative w-full",
          !bare && "mx-auto max-w-[max(60%,calc((100svh-56.25cqw-2rem)*1.7))]",
        )}
      >
        <CourtDiagram
          spec={topdown.court}
          label="The court from above, with a dot where each person stands"
          className={missing ? "opacity-40" : undefined}
        />
        <canvas
          ref={canvasRef}
          aria-hidden="true"
          className="pointer-events-none absolute inset-0 size-full"
        />
        {missing && (
          <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 p-3 text-center">
            <p className="rounded-full bg-background px-3 py-1 text-sm font-medium shadow-sm ring-1 ring-foreground/10">
              {MISSING_TEXT[missing]}
            </p>
            {missing === "drifted" && (
              <Button
                variant="outline"
                size="sm"
                // Not a link, because the moment is only known when it's clicked.
                onClick={() => router.push(`${setupPage}?t=${clock.time().toFixed(3)}`)}
              >
                Mark the court at this moment
              </Button>
            )}
          </div>
        )}
      </div>
      {!bare && (
        <p className="text-sm text-muted-foreground">
          Each dot has the color and ID of its box. {lengthText(topdown)}{" "}
          <Link href={setupPage} className="underline underline-offset-4 hover:text-foreground">
            Set up the court again
          </Link>{" "}
          if the dots look out of place.
        </p>
      )}
    </div>
  );
}

/** Holds the court's place while the positions load, or says that they didn't. */
export function CourtPlaceholder({ status }: { status: "loading" | "error" }) {
  if (status === "error") {
    return (
      <p className="text-sm text-muted-foreground" role="status">
        We couldn&apos;t load the court view for this game. Reloading the page may help.
      </p>
    );
  }
  return (
    <p
      role="status"
      className="flex aspect-video w-full items-center justify-center gap-2 rounded-xl bg-muted text-sm text-muted-foreground"
    >
      <Loader2 className="size-4 shrink-0 animate-spin" aria-hidden="true" />
      Loading the court view…
    </p>
  );
}
