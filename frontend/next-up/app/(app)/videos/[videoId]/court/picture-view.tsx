"use client";

import {
  Fragment,
  useEffect,
  useRef,
  useState,
  type Dispatch,
  type KeyboardEvent,
  type PointerEvent,
  type RefObject,
} from "react";

import type { CourtPreview } from "@/lib/api";
import { landmarkLabel, type Point } from "@/lib/court";
import {
  arrowStep,
  closeUpZoom,
  nearest,
  toSource,
  type MarksAction,
  type Shot,
  type Size,
} from "@/lib/court-setup";
import { cn } from "@/lib/utils";

import type { Picture } from "./video-stage";

type Lines = CourtPreview["lines"];

/** A pink that no gym floor is painted in. */
const LINE_COLOR = "#ff2fd0";
const HALO = "rgb(0 0 0 / 0.55)";
/** How far from a marked point a click still grabs it, in screen pixels. */
const GRAB = { mouse: 10, touch: 16 };
/** Less than this is an unsteady click, not a drag. */
const DRAG_FROM = 3;

/**
 * One picture from the video with the solved court's `lines` drawn over it, and with `marking`,
 * the coach's points to place and move. Shows a close-up of the spot under the pointer.
 */
export function PictureView({
  picture,
  lines = [],
  marking,
}: {
  picture: Picture;
  lines?: Lines;
  marking?: {
    shot: Shot;
    asked: string | null;
    selected: string | null;
    flagged: string[];
    dispatch: Dispatch<MarksAction>;
  };
}) {
  const size: Size = picture.canvas;
  const rootRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  // What the mouse or finger is at, or the point that it drags.
  const [pointer, setPointer] = useState<Point | null>(null);
  // Where the keyboard would place the next point; null while the mouse is used.
  const [cursor, setCursor] = useState<Point | null>(null);
  const drag = useRef<{ x: number; y: number; from: Point; moved: boolean } | null>(null);

  useEffect(() => {
    canvasRef.current?.getContext("2d")?.drawImage(picture.canvas, 0, 0);
  }, [picture]);

  const { shot, asked, selected, flagged, dispatch } = marking ?? {};
  const points = shot?.points ?? {};
  const chosen = selected ? points[selected] : null;

  const locate = (event: PointerEvent) =>
    toSource(event.clientX, event.clientY, event.currentTarget.getBoundingClientRect(), size);

  const onPointerDown = (event: PointerEvent<HTMLDivElement>) => {
    if (event.button !== 0) return;
    const at = locate(event);
    setPointer(at);
    setCursor(null);
    event.currentTarget.setPointerCapture(event.pointerId); // a finger's close-up follows it too
    if (!dispatch) return;
    const reach = event.pointerType === "mouse" ? GRAB.mouse : GRAB.touch;
    const hit = nearest(points, at, (reach * size.width) / event.currentTarget.clientWidth);
    if (!hit && !asked) return dispatch({ type: "select", name: null });
    dispatch(hit ? { type: "select", name: hit } : { type: "place", at });
    const { clientX: x, clientY: y } = event;
    drag.current = { x, y, from: hit ? points[hit] : at, moved: !hit };
  };
  const onPointerMove = (event: PointerEvent<HTMLDivElement>) => {
    if (event.pointerType === "mouse") setCursor(null);
    const start = drag.current;
    if (!start || !dispatch) return setPointer(locate(event));
    const [dx, dy] = [event.clientX - start.x, event.clientY - start.y];
    if (!start.moved && Math.hypot(dx, dy) < DRAG_FROM) return;
    start.moved = true;
    // Moves by as much as the pointer does, so grabbing a point beside its middle doesn't shift it.
    const box = event.currentTarget.getBoundingClientRect();
    const [x, y] = start.from;
    const left = box.left + (x / size.width) * box.width;
    const top = box.top + (y / size.height) * box.height;
    const at = toSource(left + dx, top + dy, box, size);
    dispatch({ type: "move", at });
    setPointer(at);
  };
  const onPointerEnd = (event: PointerEvent<HTMLDivElement>) => {
    if (event.pointerType !== "mouse") setPointer(null);
    if (drag.current) dispatch?.({ type: "settle" });
    drag.current = null;
  };

  const onKeyDown = (event: KeyboardEvent) => {
    if (!dispatch || event.altKey) return;
    if (event.ctrlKey || event.metaKey) {
      if (event.key !== "z") return;
      dispatch({ type: "undo" });
    } else if (event.key.startsWith("Arrow")) {
      const from = chosen ?? cursor ?? pointer ?? [size.width / 2, size.height / 2];
      const to = arrowStep(from, event.key, event.shiftKey, size);
      if (!to) return;
      setPointer(null);
      if (chosen) dispatch({ type: "move", at: to });
      else setCursor(to);
    } else if (event.key === "Enter" || event.key === " ") {
      if (chosen) {
        // Done with this point: go on from here to the next.
        setCursor(chosen);
        dispatch({ type: "select", name: null });
      } else if (cursor && asked) {
        dispatch({ type: "place", at: cursor });
        dispatch({ type: "settle" });
      } else setCursor([size.width / 2, size.height / 2]);
    } else if (event.key === "Escape" && chosen) {
      dispatch({ type: "select", name: null });
    } else if ((event.key === "Delete" || event.key === "Backspace") && selected) {
      setCursor(chosen);
      dispatch({ type: "remove", name: selected });
    } else return;
    event.preventDefault();
  };

  const closeUpAt = pointer ?? chosen ?? cursor;
  const place = ([x, y]: Point) => ({
    left: `${(x / size.width) * 100}%`,
    top: `${(y / size.height) * 100}%`,
  });

  return (
    <div
      ref={rootRef}
      className={cn(
        "absolute inset-0 touch-none outline-none select-none",
        dispatch &&
          "cursor-crosshair focus-visible:ring-4 focus-visible:ring-sky-400 focus-visible:ring-inset",
      )}
      {...(dispatch && {
        tabIndex: 0,
        role: "application",
        "aria-label": "Picture from the video",
        "aria-describedby": "picture-keys",
        onKeyDown,
      })}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerEnd}
      onPointerCancel={onPointerEnd}
      onPointerLeave={() => setPointer(null)}
      onBlur={() => setCursor(null)}
    >
      <canvas
        ref={canvasRef}
        width={size.width}
        height={size.height}
        className="block size-full"
        role="img"
        aria-label="A picture of the court from the video"
      />
      <svg
        viewBox={`0 0 ${size.width} ${size.height}`}
        className="pointer-events-none absolute inset-0 size-full"
        aria-hidden="true"
        fill="none"
        strokeLinejoin="round"
      >
        {[
          { stroke: HALO, strokeWidth: 4 },
          { stroke: LINE_COLOR, strokeWidth: 2 },
        ].map((style) => (
          <g key={style.stroke} {...style}>
            {lines.map((line, i) => (
              <polyline
                key={i}
                points={line.points.map((point) => point.join()).join(" ")}
                vectorEffect="non-scaling-stroke"
              />
            ))}
          </g>
        ))}
      </svg>
      {Object.entries(points).map(([name, at], i) => {
        const isChosen = name === selected;
        const wrong = flagged?.includes(name);
        return (
          <Fragment key={name}>
            <span
              className={cn(
                "pointer-events-none absolute -translate-x-1/2 -translate-y-1/2 rounded-full border-2 shadow-[0_0_0_1.5px_rgb(0_0_0/0.7),inset_0_0_0_1px_rgb(0_0_0/0.5)]",
                isChosen ? "size-5 border-sky-400" : "size-3 border-white sm:size-3.5",
                wrong && "border-red-500",
              )}
              style={place(at)}
            />
            {/* Beside the point, not on it: what is under it has to stay visible. */}
            <span
              className={cn(
                "pointer-events-none absolute rounded-full px-1 py-px text-[10px] leading-none sm:px-1.5 sm:py-0.5 sm:text-xs font-semibold whitespace-nowrap shadow-[0_0_0_1px_rgb(0_0_0/0.6)]",
                at[0] > size.width * 0.6 ? "-translate-x-[calc(100%+0.5rem)]" : "translate-x-2",
                at[1] < size.height * 0.1 ? "translate-y-2" : "-translate-y-[calc(100%+0.25rem)]",
                wrong ? "bg-red-600 text-white" : isChosen ? "bg-sky-300 text-black" : "bg-white text-black",
              )}
              style={place(at)}
            >
              {i + 1}
              {isChosen && <span className="max-sm:hidden"> {landmarkLabel(name)}</span>}
            </span>
          </Fragment>
        );
      })}
      {cursor && !chosen && (
        <span
          className="pointer-events-none absolute size-7 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-dashed border-sky-300 shadow-[0_0_0_1.5px_rgb(0_0_0/0.7)]"
          style={place(cursor)}
        />
      )}
      {closeUpAt && (
        <CloseUp
          picture={picture}
          at={closeUpAt}
          lines={lines}
          others={Object.entries(points)
            .filter(([name]) => name !== selected)
            .map(([, at]) => at)}
          rootRef={rootRef}
        />
      )}
    </div>
  );
}

/** An enlarged piece of the picture, in the top corner that is out of the way. */
function CloseUp({
  picture,
  at,
  lines,
  others,
  rootRef,
}: {
  picture: Picture;
  at: Point;
  lines: Lines;
  others: Point[];
  rootRef: RefObject<HTMLElement | null>;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const { width, height } = picture.canvas;

  useEffect(() => {
    const canvas = ref.current;
    const context = canvas?.getContext("2d");
    if (!canvas || !context || !rootRef.current) return;
    const ratio = window.devicePixelRatio || 1;
    const side = canvas.clientWidth;
    canvas.width = canvas.height = Math.round(side * ratio); // clears it as well
    const zoom = closeUpZoom(rootRef.current.clientWidth, picture.canvas);
    const x = (value: number) => side / 2 + (value - at[0]) * zoom;
    const y = (value: number) => side / 2 + (value - at[1]) * zoom;
    context.scale(ratio, ratio);
    context.drawImage(picture.canvas, x(0), y(0), width * zoom, height * zoom);

    context.beginPath();
    for (const { points } of lines) {
      points.forEach(([px, py], i) => context[i === 0 ? "moveTo" : "lineTo"](x(px), y(py)));
    }
    context.strokeStyle = LINE_COLOR;
    context.lineWidth = 1.5;
    context.stroke();

    context.strokeStyle = "white";
    for (const [px, py] of others) {
      context.beginPath();
      context.arc(x(px), y(py), 6, 0, 2 * Math.PI);
      context.stroke();
    }

    // A cross with an open middle, so that the exact spot can be seen.
    context.beginPath();
    for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
      context.moveTo(side / 2 + dx * 5, side / 2 + dy * 5);
      context.lineTo(side / 2 + dx * 24, side / 2 + dy * 24);
    }
    for (const [color, lineWidth] of [["black", 3.5], ["#7dd3fc", 1.5]] as const) {
      context.strokeStyle = color;
      context.lineWidth = lineWidth;
      context.stroke();
    }
  }, [picture, at, lines, others, rootRef, width, height]);

  const covered = at[0] < width * 0.45 && at[1] < height * 0.6;
  return (
    <canvas
      ref={ref}
      aria-hidden="true"
      className={cn(
        "pointer-events-none absolute top-2 size-24 rounded-full bg-black ring-2 ring-white sm:size-44",
        covered ? "right-2" : "left-2",
      )}
    />
  );
}
