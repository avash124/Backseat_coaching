"use client";

import { X } from "lucide-react";
import type { Dispatch, MouseEvent } from "react";

import { CourtDiagram } from "@/components/court-diagram";
import { Button } from "@/components/ui/button";
import { courtToSvg, courtViewBox, landmarkLabel, landmarks, type CourtSpec } from "@/lib/court";
import { landmarkGroups, nearest, type MarksAction, type Shot } from "@/lib/court-setup";
import { cn } from "@/lib/utils";

/** How far from a landmark a click on the diagram still means it. */
const REACH_FT = 5;

interface PickerProps {
  spec: CourtSpec;
  shot: Shot;
  asked: string | null;
  selected: string | null;
  flagged: string[];
  dispatch: Dispatch<MarksAction>;
}

/** The court from above: which point is asked for, and which are marked, by number. */
export function LandmarkDiagram({ spec, shot, asked, selected, flagged, dispatch }: PickerProps) {
  const spots = landmarks(spec);
  const marked = Object.keys(shot.points);
  const view = courtViewBox(spec);

  const pick = (event: MouseEvent<SVGRectElement>) => {
    const toFeet = event.currentTarget.getScreenCTM()?.inverse();
    if (!toFeet) return;
    const { x, y } = new DOMPoint(event.clientX, event.clientY).matrixTransform(toFeet);
    const name = nearest(spots, courtToSvg(x, y), REACH_FT); // its own reverse
    if (name) dispatch({ type: "ask", name });
  };

  return (
    <figure className="flex flex-col gap-1 text-center text-xs text-muted-foreground">
      <span aria-hidden="true">Far side</span>
      <CourtDiagram
        spec={spec}
        label={`The court from above. ${asked ? `Next point: ${landmarkLabel(asked)}.` : ""} ${marked.length} points marked.`}
      >
        {/* For the mouse and fingers. The list below does the same for keyboards. */}
        <g aria-hidden="true">
          {Object.entries(spots).map(([name, at]) => {
            const [cx, cy] = courtToSvg(...at);
            if (name === asked || name in shot.points) return null;
            const skipped = shot.skipped.includes(name);
            return (
              <circle
                key={name}
                cx={cx}
                cy={cy}
                r={0.9}
                strokeWidth={0.3}
                className={skipped ? "fill-none stroke-foreground/30" : "fill-foreground/45"}
              />
            );
          })}
          {marked.map((name, i) => {
            const [cx, cy] = courtToSvg(...spots[name]);
            return (
              <g key={name}>
                <circle
                  cx={cx}
                  cy={cy}
                  r={2.1}
                  className={cn(
                    "fill-foreground",
                    name === selected && "fill-sky-600 dark:fill-sky-300",
                    flagged.includes(name) && "fill-red-600",
                  )}
                />
                <text
                  x={cx}
                  y={cy}
                  dy="0.35em"
                  textAnchor="middle"
                  className={cn(
                    "fill-background text-[2.7px] font-semibold",
                    flagged.includes(name) && "fill-white",
                  )}
                >
                  {i + 1}
                </text>
              </g>
            );
          })}
          {asked && <Asked at={courtToSvg(...spots[asked])} />}
          <rect {...view} fill="transparent" className="cursor-pointer" onClick={pick} />
        </g>
      </CourtDiagram>
      <span>
        Near side: your camera is here. Left and right are as you see them in the picture.
      </span>
    </figure>
  );
}

function Asked({ at: [cx, cy] }: { at: [number, number] }) {
  return (
    <>
      <circle
        cx={cx}
        cy={cy}
        r={2.6}
        strokeWidth={0.7}
        className="animate-pulse fill-sky-500/30 stroke-sky-600 motion-reduce:animate-none dark:stroke-sky-300"
      />
      <circle cx={cx} cy={cy} r={0.9} className="fill-sky-600 dark:fill-sky-300" />
    </>
  );
}

/** A list of every landmark that isn't marked yet. */
export function LandmarkSelect({
  spec,
  shot,
  label,
  onPick,
}: {
  spec: CourtSpec;
  shot: Shot;
  label: string;
  onPick: (name: string) => void;
}) {
  return (
    <select
      aria-label={label}
      value=""
      onChange={(event) => onPick(event.target.value)}
      className="h-8 min-w-0 rounded-lg border border-input bg-background px-2 text-sm outline-none focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-ring/50 dark:bg-popover"
    >
      <option value="" disabled>
        {label}
      </option>
      {landmarkGroups(spec).map((group) => (
        <optgroup key={group.label} label={group.label}>
          {group.names
            .filter((name) => !(name in shot.points))
            .map((name) => (
              <option key={name} value={name}>
                {landmarkLabel(name)}
              </option>
            ))}
        </optgroup>
      ))}
    </select>
  );
}

/** The marked points, with the numbers they have in the picture and on the diagram. */
export function MarkedPoints({ spec, shot, selected, flagged, dispatch }: PickerProps) {
  const names = Object.keys(shot.points);
  if (names.length === 0) return null;
  return (
    <ol className="flex flex-col gap-0.5" aria-label="Marked points">
      {names.map((name, i) => (
        <li key={name} className={cn("rounded-lg", name === selected && "bg-muted")}>
          <div className="flex items-center gap-1">
            <button
              type="button"
              aria-pressed={name === selected}
              onClick={() => dispatch({ type: "select", name: name === selected ? null : name })}
              className="flex min-w-0 flex-1 items-center gap-2 rounded-lg px-2 py-1.5 text-left text-sm outline-none hover:bg-muted focus-visible:ring-3 focus-visible:ring-ring/50"
            >
              <span
                className={cn(
                  "flex size-5 shrink-0 items-center justify-center rounded-full bg-foreground text-xs font-semibold text-background",
                  flagged.includes(name) && "bg-red-600 text-white",
                )}
              >
                {i + 1}
              </span>
              <span>
                {landmarkLabel(name)}
                {flagged.includes(name) && <span className="text-destructive"> (check this)</span>}
              </span>
            </button>
            <Button
              variant="ghost"
              size="icon"
              aria-label={`Remove point ${i + 1}, ${landmarkLabel(name)}`}
              onClick={() => dispatch({ type: "remove", name })}
            >
              <X aria-hidden="true" />
            </Button>
          </div>
          {name === selected && (
            <div className="flex px-2 pb-2">
              <LandmarkSelect
                spec={spec}
                shot={shot}
                label="It's really a different point…"
                onPick={(to) => dispatch({ type: "rename", to })}
              />
            </div>
          )}
        </li>
      ))}
    </ol>
  );
}
