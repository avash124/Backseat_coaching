import type { ReactNode } from "react";

import { courtPaths, courtViewBox, type CourtSpec } from "@/lib/court";
import { cn } from "@/lib/utils";

/**
 * A court from above, with the near sideline at the bottom. It is drawn in feet: children go on top
 * of it in the coordinates that courtToSvg gives.
 */
export function CourtDiagram({
  spec,
  className,
  label,
  children,
}: {
  spec: CourtSpec;
  className?: string;
  /** What a screen reader says the picture is. */
  label: string;
  children?: ReactNode;
}) {
  const view = courtViewBox(spec);
  const { length_ft: length, width_ft: width, lane_width_ft: lane } = spec;
  const { ft_line_from_baseline_ft: ft, basket_from_baseline_ft: basket } = spec;
  return (
    <svg
      viewBox={`${view.x} ${view.y} ${view.width} ${view.height}`}
      className={cn("block w-full rounded-xl bg-muted text-muted-foreground", className)}
    >
      {/* Not on the svg itself: a picture's children are hidden from screen readers. */}
      <g role="img" aria-label={label} fill="none" stroke="currentColor" strokeWidth={0.3}>
        <rect
          x={-length / 2}
          y={-width / 2}
          width={length}
          height={width}
          className="fill-background"
          stroke="none"
        />
        {[-1, 1].map((s) => (
          <g key={s}>
            <rect
              x={s < 0 ? -length / 2 : length / 2 - ft}
              y={-lane / 2}
              width={ft}
              height={lane}
              className="fill-muted"
              stroke="none"
            />
            {/* The backboard, 4 ft in and 6 ft wide, and the rim. */}
            <path d={`M${s * (length / 2 - 4)} -3V3`} strokeWidth={0.5} />
            <circle cx={s * (length / 2 - basket)} r={0.75} />
          </g>
        ))}
        {courtPaths(spec).map((line) => (
          <path key={line.name} d={line.d} />
        ))}
      </g>
      {children}
    </svg>
  );
}
