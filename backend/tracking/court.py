"""Which people are on the court, and the way from a coach's clicks to a solved court.

CourtFilter uses an outline drawn by hand in one picture, in normalized image coordinates. It is
no calibrated court, and fits only a camera that doesn't move. MappedCourtFilter uses the camera
that registration.py found for every frame.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tracking.schemas import CourtClicks, CourtProblem, CourtSolution

if TYPE_CHECKING:
    import numpy as np

    from tracking.registration import CourtRegistration

Coordinate = Annotated[float, Field(ge=0, le=1)]


class CourtConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    polygon: tuple[tuple[Coordinate, Coordinate], ...] = Field(min_length=3)
    # Tolerance for foot-point jitter/inbounders, as a fraction of image height.
    margin: float = Field(default=0.008, ge=0, le=0.1)

    @model_validator(mode="after")
    def valid_polygon(self):
        points = self.polygon
        twice_area = abs(
            sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(points, points[1:] + points[:1]))
        )
        if len(set(points)) != len(points) or twice_area < 2e-6:
            raise ValueError("Court polygon needs distinct vertices and nonzero area")

        def cross(a, b, c):
            return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))

        def on_segment(a, b, c):
            return (
                abs(cross(a, b, c)) < 1e-8
                and min(a[0], b[0]) <= c[0] <= max(a[0], b[0])
                and min(a[1], b[1]) <= c[1] <= max(a[1], b[1])
            )

        for i in range(len(points)):
            a, b = points[i], points[(i + 1) % len(points)]
            for j in range(i + 1, len(points)):
                if j == i + 1 or (i == 0 and j == len(points) - 1):
                    continue
                c, d = points[j], points[(j + 1) % len(points)]
                crossing = (
                    cross(a, b, c) * cross(a, b, d) < 0 and cross(c, d, a) * cross(c, d, b) < 0
                )
                if crossing or any(
                    (
                        on_segment(a, b, c),
                        on_segment(a, b, d),
                        on_segment(c, d, a),
                        on_segment(c, d, b),
                    )
                ):
                    raise ValueError("Court polygon edges must not intersect")
        return self

    @classmethod
    def from_file(cls, path: Path):
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


class CourtFilter:
    def __init__(self, config: CourtConfig, width: int, height: int):
        import numpy as np

        self.polygon = np.asarray(config.polygon, dtype=np.float32) * (width, height)
        self.polygon = self.polygon.astype(np.float32)
        self.margin_pixels = config.margin * height

    def contains(self, detections: np.ndarray, frame_index: int | None = None) -> np.ndarray:
        """Boolean mask of rows whose foot point lies inside the boundary plus margin.

        The boundary is the same in every frame; MappedCourtFilter needs to know which one.
        """
        import cv2
        import numpy as np

        # Bottom center estimates feet; the torso may overlap off-court seating.
        keep = [
            cv2.pointPolygonTest(self.polygon, (float((box[0] + box[2]) / 2), float(box[3])), True)
            >= -self.margin_pixels
            for box in detections
        ]
        return np.asarray(keep, dtype=bool).reshape(-1)

    def filter(self, detections: np.ndarray) -> np.ndarray:
        return detections[self.contains(detections)]


class MappedCourtFilter:
    """Keeps people up to ``margin_ft`` outside the lines, and everybody where the court is lost."""

    def __init__(self, registration: CourtRegistration, margin_ft: float):
        self.registration = registration
        self.margin_ft = margin_ft

    def contains(self, detections: np.ndarray, frame_index: int) -> np.ndarray:
        import numpy as np

        camera = self.registration.camera(frame_index)
        if camera is None:
            return np.ones(len(detections), dtype=bool)
        feet = np.column_stack(((detections[:, 0] + detections[:, 2]) / 2, detections[:, 3]))
        # Feet above the horizon have no place on the floor (NaN) and count as outside.
        return self.registration.spec.contains(camera.image_to_court(feet), self.margin_ft)


def people_masks(
    detections: Path, images: dict[float, np.ndarray]
) -> dict[float, np.ndarray] | None:
    """Hides people in the pictures, from the saved detections of the same film.

    None if those don't cover every picture. Of film faster than 45 fps every second frame is
    analyzed, so the nearest one is less than 1/45 s away.
    """
    import numpy as np

    from tracking.config import MotionConfig
    from tracking.motion import motion_mask

    config = MotionConfig()
    nearest = {time: (0.03, None) for time in images}
    with Path(detections).open(encoding="utf-8") as handle:
        for line in handle:
            # Parsing every line of a full game would take longer than solving the court.
            frame_time = float(line.partition('"timestamp_s": ')[2].partition(",")[0])
            for time, (distance, _) in nearest.items():
                if abs(frame_time - time) < distance:
                    nearest[time] = (abs(frame_time - time), line)
    if any(line is None for _, line in nearest.values()):
        return None
    masks = {}
    for time, (_, line) in nearest.items():
        rows = np.asarray(json.loads(line)["detections"], dtype=float).reshape(-1, 6)
        people = rows[rows[:, 4] >= config.people_min_confidence, :4]
        masks[time] = motion_mask(images[time].shape, people, (), config.people_margin)
    return masks


def solve_clicks(
    source: str | Path, clicks: CourtClicks, detections: Path | None = None
) -> tuple[CourtSolution | None, list[CourtProblem]]:
    """court_solve.solve_court with the clicked pictures, read from a file or a link."""
    from tracking.court_solve import solve_court
    from tracking.decode import read_frames_at

    images = read_frames_at(source, [frame.timestamp_s for frame in clicks.keyframes])
    problems = []
    for frame in clicks.keyframes:
        image = images.get(frame.timestamp_s)
        if image is None:
            detail = "the film ends before this time"
        elif (size := (image.shape[1], image.shape[0])) != clicks.image_size:
            detail = f"the picture is {size}, the clicks are for {clicks.image_size}"
        else:
            continue
        problems.append(
            CourtProblem(code="frame_not_found", timestamp_s=frame.timestamp_s, detail=detail)
        )
    if problems:
        return None, problems
    return solve_court(clicks, images, people_masks(detections, images) if detections else None)
