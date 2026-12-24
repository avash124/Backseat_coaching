"""Basketball court geometry in feet, and the shared normalized court space.

Court feet (one video's real court)
    Origin at center court. ``x`` runs along the length toward the RIGHT basket,
    ``x`` in [-L/2, L/2]; ``y`` runs across toward the FAR sideline, ``y`` in
    [-W/2, W/2]. "Left/right" and "near/far" are as seen from the camera: the near
    sideline (closest to the camera) is ``y = -W/2`` and the left basket is ``x < 0``.

Normalized court space (shared by every level)
    Levels differ in length (HS often 84 ft, NCAA/NBA 94 ft) and in where the lines
    sit (3-pt arc 19.75 / 22.15 / 23.75 ft). Stretching the whole court to one length
    would move every player's distance to the basket, the quantity plays are built
    on. Instead, a point within ``BASKET_ZONE_FT`` (30 ft) of a baseline keeps its real
    distance from that baseline, and only the midcourt band between the two zones is
    stretched linearly onto a 94 ft reference court. 30 ft covers the deepest arc top
    (NBA: 5.25 + 23.75 = 29 ft from the baseline). Width is scaled linearly to 50 ft.
    ``u, v`` are that reference position divided into [0, 1]: ``u = (x_ref + 47) / 94``,
    ``v = (y_ref + 25) / 50``. Real line positions are NOT normalized away: whether a
    shot is a three must be decided against the video's own ``CourtSpec``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

Level = Literal["hs", "ncaa", "nba"]
REFERENCE_LENGTH_FT = 94.0
REFERENCE_WIDTH_FT = 50.0
BASKET_ZONE_FT = 30.0
HASH_FROM_BASELINE_FT = 28.0


@dataclass(frozen=True)
class CourtSpec:
    level: Level
    length_ft: float
    width_ft: float
    lane_width_ft: float
    # Basket center to the 3-pt arc, and to the straight corner lines (lateral).
    three_radius_ft: float
    three_corner_ft: float
    ft_line_from_baseline_ft: float = 19.0  # 15 ft from the backboard face
    basket_from_baseline_ft: float = 5.25  # 4 ft to the backboard + 15 in to rim center
    circle_radius_ft: float = 6.0  # center circle and free-throw circles
    restricted_radius_ft: float | None = None

    def __post_init__(self):
        if self.length_ft <= 2 * BASKET_ZONE_FT or not 30 <= self.width_ft <= 60:
            raise ValueError("Court must be longer than 60 ft and 30-60 ft wide")
        if self.three_corner_ft > self.three_radius_ft:
            raise ValueError("The corner 3-pt line cannot lie outside the arc radius")
        if self.three_corner_ft >= self.width_ft / 2:
            raise ValueError("The corner 3-pt line must be inside the sidelines")

    @property
    def half_length(self) -> float:
        return self.length_ft / 2

    @property
    def half_width(self) -> float:
        return self.width_ft / 2

    @property
    def three_straight_ft(self) -> float:
        """Distance from the baseline where the straight corner line meets the arc."""
        r, c = self.three_radius_ft, self.three_corner_ft
        return self.basket_from_baseline_ft + math.sqrt(max(r * r - c * c, 0.0))

    def to_dict(self) -> dict:
        return {
            "level": self.level,
            "length_ft": self.length_ft,
            "width_ft": self.width_ft,
            "lane_width_ft": self.lane_width_ft,
            "three_radius_ft": self.three_radius_ft,
            "three_corner_ft": self.three_corner_ft,
            "ft_line_from_baseline_ft": self.ft_line_from_baseline_ft,
            "basket_from_baseline_ft": self.basket_from_baseline_ft,
            "circle_radius_ft": self.circle_radius_ft,
            "restricted_radius_ft": self.restricted_radius_ft,
        }

    # ------------------------------------------------------------------ landmarks
    def landmarks(self) -> dict[str, tuple[float, float]]:
        """Named floor points in court feet: line intersections and arc extremes."""
        L, W = self.half_length, self.half_width
        lane, ft, r = self.lane_width_ft / 2, self.ft_line_from_baseline_ft, self.circle_radius_ft
        b, R, c = self.basket_from_baseline_ft, self.three_radius_ft, self.three_corner_ft
        points: dict[str, tuple[float, float]] = {
            "center": (0.0, 0.0),
            "halfcourt_near": (0.0, -W),
            "halfcourt_far": (0.0, W),
            "center_circle_near": (0.0, -r),
            "center_circle_far": (0.0, r),
            "center_circle_left": (-r, 0.0),
            "center_circle_right": (r, 0.0),
        }
        for end, s in (("left", -1.0), ("right", 1.0)):
            for side, t in (("near", -1.0), ("far", 1.0)):
                points[f"{end}_corner_{side}"] = (s * L, t * W)
                points[f"{end}_lane_baseline_{side}"] = (s * L, t * lane)
                points[f"{end}_elbow_{side}"] = (s * (L - ft), t * lane)
                points[f"{end}_three_baseline_{side}"] = (s * L, t * c)
                if self.three_straight_ft > b + 1e-6:
                    points[f"{end}_three_join_{side}"] = (s * (L - self.three_straight_ft), t * c)
            points[f"{end}_ft_circle_top"] = (s * (L - ft - r), 0.0)
            points[f"{end}_three_top"] = (s * (L - b - R), 0.0)
            if L > HASH_FROM_BASELINE_FT:
                # Coaching-box / 28-ft hash marks where they meet the sideline.
                for side, t in (("near", -1.0), ("far", 1.0)):
                    points[f"{end}_hash28_{side}"] = (s * (L - HASH_FROM_BASELINE_FT), t * W)
        return points

    def landmark_lines(self) -> dict[str, tuple[str, str]]:
        """Landmarks that are the crossing of two painted lines -> the two line names.

        These can be measured in the image (``calibration.measure_landmarks``), which makes
        them held-out test points for a camera that is already roughly right.
        """
        out = {
            "halfcourt_near": ("halfcourt", "sideline_near"),
            "halfcourt_far": ("halfcourt", "sideline_far"),
            "center_circle_near": ("halfcourt", "center_circle"),
            "center_circle_far": ("halfcourt", "center_circle"),
        }
        names = {line.name for line in self.lines()}
        for end in ("left", "right"):
            for side in ("near", "far"):
                out[f"{end}_corner_{side}"] = (f"baseline_{end}", f"sideline_{side}")
                out[f"{end}_lane_baseline_{side}"] = (f"baseline_{end}", f"{end}_lane_{side}")
                out[f"{end}_elbow_{side}"] = (f"{end}_ft_line", f"{end}_lane_{side}")
                if f"{end}_three_corner_{side}" in names:
                    out[f"{end}_three_baseline_{side}"] = (
                        f"baseline_{end}",
                        f"{end}_three_corner_{side}",
                    )
        return out

    def basket(self, end: Literal["left", "right"]) -> tuple[float, float]:
        """Floor point under the rim center (not visible; for geometry only)."""
        s = -1.0 if end == "left" else 1.0
        return (s * (self.half_length - self.basket_from_baseline_ft), 0.0)

    # ---------------------------------------------------------------------- lines
    def lines(self) -> list[CourtLine]:
        """Every painted line as a straight segment or a circular arc, in feet."""
        L, W = self.half_length, self.half_width
        lane, ft, r = self.lane_width_ft / 2, self.ft_line_from_baseline_ft, self.circle_radius_ft
        b, R, c = self.basket_from_baseline_ft, self.three_radius_ft, self.three_corner_ft
        out = [
            CourtLine.segment("sideline_near", (-L, -W), (L, -W)),
            CourtLine.segment("sideline_far", (-L, W), (L, W)),
            CourtLine.segment("halfcourt", (0.0, -W), (0.0, W)),
            CourtLine.arc("center_circle", (0.0, 0.0), r, 0.0, 2 * math.pi),
        ]
        for end, s in (("left", -1.0), ("right", 1.0)):
            out.append(CourtLine.segment(f"baseline_{end}", (s * L, -W), (s * L, W)))
            for side, t in (("near", -1.0), ("far", 1.0)):
                out.append(
                    CourtLine.segment(f"{end}_lane_{side}", (s * L, t * lane), (s * (L - ft), t * lane))
                )
                straight = self.three_straight_ft
                if straight > 1e-6:
                    out.append(
                        CourtLine.segment(
                            f"{end}_three_corner_{side}", (s * L, t * c), (s * (L - straight), t * c)
                        )
                    )
            out.append(
                CourtLine.segment(f"{end}_ft_line", (s * (L - ft), -lane), (s * (L - ft), lane))
            )
            # Arcs open toward midcourt: the right end faces -x (angle pi), the left +x (0).
            facing = math.pi if s > 0 else 0.0
            ft_center = (s * (L - ft), 0.0)
            out.append(
                CourtLine.arc(f"{end}_ft_circle", ft_center, r, facing - math.pi / 2, facing + math.pi / 2)
            )
            alpha = math.asin(min(c / R, 1.0))
            out.append(
                CourtLine.arc(f"{end}_three_arc", (s * (L - b), 0.0), R, facing - alpha, facing + alpha)
            )
            if self.restricted_radius_ft:
                out.append(
                    CourtLine.arc(
                        f"{end}_restricted",
                        (s * (L - b), 0.0),
                        self.restricted_radius_ft,
                        facing - math.pi / 2,
                        facing + math.pi / 2,
                    )
                )
        return out

    def line(self, name: str) -> CourtLine:
        for item in self.lines():
            if item.name == name:
                return item
        raise KeyError(f"No court line named {name!r}")

    def sample_lines(
        self, spacing_ft: float = 1.0, exclude: tuple[str, ...] = ()
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Points every ``spacing_ft`` along all lines: (N,2) points, (N,2) unit tangents, names."""
        points, tangents, names = [], [], []
        for item in self.lines():
            if item.name in exclude:
                continue
            p, t = item.sample(spacing_ft)
            points.append(p)
            tangents.append(t)
            names.extend([item.name] * len(p))
        return np.vstack(points), np.vstack(tangents), names

    def outline(self, margin_ft: float = 0.0) -> np.ndarray:
        L, W = self.half_length + margin_ft, self.half_width + margin_ft
        return np.array([(-L, -W), (L, -W), (L, W), (-L, W)], dtype=np.float64)

    def contains(self, points_ft: np.ndarray, margin_ft: float = 0.0) -> np.ndarray:
        points_ft = np.asarray(points_ft, dtype=np.float64).reshape(-1, 2)
        return (np.abs(points_ft[:, 0]) <= self.half_length + margin_ft) & (
            np.abs(points_ft[:, 1]) <= self.half_width + margin_ft
        )

    # ----------------------------------------------------------------- normalized
    def to_reference(self, points_ft: np.ndarray) -> np.ndarray:
        """Court feet -> reference-court feet (94 x 50), basket zones kept at true scale."""
        p = np.asarray(points_ft, dtype=np.float64).reshape(-1, 2)
        x, y = p[:, 0], p[:, 1]
        half, ref_half = self.half_length, REFERENCE_LENGTH_FT / 2
        band, ref_band = half - BASKET_ZONE_FT, ref_half - BASKET_ZONE_FT
        ax = np.abs(x)
        x_ref = np.where(ax <= band, ax * (ref_band / band), ax + (ref_half - half))
        return np.column_stack(
            (np.sign(x) * x_ref, y * (REFERENCE_WIDTH_FT / self.width_ft))
        )

    def from_reference(self, points_ref: np.ndarray) -> np.ndarray:
        p = np.asarray(points_ref, dtype=np.float64).reshape(-1, 2)
        x, y = p[:, 0], p[:, 1]
        half, ref_half = self.half_length, REFERENCE_LENGTH_FT / 2
        band, ref_band = half - BASKET_ZONE_FT, ref_half - BASKET_ZONE_FT
        ax = np.abs(x)
        x_ft = np.where(ax <= ref_band, ax * (band / ref_band), ax - (ref_half - half))
        return np.column_stack((np.sign(x) * x_ft, y * (self.width_ft / REFERENCE_WIDTH_FT)))

    def to_normalized(self, points_ft: np.ndarray) -> np.ndarray:
        """Court feet -> (u, v) in [0, 1] on the shared reference court."""
        ref = self.to_reference(points_ft)
        return np.column_stack(
            (
                (ref[:, 0] + REFERENCE_LENGTH_FT / 2) / REFERENCE_LENGTH_FT,
                (ref[:, 1] + REFERENCE_WIDTH_FT / 2) / REFERENCE_WIDTH_FT,
            )
        )


@dataclass(frozen=True)
class CourtLine:
    name: str
    kind: Literal["segment", "arc"]
    p0: tuple[float, float] = (0.0, 0.0)
    p1: tuple[float, float] = (0.0, 0.0)
    center: tuple[float, float] = (0.0, 0.0)
    radius: float = 0.0
    theta0: float = 0.0
    theta1: float = 0.0
    meta: dict = field(default_factory=dict, compare=False)

    @classmethod
    def segment(cls, name, p0, p1):
        return cls(name=name, kind="segment", p0=tuple(p0), p1=tuple(p1))

    @classmethod
    def arc(cls, name, center, radius, theta0, theta1):
        return cls(
            name=name, kind="arc", center=tuple(center), radius=radius, theta0=theta0, theta1=theta1
        )

    @property
    def length(self) -> float:
        if self.kind == "segment":
            return math.dist(self.p0, self.p1)
        return self.radius * abs(self.theta1 - self.theta0)

    def sample(self, spacing_ft: float) -> tuple[np.ndarray, np.ndarray]:
        n = max(2, math.ceil(self.length / spacing_ft) + 1)
        s = np.linspace(0.0, 1.0, n)
        if self.kind == "segment":
            p0, p1 = np.asarray(self.p0), np.asarray(self.p1)
            direction = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-12)
            return p0 + s[:, None] * (p1 - p0), np.repeat(direction[None], n, axis=0)
        theta = self.theta0 + s * (self.theta1 - self.theta0)
        if abs(self.theta1 - self.theta0 - 2 * math.pi) < 1e-9:
            theta = theta[:-1]  # full circle: do not repeat the start point
        cx, cy = self.center
        points = np.column_stack((cx + self.radius * np.cos(theta), cy + self.radius * np.sin(theta)))
        tangents = np.column_stack((-np.sin(theta), np.cos(theta)))
        return points, tangents

    def signed_distance(self, points_ft: np.ndarray) -> np.ndarray:
        """Signed distance in feet to the line's infinite extension (segment) or circle (arc)."""
        p = np.asarray(points_ft, dtype=np.float64).reshape(-1, 2)
        if self.kind == "segment":
            a, b = np.asarray(self.p0), np.asarray(self.p1)
            t = (b - a) / max(np.linalg.norm(b - a), 1e-12)
            return (p - a) @ np.array([-t[1], t[0]])
        return np.linalg.norm(p - np.asarray(self.center), axis=1) - self.radius

    def normal_at(self, points_ft: np.ndarray) -> np.ndarray:
        """Unit normals (feet) matching the sign of ``signed_distance``."""
        p = np.asarray(points_ft, dtype=np.float64).reshape(-1, 2)
        if self.kind == "segment":
            a, b = np.asarray(self.p0), np.asarray(self.p1)
            t = (b - a) / max(np.linalg.norm(b - a), 1e-12)
            return np.repeat(np.array([[-t[1], t[0]]]), len(p), axis=0)
        radial = p - np.asarray(self.center)
        return radial / np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-12)

    def distance(self, points_ft: np.ndarray) -> np.ndarray:
        """Unsigned distance in feet from each point to this line (segment clamped)."""
        p = np.asarray(points_ft, dtype=np.float64).reshape(-1, 2)
        if self.kind == "segment":
            a, b = np.asarray(self.p0), np.asarray(self.p1)
            ab = b - a
            t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-12), 0.0, 1.0)
            return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)
        return np.abs(np.linalg.norm(p - np.asarray(self.center), axis=1) - self.radius)


SPECS: dict[str, CourtSpec] = {
    # NFHS: semicircular 19 ft 9 in arc whose straight lines run 63 in from the baseline,
    # so the corner distance equals the arc radius. No restricted-area arc.
    "hs": CourtSpec("hs", 84.0, 50.0, 12.0, 19.75, 19.75),
    # NCAA (men 2019-20, women 2021-22): 22 ft 1.75 in arc, 21 ft 7.875 in in the corners.
    "ncaa": CourtSpec("ncaa", 94.0, 50.0, 12.0, 22.0 + 1.75 / 12, 21.0 + 7.875 / 12, restricted_radius_ft=4.0),
    # NBA: 23 ft 9 in arc, 22 ft corners, 16 ft lane.
    "nba": CourtSpec("nba", 94.0, 50.0, 16.0, 23.75, 22.0, restricted_radius_ft=4.0),
}


def court_spec(level: Level, length_ft: float | None = None, width_ft: float | None = None) -> CourtSpec:
    """The standard court for a level; override length/width for non-standard gyms."""
    base = SPECS[level]
    if length_ft is None and width_ft is None:
        return base
    values = base.to_dict()
    values["length_ft"] = length_ft or base.length_ft
    values["width_ft"] = width_ft or base.width_ft
    return CourtSpec(**values)
