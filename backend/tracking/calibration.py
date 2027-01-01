"""Court registration: camera models that map image pixels to court feet, and their fitting.

Two camera models, chosen per video in the calibration file:

``planar`` (operated broadcast or tripod cameras; g002)
    A homography G from the floor plane (court feet) to undistorted pixels, after an
    optional radial lens correction (division model)::

        p_u = c + (p_d - c) / (1 + k1 r^2 + k2 r^4),   r = |p_d - c| / half_diagonal

    k1 < 0 undoes barrel distortion. Panning and zooming change G every frame.
``panorama`` (AI/auto-tracking cameras that crop a virtual view out of a fixed
    stitched panorama; g001)
    A physical camera at ``position`` (feet; z = height) with orientation ``rvec``,
    imaged through a CYLINDRICAL projection: column = f * azimuth + u0, row =
    f * tan(elevation) + v0. That is why such footage shows the near sideline as a
    deep curve while lines pointing at the camera stay perfectly straight, which no
    radial lens model reproduces. Panning only shifts the crop: per frame just
    ``u0`` (and ``v0``/``f`` for tilt/zoom) changes; position and orientation stay.

Both expose ``court_to_image`` / ``image_to_court`` (floor plane only: a head, the rim
or a ball in the air projects to the wrong court point, which is why trajectories use
the foot point). Fitting minimizes PIXEL residuals (click and line noise live in
pixels) and accuracy is reported in FEET. Observations per view: named landmarks,
points on named court lines, groups of points on unnamed straight floor lines (any
sport's lines; they constrain lens shape) and automatic line matches from
``match_lines``, which snaps the projected model lines onto painted lines.

A solver can settle on a wrong camera that looks fine on paper, so ``solve_calibration``
checks every camera against the clicks and the painted lines and lists its ``problems``.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field, replace
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy.optimize import least_squares

from tracking.court_model import CourtSpec, court_spec

DistortionModel = Literal["none", "division", "division2"]
CameraKind = Literal["planar", "panorama"]
LineStyle = Literal["dark", "bright", "edge", "any"]
CALIBRATION_SCHEMA = "court-calibration-1"
COURT_SCALE_FT = 50.0  # court coordinates are divided by this inside the optimizer
G_PARAMS = tuple(f"g{i}" for i in range(8))
PANORAMA_PARAMS = ("x", "y", "z", "r0", "r1", "r2", "f", "u0", "v0")
PINHOLE_PARAMS = ("x", "y", "z", "r0", "r1", "r2", "f", "k1")
PANORAMA_STARTS = 5  # best grid poses that get a full fit; the closest fit wins
# Sanity gate (solution_problems). Good g001 solves align at about 0.75, but only with the
# right court length: 2 ft short costs 0.25. In 324 solves with 2 to 6 px of click noise, none
# of the 122 bad cameras (feet off somewhere on the court) reached 0.60, and 95% of the good
# ones did. Click errors alone miss a camera that is right only near the clicks.
MIN_LINE_ALIGNMENT = 0.60
MAX_MEDIAN_CLICK_ERROR_FT = 1.0


# ----------------------------------------------------------------------------- distortion
@dataclass(frozen=True)
class Distortion:
    cx: float
    cy: float
    scale: float
    k1: float = 0.0
    k2: float = 0.0

    @classmethod
    def centered(cls, width: int, height: int, k1: float = 0.0, k2: float = 0.0) -> Distortion:
        return cls(width / 2.0, height / 2.0, math.hypot(width, height) / 2.0, k1, k2)

    @property
    def is_identity(self) -> bool:
        return self.k1 == 0.0 and self.k2 == 0.0

    def undistort(self, points: np.ndarray) -> np.ndarray:
        p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        if self.is_identity:
            return p.copy()
        d = (p - (self.cx, self.cy)) / self.scale
        r2 = (d * d).sum(axis=1)
        denom = 1.0 + self.k1 * r2 + self.k2 * r2 * r2
        denom = np.where(denom > 1e-3, denom, np.nan)
        return (self.cx, self.cy) + d * (self.scale / denom)[:, None]

    def distort(self, points: np.ndarray) -> np.ndarray:
        p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        if self.is_identity:
            return p.copy()
        u = (p - (self.cx, self.cy)) / self.scale
        ru = np.linalg.norm(u, axis=1)
        k1, k2 = self.k1, self.k2
        # Closed form for k2 = 0: k1 ru rd^2 - rd + ru = 0, the root that -> ru as k1 -> 0.
        with np.errstate(divide="ignore", invalid="ignore"):
            disc = np.clip(1.0 - 4.0 * k1 * ru * ru, 0.0, None)
            rd = np.where(np.abs(k1 * ru) > 1e-12, (1.0 - np.sqrt(disc)) / (2.0 * k1 * ru), ru)
            for _ in range(20 if k2 else 0):
                rd2 = rd * rd
                g = rd - ru * (1.0 + k1 * rd2 + k2 * rd2 * rd2)
                dg = 1.0 - ru * (2.0 * k1 * rd + 4.0 * k2 * rd2 * rd)
                rd = rd - g / np.where(np.abs(dg) > 1e-9, dg, 1e-9)
            factor = np.where(ru > 1e-12, rd / ru, 1.0)
        return (self.cx, self.cy) + u * (factor * self.scale)[:, None]

    def to_dict(self) -> dict:
        return {"cx": self.cx, "cy": self.cy, "scale": self.scale, "k1": self.k1, "k2": self.k2}

    @classmethod
    def from_dict(cls, value: dict) -> Distortion:
        return cls(**{key: float(value[key]) for key in ("cx", "cy", "scale", "k1", "k2")})


def apply_h(H: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Projective map; NaN where the point lands on or behind the horizon (w <= 0)."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    q = np.column_stack((p, np.ones(len(p)))) @ np.asarray(H, dtype=np.float64).T
    w = q[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = q[:, :2] / w[:, None]
    out[w <= 1e-12] = np.nan
    return out


# --------------------------------------------------------------------------------- cameras
class _CameraBase:
    kind: str
    PARAMS: tuple[str, ...]

    def pixels_per_foot(self, points_ft: np.ndarray) -> np.ndarray:
        """Local image scale (px per court ft, geometric mean of both axes)."""
        p = np.asarray(points_ft, dtype=np.float64).reshape(-1, 2)
        base = self.court_to_image(p)
        dx = self.court_to_image(p + (0.5, 0.0)) - base
        dy = self.court_to_image(p + (0.0, 0.5)) - base
        return np.sqrt(np.abs(dx[:, 0] * dy[:, 1] - dx[:, 1] * dy[:, 0]) / 0.25)


@dataclass(frozen=True, eq=False)
class PlanarCamera(_CameraBase):
    """court feet --G--> undistorted pixels --distort--> image pixels."""

    G: np.ndarray
    distortion: Distortion
    kind = "planar"
    PARAMS = (*G_PARAMS, "k1", "k2")

    @property
    def H(self) -> np.ndarray:
        """Undistorted pixels -> court feet."""
        return np.linalg.inv(self.G)

    def image_to_court(self, points_px: np.ndarray) -> np.ndarray:
        return apply_h(self.H, self.distortion.undistort(points_px))

    def court_to_image(self, points_ft: np.ndarray) -> np.ndarray:
        return self.distortion.distort(apply_h(self.G, points_ft))

    def with_G(self, G: np.ndarray) -> PlanarCamera:
        G = np.asarray(G, dtype=np.float64)
        return PlanarCamera(G / G[2, 2], self.distortion)

    def _normalizers(self):
        d = self.distortion
        T_img = np.array([[1 / d.scale, 0, -d.cx / d.scale], [0, 1 / d.scale, -d.cy / d.scale], [0, 0, 1.0]])
        return T_img, np.diag([1 / COURT_SCALE_FT, 1 / COURT_SCALE_FT, 1.0])

    def vector(self, names) -> np.ndarray:
        T_img, T_court = self._normalizers()
        Gn = T_img @ self.G @ np.linalg.inv(T_court)
        values = dict(zip(G_PARAMS, (Gn / Gn[2, 2]).ravel()[:8], strict=True))
        values.update(k1=self.distortion.k1, k2=self.distortion.k2)
        return np.array([values[n] for n in names], dtype=np.float64)

    def with_vector(self, names, values) -> PlanarCamera:
        if not len(names):
            return self
        current = dict(zip(self.PARAMS, self.vector(self.PARAMS), strict=True))
        current.update(zip(names, (float(v) for v in values), strict=True))
        dist = replace(self.distortion, k1=current["k1"], k2=current["k2"])
        T_img, T_court = PlanarCamera(self.G, dist)._normalizers()
        Gn = np.append([current[n] for n in G_PARAMS], 1.0).reshape(3, 3)
        return PlanarCamera(np.linalg.inv(T_img) @ Gn @ T_court, dist)

    def apply_motion(self, M: np.ndarray, free=None) -> PlanarCamera:
        """Predict the next frame: M maps previous-frame pixels to current-frame pixels."""
        return self.with_G(np.asarray(M, dtype=np.float64) @ self.G)

    def to_dict(self) -> dict:
        return {"kind": "planar", "G": self.G.ravel().tolist(), "distortion": self.distortion.to_dict()}


@dataclass(frozen=True, eq=False)
class PanoramaCamera(_CameraBase):
    """Physical camera + cylindrical projection (a crop of a stitched panorama)."""

    position: tuple[float, float, float]
    rvec: tuple[float, float, float]
    f: float
    u0: float
    v0: float
    kind = "panorama"
    PARAMS = PANORAMA_PARAMS

    @property
    def R(self) -> np.ndarray:
        return cv2.Rodrigues(np.asarray(self.rvec, dtype=np.float64))[0]

    def court_to_image(self, points_ft: np.ndarray) -> np.ndarray:
        X = np.asarray(points_ft, dtype=np.float64).reshape(-1, 2)
        world = np.column_stack((X, np.zeros(len(X))))
        d = (world - np.asarray(self.position)) @ self.R.T
        horizontal = np.hypot(d[:, 0], d[:, 2])
        with np.errstate(divide="ignore", invalid="ignore"):
            theta = np.arctan2(d[:, 0], d[:, 2])
            out = np.column_stack((self.u0 + self.f * theta, self.v0 + self.f * d[:, 1] / horizontal))
        out[(np.abs(theta) > 1.75) | (horizontal < 1e-9)] = np.nan
        return out

    def image_to_court(self, points_px: np.ndarray) -> np.ndarray:
        P = np.asarray(points_px, dtype=np.float64).reshape(-1, 2)
        theta = (P[:, 0] - self.u0) / self.f
        t = (P[:, 1] - self.v0) / self.f
        w = np.column_stack((np.sin(theta), t, np.cos(theta))) @ self.R
        with np.errstate(divide="ignore", invalid="ignore"):
            s = -self.position[2] / w[:, 2]
            out = np.asarray(self.position[:2]) + s[:, None] * w[:, :2]
        out[~(s > 0)] = np.nan
        return out

    def vector(self, names) -> np.ndarray:
        values = dict(zip(PANORAMA_PARAMS, (*self.position, *self.rvec, self.f, self.u0, self.v0), strict=True))
        return np.array([values[n] for n in names], dtype=np.float64)

    def with_vector(self, names, values) -> PanoramaCamera:
        if not len(names):
            return self
        v = dict(zip(PANORAMA_PARAMS, self.vector(PANORAMA_PARAMS), strict=True))
        v.update(zip(names, (float(x) for x in values), strict=True))
        return PanoramaCamera(
            (v["x"], v["y"], v["z"]), (v["r0"], v["r1"], v["r2"]), v["f"], v["u0"], v["v0"]
        )

    def apply_motion(self, M: np.ndarray, free=("u0",), center=(0.0, 0.0)) -> PanoramaCamera:
        """A crop shift/zoom: move u0 (and v0/f when free) by M's effect at ``center``."""
        M = np.asarray(M, dtype=np.float64)
        c = np.asarray(center, dtype=np.float64)
        moved = apply_h(M, c[None])[0]
        if not np.isfinite(moved).all():
            return self
        delta = moved - c
        scale = math.sqrt(abs(np.linalg.det(M[:2, :2]))) if "f" in free else 1.0
        return PanoramaCamera(
            self.position,
            self.rvec,
            self.f * scale,
            self.u0 + delta[0] if "u0" in free else self.u0,
            self.v0 + delta[1] if "v0" in free else self.v0,
        )

    def to_dict(self) -> dict:
        return {
            "kind": "panorama",
            "projection": "cylindrical",
            "position": list(self.position),
            "rvec": list(self.rvec),
            "f": self.f,
            "u0": self.u0,
            "v0": self.v0,
        }


@dataclass(frozen=True, eq=False)
class PinholeCamera(_CameraBase):
    """A planar camera described by where it stands, for solving only: ``planar()`` is kept.

    With square pixels and the lens centered on the picture, 7 numbers describe a view and not
    8. That steadies a solve from a few noisy clicks, and views that share a tripod can share
    its position.
    """

    position: tuple[float, float, float]
    rvec: tuple[float, float, float]
    f: float
    image_size: tuple[int, int]
    k1: float = 0.0
    kind = "pinhole"
    PARAMS = PINHOLE_PARAMS

    @cached_property
    def _planar(self) -> PlanarCamera:
        R = cv2.Rodrigues(np.asarray(self.rvec, dtype=np.float64))[0]
        width, height = self.image_size
        K = np.array([[self.f, 0, width / 2], [0, self.f, height / 2], [0, 0, 1.0]])
        # Not divided by G[2, 2], which is 0 or less if center court is beside or behind the
        # camera: apply_h tells the front from the back by the sign.
        G = K @ np.column_stack((R[:, 0], R[:, 1], -R @ np.asarray(self.position)))
        return PlanarCamera(G, Distortion.centered(width, height, self.k1))

    def planar(self) -> PlanarCamera:
        return self._planar

    def court_to_image(self, points_ft: np.ndarray) -> np.ndarray:
        return self._planar.court_to_image(points_ft)

    def image_to_court(self, points_px: np.ndarray) -> np.ndarray:
        return self._planar.image_to_court(points_px)

    def vector(self, names) -> np.ndarray:
        values = dict(zip(PINHOLE_PARAMS, (*self.position, *self.rvec, self.f, self.k1), strict=True))
        return np.array([values[n] for n in names], dtype=np.float64)

    def with_vector(self, names, values) -> PinholeCamera:
        v = dict(zip(PINHOLE_PARAMS, self.vector(PINHOLE_PARAMS), strict=True))
        v.update(zip(names, (float(x) for x in values), strict=True))
        position, rvec = (v["x"], v["y"], v["z"]), (v["r0"], v["r1"], v["r2"])
        return PinholeCamera(position, rvec, v["f"], self.image_size, v["k1"])


Camera = PlanarCamera | PanoramaCamera
CameraModel = PlanarCamera  # backwards-compatible name


def camera_from_dict(value: dict) -> Camera:
    if value["kind"] == "planar":
        return PlanarCamera(
            np.asarray(value["G"], dtype=np.float64).reshape(3, 3),
            Distortion.from_dict(value["distortion"]),
        )
    if value["kind"] == "panorama":
        return PanoramaCamera(
            tuple(value["position"]), tuple(value["rvec"]), value["f"], value["u0"], value["v0"]
        )
    raise ValueError(f"Unknown camera kind {value['kind']!r}")


def look_at_rvec(position, target) -> tuple[float, float, float]:
    """Rodrigues vector (world -> camera; x right, y down, z forward) looking at target."""
    forward = np.asarray(target, dtype=np.float64) - np.asarray(position, dtype=np.float64)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    return tuple(cv2.Rodrigues(np.vstack((right, down, forward)))[0].ravel())


# ------------------------------------------------------------------------ calibration file
class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


Point = tuple[float, float]


class LinePoints(_Model):
    """Pixels on one painted line. ``line`` names a court line (court_model.CourtSpec.lines);
    None means "some straight floor line" (any sport), which only constrains lens shape."""

    line: str | None = None
    points: list[Point] = Field(min_length=2)


class Keyframe(_Model):
    frame_index: int = Field(ge=0)
    timestamp_s: float = Field(ge=0)
    landmarks: dict[str, Point] = Field(default_factory=dict)
    lines: list[LinePoints] = Field(default_factory=list)


class CourtSettings(_Model):
    level: Literal["hs", "ncaa", "nba"] = "hs"
    length_ft: float | None = Field(default=None, gt=60, le=100)
    width_ft: float | None = Field(default=None, ge=30, le=60)

    def spec(self) -> CourtSpec:
        return court_spec(self.level, self.length_ft, self.width_ft)


class CalibrationFile(_Model):
    """Per-video court calibration input (clicked with tracking.calibrate_tool)."""

    schema_version: Literal["court-calibration-1"] = CALIBRATION_SCHEMA
    video: str
    video_sha256: str | None = None
    image_size: tuple[int, int]
    court: CourtSettings = CourtSettings()
    camera_model: CameraKind = "planar"
    # planar only: lens model to fit, or a distortion measured once per camera.
    distortion: DistortionModel = "none"
    distortion_fixed: dict[str, float] | None = None
    # Parameters that may change from frame to frame. planar: all of G; panorama: the
    # crop offset u0 (add "v0" / "f" if the virtual camera also tilts or zooms).
    frame_params: list[str] | None = None
    # Painted-line contrast used to snap and score: black lines are "dark"; painted
    # lanes (a colour boundary) are "edge".
    line_style: LineStyle = "any"
    exclude_lines: list[str] = Field(default_factory=list)
    # Normalized [x0, y0, x1, y1] regions with no court (scoreboard, channel logo, UI).
    ignore_regions: list[tuple[float, float, float, float]] = Field(default_factory=list)
    source: str = "manual"
    notes: str = ""
    keyframes: list[Keyframe] = Field(min_length=1)

    @classmethod
    def load(cls, path) -> CalibrationFile:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))

    def spec(self) -> CourtSpec:
        return self.court.spec()

    def per_frame_params(self) -> tuple[str, ...]:
        if self.frame_params:
            return tuple(self.frame_params)
        return G_PARAMS if self.camera_model == "planar" else ("u0",)

    def ignore_mask(self, width: int | None = None, height: int | None = None) -> np.ndarray:
        """uint8 mask, 255 where court lines may be searched."""
        width = width or self.image_size[0]
        height = height or self.image_size[1]
        mask = np.full((height, width), 255, np.uint8)
        for x0, y0, x1, y1 in self.ignore_regions:
            mask[
                int(y0 * height) : math.ceil(y1 * height),
                int(x0 * width) : math.ceil(x1 * width),
            ] = 0
        return mask


# --------------------------------------------------------------------------- observations
@dataclass
class LineMatches:
    """Court samples (feet) matched to image pixels by ``match_lines``."""

    court: np.ndarray  # (N, 2) feet
    tangent: np.ndarray  # (N, 2) unit court tangents
    image: np.ndarray  # (N, 2) image pixels
    weight: np.ndarray  # (N,)
    names: list[str] = field(default_factory=list)

    @cached_property
    def end(self) -> np.ndarray:
        return np.array([_end(name) for name in self.names])

    @classmethod
    def empty(cls) -> LineMatches:
        z = np.zeros((0, 2))
        return cls(z, z, z, np.zeros(0), [])

    def subset(self, keep: np.ndarray) -> LineMatches:
        keep = np.asarray(keep, dtype=bool)
        return LineMatches(
            self.court[keep],
            self.tangent[keep],
            self.image[keep],
            self.weight[keep],
            [n for n, k in zip(self.names, keep, strict=True) if k],
        )


@dataclass
class ViewObservations:
    landmarks: dict[str, Point] = field(default_factory=dict)
    lines: list[LinePoints] = field(default_factory=list)
    matches: LineMatches = field(default_factory=LineMatches.empty)
    landmark_weight: float = 1.0
    # Weak pull toward a prior camera (used when refining a propagated frame).
    prior: Camera | None = None
    prior_points_ft: np.ndarray | None = None
    prior_weight: float = 0.0


@dataclass
class FitResult:
    cameras: list
    rms_px: float
    landmark_residuals_px: list[dict[str, float]]
    success: bool
    length_ft: float  # the spec's, or the fitted one with ``fit_length``
    # One sigma of the fitted length per pixel of noise; infinite if nothing holds it.
    length_sigma_ft: float = math.inf


def _end(name: str) -> int:
    """-1 for what moves with the left baseline, 1 with the right one, 0 at midcourt.

    The sidelines grow with the court but stay the same line, so they count as 0."""
    return -("left" in name) + ("right" in name)


def _local_scale(camera, points_ft: np.ndarray, normals_ft: np.ndarray) -> np.ndarray:
    a = camera.court_to_image(points_ft)
    b = camera.court_to_image(points_ft + 0.5 * normals_ft)
    return np.linalg.norm(b - a, axis=1) / 0.5


def _view_residuals(
    camera, obs: ViewObservations, spec: CourtSpec, landmarks: dict, longer_ft: float = 0.0
) -> list:
    out = []
    if obs.landmarks:
        names = list(obs.landmarks)
        court = np.array([landmarks[n] for n in names])
        if longer_ft:
            court[:, 0] += [_end(n) * longer_ft / 2 for n in names]
        pred = camera.court_to_image(court)
        out.append(obs.landmark_weight * (pred - np.array([obs.landmarks[n] for n in names])).ravel())
    for group in obs.lines:
        court = camera.image_to_court(np.array(group.points, dtype=np.float64))
        if group.line is None:
            # Straightness on the floor: TLS distances of the back-projected points.
            good = np.isfinite(court).all(axis=1)
            if good.sum() < 3:
                out.append(np.full(len(court), 50.0))
                continue
            center = court[good].mean(axis=0)
            _, _, vt = np.linalg.svd(court[good] - center, full_matrices=False)
            normal = np.repeat(vt[1][None], len(court), axis=0)
            d = (court - center) @ vt[1]
        else:
            line = spec.line(group.line)
            d = line.signed_distance(court)
            normal = line.normal_at(court)
        out.append(d * _local_scale(camera, court, normal))
    m = obs.matches
    if len(m.court):
        court = m.court
        if longer_ft:
            court = court + np.outer(m.end, (longer_ft / 2, 0.0))
        # Both ends of the tangents in one call: this is the inner loop of every fit.
        both = camera.court_to_image(np.vstack((court, court + 0.25 * m.tangent)))
        base = both[: len(court)]
        t = both[len(court) :] - base
        n = np.column_stack((-t[:, 1], t[:, 0]))
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        out.append(m.weight * ((m.image - base) * n).sum(axis=1))
    if obs.prior is not None and obs.prior_weight > 0 and obs.prior_points_ft is not None:
        now = camera.court_to_image(obs.prior_points_ft)
        then = obs.prior.court_to_image(obs.prior_points_ft)
        out.append(obs.prior_weight * (now - then).ravel())
    return out


def _project_many(cameras: list, points_ft: np.ndarray) -> np.ndarray:
    """(B, N, 2) pixels of (B, N, 2) court points, each row through its own camera."""
    X, Y = points_ft[..., 0], points_ft[..., 1]
    if cameras[0].kind == "panorama":
        R = np.stack([c.R for c in cameras])
        position = np.array([c.position for c in cameras])[:, None]
        f, u0, v0 = np.array([(c.f, c.u0, c.v0) for c in cameras]).T[..., None]
        world = np.stack((X, Y, np.zeros_like(X)), axis=-1) - position
        d = world @ R.transpose(0, 2, 1)
        horizontal = np.hypot(d[..., 0], d[..., 2])
        with np.errstate(divide="ignore", invalid="ignore"):
            theta = np.arctan2(d[..., 0], d[..., 2])
            out = np.stack((u0 + f * theta, v0 + f * d[..., 1] / horizontal), axis=-1)
        out[(np.abs(theta) > 1.75) | (horizontal < 1e-9)] = np.nan
        return out
    planar = [c.planar() for c in cameras]
    q = np.stack((X, Y, np.ones_like(X)), axis=-1) @ np.stack([c.G.T for c in planar])
    lens = planar[0].distortion
    center = np.array((lens.cx, lens.cy))
    k1 = np.array([c.distortion.k1 for c in planar])[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = (q[..., :2] / q[..., 2:] - center) / lens.scale
        ru = np.sqrt((u * u).sum(axis=-1))
        # Distortion.distort for k2 = 0, written so that k1 = 0 needs no case of its own.
        rest = 1.0 - 4.0 * k1 * ru * ru
        factor = np.where(rest > 0, 2.0 / (1.0 + np.sqrt(rest)), 0.5 / (k1 * ru * ru))
        out = center + u * (factor * lens.scale)[..., None]
    out[q[..., 2] <= 1e-12] = np.nan
    return out


def _many_residuals(
    cameras: list, obs: ViewObservations, landmarks: dict, longer: np.ndarray
) -> np.ndarray:
    """(B, M) residuals of ``_view_residuals`` for B variants of one view's camera and length."""
    names, m = list(obs.landmarks), obs.matches
    clicked = np.array([landmarks[n] for n in names]).reshape(-1, 2)
    court = np.vstack((clicked, m.court, m.court + 0.25 * m.tangent))
    ends = np.concatenate(([_end(n) for n in names], m.end, m.end))
    points = np.repeat(court[None], len(cameras), axis=0)
    points[..., 0] += longer[:, None] / 2 * ends
    pixels = _project_many(cameras, points)
    split = len(names), len(names) + len(m.court)
    pred, base, ahead = np.split(pixels, split, axis=1)
    target = np.array(list(obs.landmarks.values()), dtype=np.float64).reshape(-1, 2)
    clicks = obs.landmark_weight * (pred - target)
    t = ahead - base
    n = np.stack((-t[..., 1], t[..., 0]), axis=-1)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    lines = m.weight * ((m.image - base) * n).sum(axis=-1)
    return np.concatenate((clicks.reshape(len(cameras), -1), lines), axis=1)


def fit_views(
    spec: CourtSpec,
    views: list[ViewObservations],
    cameras: list,
    per_view: tuple[str, ...],
    shared: tuple[str, ...] = (),
    f_scale_px: float = 2.0,
    max_nfev: int = 400,
    fit_length: bool = False,
) -> FitResult:
    """Fit ``shared`` parameters (one value for all views) and ``per_view`` ones (per view).

    Starts from ``cameras`` (one per view); every other parameter stays fixed. Pixel
    residuals with a soft-L1 loss, so a wrong click or a stray line match costs little.
    ``fit_length`` also fits the court length (landmarks and line matches only).
    """
    landmarks = spec.landmarks()
    for obs in views:
        unknown = set(obs.landmarks) - set(landmarks)
        if unknown:
            raise ValueError(f"Unknown landmark names: {sorted(unknown)}")
    n_shared, n_view = len(shared), len(per_view)
    x0 = np.concatenate(
        [cameras[0].vector(shared)]
        + [cam.vector(per_view) for cam in cameras]
        + [np.zeros(1 if fit_length else 0)]
    )

    def unpack(x):
        out = []
        for i, cam in enumerate(cameras):
            cam = cam.with_vector(shared, x[:n_shared])
            out.append(cam.with_vector(per_view, x[n_shared + i * n_view : n_shared + (i + 1) * n_view]))
        return out

    def fun(x):
        parts = []
        for cam, obs in zip(unpack(x), views, strict=True):
            parts += _view_residuals(cam, obs, spec, landmarks, x[-1] if fit_length else 0.0)
        r = np.concatenate(parts) if parts else np.zeros(1)
        return np.nan_to_num(r, nan=200.0, posinf=200.0, neginf=-200.0)

    def jac(x):
        """The forward differences scipy would take, but in one go, and without moving the
        cameras of the views that a parameter doesn't belong to."""
        steps = np.sqrt(np.finfo(float).eps) * np.where(x < 0, -1.0, 1.0) * np.maximum(1, abs(x))
        steps = (x + steps) - x
        rows = []
        for i, (cam, obs) in enumerate(zip(unpack(x), views, strict=True)):
            own = n_shared + i * n_view
            columns = [*range(n_shared), *range(own, own + n_view)]
            variants = [cam]
            for name, column in zip((*shared, *per_view), columns, strict=True):
                variants.append(cam.with_vector((name,), (x[column] + steps[column],)))
            longer = np.zeros(len(variants))
            if fit_length:
                columns.append(len(x) - 1)
                variants.append(cam)
                longer = np.full(len(variants), x[-1])
                longer[-1] += steps[-1]
            r = np.nan_to_num(
                _many_residuals(variants, obs, landmarks, longer),
                nan=200.0, posinf=200.0, neginf=-200.0,
            )
            block = np.zeros((r.shape[1], len(x)))
            block[:, columns] = ((r[1:] - r[0]) / steps[columns, None]).T
            rows.append(block)
        return np.vstack(rows)

    # Line points and priors, and the homography's parameters, take scipy's slower way.
    batched = all(
        cam.kind != "planar" and not obs.lines and not (obs.prior and obs.prior_weight > 0)
        for cam, obs in zip(cameras, views, strict=True)
    )
    batched = batched and any(obs.landmarks or len(obs.matches.court) for obs in views)
    sigma = math.inf
    if len(x0):
        result = least_squares(
            fun,
            x0,
            jac if batched else "2-point",
            loss="soft_l1",
            f_scale=f_scale_px,
            x_scale="jac",
            max_nfev=max_nfev,
        )
        x, success = result.x, bool(result.success)
        if fit_length:
            # What is left of the length's column once every other parameter has done its best.
            others, own = result.jac[:, :-1], result.jac[:, -1]
            others = others / np.maximum(np.linalg.norm(others, axis=0), 1e-12)
            left = own - others @ np.linalg.lstsq(others, own, rcond=None)[0]
            sigma = 1.0 / max(float(np.linalg.norm(left)), 1e-12)
    else:
        x, success = x0, True
    cams = unpack(x)
    length_ft = spec.length_ft
    if fit_length:
        length_ft += float(x[-1])
        court = replace(spec, length_ft=min(max(length_ft, 61.0), 110.0))
        landmarks = court.landmarks()
    per_view_res = []
    for cam, obs in zip(cams, views, strict=True):
        res = {}
        for name, xy in obs.landmarks.items():
            pred = cam.court_to_image(np.array([landmarks[name]]))[0]
            res[name] = float(np.linalg.norm(pred - np.asarray(xy)))
        per_view_res.append(res)
    r = fun(x)
    rms = float(np.sqrt(np.mean(r * r)))
    return FitResult(cams, rms, per_view_res, success, length_ft, sigma)


# --------------------------------------------------------------------- initial cameras
def planar_from_landmarks(
    spec: CourtSpec, landmarks_px: dict[str, Point], image_size: tuple[int, int], k1: float = 0.0
) -> PlanarCamera:
    if len(landmarks_px) < 4:
        raise ValueError("A planar camera needs at least 4 landmarks to start from")
    model = spec.landmarks()
    names = list(landmarks_px)
    dist = Distortion.centered(*image_size, k1=k1)
    src = np.array([model[n] for n in names], dtype=np.float64)
    dst = dist.undistort(np.array([landmarks_px[n] for n in names], dtype=np.float64))
    G, _ = cv2.findHomography(src, dst, 0)
    if G is None:
        raise ValueError("Landmarks are degenerate (collinear?)")
    return PlanarCamera(G / G[2, 2], dist)


@lru_cache(maxsize=8)
def _panorama_grid(half_length: float, half_width: float, width: int) -> list[PanoramaCamera]:
    grid = []
    for x, back, h, fr in itertools.product(
        np.linspace(-half_length * 0.75, half_length * 0.75, 7),
        (3.0, 10.0, 20.0, 35.0, 60.0),
        (8.0, 15.0, 25.0, 40.0),
        (0.3, 0.5, 0.8),
    ):
        position = (float(x), -half_width - back, h)
        targets = [(tx, 0.0, 0.0) for tx in (-30.0, -15.0, 0.0, 15.0, 30.0)]
        # Level: one heading is enough, because turning the camera only shifts u0.
        targets.append((position[0], 0.0, h))
        for target in targets:
            rvec = look_at_rvec(position, target)
            grid.append(PanoramaCamera(position, rvec, fr * width, 0.0, 0.0))
    return grid


def panorama_from_observations(
    spec: CourtSpec, obs: ViewObservations, image_size: tuple[int, int]
) -> PanoramaCamera:
    """Grid-search a physical camera pose on the near side, then fit all 9 parameters.

    The crop can sit anywhere in the panorama, even with (u0, v0) outside the image, so its
    offset is solved for, not guessed: for every pose (aimed at the floor, or level) and
    focal length it is the median pixel difference between the clicked and the projected
    landmarks. What is left of that difference ranks the poses. Several of the best are
    fitted, because the single best grid pose can still lead into a wrong minimum.
    """
    if not obs.landmarks:
        raise ValueError("A panorama camera needs clicked landmarks to start from")
    width = image_size[0]
    landmarks = spec.landmarks()
    court = np.array([landmarks[n] for n in obs.landmarks])
    clicks = np.array(list(obs.landmarks.values()))
    grid = _panorama_grid(spec.half_length, spec.half_width, width)
    miss = clicks - _project_many(grid, np.repeat(court[None], len(grid), axis=0))
    offsets = np.median(miss, axis=1)
    costs = np.minimum((miss - offsets[:, None]) ** 2, 1e4).sum(axis=(1, 2))
    # Not finite where a clicked landmark is behind the camera.
    best = [i for i in np.argsort(costs, kind="stable") if np.isfinite(costs[i])]
    starts = [grid[i].with_vector(("u0", "v0"), offsets[i]) for i in best[:PANORAMA_STARTS]]
    # A good start converges within 100 evaluations; the cap stops a diverging one.
    fits = [
        fit_views(spec, [obs], [cam], PANORAMA_PARAMS, f_scale_px=3.0, max_nfev=200)
        for cam in starts
    ]
    return min(fits, key=lambda fit: fit.rms_px).cameras[0]


# --------------------------------------------------------------------------- line matching
@dataclass
class MatchStats:
    visible: int
    matched: int
    inliers: int
    median_px: float | None
    # Line name -> (visible, inliers).
    by_line: dict[str, tuple[int, int]] = field(default_factory=dict)

    @property
    def alignment(self) -> float:
        """Share of visible model-line samples that sit on a painted line (0..1)."""
        return self.inliers / self.visible if self.visible else 0.0


def match_lines(
    gray: np.ndarray,
    camera,
    spec: CourtSpec,
    style: LineStyle = "any",
    search_px: float = 12.0,
    spacing_ft: float = 1.0,
    mask: np.ndarray | None = None,
    exclude: tuple[str, ...] = (),
    inlier_px: float | None = None,
    min_contrast: float = 6.0,
    only: tuple[str, ...] | None = None,
    away_from: list[tuple[Point, float]] | None = None,
) -> tuple[LineMatches, MatchStats]:
    """Search across each projected model line for the painted line.

    For every sample of every model line (``spacing_ft`` apart) the intensity profile
    across the projected line is read; the strongest response of the requested kind
    (dark ridge, bright ridge or edge) within ``search_px`` becomes a match. Samples
    off-image, behind the camera or under ``mask == 0`` (players, overlays) are not
    "visible" and do not count against the alignment score. ``only`` keeps some lines;
    ``away_from`` drops samples within a radius (feet) of given court points.
    """
    height, width = gray.shape[:2]
    gray = gray.astype(np.float32)
    inlier_px = inlier_px if inlier_px is not None else max(1.5, height / 540.0)
    pts, tans, names = spec.sample_lines(spacing_ft, exclude)
    keep = np.ones(len(pts), dtype=bool)
    if only is not None:
        keep &= np.isin(np.asarray(names), list(only))
    for center, radius in away_from or ():
        keep &= np.linalg.norm(pts - np.asarray(center), axis=1) > radius
    pts, tans, names = pts[keep], tans[keep], [n for n, k in zip(names, keep, strict=True) if k]
    if not len(pts):
        return LineMatches.empty(), MatchStats(0, 0, 0, None)
    proj = camera.court_to_image(pts)
    ahead = camera.court_to_image(pts + 0.25 * tans)
    t_img = ahead - proj
    t_norm = np.linalg.norm(t_img, axis=1)
    n_img = np.column_stack((-t_img[:, 1], t_img[:, 0])) / np.maximum(t_norm, 1e-9)[:, None]
    margin = search_px + 3
    with np.errstate(invalid="ignore"):
        ok = (
            np.isfinite(proj).all(axis=1)
            & np.isfinite(ahead).all(axis=1)
            & (t_norm > 0.05)
            & (proj[:, 0] >= margin)
            & (proj[:, 0] < width - margin)
            & (proj[:, 1] >= margin)
            & (proj[:, 1] < height - margin)
        )
    if mask is not None and ok.any():
        xi = np.clip(np.rint(proj[ok, 0]).astype(int), 0, width - 1)
        yi = np.clip(np.rint(proj[ok, 1]).astype(int), 0, height - 1)
        idx = np.flatnonzero(ok)
        ok[idx[mask[yi, xi] == 0]] = False
    idx = np.flatnonzero(ok)
    if not len(idx):
        return LineMatches.empty(), MatchStats(0, 0, 0, None)
    # Line half-width in pixels: 2 in of paint (0.167 ft) times the local scale.
    ppf = t_norm[idx] / 0.25
    half = np.clip(np.rint(0.6 * 0.167 * ppf + 1.0), 1, 6).astype(int)
    S = math.ceil(search_px)
    # Read a window wide enough that the line occupies a minority of it, so the median
    # response is a fair background level even when the peak search is narrow.
    R = max(S, 16)
    pad = 7
    offsets = np.arange(-R - pad, R + pad + 1, dtype=np.float32)
    map_x = (proj[idx, 0, None] + offsets[None] * n_img[idx, 0, None]).astype(np.float32)
    map_y = (proj[idx, 1, None] + offsets[None] * n_img[idx, 1, None]).astype(np.float32)
    prof = cv2.remap(gray, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    center = np.arange(pad, pad + 2 * R + 1)
    rows = np.arange(len(idx))[:, None]
    hc = half[:, None]
    ridge = prof[:, pad : pad + 2 * R + 1] - 0.5 * (
        prof[rows, center[None] - hc] + prof[rows, center[None] + hc]
    )
    edge = np.abs(prof[:, pad + 1 : pad + 2 * R + 2] - prof[:, pad - 1 : pad + 2 * R]) * 0.5
    score_all = {
        "dark": -ridge,
        "bright": ridge,
        "edge": edge,
        "any": np.maximum(np.abs(ridge), edge),
    }[style]
    background = np.median(np.abs(score_all), axis=1)
    score = score_all[:, R - S : R + S + 1]
    o = offsets[pad + R - S : pad + R + S + 1]
    peak = (score * (1.0 - 0.4 * (o / max(S, 1)) ** 2)[None]).argmax(axis=1)
    rng = np.arange(len(idx))
    peak_score = score[rng, peak]
    good = (peak_score >= min_contrast) & (peak_score >= 2.5 * background + 1e-6)
    # Sub-pixel peak by a parabola through the neighbours.
    inner = (peak > 0) & (peak < 2 * S)
    pk = np.clip(peak, 1, max(2 * S - 1, 1))
    a, b = score[rng, pk - 1], score[rng, pk]
    c = score[rng, np.minimum(pk + 1, 2 * S)]
    denom = a - 2 * b + c
    sub = np.where(inner & (np.abs(denom) > 1e-6), 0.5 * (a - c) / np.where(denom == 0, 1, denom), 0.0)
    offset = o[peak] + np.clip(sub, -0.5, 0.5)
    sel = idx[good]
    image = proj[sel] + offset[good, None] * n_img[sel]
    dist = np.abs(offset[good])
    matches = LineMatches(pts[sel], tans[sel], image, np.ones(len(sel)), [names[i] for i in sel])
    shown = [names[i] for i in idx]
    near = np.zeros(len(idx), dtype=bool)
    near[np.flatnonzero(good)] = dist <= inlier_px
    by_line = {n: (0, 0) for n in shown}
    for name, inlier in zip(shown, near, strict=True):
        seen, on = by_line[name]
        by_line[name] = (seen + 1, on + int(inlier))
    stats = MatchStats(
        visible=len(idx),
        matched=int(good.sum()),
        inliers=int((dist <= inlier_px).sum()),
        median_px=float(np.median(dist)) if len(dist) else None,
        by_line=by_line,
    )
    return matches, stats


def default_searches(height: int, coarse: bool = False) -> tuple[float, ...]:
    scale = max(height / 1080.0, 0.34)
    steps = (80.0, 50.0, 30.0, 18.0, 10.0, 6.0, 4.0) if coarse else (24.0, 14.0, 8.0, 5.0)
    return tuple(s * scale for s in steps)


def refine_camera(
    gray: np.ndarray,
    camera,
    spec: CourtSpec,
    style: LineStyle = "any",
    free: tuple[str, ...] | None = None,
    landmarks: dict[str, Point] | None = None,
    lines: list[LinePoints] | None = None,
    mask: np.ndarray | None = None,
    exclude: tuple[str, ...] = (),
    searches_px: tuple[float, ...] | None = None,
    prior_weight: float = 0.05,
    spacing_ft: float = 1.0,
    away_from: list[tuple[Point, float]] | None = None,
    landmark_weight: float = 0.3,
):
    """Snap a camera onto the painted lines of one frame, coarse to fine.

    ``free`` names the parameters to adjust (default: G for planar, u0 for panorama).
    The prior keeps the camera from sliding along when only one or two lines are seen.
    """
    if free is None:
        free = G_PARAMS if camera.kind == "planar" else ("u0",)
    searches = searches_px or default_searches(gray.shape[0])
    current = camera
    for search in searches:
        matches, _ = match_lines(
            gray, current, spec, style, search, spacing_ft, mask, exclude, away_from=away_from
        )
        if len(matches.court) < max(6, 2 * len(free)):
            break
        anchors = matches.court[:: max(1, len(matches.court) // 12)]
        obs = ViewObservations(
            landmarks=dict(landmarks or {}),
            lines=list(lines or []),
            matches=matches,
            landmark_weight=landmark_weight,
            prior=camera,
            prior_points_ft=anchors,
            prior_weight=prior_weight,
        )
        current = fit_views(
            spec, [obs], [current], tuple(free), f_scale_px=max(1.0, search / 4)
        ).cameras[0]
    stats = alignment(gray, current, spec, style, mask, exclude, away_from)
    return current, stats


def alignment(
    gray: np.ndarray,
    camera,
    spec: CourtSpec,
    style: LineStyle = "any",
    mask: np.ndarray | None = None,
    exclude: tuple[str, ...] = (),
    away_from=None,
) -> MatchStats:
    search = max(3.0, 4 * gray.shape[0] / 1080.0)
    return match_lines(gray, camera, spec, style, search, 1.0, mask, exclude, away_from=away_from)[1]


# ------------------------------------------------------------------ measured landmarks
def _fit_line(points: np.ndarray):
    center = points.mean(axis=0)
    _, sv, vt = np.linalg.svd(points - center, full_matrices=False)
    rms = sv[1] / math.sqrt(len(points))
    return center, vt[0], float(rms)


def _fit_circle(points: np.ndarray):
    x, y = points[:, 0], points[:, 1]
    A = np.column_stack((x, y, np.ones(len(x))))
    sol, *_ = np.linalg.lstsq(A, x * x + y * y, rcond=None)
    cx, cy = sol[0] / 2, sol[1] / 2
    r = math.sqrt(max(sol[2] + cx * cx + cy * cy, 0.0))
    rms = float(np.sqrt(np.mean((np.hypot(x - cx, y - cy) - r) ** 2)))
    return np.array([cx, cy]), r, rms


def measure_landmarks(
    gray: np.ndarray,
    camera,
    spec: CourtSpec,
    style: LineStyle = "any",
    mask: np.ndarray | None = None,
    radius_ft: float = 7.0,
    min_points: int = 5,
    max_rms_ft: float = 0.35,
    search_px: float | None = None,
) -> dict[str, Point]:
    """Find painted line crossings in the image (test points for a roughly right camera).

    Each landmark in ``CourtSpec.landmark_lines`` is the crossing of two painted lines.
    Both lines are matched densely within ``radius_ft`` of the expected crossing, the
    matched pixels are mapped to the floor, a line (or circle) is fitted to each and the
    crossing is mapped back to pixels. Crossings with too few or too scattered matches
    (occluded by players, faded paint) are skipped.
    """
    model = spec.landmarks()
    search = search_px or max(3.0, 5 * gray.shape[0] / 1080.0)
    out = {}
    for name, (a, b) in spec.landmark_lines().items():
        X = np.asarray(model[name])
        img = camera.court_to_image(X[None])[0]
        h, w = gray.shape[:2]
        if not np.isfinite(img).all() or not (0 <= img[0] < w and 0 <= img[1] < h):
            continue
        fits = []
        for line_name in (a, b):
            matches, _ = match_lines(
                gray, camera, spec, style, search, 0.25, mask, only=(line_name,)
            )
            if not len(matches.court):
                break
            near = np.linalg.norm(matches.court - X, axis=1) <= radius_ft
            court = camera.image_to_court(matches.image[near])
            court = court[np.isfinite(court).all(axis=1)]
            if len(court) < min_points:
                break
            line = spec.line(line_name)
            if line.kind == "segment":
                c, d, rms = _fit_line(court)
                fits.append(("segment", c, d, rms))
            else:
                c, r, rms = _fit_circle(court)
                fits.append(("arc", c, r, rms))
            if rms > max_rms_ft:
                break
        if len(fits) != 2 or any(f[3] > max_rms_ft for f in fits):
            continue
        point = _intersect(fits[0], fits[1], X)
        if point is None or np.linalg.norm(point - X) > radius_ft:
            continue
        pixel = camera.court_to_image(point[None])[0]
        if np.isfinite(pixel).all():
            out[name] = (float(pixel[0]), float(pixel[1]))
    return out


def _intersect(f1, f2, near: np.ndarray):
    if f1[0] == "arc":
        f1, f2 = f2, f1
    if f1[0] == "segment" and f2[0] == "segment":
        c1, d1, c2, d2 = f1[1], f1[2], f2[1], f2[2]
        A = np.column_stack((d1, -d2))
        if abs(np.linalg.det(A)) < 1e-6:
            return None
        t = np.linalg.solve(A, c2 - c1)
        return c1 + t[0] * d1
    if f1[0] == "segment" and f2[0] == "arc":
        c, d, center, r = f1[1], f1[2], f2[1], f2[2]
        oc = c - center
        b = 2 * (d @ oc)
        cc = oc @ oc - r * r
        disc = b * b - 4 * cc
        if disc < 0:
            return None
        roots = [(-b + s * math.sqrt(disc)) / 2 for s in (1, -1)]
        points = [c + t * d for t in roots]
        return min(points, key=lambda p: np.linalg.norm(p - near))
    return None


def held_out_errors(
    gray: np.ndarray,
    camera,
    spec: CourtSpec,
    measured: dict[str, Point],
    style: LineStyle = "any",
    free: tuple[str, ...] | None = None,
    mask: np.ndarray | None = None,
    exclude_radius_ft: float = 8.0,
    refit: bool = True,
    searches_px: tuple[float, ...] | None = None,
    prior_weight: float = 0.05,
) -> list[dict]:
    """Leave-one-out error in feet at each measured landmark.

    For each landmark the camera is re-snapped WITHOUT the line evidence within
    ``exclude_radius_ft`` of it, then the measured pixel is mapped to the floor and
    compared with the landmark's true court position. ``refit=False`` scores
    ``camera`` as given (e.g. a reference calibration reused unchanged).

    This is the precision of a camera known to be right, not a test that it is right:
    ``measure_landmarks`` looks for crossings only next to where ``camera`` puts them, so a
    wrong camera agrees with itself. ``solution_problems`` is the check for that.
    """
    model = spec.landmarks()
    rows = []
    for name, pixel in measured.items():
        X = np.asarray(model[name])
        cam = camera
        if refit:
            cam, _ = refine_camera(
                gray,
                camera,
                spec,
                style,
                free,
                mask=mask,
                searches_px=searches_px or default_searches(gray.shape[0])[-3:],
                away_from=[(tuple(X), exclude_radius_ft)],
                prior_weight=prior_weight,
            )
        court = cam.image_to_court(np.array([pixel]))[0]
        rows.append(
            {
                "landmark": name,
                "pixel": [round(pixel[0], 1), round(pixel[1], 1)],
                "error_ft": float(np.linalg.norm(court - X)) if np.isfinite(court).all() else None,
            }
        )
    rows.sort(key=lambda r: -(r["error_ft"] if r["error_ft"] is not None else 1e9))
    return rows


def error_summary(errors_ft) -> dict:
    e = np.asarray([v for v in errors_ft if v is not None], dtype=np.float64)
    e = e[np.isfinite(e)]
    if not len(e):
        return {"count": 0, "median_ft": None, "p90_ft": None, "max_ft": None}
    return {
        "count": len(e),
        "median_ft": round(float(np.median(e)), 3),
        "p90_ft": round(float(np.percentile(e, 90)), 3),
        "max_ft": round(float(e.max()), 3),
    }


# ------------------------------------------------------------------------- drawing
def draw_court(
    image: np.ndarray,
    camera,
    spec: CourtSpec,
    color=(0, 255, 255),
    thickness: int = 1,
    spacing_ft: float = 0.25,
) -> np.ndarray:
    """Project every court line into the image for visual checks."""
    out = image.copy()
    h, w = out.shape[:2]
    for line in spec.lines():
        pts, _ = line.sample(spacing_ft)
        img = camera.court_to_image(pts)
        with np.errstate(invalid="ignore"):
            good = np.isfinite(img).all(axis=1)
            good &= (np.abs(img[:, 0]) < 4 * w) & (np.abs(img[:, 1]) < 4 * h)
        for run in np.split(np.arange(len(img)), np.flatnonzero(~good)):
            run = run[good[run]]
            if len(run) >= 2:
                cv2.polylines(
                    out, [np.rint(img[run]).astype(np.int32)], False, color, thickness, cv2.LINE_AA
                )
    return out


# --------------------------------------------------------------------- solving a file
@dataclass
class KeyframeSolution:
    """One solved keyframe. Callers must refuse the camera if ``problems`` is not empty."""

    frame_index: int
    timestamp_s: float
    camera: object
    alignment: float
    initial_rms_px: float
    click_errors_ft: dict[str, float | None]  # see click_errors
    problems: list[str]  # see solution_problems


def click_errors(
    camera, spec: CourtSpec, landmarks_px: dict[str, Point]
) -> dict[str, float | None]:
    """Feet from each clicked pixel, mapped to the floor, to the landmark it names.

    None where no camera above the floor could have seen the click: the pixel is above the
    horizon, the landmark is behind the camera, or the court comes out mirrored (which fits
    clicks with left and right mixed up, but only from under the floor).
    """
    model = spec.landmarks()
    out = {}
    for name, pixel in landmarks_px.items():
        X = np.array([model[name]])
        error = float(np.linalg.norm(camera.image_to_court(np.array([pixel])) - X))
        base, right, far = camera.court_to_image(X + [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5)])
        dx, dy = right - base, far - base
        # Negative from above, as image y points down; positive if mirrored, NaN if behind.
        from_above = dx[0] * dy[1] - dx[1] * dy[0] < 0
        out[name] = error if from_above and math.isfinite(error) else None
    return out


def solution_problems(line_alignment: float, errors_ft: dict[str, float | None]) -> list[str]:
    """Reasons to refuse a solved camera, in plain words; empty when it passes.

    The checks cover for each other. A camera can match the clicks and still miss the painted
    lines, and one that collapses the court onto a single dark line aligns almost perfectly.
    ``held_out_errors`` replaces none of them: it scored a wrong g001 camera at 0.2 ft.
    """
    problems = []
    if line_alignment < MIN_LINE_ALIGNMENT:
        problems.append(
            f"only {line_alignment:.1%} of the projected court lines lie on painted lines "
            f"(at least {MIN_LINE_ALIGNMENT:.0%} needed); check the clicks and the court length"
        )
    if not errors_ft:
        problems.append("no clicked landmarks to check the camera against")
        return problems
    unseen = [name for name, error in errors_ft.items() if error is None]
    if unseen:
        problems.append(
            "no camera above the floor could see these landmarks where they were clicked "
            f"(names mixed up, such as left and right?): {', '.join(unseen)}"
        )
    errors = np.array([math.inf if error is None else error for error in errors_ft.values()])
    if np.median(errors) > MAX_MEDIAN_CLICK_ERROR_FT:
        bad = int((errors > MAX_MEDIAN_CLICK_ERROR_FT).sum())
        problems.append(
            f"the median click error is above {MAX_MEDIAN_CLICK_ERROR_FT:g} ft: {bad} of "
            f"{len(errors)} clicked landmarks land further than that from their court position"
        )
    return problems


def views_from_file(cal: CalibrationFile) -> list[ViewObservations]:
    return [
        ViewObservations(landmarks=dict(k.landmarks), lines=list(k.lines)) for k in cal.keyframes
    ]


def fixed_distortion(cal: CalibrationFile) -> Distortion | None:
    if cal.distortion_fixed is None:
        return None
    base = Distortion.centered(*cal.image_size)
    return replace(
        base,
        k1=float(cal.distortion_fixed.get("k1", 0.0)),
        k2=float(cal.distortion_fixed.get("k2", 0.0)),
    )


def solve_calibration(
    cal: CalibrationFile, grays: dict[int, np.ndarray], masks: dict[int, np.ndarray] | None = None
) -> list[KeyframeSolution]:
    """Clicks (+ keyframe images) -> one snapped camera per keyframe. Non-interactive.

    Planar: per-keyframe G, shared lens distortion if requested. Panorama: one physical
    camera (position, orientation, focal length) shared by every keyframe, plus each
    keyframe's crop offset.

    A solve always returns cameras, right or wrong: check each solution's ``problems``.
    """
    spec = cal.spec()
    views = views_from_file(cal)
    exclude = tuple(cal.exclude_lines)
    if cal.camera_model == "planar":
        fixed = fixed_distortion(cal)
        k_names = () if fixed else {"none": (), "division": ("k1",), "division2": ("k1", "k2")}[
            cal.distortion
        ]
        cams = [
            planar_from_landmarks(spec, v.landmarks, cal.image_size) for v in views
        ]
        if fixed:
            cams = [PlanarCamera(c.G, fixed) for c in cams]
        fit = fit_views(spec, views, cams, G_PARAMS, k_names, f_scale_px=3.0)
        per_view, shared = G_PARAMS, k_names
    else:
        first = panorama_from_observations(spec, views[0], cal.image_size)
        cams = [first] * len(views)
        crop = cal.per_frame_params()
        shared = tuple(p for p in PANORAMA_PARAMS if p not in crop)
        fit = fit_views(spec, views, cams, crop, shared, f_scale_px=3.0, max_nfev=2000)
        per_view = crop
    cams = fit.cameras
    # Snap to the painted lines, coarse to fine: keyframes jointly, then each alone.
    # The fine passes run again because the wide ones also catch other lines and can leave
    # the camera out of reach of the last, narrow searches.
    height = cal.image_size[1]
    for search in default_searches(height, coarse=True) + default_searches(height):
        snapped_views = []
        for cam, view, kf in zip(cams, views, cal.keyframes, strict=True):
            gray = grays[kf.frame_index]
            mask = (masks or {}).get(kf.frame_index)
            matches, _ = match_lines(gray, cam, spec, cal.line_style, search, 1.0, mask, exclude)
            snapped_views.append(
                ViewObservations(
                    landmarks=view.landmarks, lines=view.lines, matches=matches, landmark_weight=0.3
                )
            )
        cams = fit_views(
            spec, snapped_views, cams, per_view, shared, f_scale_px=max(1.0, search / 4)
        ).cameras
    out = []
    for cam, kf in zip(cams, cal.keyframes, strict=True):
        stats = alignment(
            grays[kf.frame_index], cam, spec, cal.line_style, (masks or {}).get(kf.frame_index), exclude
        )
        errors = click_errors(cam, spec, kf.landmarks)
        problems = solution_problems(stats.alignment, errors)
        out.append(
            KeyframeSolution(
                kf.frame_index, kf.timestamp_s, cam, stats.alignment, fit.rms_px, errors, problems
            )
        )
    return out
