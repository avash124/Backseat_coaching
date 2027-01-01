"""The camera of every frame, carried from the clicked frames through the whole film.

An operated camera stands still and only turns and zooms, so for ``planar`` solutions this
module works with four numbers per frame (``TURN``) and one position and lens for the film. Eight
free homography numbers can bend a court onto the wrong lines; these four can't, which is what
keeps wrong cameras out. A ``panorama`` camera has its solution's ``frame_params``. Either way:

1. Survey: pictures from all over the film are matched with the clicked ones by their features
   and snapped to the painted lines. They become the library of known views, and position and lens
   are fitted to many of them at once, where the clicks saw one or two.
2. One pass over the film: camera_motion.json carries the camera from snap to snap. After a cut,
   or when the lines stop fitting, the view is looked up in the library again.
3. Frames between two snaps get the blend of both, carried to them. Whatever no snap vouches for
   is left out: a missing frame is a gap, a wrong one is a lie.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import islice, pairwise, zip_longest
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from tracking.artifacts import tracks_writer
from tracking.calibration import (
    Camera,
    MatchStats,
    PanoramaCamera,
    PinholeCamera,
    PlanarCamera,
    ViewObservations,
    camera_from_dict,
    default_searches,
    fit_views,
    match_lines,
    refine_camera,
)
from tracking.config import DecodeConfig, RegistrationConfig
from tracking.court_model import CourtSpec
from tracking.court_solve import solution_camera, solution_spec
from tracking.decode import VideoReader, read_frames_at
from tracking.motion import CameraMotion, apply_homography, downscale, motion_mask, to_gray
from tracking.schemas import (
    CourtDimensions,
    CourtGap,
    CourtSolution,
    GapReason,
    RegisteredFrame,
    RegistrationArtifact,
    SolvedFrame,
)

TURN = ("r0", "r1", "r2", "f")
PLACE = ("x", "y", "z", "k1")
FilmCamera = PinholeCamera | PanoramaCamera


# ------------------------------------------------------------------------------ cameras
def pinhole_from_planar(planar: PlanarCamera, spec: CourtSpec, size: tuple[int, int]):
    """Where a planar camera stands, by the picture it takes."""
    d = planar.distortion
    A = np.array([[1, 0, -d.cx], [0, 1, -d.cy], [0, 0, 1.0]]) @ planar.G
    a, b = A[:, 0], A[:, 1]
    # The court's axes are at right angles and equally long, which gives the focal length.
    p = np.array([a[0] * b[0] + a[1] * b[1], a[0] ** 2 + a[1] ** 2 - b[0] ** 2 - b[1] ** 2])
    q = np.array([a[2] * b[2], a[2] ** 2 - b[2] ** 2])
    f = float(np.sqrt(max((p @ p) / max(-(p @ q), 1e-12), 1.0)))
    B = np.diag((1 / f, 1 / f, 1.0)) @ A
    B /= (np.linalg.norm(B[:, 0]) + np.linalg.norm(B[:, 1])) / 2
    u, _, vt = np.linalg.svd(np.column_stack((B[:, 0], B[:, 1], np.cross(B[:, 0], B[:, 1]))))
    R = u @ vt
    start = PinholeCamera(tuple(-R.T @ B[:, 2]), _rvec(R), f, size, d.k1)
    return _as_seen_by(planar, start, (*TURN, "x", "y", "z"), spec, size)


def _as_seen_by(camera, start: PinholeCamera, free, spec: CourtSpec, size) -> PinholeCamera:
    """``start`` with ``free`` changed so that it shows the court where ``camera`` does."""
    width, height = size
    grid = np.array(
        [[x, y] for x in np.linspace(0, width, 9) for y in np.linspace(0.2 * height, height, 9)]
    )
    floor = camera.image_to_court(grid)
    floor = floor[spec.contains(floor, 5.0)]
    view = ViewObservations(prior=camera, prior_points_ft=floor, prior_weight=1.0)
    return fit_views(spec, [view], [start], free).cameras[0]


def _rvec(R: np.ndarray) -> tuple[float, float, float]:
    return tuple(float(v) for v in cv2.Rodrigues(R)[0].ravel())


def moved(camera: FilmCamera, source: np.ndarray, target: np.ndarray, free) -> FilmCamera:
    """The camera after a movement that took picture points from ``source`` to ``target``.

    Fits pixels, not the numbers of a homography: a perspective term too small to see in the
    picture would otherwise turn the camera by a degree.
    """
    if camera.kind == "panorama":
        now = camera.vector(("u0", "v0", "f"))
        rays = (source - now[:2]) / now[2]
        ones, zeros = np.ones(len(rays)), np.zeros(len(rays))
        A = np.vstack(
            (np.stack((ones, zeros, rays[:, 0]), 1), np.stack((zeros, ones, rays[:, 1]), 1))
        )
        k = [("u0", "v0", "f").index(name) for name in free]
        rest = target.T.ravel() - A @ now
        return camera.with_vector(free, now[k] + np.linalg.lstsq(A[:, k], rest, rcond=None)[0])
    distortion = camera.planar().distortion
    centre = (distortion.cx, distortion.cy)
    source, target = distortion.undistort(source) - centre, distortion.undistort(target) - centre
    f = camera.f
    rays = np.column_stack((source / f, np.ones(len(source))))
    turn = np.eye(3)
    for _ in range(3):
        X, Y, Z = (rays @ turn.T).T
        u, v = f * X / Z, f * Y / Z
        J = np.vstack(
            (
                np.column_stack((-u * v / f, f + u * u / f, -v, u / f)),
                np.column_stack((-f - v * v / f, u * v / f, u, v / f)),
            )
        )
        rest = np.concatenate((target[:, 0] - u, target[:, 1] - v))
        step = np.linalg.lstsq(J, rest, rcond=None)[0]
        turn = cv2.Rodrigues(step[:3])[0] @ turn
        f += float(step[3])
    r = _rvec(turn @ cv2.Rodrigues(np.asarray(camera.rvec, np.float64))[0])
    return camera.with_vector(TURN, (*r, f))


# ------------------------------------------------------------------------- one film's court
@dataclass
class Picture:
    """What is kept of a picture to find it, and others by it."""

    gray: np.ndarray
    lines_mask: np.ndarray
    points: np.ndarray
    descriptors: np.ndarray | None


@dataclass
class Snap:
    camera: FilmCamera
    stats: MatchStats


class CourtFinder:
    """Snaps cameras to the painted lines, and finds lost views in a library of known ones."""

    def __init__(self, solution: CourtSolution, config: RegistrationConfig):
        self.solution, self.config = solution, config
        self.spec = solution_spec(solution)
        self.width, self.height = solution.image_size
        self.free = solution.frame_params if solution.camera_model == "panorama" else TURN
        x, y = np.array([0.1, 0.5, 0.9]) * self.width, np.array([0.1, 0.5, 0.9]) * self.height
        self.grid = np.array([[a, b] for a in x for b in y])
        self.sift = cv2.SIFT_create(config.features)
        self.library: list[tuple[Picture, FilmCamera]] = []
        self.min_alignment = config.min_alignment
        self.floor = FloorColor()

    def picture(self, image: np.ndarray, people, overlays) -> Picture:
        gray = to_gray(image)
        scale = min(1.0, self.config.feature_width / self.width)
        # Feature patches reach over the edge of a box, line samples don't.
        mask = motion_mask(gray.shape, people, overlays, 0.15)
        found, descriptors = self.sift.detectAndCompute(
            downscale(gray, scale), downscale(mask, scale, nearest=True)
        )
        points = np.array([p.pt for p in found], np.float64).reshape(-1, 2) / scale
        return Picture(gray, self.lines_mask(gray, people, overlays), points, descriptors)

    def lines_mask(self, gray: np.ndarray, people, overlays) -> np.ndarray:
        return motion_mask(gray.shape, people, overlays, 0.05)

    def carried(self, camera: FilmCamera, M: np.ndarray) -> FilmCamera:
        return moved(camera, self.grid, apply_homography(M, self.grid), self.free)

    def parameters(self, camera: FilmCamera) -> np.ndarray:
        """What the artifact keeps of a frame's camera."""
        kept = camera.planar() if camera.kind == "pinhole" else camera
        return kept.vector(self.solution.frame_params)

    def base_camera(self) -> Camera:
        camera = self.library[0][1]
        return camera.planar() if camera.kind == "pinhole" else camera

    def distance_ft(self, one: FilmCamera, other: FilmCamera) -> float:
        """How far apart two cameras put the same picture points of the floor."""
        a, b = one.image_to_court(self.grid), other.image_to_court(self.grid)
        near = self.spec.contains(a, 5.0) | self.spec.contains(b, 5.0)
        apart = np.linalg.norm(a - b, axis=1)[near]
        return float(np.median(apart)) if np.isfinite(apart).any() else np.inf

    def snap(self, gray, mask, camera: FilmCamera, *, wide: bool) -> Snap:
        searches = default_searches(self.height, coarse=True)[1:] if wide else None
        snapped, stats = refine_camera(
            gray,
            camera,
            self.spec,
            self.solution.line_style,
            self.free,
            mask=mask,
            exclude=self.solution.exclude_lines,
            searches_px=searches or default_searches(self.height)[-2:],
        )
        return Snap(snapped, stats)

    def fits(self, snap: Snap) -> bool:
        return (
            snap.stats.visible >= self.config.min_visible_ft
            and snap.stats.alignment >= self.min_alignment
        )

    def look_up(self, picture: Picture, library=None) -> Snap | None:
        """The picture's camera by the known view it shares most with, if the lines agree."""
        candidates = []
        if picture.descriptors is None or len(picture.descriptors) < 2:
            return None
        for known, camera in self.library if library is None else library:
            if known.descriptors is None or len(known.descriptors) < 2:
                continue
            pairs = cv2.BFMatcher().knnMatch(picture.descriptors, known.descriptors, k=2)
            pairs = [a for a, b in pairs if a.distance < 0.75 * b.distance]
            if len(pairs) < self.config.min_matches:
                continue
            source = known.points[[m.trainIdx for m in pairs]]
            target = picture.points[[m.queryIdx for m in pairs]]
            H, inliers = cv2.findHomography(source, target, cv2.RANSAC, 3 * self.width / 960)
            if H is None or inliers.sum() < self.config.min_matches:
                continue
            keep = inliers.ravel() > 0
            candidates.append((int(keep.sum()), camera, source[keep], target[keep]))
        candidates.sort(key=lambda candidate: -candidate[0])
        for _, camera, source, target in candidates[:2]:
            start = moved(camera, source, target, self.free)
            snap = self.snap(picture.gray, picture.lines_mask, start, wide=True)
            if self.fits(snap):
                return snap
        return None

    def sweep(self, gray, mask, camera: PanoramaCamera) -> Snap | None:
        """The panorama camera with its crop moved to where the lines fit best."""
        corners = camera.court_to_image(self.spec.outline())[:, 0] - camera.u0
        step = 20.0 * self.height / 1080
        tried = []
        for u0 in np.arange(-corners.max(), self.width - corners.min(), step):
            start = camera.with_vector(("u0",), (u0,))
            _, stats = match_lines(
                gray,
                start,
                self.spec,
                self.solution.line_style,
                step / 2 + 2,
                3.0,
                mask,
                self.solution.exclude_lines,
                inlier_px=step / 2,
            )
            if 3 * stats.visible >= self.config.min_visible_ft:
                tried.append((stats.alignment, start))
        tried.sort(key=lambda one: -one[0])
        snaps = [self.snap(gray, mask, start, wide=True) for _, start in tried[:5]]
        good = [snap for snap in snaps if self.fits(snap)]
        return max(good, key=lambda snap: snap.stats.alignment, default=None)

    def is_new(self, camera: FilmCamera) -> bool:
        """Whether the library has no view like this one."""
        if len(self.library) >= 2 * self.config.library_views:
            return False
        shown = self.width / camera.f
        for _, known in self.library:
            turned = abs(_heading(known) - _heading(camera)) / shown
            if turned < 0.3 and abs(np.log(known.f / camera.f)) < 0.3:
                return False
        return True

    def survey(self, pictures: list[Picture], clicked: list[Picture]) -> int:
        """Fill the library: the clicked views, then every picture that leads on from them."""
        for index, picture in enumerate(clicked):
            camera = solution_camera(self.solution, index)
            if camera.kind == "planar":
                camera = pinhole_from_planar(camera, self.spec, (self.width, self.height))
            self.library.append((picture, camera))
        self._settle()
        lost, new = pictures, self.library
        while lost and new:
            found, still_lost = [], []
            for picture in lost:
                snap = self.look_up(picture, new)
                if snap is None:
                    still_lost.append(picture)
                else:
                    found.append((picture, snap.camera))
            self.library = self.library + found
            lost, new = still_lost, found
        found = len(self.library) - len(clicked)
        self._settle()
        self.clicked = [camera for _, camera in self.library[: len(clicked)]]
        # Every further view costs time on every look-up.
        self.library = _spread(self.library, self.config.library_views)
        for picture, _ in self.library:
            picture.gray = picture.lines_mask = None
        return found

    def _settle(self):
        """Fit position and lens to all known views, then set the bar for a good snap."""
        views = self.library
        snaps = [self.snap(p.gray, p.lines_mask, camera, wide=False) for p, camera in views]
        if self.solution.camera_model == "planar" and len(views) >= self.config.min_place_views:
            sample = _spread(views, 16)
            place = self._fit_place(sample)
            tried = []
            for picture, camera in views:
                start = camera.with_vector(PLACE, place.vector(PLACE))
                size = (self.width, self.height)
                start = _as_seen_by(camera, start, TURN, self.spec, size)
                tried.append(self.snap(picture.gray, picture.lines_mask, start, wide=False))
            if _mean_alignment(tried) > _mean_alignment(snaps):
                snaps = tried
        self.library = [(p, snap.camera) for (p, _), snap in zip(views, snaps, strict=True)]
        usual = float(np.median([snap.stats.alignment for snap in snaps]))
        self.min_alignment = max(self.config.min_alignment, self.config.usual_share * usual)

    def _fit_place(self, views: list[tuple[Picture, FilmCamera]]) -> FilmCamera:
        cameras = [camera for _, camera in views]
        style, exclude = self.solution.line_style, self.solution.exclude_lines
        for search in default_searches(self.height)[1:] + default_searches(self.height)[-1:]:
            matched = [
                ViewObservations(
                    matches=match_lines(
                        p.gray, camera, self.spec, style, search, 1.5, p.lines_mask, exclude
                    )[0]
                )
                for (p, _), camera in zip(views, cameras, strict=True)
            ]
            cameras = fit_views(
                self.spec, matched, cameras, TURN, PLACE, max(1.0, search / 4), max_nfev=30
            ).cameras
        return cameras[0]


def _mean_alignment(snaps: list[Snap]) -> float:
    return float(np.mean([snap.stats.alignment for snap in snaps]))


def _spread(views: list, count: int) -> list:
    """At most ``count`` views, evenly spread over where the camera pointed."""
    if len(views) <= count:
        return views
    turned = sorted(views, key=lambda view: _heading(view[1]))
    return [turned[i] for i in np.linspace(0, len(turned) - 1, count).astype(int)]


def _heading(camera: FilmCamera) -> float:
    if camera.kind == "panorama":
        return -camera.u0 / camera.f
    forward = cv2.Rodrigues(np.asarray(camera.rvec, np.float64))[0][2]
    return float(np.arctan2(forward[0], forward[1]))


class FloorColor:
    """Tells the court from a close-up or the crowd, by how much floor a picture shows."""

    BINS, RANGES = (18, 8, 8), (0, 180, 0, 256, 0, 256)

    def __init__(self):
        self.histogram = np.zeros(self.BINS, np.float32)

    def learn(self, image: np.ndarray, camera: FilmCamera, spec: CourtSpec, mask: np.ndarray):
        ys, xs = np.mgrid[0 : image.shape[0] : 8, 0 : image.shape[1] : 8]
        court = camera.image_to_court(np.column_stack((xs.ravel(), ys.ravel())))
        on_floor = spec.contains(court).reshape(xs.shape) & (mask[::8, ::8] > 0)
        self.histogram += self._count(image, on_floor.astype(np.uint8))

    def share(self, image: np.ndarray) -> float:
        """How much of the picture has one of the colors that make up most of the floor."""
        ranked = np.sort(self.histogram.ravel())[::-1]
        rarest = ranked[np.searchsorted(ranked.cumsum(), 0.8 * ranked.sum())]
        counts = self._count(image, None)
        return float(counts[self.histogram >= max(rarest, 1.0)].sum() / counts.sum())

    def _count(self, image: np.ndarray, where: np.ndarray | None) -> np.ndarray:
        hsv = cv2.cvtColor(image[::8, ::8].copy(), cv2.COLOR_BGR2HSV)
        return cv2.calcHist([hsv], [0, 1, 2], where, self.BINS, self.RANGES)


# ---------------------------------------------------------------------------- the film
@dataclass
class Check:
    """A frame whose lines were looked at."""

    camera: FilmCamera | None  # None: the lines didn't fit, or nothing led here
    alignment: float = 0.0
    blind: bool = False  # too few lines in view to say anything
    reason: GapReason = "drifted"  # if the frame stays without a camera


def _people(record: dict) -> list[list[float]]:
    return [row[:4] for row in record["detections"]]


def _survey_film(video: Path, detections: Path, motion: CameraMotion, finder: CourtFinder) -> dict:
    """Survey the film. Fills the finder's library and floor colors."""
    frames, config = motion.frames, finder.config
    times = np.array([frame.timestamp_s for frame in frames])
    clicked = [int(np.abs(times - k.timestamp_s).argmin()) for k in finder.solution.keyframes]
    count = min(config.survey_frames, int((times[-1] - times[0]) / config.survey_step_s))
    others = np.linspace(0, len(frames) - 1, count + 2)[1:-1].astype(int).tolist()
    wanted = set(clicked + others)
    with Path(detections).open(encoding="utf-8") as handle:
        people = {
            k: _people(json.loads(line))
            for k, line in enumerate(islice(handle, max(wanted) + 1))
            if k in wanted
        }

    def look(positions: list[int]) -> dict[int, np.ndarray]:
        images = read_frames_at(video, [frames[k].timestamp_s for k in positions])
        return {k: images[frames[k].timestamp_s] for k in positions}

    images = look(sorted(set(clicked)))
    pictures = []
    for start in range(0, len(others), 4):  # a film's worth of full pictures is too much
        for k, image in look(others[start : start + 4]).items():
            pictures.append(finder.picture(image, people[k], motion.overlay_boxes))
    at_clicks = [finder.picture(images[k], people[k], motion.overlay_boxes) for k in clicked]
    found = finder.survey(pictures, at_clicks)
    for k, camera in zip(clicked, finder.clicked, strict=True):
        mask = finder.lines_mask(images[k], people[k], motion.overlay_boxes)
        finder.floor.learn(images[k], camera, finder.spec, mask)
    return {"survey_frames": len(others), "survey_found": found}


def _walk(
    video: Path,
    detections: Path,
    motion: CameraMotion,
    finder: CourtFinder,
    decode_config: DecodeConfig,
) -> dict[int, Check]:
    """One pass over the film: which frames were snapped to the lines, by position."""
    config = finder.config
    checks: dict[int, Check] = {}
    anchor: FilmCamera | None = None  # the last good snap of this take, and how far it is
    anchor_s, since_anchor = 0.0, np.eye(3)
    due_s = look_up_s = -np.inf
    cut = False  # whether this take began with a cut and was never mapped
    with (
        VideoReader(video, decode_config) as reader,
        Path(detections).open(encoding="utf-8") as lines,
    ):
        steps = motion.frames
        for k, (frame, line, step) in enumerate(zip_longest(reader, lines, steps)):
            if frame is None or line is None or step is None or step.frame_index != frame.index:
                raise ValueError("Detections or camera motion do not match the video frames")
            now = frame.timestamp_s
            broken = step.reset or not step.ok
            last = None
            if step.reset:
                cut, look_up_s = k > 0, -np.inf
            if broken and anchor is not None:
                last = None if step.reset else finder.carried(anchor, since_anchor)
                look_up_s = -np.inf
            if broken or now - anchor_s > config.max_carry_s:
                anchor = None
            since_anchor = np.asarray(step.H) @ since_anchor
            due = now >= (look_up_s if anchor is None else due_s)
            if not (due or step.reset or last is not None):
                continue
            record = json.loads(line)
            gray = to_gray(frame.image)
            people = _people(record)
            mask = finder.lines_mask(gray, people, motion.overlay_boxes)
            good, blind = None, False
            if anchor is not None or last is not None:
                start = last or finder.carried(anchor, since_anchor)
                for wide in (False, True):
                    snap = finder.snap(gray, mask, start, wide=wide)
                    if finder.fits(snap):
                        good = snap
                        break
                    if snap.stats.visible < config.min_visible_ft:
                        blind = True
                        break
            if good is None and not blind and now >= look_up_s:
                look_up_s = now + config.look_up_every_s
                good = finder.look_up(finder.picture(frame.image, people, motion.overlay_boxes))
            due_s = now + config.snap_every_s
            if good is not None:
                anchor, anchor_s, since_anchor, cut = good.camera, now, np.eye(3), False
                checks[k] = Check(good.camera, good.stats.alignment)
                if finder.is_new(good.camera):
                    picture = finder.picture(frame.image, people, motion.overlay_boxes)
                    picture.gray = picture.lines_mask = None
                    finder.library.append((picture, good.camera))
                continue
            heights = [y2 - y1 for _, y1, _, y2 in people]
            close_up = heights and np.median(heights) > config.close_up_height * len(gray)
            if close_up or finder.floor.share(frame.image) < config.min_floor_share:
                reason = "no_court_in_view"
            else:
                reason = "other_view" if cut else "drifted"
            checks[k] = Check(None, blind=blind, reason=reason)
    return checks


def _fill(
    motion: CameraMotion, checks: dict[int, Check], finder: CourtFinder
) -> list[np.ndarray | None]:
    """Parameters for every frame that good snaps vouch for, None for the others."""
    steps, limit_s = motion.frames, finder.config.max_carry_s
    params: list[np.ndarray | None] = [None] * len(steps)
    looked = sorted(checks)

    def carry(start: int, stop: int) -> dict[int, np.ndarray]:
        """Camera movement from ``start`` to every frame up to ``stop``, while it is known."""
        moves, M, way = {}, np.eye(3), 1 if stop > start else -1
        for k in range(start + way, stop + way, way):
            step = steps[max(k, k - way)]
            seconds = abs(steps[k].timestamp_s - steps[start].timestamp_s)
            if step.reset or not step.ok or seconds > limit_s:
                break
            H = np.asarray(step.H)
            M = (H if way > 0 else np.linalg.inv(H)) @ M
            moves[k] = M
        return moves

    def at(k: int, M: np.ndarray) -> np.ndarray:
        return finder.parameters(finder.carried(checks[k].camera, M))

    # Pairs of snaps that motion joins and that agree about the camera.
    joined, disagree = set(), set()
    good = [k for k in looked if checks[k].camera is not None]
    for a, b in pairwise(good):
        moves = carry(a, b)
        if b not in moves:
            continue
        off_ft = finder.distance_ft(finder.carried(checks[a].camera, moves[b]), checks[b].camera)
        if off_ft > finder.config.max_disagreement_ft:
            disagree |= {(a, 1), (b, -1)}
            continue
        joined |= {(a, 1), (b, -1)}
        back = np.linalg.inv(moves[b])
        for k in range(a + 1, b):
            share = (k - a) / (b - a)
            params[k] = (1 - share) * at(a, moves[k]) + share * at(b, moves[k] @ back)

    takes = np.cumsum([step.reset for step in steps])
    place = {k: i for i, k in enumerate(looked)}

    def beyond(k: int, way: int) -> tuple[int, bool]:
        """How far a snap may be carried on, and whether a failed look is what ends it."""
        end = 0 if way < 0 else len(steps) - 1
        clear = k
        for i in range(place[k] + way, -1 if way < 0 else len(looked), way):
            j = looked[i]
            if takes[j] != takes[k]:
                return end, False
            if checks[j].camera is not None:
                return j - way, False
            if not checks[j].blind:
                return clear, True
            clear = j
        return end, False

    for k in good:
        ways = {way: beyond(k, way) for way in (-1, 1)}
        if (k, -1) not in joined and (k, 1) not in joined and any(f for _, f in ways.values()):
            # Alone among looks that failed: more likely a chance fit than a view of the court.
            continue
        params[k] = finder.parameters(checks[k].camera)
        for way, (stop, _) in ways.items():
            if (k, way) not in joined and (k, way) not in disagree and stop != k:
                for j, M in carry(k, stop).items():
                    params[j] = at(k, M)
    return params


def _gaps(
    motion: CameraMotion, checks: dict[int, Check], params: list, blink_s: float
) -> list[CourtGap]:
    """Stretches without a camera. A cut ends one if the reason changes with it.

    A loss of less than ``blink_s`` is a dissolve between two shots: no click could repair it.
    """
    steps = motion.frames
    looked = sorted(checks)
    gaps, i, reason, previous = [], 0, "drifted", None
    for k, step in enumerate(steps):
        while i < len(looked) and looked[i] <= k:
            reason, i = checks[looked[i]].reason, i + 1
        if params[k] is not None:
            previous = None
            continue
        if previous == reason or (previous is not None and not step.reset):
            gaps[-1][1] = step.timestamp_s
        else:
            gaps.append([step.timestamp_s, step.timestamp_s, reason])
            previous = reason
    for gap in gaps:
        if gap[2] == "drifted" and gap[1] - gap[0] < blink_s:
            gap[2] = "no_court_in_view"
    return [CourtGap(start_s=a, end_s=b, reason=why) for a, b, why in gaps]


def register_video(
    video: Path,
    detections: Path,
    camera_motion: Path,
    solution: CourtSolution,
    output: Path,
    header: dict,
    decode_config: DecodeConfig,
    config: RegistrationConfig,
) -> dict:
    """Write court_registration.json for every processed frame; return summary stats."""
    motion = CameraMotion.load(camera_motion)
    if (motion.video.width, motion.video.height) != solution.image_size:
        raise ValueError("The calibration was made for another picture size")
    started = perf_counter()
    finder = CourtFinder(solution, config)
    survey = _survey_film(video, detections, motion, finder)
    surveyed = perf_counter()
    checks = _walk(video, detections, motion, finder, decode_config)
    walked = perf_counter()
    params = _fill(motion, checks, finder)
    gaps = _gaps(motion, checks, params, config.look_up_every_s)
    base = finder.base_camera()
    top = {
        "schema_version": "registration-1",
        "video": header["video"],
        "provenance": header["provenance"],
        "court": solution.court.model_dump(),
        "base_camera": base.to_dict(),
        "frame_params": list(solution.frame_params),
        "gaps": [gap.model_dump() for gap in gaps],
    }
    with tracks_writer(output, top) as save_frame:
        for k, (step, values) in enumerate(zip(motion.frames, params, strict=True)):
            snapped = values is not None and k in checks and checks[k].camera is not None
            save_frame(
                RegisteredFrame(
                    frame_index=step.frame_index,
                    timestamp_s=step.timestamp_s,
                    params=None if values is None else tuple(round(float(v), 9) for v in values),
                    alignment=round(checks[k].alignment, 3) if snapped else None,
                )
            )
    mapped = sum(values is not None for values in params)
    alignments = [check.alignment for check in checks.values() if check.camera is not None]
    seconds = (surveyed - started, walked - surveyed, perf_counter() - walked)
    return {
        "frames": len(params),
        "mapped_frames": mapped,
        "mapped_fraction": round(mapped / max(len(params), 1), 4),
        "gaps": len(gaps),
        "snapped_frames": len(alignments),
        "median_alignment": round(float(np.median(alignments)), 3) if alignments else None,
        "min_alignment": round(finder.min_alignment, 3),
        **survey,
        "seconds": dict(
            zip(("survey", "film", "fill"), (round(s, 1) for s in seconds), strict=True)
        ),
    }


# ---------------------------------------------------------------------------- saved courts
def locate_saved(
    solution: CourtSolution,
    images: dict[float, np.ndarray],
    masks: dict[float, np.ndarray] | None = None,
) -> CourtSolution | None:
    """Find a saved, fixed panorama camera in the pictures of another game, without clicks.

    Only the part of the panorama that a picture shows is new, so it is swept across the court.
    Operated cameras are set up anew for every game: None, as when most pictures don't fit.
    """
    if solution.camera_model != "panorama" or not images:
        return None
    finder = CourtFinder(solution, RegistrationConfig())
    usual = float(np.median([key.alignment for key in solution.keyframes]))
    finder.min_alignment = max(finder.min_alignment, finder.config.usual_share * usual)
    found = []
    for timestamp_s, image in sorted(images.items()):
        if (image.shape[1], image.shape[0]) != solution.image_size:
            return None
        mask = None if masks is None else masks.get(timestamp_s)
        snap = finder.sweep(to_gray(image), mask, solution_camera(solution, 0))
        if snap is not None:
            found.append(
                SolvedFrame(
                    timestamp_s=timestamp_s,
                    camera=snap.camera.to_dict(),
                    alignment=snap.stats.alignment,
                )
            )
    if 2 * len(found) < len(images):
        return None
    return solution.model_copy(update={"keyframes": found})


class CourtRegistration:
    """Reader for court_registration.json."""

    def __init__(self, artifact: RegistrationArtifact):
        self.artifact = artifact
        self.court: CourtDimensions = artifact.court
        self.spec: CourtSpec = solution_spec(artifact.court)
        self.gaps: list[CourtGap] = artifact.gaps
        self._base = camera_from_dict(artifact.base_camera)
        self._params = {frame.frame_index: frame.params for frame in artifact.frames}

    @classmethod
    def load(cls, path: Path) -> CourtRegistration:
        return cls(RegistrationArtifact.model_validate_json(Path(path).read_text(encoding="utf-8")))

    def camera(self, frame_index: int) -> Camera | None:
        """The frame's camera, or None where the court is lost."""
        params = self._params[frame_index]
        return (
            None if params is None else self._base.with_vector(self.artifact.frame_params, params)
        )
