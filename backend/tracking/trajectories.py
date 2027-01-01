"""Where everybody stood: boxes in tracks.json -> court feet at a steady rate (trajectories.json).

The foot point is the middle between a person's shoes as far as the box shows it (see
``_foot_points``), put on the floor by that frame's camera (court_registration.json). A few
pixels there are inches near the camera and feet across the court, much more along the view than
sideways, so noise is described in pixels and carried to the floor through each point's own
Jacobian. Per track, in order:

1. Foot points that say nothing are left out: boxes cut off by the bottom of the picture,
   filled-in boxes (postprocess.py draws them on a straight line), points far off the court.
2. Points are chained into paths a person can run. A short excursion that no one could run
   (a box swapped with somebody else's) falls out; if the track stays there, a new path starts.
   A path never spans a frame without a camera or a hole longer than ``max_gap_s``.
3. Each path is smoothed as a whole, so it doesn't lag: the curve that best balances the foot
   points against the acceleration a player needs (a smoothing spline, the same estimate as a
   Kalman smoother with a constant-velocity model), solved again with less weight on points far
   off it.

Boxes err upwards, not down: a jump lifts the bottom edge, and someone in front hides the feet.
Both look like a dash away from the camera (a 2 ft jump is about 6 ft of floor at a usual camera
height). So a foot point above the curve loses weight sooner than one below it, and a box
shorter than the player's usual height is trusted less the shorter it is. Feet hidden
for seconds, or a player who enters the picture without visible feet, stay wrong.
"""

import json
import math
from array import array
from pathlib import Path

import numpy as np
from scipy.linalg import solveh_banded
from scipy.ndimage import median_filter

from tracking.artifacts import atomic_path
from tracking.calibration import Camera
from tracking.config import TrajectoryConfig
from tracking.overlay import _iter_tracks_file
from tracking.registration import CourtRegistration

ITERATIONS = 8  # of the reweighted fit; 95% of positions move less than 0.05 ft after that
_COLUMNS = 10  # frame, track_id, x, y, 4 x Jacobian, height, usable


def compute_trajectories(
    tracks: Path, registration: Path, output: Path, header: dict, config: TrajectoryConfig
) -> dict:
    """Write trajectories.json; return summary stats.

    ``header`` holds the artifact's ``video`` and ``provenance``. Memory grows with the number
    of boxes (about 40 bytes each), not with the size of the JSON files.
    """
    court = CourtRegistration.load(registration)
    times, frame_mapped, boxes, roles = _read_boxes(tracks, court, config)
    grid = _time_grid(times, config.rate_hz)
    mapped = _mapped_steps(grid, times, frame_mapped, config.rate_hz)
    block = np.cumsum(~frame_mapped)  # frames with the same number have no lost frame between them
    boxes = boxes[np.argsort(boxes[:, 1], kind="stable")]
    ids, starts = np.unique(boxes[:, 1], return_index=True)
    stats = {"tracks": 0, "tracks_without_position": 0, "positions": 0, "paths": 0}
    stats |= {"boxes": len(boxes), "boxes_without_foot": int((boxes[:, 9] == 0).sum())}
    stats["outliers"] = 0
    head = {
        **header,
        "schema_version": "trajectories-1",
        "court": court.court.model_dump(mode="json"),
        "rate_hz": config.rate_hz,
        "t": grid.tolist(),
        "mapped": mapped.tolist(),
        "gaps": [gap.model_dump(mode="json") for gap in court.gaps],
    }
    with atomic_path(output) as temporary, temporary.open("w", encoding="utf-8") as handle:
        # The layout of artifacts.tracks_writer, with one track per line.
        handle.write(json.dumps(head, allow_nan=False)[:-1] + ', "tracks": [')
        separator = "\n"
        for track_id, rows in zip(ids.astype(int).tolist(), np.split(boxes, starts[1:])):
            frame = rows[:, 0].astype(int)
            xy, observed, paths, outliers = _track_positions(
                times[frame], block[frame], rows, grid, mapped, config
            )
            stats["paths"] += paths
            stats["outliers"] += outliers
            present = np.flatnonzero(np.isfinite(xy[:, 0]))
            if not len(present):
                stats["tracks_without_position"] += 1
                continue
            stats["tracks"] += 1
            stats["positions"] += len(present)
            span = slice(present[0], present[-1] + 1)
            uv = court.spec.to_normalized(xy[span])
            track = {
                "track_id": track_id,
                "role": roles[track_id],
                "start": int(present[0]),
                "x_ft": _rounded(xy[span, 0], 2),
                "y_ft": _rounded(xy[span, 1], 2),
                "u": _rounded(uv[:, 0], 5),
                "v": _rounded(uv[:, 1], 5),
                "observed": observed[span].tolist(),
            }
            handle.write(separator + json.dumps(track, allow_nan=False))
            separator = ",\n"
        handle.write("\n]}\n")
    stats["steps"] = len(grid)
    stats["mapped_fraction"] = float(mapped.mean()) if len(mapped) else 0.0
    return stats


def _rounded(values: np.ndarray, digits: int) -> list[float | None]:
    return [None if math.isnan(v) else v for v in np.round(values, digits).tolist()]


def _read_boxes(tracks: Path, court: CourtRegistration, config: TrajectoryConfig):
    """Frame times, whether each frame has a camera, one row per box (_COLUMNS), and roles."""
    video, track_info, frames = _iter_tracks_file(tracks)
    roles = {info.track_id: info.role for info in track_info}
    times, mapped, table = array("d"), array("b"), array("f")
    for position, frame in enumerate(frames):
        times.append(frame.timestamp_s)
        camera = court.camera(frame.frame_index)
        mapped.append(camera is not None)
        for track in frame.tracks:
            roles.setdefault(track.track_id, track.role or "unknown")
        if camera is None or not frame.tracks:
            continue
        box = np.array([track.bbox_xyxy for track in frame.tracks])
        foot = _foot_points(camera, box, config.foot_height)
        floor = camera.image_to_court(np.vstack((foot, foot + (1.0, 0.0), foot + (0.0, 1.0))))
        xy, right, down = floor.reshape(3, -1, 2)
        rows = np.empty((len(box), _COLUMNS), dtype=np.float32)
        rows[:, 0] = position
        rows[:, 1] = [track.track_id for track in frame.tracks]
        rows[:, 2:4] = xy
        rows[:, 4:6], rows[:, 6:8] = right - xy, down - xy  # feet per pixel
        rows[:, 8] = box[:, 3] - box[:, 1]
        rows[:, 9] = (
            np.isfinite(rows[:, 2:8]).all(axis=1)
            & [track.observed for track in frame.tracks]
            & (box[:, 3] < video.height - config.edge_px)
            & court.spec.contains(xy, config.max_outside_ft)
        )
        table.frombytes(rows.tobytes())
    boxes = np.frombuffer(table, dtype=np.float32).reshape(-1, _COLUMNS)
    return np.array(times), np.array(mapped, dtype=bool), boxes, roles


def _foot_points(camera: Camera, box: np.ndarray, foot_height: float) -> np.ndarray:
    """Pixels of the middle between each person's shoes.

    A box ends at the toes of the nearer shoe, so its bottom edge lies too near to the camera;
    the middle is ``foot_height`` of the box's height above it. In a stitched picture people lean
    outward near the ends, which leaves the box's middle beside the feet: from there, the foot
    point is straight down as that person stands, not as the picture does.
    """
    height = box[:, 3] - box[:, 1]
    foot = np.column_stack(((box[:, 0] + box[:, 2]) / 2, box[:, 3] - foot_height * height))
    if camera.kind == "panorama":
        # In the picture, up from a point on the floor is the way a step back from the camera
        # goes. Planar cameras show people upright enough (at most 0.25 sideways per 1 up).
        floor = camera.image_to_court(foot)
        step = camera.court_to_image(floor + 0.01 * (floor - camera.position[:2])) - foot
        foot[:, 0] += (0.5 - foot_height) * height * step[:, 0] / step[:, 1]
    return foot


def _time_grid(times: np.ndarray, rate_hz: float) -> np.ndarray:
    """Multiples of 1 / rate within the film."""
    if not len(times):
        return np.zeros(0)
    first, last = math.ceil(times[0] * rate_hz - 1e-6), math.floor(times[-1] * rate_hz + 1e-6)
    return np.round(np.arange(first, last + 1) / rate_hz, 6)


def _mapped_steps(grid, times, frame_mapped, rate_hz) -> np.ndarray:
    """A lost frame counts at its nearest step, so that the shortest gap still shows."""
    mapped = np.ones(len(grid), dtype=bool)
    if len(grid):
        lost = np.rint((times[~frame_mapped] - grid[0]) * rate_hz).astype(int)
        mapped[np.clip(lost, 0, len(grid) - 1)] = False
    return mapped


def _track_positions(t, block, rows, grid, mapped, config: TrajectoryConfig):
    """One track on the grid: positions (NaN where unknown), observed, paths, outliers."""
    positions = np.full((len(grid), 2), np.nan)
    observed = np.zeros(len(grid), dtype=bool)
    usable = np.flatnonzero(rows[:, 9])
    if not len(usable):
        return positions, observed, 0, 0
    xy = rows[usable, 2:4].astype(float)
    # d(court feet) / d(pixel right, pixel down), one 2 x 2 matrix per box
    J = rows[usable, 4:8].astype(float).reshape(-1, 2, 2).transpose(0, 2, 1)
    noise = _pixel_noise(t[usable], J, rows[usable, 8], config)
    paths = _paths(t[usable], block[usable], xy, J, noise, config)
    for members in paths:
        span = slice(usable[members[0]], usable[members[-1]] + 1)
        # Every box from the first to the last member is a node; the others carry no weight.
        nodes = t[span]
        member = usable[members] - span.start
        smooth = _smooth(nodes, member, xy[members], J[members], noise[members], config)
        first, last = np.searchsorted(grid, (nodes[0] - 1e-6, nodes[-1] + 1e-6))
        steps = grid[first:last]
        for axis in range(2):
            positions[first:last, axis] = np.interp(steps, nodes, smooth[:, axis])
        positions[first:last][~mapped[first:last]] = np.nan
        # Observed: the box of this moment is one of the foot points that were used.
        detected = np.zeros(len(nodes), dtype=bool)
        detected[member] = True
        right = np.clip(np.searchsorted(nodes, steps), 1, max(len(nodes) - 1, 1))
        nearest = np.where(steps - nodes[right - 1] <= nodes[right] - steps, right - 1, right)
        close = np.abs(nodes[nearest] - steps) <= 0.5 / config.rate_hz
        observed[first:last] = detected[nearest] & close
        # Leave a step empty after the previous path, or the browser would draw a slide.
        if first and np.isfinite(positions[first - 1, 0]):
            positions[first] = np.nan
    return positions, observed, len(paths), len(usable) - sum(map(len, paths))


def _pixel_noise(t, J, height, config: TrajectoryConfig) -> np.ndarray:
    """Standard deviation of each foot point in pixels: sideways, up and down."""
    step = np.median(np.diff(t)) if len(t) > 1 else 1.0
    size = max(1, round(config.height_window_s / step))
    # In feet a player's height stays the same, wherever they run and the camera zooms.
    feet_per_pixel = np.hypot(J[:, 0, 0], J[:, 1, 0])
    # The median, because boxes that also cover somebody else, or belong to somebody nearer, would
    # raise a higher percentile; then every right box after them looks short and is ignored.
    usual = median_filter(height * feet_per_pixel, size=size, mode="nearest")
    usual /= feet_per_pixel
    base = config.noise_px + config.noise_heights * usual
    # Doubled, because half of what is missing doesn't show: a box cut short stands farther
    # away, where fewer pixels make the same height.
    short = 2.0 * np.maximum(usual - height - base, 0.0)
    return np.column_stack((base, np.hypot(base, short)))


def _paths(t, block, xy, J, noise, config: TrajectoryConfig) -> list[np.ndarray]:
    """Members of each path, in time order; points on none of them are outliers."""

    def reachable(a, b):
        """Whether one person can be at point a and then at point b (index arrays)."""
        step = xy[b] - xy[a]
        distance = np.hypot(step[..., 0], step[..., 1])
        along = step / np.maximum(distance, 1e-9)[..., None]
        spread = sum(
            np.hypot(*np.moveaxis(np.einsum("...i,...ij->...j", along, J[k]) * noise[k], -1, 0))
            for k in (a, b)
        )
        elapsed = t[b] - t[a]
        return (
            (block[a] == block[b])
            & (elapsed <= config.max_gap_s)
            & (distance <= config.max_speed_ft_s * elapsed + 3.0 * spread)
        )

    index = np.arange(len(t))
    runs = np.split(index, np.flatnonzero(~reachable(index[:-1], index[1:])) + 1)
    chains: list[list[np.ndarray]] = []
    open_chains: list[list[np.ndarray]] = []
    for run in runs:
        open_chains = [c for c in open_chains if t[run[0]] - t[c[-1][-1]] <= config.max_gap_s]
        fitting = [c for c in open_chains if reachable(c[-1][-1], run[0])]
        if fitting:
            max(fitting, key=lambda chain: sum(map(len, chain))).append(run)
        else:
            chains.append([run])
            open_chains.append(chains[-1])
    kept: list[np.ndarray] = []
    for members in sorted(map(np.concatenate, chains), key=len, reverse=True):
        long_enough = t[members[-1]] - t[members[0]] >= config.min_path_s
        if long_enough and all(members[-1] < k[0] or members[0] > k[-1] for k in kept):
            kept.append(members)
    return sorted(kept, key=lambda members: members[0])


def _smooth(nodes, member, xy, J, noise, config: TrajectoryConfig) -> np.ndarray:
    """Positions at ``nodes`` from the foot points ``xy`` at ``nodes[member]``."""
    n = len(nodes)
    dt = np.diff(nodes)
    # Unknowns x0, y0, x1, y1, ...; upper bands of the symmetric system, main diagonal last.
    penalty = np.zeros((5, 2 * n))
    if n > 2:
        # Acceleration as a second difference, squared and integrated over time.
        weight = 2.0 / (dt[:-1] + dt[1:]) / config.accel_density
        a, c = 1.0 / dt[:-1], 1.0 / dt[1:]
        b = -(a + c)
        for axis in range(2):
            at = 2 * np.arange(n - 2) + axis
            penalty[4, at] += weight * a * a
            penalty[4, at + 2] += weight * b * b
            penalty[4, at + 4] += weight * c * c
            penalty[2, at + 2] += weight * a * b
            penalty[2, at + 4] += weight * b * c
            penalty[0, at + 4] += weight * a * c
    to_pixels = np.linalg.inv(J)
    # Neighboring frames repeat each other's error, so faster film doesn't know more.
    share = min(1.0, np.median(dt) / config.noise_correlation_s) if n > 1 else 1.0
    robust = np.ones_like(noise)
    smooth = np.empty((n, 2))
    for _ in range(ITERATIONS):
        scaled = to_pixels * (np.sqrt(share * robust) / noise)[:, :, None]
        information = np.einsum("nki,nkj->nij", scaled, scaled)
        bands = penalty.copy()
        bands[4, 2 * member] += information[:, 0, 0]
        bands[4, 2 * member + 1] += information[:, 1, 1]
        bands[3, 2 * member + 1] += information[:, 0, 1]
        target = np.zeros((n, 2))
        target[member] = np.einsum("nij,nj->ni", information, xy)
        smooth = solveh_banded(bands, target.ravel(), check_finite=False).reshape(n, 2)
        off = np.einsum("nij,nj->ni", to_pixels, xy - smooth[member]) / noise
        limit = np.full_like(off, config.outlier_sigmas)
        limit[off[:, 1] < 0, 1] = config.outlier_sigmas_up  # the image's y points down
        robust = 1.0 / (1.0 + (off / limit) ** 2) ** 2
    return smooth
