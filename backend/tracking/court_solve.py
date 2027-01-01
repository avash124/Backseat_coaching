"""Court clicks -> a checked camera (``CourtSolution``), or the reasons why not.

The coach clicks about 6 landmarks a few pixels off and picks the level. Everything else is
found by trying: both kinds of camera, several court lengths and ways of snapping onto the
painted lines all start from the clicks, and the one that explains lines and clicks best wins.
From there the length is measured together with the camera, if the film shows midcourt and an
end. Refusing a good camera costs the coach another click; accepting a wrong one costs the whole
game, so ``_problems`` has the last word. ``tests/court_simulation.py`` measures both.

Planar cameras are solved as pinholes (``PinholeCamera``) on one tripod for all keyframes: unlike
a free homography they can't bend until they fit the wrong lines.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import cv2
import numpy as np

from tracking.calibration import (
    G_PARAMS,
    PANORAMA_PARAMS,
    PINHOLE_PARAMS,
    Camera,
    LineStyle,
    PanoramaCamera,
    PinholeCamera,
    ViewObservations,
    alignment,
    camera_from_dict,
    click_errors,
    fit_views,
    match_lines,
    panorama_from_observations,
)
from tracking.config import COURT_SOLVER_VERSION
from tracking.court_model import SPECS, CourtSpec, court_spec
from tracking.schemas import (
    CourtClicks,
    CourtDimensions,
    CourtProblem,
    CourtSolution,
    PreviewFrame,
    PreviewLine,
    SolvedFrame,
)

MIN_LANDMARKS = 6  # in at least one keyframe
MIN_LANDMARKS_PER_FRAME = 4
MIN_SPREAD_FT = 3.0  # standard deviation across the clicks' narrow direction on the court
MIN_CAMERA_HEIGHT_FT = 4.0
LENGTH_STARTS_FT = (74.0, 79.0, 84.0, 89.0, 94.0)
LENGTH_RANGE_FT = (68.0, 98.0)
# Search distances (pixels at 1080p) of the ways to snap onto the lines, coarse to fine, and the
# step from which the length moves too. None is best everywhere: the wide ones reach further,
# the narrow ones catch fewer lines of other sports.
FINE = (24.0, 14.0, 8.0, 5.0)
SCHEDULES = (
    ((80.0, 50.0, 30.0, 18.0, 10.0, 6.0, 4.0, *FINE), 5),
    ((30.0, 18.0, 10.0, 6.0, 4.0, *FINE), 3),
    (FINE, 1),
)
NARROW = ((8.0, 5.0, 5.0), 0)
STYLES: tuple[LineStyle, ...] = ("any", "dark", "bright", "edge")
SUPPORT_SEARCH_PX = 12.0  # at 1080p; wider than ``alignment`` looks, so that luck counts less
CLICK_TOLERANCE = 0.02  # of the picture width: further off is a slip, not a shaky hand
MIN_SUPPORT = 0.62
DOUBTFUL_SUPPORT = 0.7  # below it another try is worth the seconds
# Through a long lens both kinds of camera see nearly the same, and a planar film tracked as a
# panorama is lost at the first zoom. Real panoramas win by 0.2 and more, and against a pinhole
# with a lens so strong that it bends like one, both start equal.
CURVED_HANDICAP = 0.1
MAX_LENGTH_SIGMA_FT = 0.4  # per pixel of noise; above it the length isn't pinned down
MAX_LENGTH_DOUBT_FT = 1.0  # with more, the level's usual length is the better guess
# ``length_sigma_ft`` takes every match for a reading of its own, but all matches on one line share
# what its paint and the lens do to it. 18 sigma covered all but 2 of 126 lengths on drawn courts:
# about 1 ft at 1080p and 1.8 at 360p. More than 2 ft off, the lines themselves tell.
SPREAD_SIGMAS = 18.0
MAX_SPREAD_FT = 2.0
LENGTH_MARGIN = 0.05  # of score: closer lengths fit about as well
MAX_LEFT_OUT = 12  # clicks left out in turn, from 3 pictures on
SURE_SCORE = 0.8  # above it no wrong level was ever accepted
LEVEL_MARGIN = 0.08  # of score: the right level led by at least 0.09 on real film
CONTRADICTION = 0.1  # of score: so much worse, the usual length is no guess but an error
# Lines that every court has and that people rarely hide from end to end, unlike a sideline
# with a bench in front of it.
ALWAYS_PAINTED = ("halfcourt", "baseline", "ft_line", "lane")
PREVIEW_STEP_FT = 1.0


@dataclass
class _View:
    timestamp_s: float
    gray: np.ndarray
    mask: np.ndarray | None
    landmarks: dict[str, tuple[float, float]]


@dataclass
class _Fit:
    spec: CourtSpec
    cameras: list
    style: LineStyle = "any"
    exclude: tuple[str, ...] = ()
    click_rms_px: float = 0.0
    length_sigma_ft: float = math.inf
    length_doubt_ft: float = 0.0  # set if neither this length nor the usual one can be believed
    # The length the film shows and how far off it may be, if it shows one at all.
    shown_length_ft: tuple[float, float] | None = None
    support: float = 0.0  # share of the visible lines that are painted there
    by_line: dict[str, tuple[int, int]] | None = None  # visible and supported feet of line
    click_errors_px: list[dict[str, float]] | None = None
    score: float = -1.0

    @property
    def params(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """(shared by all keyframes, own to each)."""
        if self.cameras[0].kind == "panorama":
            return tuple(p for p in PANORAMA_PARAMS if p != "u0"), ("u0",)
        return ("x", "y", "z", "k1"), ("r0", "r1", "r2", "f")


# --------------------------------------------------------------------------- first cameras
def _observations(views: list[_View]) -> list[ViewObservations]:
    return [ViewObservations(landmarks=view.landmarks) for view in views]


def _pinhole_from_clicks(spec: CourtSpec, view: _View) -> PinholeCamera | None:
    height, width = view.gray.shape
    model = spec.landmarks()
    court = np.array([(*model[name], 0.0) for name in view.landmarks])
    pixels = np.array(list(view.landmarks.values()), dtype=np.float64)
    starts = []
    for f in np.geomspace(0.45, 6.0, 12) * width:
        K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])
        try:
            _, rvecs, tvecs, errors = cv2.solvePnPGeneric(
                court, pixels, K, None, flags=cv2.SOLVEPNP_IPPE
            )
        except cv2.error:
            continue
        for rvec, tvec, error in zip(rvecs, tvecs, () if errors is None else errors, strict=False):
            position = (-cv2.Rodrigues(rvec)[0].T @ tvec).ravel()
            if position[2] > 0 and np.isfinite(error).all():
                camera = PinholeCamera(
                    tuple(position), tuple(rvec.ravel()), float(f), (width, height)
                )
                starts.append((float(error[0]), camera))
    starts.sort(key=lambda start: start[0])
    free = tuple(p for p in PINHOLE_PARAMS if p != "k1")
    fits = [
        fit_views(spec, _observations([view]), [camera], free, f_scale_px=3.0, max_nfev=60)
        for _, camera in starts[:3]
    ]
    return min(fits, key=lambda fit: fit.rms_px).cameras[0] if fits else None


def _panorama_from_clicks(spec: CourtSpec, views: list[_View], start) -> list:
    """``start``: a panorama camera solved at another length, or None."""
    most = max(views, key=lambda view: len(view.landmarks))
    height, width = most.gray.shape
    if start is None:
        start = panorama_from_observations(spec, _observations([most])[0], (width, height))
    cameras = []
    for view in views:  # only the crop differs
        model = spec.landmarks()
        court = np.array([model[name] for name in view.landmarks])
        miss = np.array(list(view.landmarks.values())) - start.court_to_image(court)
        offset = np.nan_to_num(np.nanmedian(miss[:, 0])) if np.isfinite(miss).any() else 0.0
        cameras.append(start.with_vector(("u0",), (start.u0 + offset,)))
    return cameras


def _starts(
    level: str, views: list[_View], lengths: tuple[float, ...], kind: str | None
) -> list[_Fit]:
    out = []
    panorama = None
    for length in lengths:
        spec = court_spec(level, length)
        pinholes = []
        if kind != "panorama":
            pinholes = [_pinhole_from_clicks(spec, view) for view in views]
        if panorama and panorama[0].position[2] < MIN_CAMERA_HEIGHT_FT:
            panorama = None  # on the floor, where every line looks the same: start afresh
        if kind != "pinhole":
            panorama = _panorama_from_clicks(spec, views, panorama and panorama[0])
        for cameras in filter(None, (pinholes, panorama)):
            if None in cameras or cameras[0].position[2] < MIN_CAMERA_HEIGHT_FT:
                continue
            fit = _Fit(spec, cameras)
            shared, own = fit.params
            shared = tuple(p for p in shared if p != "k1")
            solved = fit_views(
                spec, _observations(views), cameras, own, shared, f_scale_px=3.0, max_nfev=200
            )
            fit.cameras, fit.click_rms_px = solved.cameras, solved.rms_px
            if cameras is panorama:
                panorama = solved.cameras
            out.append(fit)
    return out


# ---------------------------------------------------------------------- snapping, scoring
def _scale(view: _View) -> float:
    return max(view.gray.shape[0] / 1080.0, 0.34)


def _observe(
    fit: _Fit, views: list[_View], search_px: float, spacing_ft: float
) -> list[ViewObservations]:
    """The clicks, and the painted lines near where the cameras expect them."""
    out = []
    for view, camera in zip(views, fit.cameras, strict=True):
        search = search_px * _scale(view)
        matches, _ = match_lines(
            view.gray, camera, fit.spec, fit.style, search, spacing_ft, view.mask, fit.exclude
        )
        out.append(ViewObservations(landmarks=view.landmarks, matches=matches, landmark_weight=0.3))
    return out


def _snap(fit: _Fit, views: list[_View], schedule, fit_length: bool) -> _Fit:
    """Pull the cameras (and the length) onto the painted lines."""
    steps, length_from = schedule
    spec, cameras, sigma = fit.spec, fit.cameras, math.inf
    shared, own = fit.params
    for i, step in enumerate(steps):
        now = replace(fit, spec=spec, cameras=cameras)
        observations = _observe(now, views, step, 1.0 if i >= len(steps) - 3 else 2.0)
        if sum(len(o.matches.court) for o in observations) < 20:
            break
        with_length = fit_length and i >= length_from
        # The matches are only as good as the camera: no use in converging before the end.
        options = {
            "f_scale_px": max(1.0, step * _scale(views[0]) / 4),
            "max_nfev": 12 if i == len(steps) - 1 else 5,
        }
        solved = fit_views(
            spec, observations, cameras, own, shared, fit_length=with_length, **options
        )
        sigma = solved.length_sigma_ft
        if with_length and sigma > MAX_LENGTH_SIGMA_FT:  # nothing holds it: it would drift
            solved = fit_views(spec, observations, cameras, own, shared, **options)
        cameras = solved.cameras
        spec = replace(spec, length_ft=float(np.clip(solved.length_ft, *LENGTH_RANGE_FT)))
    return _score(replace(fit, spec=spec, cameras=cameras, length_sigma_ft=sigma), views)


def _score(fit: _Fit, views: list[_View]) -> _Fit:
    by_line: dict[str, tuple[int, int]] = {}
    errors = []
    model = fit.spec.landmarks()
    for view, camera in zip(views, fit.cameras, strict=True):
        _, stats = match_lines(
            view.gray,
            camera,
            fit.spec,
            fit.style,
            SUPPORT_SEARCH_PX * _scale(view),
            1.0,
            view.mask,
            fit.exclude,
        )
        for name, (visible, supported) in stats.by_line.items():
            seen, on = by_line.get(name, (0, 0))
            by_line[name] = (seen + visible, on + supported)
        found = camera.court_to_image(np.array([model[name] for name in view.landmarks]))
        off = np.linalg.norm(found - np.array(list(view.landmarks.values())), axis=1)
        errors.append(dict(zip(view.landmarks, np.nan_to_num(off, nan=1e4).tolist(), strict=True)))
    visible = sum(v for v, _ in by_line.values())
    support = sum(s for _, s in by_line.values()) / visible if visible else 0.0
    limit = CLICK_TOLERANCE * views[0].gray.shape[1]
    # The lines decide, unless that leaves clicks behind: a court with midcourt outside the
    # picture isn't punished by the lines for missing the halfcourt line.
    off = [min(1.0, (e / limit) ** 2) for frame in errors for e in frame.values()]
    score = support - 0.3 * float(np.mean(off))
    if _curved(fit):
        score -= CURVED_HANDICAP
    return replace(fit, by_line=by_line, support=support, click_errors_px=errors, score=score)


def _best_fit(
    level: str,
    views: list[_View],
    length_ft: float | None,
    exclude: tuple[str, ...] = (),
    quick: bool = False,
    kind: str | None = None,
) -> _Fit | None:
    """``length_ft`` None: try several and let the length move with the camera."""
    lengths = LENGTH_STARTS_FT[1::2] if quick else LENGTH_STARTS_FT
    starts = _starts(level, views, (length_ft,) if length_ft else lengths, kind)
    if not starts:
        return None
    # A camera model or length that the clicks rule out isn't worth snapping.
    limit = 2.5 * min(s.click_rms_px for s in starts) + 6.0 * _scale(views[0])
    starts = [replace(s, exclude=exclude) for s in starts if s.click_rms_px <= limit]
    starts.sort(key=lambda start: start.click_rms_px)
    free = length_ft is None
    if quick:
        return max((_snap(s, views, SCHEDULES[0], free) for s in starts[:4]), key=_by_score)
    fits = [_snap(start, views, schedule, free) for start in starts for schedule in SCHEDULES]
    # Next to a line there is often another edge, like the foot of the boards behind a sideline.
    # From the clicks themselves, a short search in one style can find the line where the wide
    # ones above were caught by its neighbor.
    fits += [
        _snap(replace(start, style=style), views, NARROW, free)
        for start in starts[:3]
        for style in STYLES
    ]
    best = max(fits, key=_by_score)
    if best.cameras[0].kind == "pinhole" and (_curved(best) or best.support < DOUBTFUL_SUPPORT):
        # Perhaps a panorama that didn't get going from the clicks. Now it can.
        fits += _as_panorama(best, views, free)
    elif best.cameras[0].kind == "panorama" and kind is None:
        fits += _as_pinhole(best, views, free)
    return _polish(fits, views, free, count=1 if kind else 2)


def _as_panorama(fit: _Fit, views: list[_View], free: bool) -> list[_Fit]:
    """Panorama cameras through the painted lines that a pinhole fit has found."""
    camera = fit.cameras[0]
    width, height = camera.image_size
    start = PanoramaCamera(camera.position, camera.rvec, camera.f, width / 2, height / 2)
    start = replace(fit, cameras=_panorama_from_clicks(fit.spec, views, start), style="any")
    shared, own = start.params
    start.cameras = fit_views(
        fit.spec, _observe(fit, views, FINE[0], 1.0), start.cameras, own, shared
    ).cameras
    return [_snap(start, views, schedule, free) for schedule in SCHEDULES]


def _as_pinhole(fit: _Fit, views: list[_View], free: bool) -> list[_Fit]:
    """The other way round: pinholes through where the panorama puts the landmarks, which are
    more and less shaky than the clicks. Only a film that really is curved keeps them out."""
    model = fit.spec.landmarks()
    cameras = []
    for view, camera in zip(views, fit.cameras, strict=True):
        height, width = view.gray.shape
        pixels = camera.court_to_image(np.array(list(model.values())))
        with np.errstate(invalid="ignore"):
            inside = ((pixels >= 0) & (pixels < (width, height))).all(axis=1)
        seen = {name: tuple(p) for name, p, ok in zip(model, pixels, inside, strict=True) if ok}
        if len(seen) < MIN_LANDMARKS_PER_FRAME:
            return []
        cameras.append(_pinhole_from_clicks(fit.spec, replace(view, landmarks=seen)))
    if None in cameras:
        return []
    start = replace(fit, cameras=cameras, style="any")
    return [_snap(start, views, schedule, free) for schedule in SCHEDULES]


def _polish(fits: list[_Fit], views: list[_View], free: bool, count: int = 2) -> _Fit:
    best = sorted(fits, key=_by_score, reverse=True)[:count]
    fits = fits + [
        _snap(replace(fit, style=style), views, schedule, free)
        for fit in best
        for style in STYLES
        for schedule in (SCHEDULES[2], NARROW)
    ]
    best = max(fits, key=_by_score)
    return max(best, _snap(best, views, NARROW, free), key=_by_score)


def _curved(fit: _Fit) -> bool:
    camera = fit.cameras[0]
    return camera.kind == "panorama" or abs(camera.k1) > 0.2


def _by_score(fit: _Fit) -> float:
    return fit.score


# ------------------------------------------------------------------------- what to believe
def _unlike_the_rulebook(fit: _Fit) -> tuple[str, ...]:
    """Circles this gym paints differently or not at all, like a big logo at center court."""
    out = []
    for kind in ("center_circle", "restricted"):
        counts = [count for name, count in fit.by_line.items() if kind in name]
        visible, supported = sum(v for v, _ in counts), sum(s for _, s in counts)
        if visible >= 10 and supported < 0.35 * visible:
            out += [line.name for line in fit.spec.lines() if kind in line.name]
    return tuple(out)


def _length_spread_ft(fit: _Fit) -> float:
    """Two lengths closer than this can't be told apart in pictures of this size."""
    return min(SPREAD_SIGMAS * fit.length_sigma_ft, MAX_SPREAD_FT)


def _length_doubt_ft(fit: _Fit, views: list[_View]) -> float:
    """How far off the length may be: the furthest one tried that fits about as well.

    A narrow minimum is the only thing that says "measured". At 360p the cameras of a single
    picture make up for 2 ft of court, while the residuals alone claim a few inches.
    """
    if fit.length_sigma_ft > MAX_LENGTH_SIGMA_FT or any(_misplaced(fit, views)):
        return math.inf
    offsets = (-3.0, -2.0, -1.0, 1.0, 2.0, 3.0)
    scores = {}
    for off in offsets:
        other = replace(fit, spec=replace(fit.spec, length_ft=fit.spec.length_ft + off))
        scores[off] = max(_snap(other, views, s, False).score for s in SCHEDULES[1:])
    close = [abs(off) for off in offsets if scores[off] > fit.score - LENGTH_MARGIN]
    if close:
        return max(close)
    # Every picture has to agree, if it can tell at all.
    for i, view in enumerate(views if len(views) > 1 else ()):
        alone = replace(fit, cameras=[fit.cameras[i]])
        alone = _snap(alone, [view], SCHEDULES[2], True)
        off = abs(alone.spec.length_ft - fit.spec.length_ft)
        if alone.length_sigma_ft <= MAX_LENGTH_SIGMA_FT and off > MAX_LENGTH_DOUBT_FT:
            return off
    return 0.5  # between the steps tried


def _solve_level(level: str, views: list[_View], length_ft: float | None) -> tuple[_Fit, str]:
    """The best camera at this level and where its length comes from."""
    fit = _best_fit(level, views, length_ft)
    if fit is None:
        return None, ""
    return _finish(fit, level, views, length_ft)


def _finish(fit: _Fit, level: str, views: list[_View], length_ft: float | None) -> tuple[_Fit, str]:
    exclude = _unlike_the_rulebook(fit)
    if exclude:
        known = _score(replace(fit, exclude=exclude), views)
        fit = max(known, _best_fit(level, views, length_ft, exclude) or known, key=_by_score)
    if length_ft is not None:
        return fit, "given"
    # The rulebook lengths get their own full search: they are what the floor most likely has,
    # and a camera caught at another length doesn't find its way there.
    standard = court_spec(level).length_ft
    known = {
        length: _best_fit(level, views, length, exclude, kind=fit.cameras[0].kind)
        for length in sorted({spec.length_ft for spec in SPECS.values()})
        if abs(fit.spec.length_ft - length) > MAX_LENGTH_DOUBT_FT or length == standard
    }
    found = max([fit, *(f for f in known.values() if f)], key=_by_score)
    if found is not fit:
        moved = _snap(found, views, SCHEDULES[2], True)
        fit = max(found, moved, key=_by_score)
        # Solved at a fixed length, it doesn't know yet how firmly the film holds that length.
        fit = replace(fit, length_sigma_ft=moved.length_sigma_ft)
    doubt = _length_doubt_ft(fit, views)
    for other in known.values():
        off = abs(other.spec.length_ft - fit.spec.length_ft) if other else 0.0
        if off > MAX_LENGTH_DOUBT_FT and other.score > fit.score - LENGTH_MARGIN:
            doubt = max(doubt, off)
    spread = _length_spread_ft(fit)
    shown = (fit.spec.length_ft, spread) if doubt <= MAX_LENGTH_DOUBT_FT else None
    could_be_standard = abs(fit.spec.length_ft - standard) <= spread
    if could_be_standard:
        doubt = max(doubt, spread)
    if doubt > MAX_LENGTH_DOUBT_FT:
        usual = known[standard]
        likely = usual is not None and (
            fit.score - usual.score <= CONTRADICTION
            or (could_be_standard and not _problems(usual, views))
        )
        if not likely:
            return replace(fit, length_doubt_ft=doubt), ""
        return replace(usual, shown_length_ft=shown), "standard"
    length = round(fit.spec.length_ft, 2)
    nearest = min((spec.length_ft for spec in SPECS.values()), key=lambda v: abs(v - length))
    if abs(nearest - length) <= MAX_LENGTH_DOUBT_FT:  # can't be told apart
        length = nearest
    spec = replace(fit.spec, length_ft=length)
    snapped = _snap(replace(fit, spec=spec), views, NARROW, False)
    return replace(snapped, shown_length_ft=shown), "measured"


def _misplaced(fit: _Fit, views: list[_View]) -> list[list[str]]:
    """Per keyframe, the clicks that are further off than a shaky hand."""
    out = []
    for view, camera, errors in zip(views, fit.cameras, fit.click_errors_px, strict=True):
        limit = CLICK_TOLERANCE * view.gray.shape[1]
        feet = click_errors(camera, fit.spec, view.landmarks)
        out.append([n for n, px in errors.items() if px > limit or feet[n] is None])
    return out


def _missing(fit: _Fit, views: list[_View]) -> list[str]:
    """Lines that every court has, but with no paint of any kind near them. Near, not on: next
    to a lane in another color a line that is there can measure a few pixels off."""
    names = tuple(
        line.name
        for line in fit.spec.lines()
        if any(kind in line.name for kind in ALWAYS_PAINTED) and line.name not in fit.exclude
    )
    seen, near = dict.fromkeys(names, 0), dict.fromkeys(names, 0)
    for view, camera in zip(views, fit.cameras, strict=True):
        search = SUPPORT_SEARCH_PX * _scale(view)
        both = [
            match_lines(
                view.gray,
                camera,
                fit.spec,
                style,
                search,
                1.0,
                view.mask,
                inlier_px=0.6 * search,
                only=names,
            )[1].by_line
            for style in {fit.style, "any"}
        ]
        for name in both[0]:
            seen[name] += both[0][name][0]
            near[name] += max(lines[name][1] for lines in both)
    return [name for name in names if seen[name] >= 10 and near[name] < 0.15 * seen[name]]


def _problems(fit: _Fit, views: list[_View]) -> list[CourtProblem]:
    """Reasons not to believe this camera. The checks cover for each other: lines alone would
    accept a court that collapsed onto one of them, clicks alone one that fits only there."""
    out = []
    misplaced = _misplaced(fit, views)
    # One slip in 6 changes nothing, unless it leaves the length open.
    unsure = math.isinf(fit.length_doubt_ft) and any(misplaced)
    for view, names in zip(views, misplaced, strict=True):
        if len(names) > len(view.landmarks) / 6 or (names and unsure):
            out.append(
                CourtProblem(
                    code="landmark_misplaced",
                    timestamp_s=view.timestamp_s,
                    landmarks=names,
                    detail=f"support {fit.support:.2f}",
                )
            )
    missing = _missing(fit, views)
    if missing:
        detail = f"not painted where they should be: {', '.join(missing)}"
        out.append(CourtProblem(code="lines_do_not_fit", detail=detail))
    if fit.length_doubt_ft and not unsure:
        detail = f"{fit.spec.length_ft:.1f} ft (+/- {fit.length_doubt_ft:.1f}) fits much better"
        detail += f" than {court_spec(fit.spec.level).length_ft:g} ft"
        # Worth telling the coach only if the film says something about the length at all.
        length = round(fit.spec.length_ft, 1) if math.isfinite(fit.length_doubt_ft) else None
        out.append(CourtProblem(code="lines_do_not_fit", detail=detail, better_length_ft=length))
    if fit.support < MIN_SUPPORT:
        out.append(
            CourtProblem(
                code="lines_do_not_fit",
                detail=f"{fit.support:.0%} of the projected lines are painted there, "
                f"{MIN_SUPPORT:.0%} needed; {fit.cameras[0].kind}, {fit.spec.length_ft:.1f} ft",
            )
        )
    return out


def _better_level(fit: _Fit, views: list[_View]) -> str | None:
    """Another level whose 3-point line is painted where this level's isn't."""

    def arc_support(level: str) -> tuple[int, float]:
        spec = court_spec(level, fit.spec.length_ft)
        arcs = tuple(line.name for line in spec.lines() if "three" in line.name)
        visible = on = 0
        for view, camera in zip(views, fit.cameras, strict=True):
            _, stats = match_lines(
                view.gray,
                camera,
                spec,
                fit.style,
                SUPPORT_SEARCH_PX * _scale(view),
                1.0,
                view.mask,
                only=arcs,
            )
            visible, on = visible + stats.visible, on + stats.inliers
        return visible, on / max(visible, 1)

    visible, own = arc_support(fit.spec.level)
    if visible < 20 or own > 0.35:
        return None
    others = {level: arc_support(level)[1] for level in SPECS if level != fit.spec.level}
    level = max(others, key=others.get)
    return level if others[level] > 0.6 else None


def _at_level(views: list[_View], level: str) -> list[_View] | None:
    """The clicks on landmarks that this level has too, or None if they are too few."""
    known = court_spec(level).landmarks()
    views = [
        replace(v, landmarks={n: p for n, p in v.landmarks.items() if n in known}) for v in views
    ]
    enough = min(len(view.landmarks) for view in views) >= MIN_LANDMARKS_PER_FRAME
    return views if enough else None


def _rival_level(clicks: CourtClicks, views: list[_View], fit: _Fit) -> CourtProblem | None:
    """Another level that fits this film as well as the accepted one.

    ``_better_level`` trusts the camera. But a camera can stretch until most of a wrong level's
    lines lie on something, above all at 360p, and then only a camera solved for the other level
    shows it. That takes seconds, and no such camera came near SURE_SCORE.
    """
    if fit.score >= SURE_SCORE:
        return None
    rivals = {}
    for level in SPECS:
        named = _at_level(views, level) if level != clicks.level else None
        if named:
            other = _best_fit(level, named, clicks.length_ft, kind=fit.cameras[0].kind)
            if other is not None:
                rivals[level] = other.score
    level = max(rivals, key=rivals.get, default=None)
    if level is None or rivals[level] < fit.score - LEVEL_MARGIN:
        return None
    detail = f"{level} scores {rivals[level]:.2f}, {clicks.level} {fit.score:.2f}"
    clear = rivals[level] > fit.score + LEVEL_MARGIN
    return CourtProblem(code="wrong_level", better_level=level if clear else None, detail=detail)


# ------------------------------------------------------------------------------- the solver
def _views(
    clicks: CourtClicks, images: dict[float, np.ndarray], masks: dict[float, np.ndarray]
) -> tuple[list[_View], list[CourtProblem]]:
    views, problems = [], []
    model = court_spec(clicks.level, clicks.length_ft).landmarks()
    width, height = clicks.image_size

    def problem(code, frame, detail=""):
        problems.append(CourtProblem(code=code, timestamp_s=frame.timestamp_s, detail=detail))

    for frame in clicks.keyframes:
        image = images.get(frame.timestamp_s)
        if image is None or image.shape[:2] != (height, width):
            size = "no picture" if image is None else f"{image.shape[1]}x{image.shape[0]}"
            problem("frame_not_found", frame, f"{size}, clicked in {width}x{height}")
            continue
        landmarks = {n: p for n, p in frame.landmarks.items() if n in model}
        if len(landmarks) < MIN_LANDMARKS_PER_FRAME:
            problem("too_few_landmarks", frame, f"{len(landmarks)}")
            continue
        court = np.array([model[name] for name in landmarks])
        spread = math.sqrt(max(np.linalg.eigvalsh(np.cov(court.T))[0], 0.0))
        if spread < MIN_SPREAD_FT:
            problem("landmarks_bunched", frame, f"{spread:.1f} ft across")
            continue
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        views.append(_View(frame.timestamp_s, gray, masks.get(frame.timestamp_s), landmarks))
    if not problems and max(len(view.landmarks) for view in views) < MIN_LANDMARKS:
        for frame in clicks.keyframes:
            problem("too_few_landmarks", frame, f"no picture has {MIN_LANDMARKS}")
    return views, problems


def solve_court(
    clicks: CourtClicks,
    images: dict[float, np.ndarray],
    masks: dict[float, np.ndarray] | None = None,
) -> tuple[CourtSolution | None, list[CourtProblem]]:
    """``images``: keyframe time -> upright BGR picture; ``masks``: 0 on people and overlays.

    Returns a solution and no problems, or None and the reasons.
    """
    views, problems = _views(clicks, images, masks or {})
    if problems:
        return None, problems
    fit, source = _solve_level(clicks.level, views, clicks.length_ft)
    if fit is not None and fit.length_doubt_ft and fit.support >= DOUBTFUL_SUPPORT:
        return None, _problems(fit, views)  # the camera is fine: only its length is unknown
    doubtful = fit is None or (fit.support < DOUBTFUL_SUPPORT and len(views) == 1)
    if doubtful or _problems(fit, views):
        again = _without_one_click(clicks, views, fit)
        if again is not None and (fit is None or again.score > fit.score):
            fit, source = _finish(again, clicks.level, views, clicks.length_ft)
    problems = _problems(fit, views) if fit else []
    if fit is None or problems:
        return None, _explain(clicks, views, problems)
    level = _better_level(fit, views)
    if level:
        return None, [CourtProblem(code="wrong_level", better_level=level, detail=level)]
    rival = _rival_level(clicks, views, fit)
    if rival:
        return None, [rival]
    better = _better_length(clicks, views, fit.score + 0.04)
    if better:
        return None, [better]
    return _solution(clicks, views, fit, source), []


def _better_length(
    clicks: CourtClicks, views: list[_View], score_to_beat: float = -math.inf
) -> CourtProblem | None:
    """Whether the film clearly shows another length than the one typed in."""
    if clicks.length_ft is None:
        return None
    fit, _ = _solve_level(clicks.level, views, None)
    if fit is None or fit.shown_length_ft is None:
        return None
    if _problems(fit, views) or fit.score <= score_to_beat:
        return None
    shown_ft, spread = fit.shown_length_ft
    if abs(shown_ft - clicks.length_ft) <= max(MAX_LENGTH_DOUBT_FT, spread):
        return None
    detail = f"{fit.spec.length_ft:.1f} ft fits better than {clicks.length_ft:g} ft"
    return CourtProblem(
        code="lines_do_not_fit", detail=detail, better_length_ft=round(fit.spec.length_ft, 1)
    )


def _without_one_click(clicks: CourtClicks, views: list[_View], fit: _Fit | None) -> _Fit | None:
    """One slip can lead every start astray, so leave each click out in turn. What comes out is
    judged with all of them again."""
    tries = [
        (i, name)
        for i, view in enumerate(views)
        if len(view.landmarks) > MIN_LANDMARKS_PER_FRAME
        for name in view.landmarks
    ]
    if len(views) > 2 and fit is not None:  # with 8 pictures, trying all takes minutes
        tries.sort(key=lambda at: fit.click_errors_px[at[0]][at[1]], reverse=True)
        tries = tries[:MAX_LEFT_OUT]
    found = []
    for i, name in tries:
        rest = {n: p for n, p in views[i].landmarks.items() if n != name}
        fewer = [*views[:i], replace(views[i], landmarks=rest), *views[i + 1 :]]
        without = _best_fit(clicks.level, fewer, clicks.length_ft, quick=True)
        if without is not None:
            found.append(_score(without, views))
    return _polish(found, views, clicks.length_ft is None) if found else None


def _explain(
    clicks: CourtClicks, views: list[_View], problems: list[CourtProblem]
) -> list[CourtProblem]:
    """Better reasons than "it doesn't fit", where another try finds what does."""
    better = _better_length(clicks, views)
    if better:
        return [better]
    swap = {"left": "right", "right": "left"}
    mirrored = [
        replace(
            view,
            landmarks={
                "_".join(swap.get(part, part) for part in name.split("_")): p
                for name, p in view.landmarks.items()
            },
        )
        for view in views
    ]
    fit = _best_fit(clicks.level, mirrored, clicks.length_ft, quick=True)
    if fit is not None and not _problems(fit, mirrored):
        return [
            CourtProblem(
                code="landmark_misplaced",
                timestamp_s=view.timestamp_s,
                landmarks=[n for n in view.landmarks if "left" in n or "right" in n],
                detail="fits with left and right swapped",
            )
            for view in views
        ]
    for level in SPECS:
        if level != clicks.level:
            named = _at_level(views, level)
            if named is None:
                continue
            fit = _best_fit(level, named, clicks.length_ft, quick=True)
            if fit is not None:
                fit = _polish([fit], named, clicks.length_ft is None)
            if fit is not None and not _problems(fit, named):
                return [CourtProblem(code="wrong_level", better_level=level, detail=level)]
    return problems or [CourtProblem(code="lines_do_not_fit", detail="no camera fits the clicks")]


def _solution(clicks: CourtClicks, views: list[_View], fit: _Fit, source: str) -> CourtSolution:
    keyframes = []
    for view, camera in zip(views, fit.cameras, strict=True):
        stats = alignment(view.gray, camera, fit.spec, fit.style, view.mask, fit.exclude)
        kept = camera.planar() if camera.kind == "pinhole" else camera
        keyframes.append(
            SolvedFrame(
                timestamp_s=view.timestamp_s,
                camera=kept.to_dict(),
                alignment=stats.alignment,
                landmarks=view.landmarks,
            )
        )
    panorama = fit.cameras[0].kind == "panorama"
    return CourtSolution(
        solver_version=COURT_SOLVER_VERSION,
        court=CourtDimensions(**fit.spec.to_dict(), length_source=source),
        image_size=clicks.image_size,
        camera_model="panorama" if panorama else "planar",
        frame_params=("u0",) if panorama else G_PARAMS,
        line_style=fit.style,
        exclude_lines=fit.exclude,
        keyframes=keyframes,
    )


def solution_spec(court: CourtSolution | CourtDimensions) -> CourtSpec:
    dimensions = court.court if isinstance(court, CourtSolution) else court
    return CourtSpec(**dimensions.model_dump(exclude={"length_source"}))


def solution_camera(solution: CourtSolution, index: int) -> Camera:
    return camera_from_dict(solution.keyframes[index].camera)


def preview(solution: CourtSolution) -> list[PreviewFrame]:
    """The court drawn into every keyframe: runs of points inside the picture, per line."""
    spec = solution_spec(solution)
    width, height = solution.image_size
    frames = []
    for index, keyframe in enumerate(solution.keyframes):
        camera = solution_camera(solution, index)
        lines = []
        for line in spec.lines():
            points = camera.court_to_image(line.sample(PREVIEW_STEP_FT)[0])
            with np.errstate(invalid="ignore"):
                inside = ((points >= 0) & (points <= (width, height))).all(axis=1)
            runs = np.split(np.arange(len(points)), np.flatnonzero(np.diff(inside)) + 1)
            for run in runs:
                if inside[run[0]] and len(run) > 1:
                    pixels = [(round(float(x), 1), round(float(y), 1)) for x, y in points[run]]
                    lines.append(PreviewLine(name=line.name, points=pixels))
        frames.append(PreviewFrame(timestamp_s=keyframe.timestamp_s, lines=lines))
    return frames
