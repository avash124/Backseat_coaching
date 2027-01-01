"""How often does the court solver get it right? Drawn courts, seen by drawn cameras.

    python -m tracking.tests.court_simulation --trials 20 --workers 4
    python -m tracking.tests.court_simulation --trials 5 --mistake swapped
    python -m tracking.tests.court_simulation --trials 10 --lengths

Every trial draws a gym (floor, lines, other sports' lines, painted lane and borders, people in
the way) through a random camera, clicks 6 spread-out landmarks a few pixels off, solves, and
compares with the true camera. One row per level and length:

    usable    accepted, and right to within USABLE_FT wherever it will be used
    refused   no solution: costs the coach a re-click
    WRONG     accepted but off by more than that, or the wrong kind of camera: costs the game
"""

from __future__ import annotations

import argparse
import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np

from tracking.calibration import Camera, Distortion, PanoramaCamera, PlanarCamera, look_at_rvec
from tracking.court_model import CourtSpec, court_spec
from tracking.schemas import ClickedFrame, CourtClicks

W, H = 1280, 720
COURTS = [("hs", 84.0), ("hs", 94.0), ("hs", 85.75), ("hs", 74.0), ("ncaa", 94.0), ("nba", 94.0)]
VIEWS = ("one end", "midcourt and an end", "both ends")
USABLE_FT = 1.5
TEXTURE_PPF = 20  # pixels per foot of the drawn floor
APRON_FT = 14.0


@dataclass
class Scene:
    spec: CourtSpec
    kind: str  # panorama | planar
    camera: Camera
    image: np.ndarray
    clicks: CourtClicks


def _floor(spec: CourtSpec, rng, painted: bool) -> np.ndarray:
    """The gym from straight above, BGR; row 0 is the far side."""
    size = (
        int((spec.length_ft + 2 * APRON_FT) * TEXTURE_PPF),
        int((spec.width_ft + 2 * APRON_FT) * TEXTURE_PPF),
    )
    wood = np.array([110, 165, 205]) + rng.integers(-15, 25, 3)
    planks = rng.normal(0, 5, (size[1] // 6 + 1, size[0] // 80 + 1, 1)).astype(np.float32)
    grain = cv2.resize(planks, size, interpolation=cv2.INTER_NEAREST)
    floor = np.clip(wood + grain[..., None], 0, 255).astype(np.uint8)

    def px(points):
        p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        x = (p[:, 0] + spec.half_length + APRON_FT) * TEXTURE_PPF
        y = (spec.half_width + APRON_FT - p[:, 1]) * TEXTURE_PPF
        return np.rint(np.column_stack((x, y))).astype(np.int32)

    def stroke(points, color, feet=0.167):
        cv2.polylines(floor, [px(points)], False, color, max(2, round(feet * TEXTURE_PPF)))

    line = (25, 25, 25) if rng.random() < 0.5 else (245, 245, 245)
    if painted:
        paint = tuple(int(v) for v in rng.choice([(130, 40, 90), (160, 60, 20), (40, 30, 150)]))
        border = float(rng.uniform(3, 8))
        outer, inner = px(spec.outline(border)), px(spec.outline())
        ring = np.zeros(floor.shape[:2], np.uint8)
        cv2.fillPoly(ring, [outer], 255)
        cv2.fillPoly(ring, [inner], 0)
        floor[ring > 0] = paint
        for s in (-1, 1):
            base, ft = s * spec.half_length, s * (spec.half_length - spec.ft_line_from_baseline_ft)
            lane = spec.lane_width_ft / 2
            cv2.fillPoly(floor, [px([(base, -lane), (ft, -lane), (ft, lane), (base, lane)])], paint)
            for k in range(8):  # letters along the baseline
                y = -16 + 4.5 * k
                stroke([(base + s * 1, y), (base + s * (border - 1), y + 2)], (230, 230, 230), 0.7)
        logo = 6.0 if rng.random() < 0.6 else float(rng.uniform(7, 10))  # some paint it bigger
        cv2.circle(
            floor, tuple(int(v) for v in px([(0, 0)])[0]), int(logo * TEXTURE_PPF), paint, -1
        )
        stroke([(-3, -2), (0, 3), (3, -2)], (230, 230, 230), 1.0)
    else:  # a multi-sport floor
        L, half = spec.half_length, spec.half_width
        for color, x, y in (((240, 240, 240), 30, 15), ((40, 210, 230), 22, half + 4)):
            if line[0] > 200 and color[0] > 200:
                color = (150, 60, 30)
            corners = [(-x, -y), (x, -y), (x, y), (-x, y), (-x, -y)]
            stroke(corners, color)
            for t in (-10, 10):
                stroke([(t, -y), (t, y)], color)
        stroke([(-L, half + 6), (L, half + 6)], (60, 60, 200))
    skip = {n for n in ("sideline", "baseline", "lane") if painted and rng.random() < 0.5}
    if painted and logo > 6:
        skip.add("center_circle")
    for item in spec.lines():
        if not any(word in item.name for word in skip):  # else only the colors meet there
            stroke(item.sample(0.1)[0], line)
    return floor


def _shows(camera: Camera, spec: CourtSpec, view: str) -> bool:
    seen = visible_landmarks(camera, spec)
    ends = sum(
        any(f"{end}_elbow" in n for n in seen) and any(f"{end}_lane_baseline" in n for n in seen)
        for end in ("left", "right")
    )
    middle = any("halfcourt" in name for name in seen)
    return {
        "one end": ends == 1 and not any("half" in n or "center" in n for n in seen),
        "midcourt and an end": ends == 1 and middle,
        "both ends": ends == 2,
    }[view]


def _camera(kind: str, spec: CourtSpec, rng, view: str | None = None) -> Camera:
    x = float(rng.uniform(-10, 10))
    side = float(rng.choice([-1, 1]))
    if kind == "panorama":
        position = (x, -spec.half_width - float(rng.uniform(6, 25)), float(rng.uniform(11, 25)))
        tilt = position[2] if rng.random() < 0.3 else 0.0
        f = float(rng.uniform(0.33, 0.6)) * W
        camera = PanoramaCamera(position, look_at_rvec(position, (x, 0.0, tilt)), f, 0.0, 0.0)
        # The crop sits so that the middle of one half is in the middle of the picture.
        aim = camera.court_to_image(np.array([[side * rng.uniform(12, 28), -4.0]]))[0]
        return camera.with_vector(("u0", "v0"), (W / 2 - aim[0], H * 0.55 - aim[1]))
    position = np.array([x, -spec.half_width - rng.uniform(20, 60), rng.uniform(13, 40)])
    # Some show only one end, where the length can't be measured.
    target = (side * rng.uniform(16, 34), rng.uniform(-6, 4), 0.0)
    f = W / 2 / math.tan(math.radians(rng.uniform(30, 62)) / 2)
    if view == "both ends":
        target, f = (0.0, -4.0, 0.0), W / 2 / math.tan(math.radians(rng.uniform(60, 90)) / 2)
    R = cv2.Rodrigues(np.asarray(look_at_rvec(position, target)))[0]
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    G = K @ np.column_stack((R[:, 0], R[:, 1], -R @ position))
    k1 = float(rng.uniform(-0.12, 0)) if rng.random() < 0.3 else 0.0
    return PlanarCamera(G / G[2, 2], Distortion.centered(W, H, k1))


def _draw(kind: str, camera: Camera, spec: CourtSpec, floor: np.ndarray, rng) -> np.ndarray:
    scale = 2  # drawn larger and shrunk, so that far lines fade like in a real picture
    u, v = np.meshgrid(np.arange(W * scale) + 0.5, np.arange(H * scale) + 0.5)
    pixels = np.column_stack((u.ravel(), v.ravel())) / scale
    court = camera.image_to_court(pixels)
    map_x = (court[:, 0] + spec.half_length + APRON_FT) * TEXTURE_PPF
    map_y = (spec.half_width + APRON_FT - court[:, 1]) * TEXTURE_PPF
    maps = [
        np.nan_to_num(m, nan=-1).reshape(H * scale, W * scale).astype(np.float32)
        for m in (map_x, map_y)
    ]
    big = cv2.remap(floor, *maps, cv2.INTER_LINEAR, borderValue=(1, 2, 3))
    image = cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA)
    crowd = cv2.resize(rng.integers(0, 200, (H // 9, W // 9, 3), np.uint8), (W, H))
    off_floor = cv2.resize((big == (1, 2, 3)).all(axis=2).astype(np.uint8), (W, H)) > 0
    image[off_floor] = crowd[off_floor]
    feet = [(rng.uniform(-0.5, 0.5) * spec.length_ft, rng.uniform(-24, 24)) for _ in range(13)]
    if kind == "planar" and rng.random() < 0.5:  # benches in front of the near sideline
        feet += [(x, -spec.half_width - rng.uniform(1, 5)) for x in np.arange(-45, 45, 2.5)]
    if kind == "planar" and rng.random() < 0.5:  # advertising boards behind the far sideline
        back = spec.half_width + float(rng.uniform(2.5, 6))
        for x in np.arange(-spec.half_length, spec.half_length, 8.0):
            ends = np.array([[x, back], [x + 8, back]])
            low, ppf = camera.court_to_image(ends), camera.pixels_per_foot(ends)
            if np.isfinite(low).all() and np.isfinite(ppf).all():
                high = low - np.column_stack((np.zeros(2), 4.5 * ppf))
                color = tuple(int(c) for c in rng.choice([20, 120, 240], 3))
                board = np.rint([low[0], low[1], high[1], high[0]]).astype(np.int32)
                cv2.fillPoly(image, [board], color)
    for foot in feet:  # people
        foot = np.array([foot])
        [p], [ppf] = camera.court_to_image(foot), camera.pixels_per_foot(foot)
        if np.isfinite(p).all() and np.isfinite(ppf) and 0 < p[0] < W and 0 < p[1] < H:
            half, tall = max(2, 0.9 * ppf), 7.0 * ppf
            center = (int(p[0]), int(p[1] - tall / 2))
            color = tuple(int(c) for c in rng.integers(0, 255, 3))
            cv2.ellipse(image, center, (int(half), int(tall / 2)), 0, 0, 360, color, -1)
    image = cv2.GaussianBlur(image, (0, 0), float(rng.uniform(0.5, 1.0)))
    noisy = image + rng.normal(0, 3, image.shape)
    jpeg = cv2.imencode(
        ".jpg", np.clip(noisy, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 70]
    )
    return cv2.imdecode(jpeg[1], cv2.IMREAD_COLOR)


def visible_landmarks(camera: Camera, spec: CourtSpec) -> dict[str, np.ndarray]:
    out = {}
    for name, xy in spec.landmarks().items():
        p = camera.court_to_image(np.array([xy]))[0]
        if np.isfinite(p).all() and 5 < p[0] < W - 5 and 5 < p[1] < H - 5:
            out[name] = p
    return out


def _click(camera: Camera, spec: CourtSpec, rng, count: int, noise_px: float) -> dict:
    """Spread out like the page asks for: each click the farthest of a few random ones."""
    seen = {n: p for n, p in visible_landmarks(camera, spec).items() if "hash" not in n}
    names = [str(rng.choice(list(seen)))]
    while len(names) < min(count, len(seen)):
        rest = [n for n in seen if n not in names]
        some = rng.choice(rest, min(8, len(rest)), replace=False)
        names.append(
            str(max(some, key=lambda n: min(np.linalg.norm(seen[n] - seen[m]) for m in names)))
        )
    return {n: tuple(float(v) for v in seen[n] + rng.normal(0, noise_px, 2)) for n in names}


def make_scene(
    level: str,
    length_ft: float,
    kind: str,
    seed: int,
    clicks: int = 6,
    noise_px: float | None = None,
    view: str | None = None,
) -> Scene:
    """``view``: one of VIEWS, for planar cameras; None: whatever comes."""
    rng = np.random.default_rng([seed, int(length_ft * 100), len(level), len(kind)])
    spec = court_spec(level, length_ft)
    painted = kind == "planar" and rng.random() < 0.6
    while True:
        camera = _camera(kind, spec, rng, view)
        if len(visible_landmarks(camera, spec)) >= 10 and (not view or _shows(camera, spec, view)):
            break
    noise = float(rng.uniform(2, 6)) if noise_px is None else noise_px
    image = _draw(kind, camera, spec, _floor(spec, rng, painted), rng)
    frame = ClickedFrame(timestamp_s=1.0, landmarks=_click(camera, spec, rng, clicks, noise))
    return Scene(
        spec, kind, camera, image, CourtClicks(level=level, image_size=(W, H), keyframes=[frame])
    )


def court_errors(
    camera: Camera, spec: CourtSpec, scene: Scene, from_baseline: bool = False
) -> np.ndarray:
    """Feet between where the solved and the true camera put the same pixel.

    A panorama camera is used on every crop, so the whole court counts; a planar one is only
    this picture. ``from_baseline``: count from the nearer baseline, for a length that the
    solver says it could not measure.
    """
    truth = scene.spec
    x, y = np.meshgrid(
        np.linspace(-1, 1, 25) * truth.half_length, np.linspace(-1, 1, 15) * truth.half_width
    )
    court = np.column_stack((x.ravel(), y.ravel()))
    pixels = scene.camera.court_to_image(court)
    keep = np.isfinite(pixels).all(axis=1)
    if scene.kind == "planar":
        with np.errstate(invalid="ignore"):
            keep &= ((pixels >= 0) & (pixels < (W, H))).all(axis=1)
    found, court = camera.image_to_court(pixels[keep]), court[keep]
    if from_baseline:
        court[:, 0] += np.sign(court[:, 0]) * (spec.half_length - truth.half_length)
    return np.nan_to_num(np.linalg.norm(found - court, axis=1), nan=1e3)


def with_mistake(clicks: CourtClicks, mistake: str, seed: int) -> CourtClicks:
    """What a coach can get wrong besides a shaky hand."""
    rng = np.random.default_rng(seed)
    [frame] = clicks.keyframes
    landmarks = dict(frame.landmarks)
    names = list(landmarks)
    if mistake == "slip":  # one click somewhere else
        landmarks[str(rng.choice(names))] = (float(rng.uniform(0, W)), float(rng.uniform(H / 3, H)))
    elif mistake == "exchanged":  # two landmarks taken for each other
        a, b = (str(n) for n in rng.choice(names, 2, replace=False))
        landmarks[a], landmarks[b] = landmarks[b], landmarks[a]
    elif mistake == "swapped":  # left and right mixed up everywhere
        other = {"left": "right", "right": "left"}
        landmarks = {
            "_".join(other.get(part, part) for part in name.split("_")): p
            for name, p in landmarks.items()
        }
    frame = frame.model_copy(update={"landmarks": landmarks})
    update = {"keyframes": [frame]}
    if mistake == "level":
        update["level"] = "hs" if clicks.level != "hs" else "ncaa"
    if mistake == "length":  # typed in, 3 to 6 ft off
        spec = court_spec(clicks.level, clicks.length_ft)
        update["length_ft"] = spec.length_ft + float(rng.choice([-1, 1]) * rng.uniform(3, 6))
    return clicks.model_copy(update=update)


def run_trial(args) -> dict:
    from tracking.court_solve import solution_camera, solution_spec, solve_court

    level, length, kind, seed, mistake, view = args
    cv2.setNumThreads(1)
    scene = make_scene(level, length, kind, seed, view=view)
    clicks = scene.clicks
    if mistake == "length":
        clicks = clicks.model_copy(update={"length_ft": length})
    if mistake:
        clicks = with_mistake(clicks, mistake, seed)
    started = time.perf_counter()
    solution, problems = solve_court(clicks, {1.0: scene.image})
    row = {"level": level, "length": length, "kind": kind, "seed": seed, "view": view}
    row["seconds"] = time.perf_counter() - started
    if solution is None:
        return {
            **row,
            "result": "refused",
            "why": [(p.code, p.better_level, p.detail, p.landmarks) for p in problems],
        }
    camera, spec = solution_camera(solution, 0), solution_spec(solution)
    errors = court_errors(camera, spec, scene, solution.court.length_source == "standard")
    row |= {
        "max_ft": float(errors.max()),
        "median_ft": float(np.median(errors)),
        "model": solution.camera_model,
        "right_model": solution.camera_model == kind,
        "style": solution.line_style,
        "alignment": solution.keyframes[0].alignment,
        "length_ft": solution.court.length_ft,
        "source": solution.court.length_source,
    }
    right = errors.max() <= USABLE_FT and row["right_model"]
    return {**row, "result": "usable" if right else "WRONG"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trials", type=int, default=20, help="per court and kind of camera")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--first-seed", type=int, default=1000)
    parser.add_argument("--mistake", choices=["slip", "exchanged", "swapped", "level", "length"])
    parser.add_argument(
        "--lengths", action="store_true", help="only: is the length right, by what the film shows?"
    )
    args = parser.parse_args()
    seeds = range(args.first_seed, args.first_seed + args.trials)
    groups = [(*court, kind, None) for court in COURTS for kind in ("panorama", "planar")]
    if args.lengths:
        groups = [("hs", ft, "planar", view) for view in VIEWS for ft in (84.0, 85.75, 89.0, 94.0)]
    tasks = [
        (level, length, kind, seed, args.mistake, view)
        for level, length, kind, view in groups
        for seed in seeds
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(run_trial, tasks))
    for row in rows:
        if row["result"] != "usable":
            print(row)
    print(f"\n{'court':34}{'usable':>8}{'refused':>9}{'WRONG':>7}{'measured':>10}{'worst':>8}")
    for i, (level, length, kind, view) in enumerate(groups):
        some = rows[i * args.trials : (i + 1) * args.trials]
        results = [row["result"] for row in some]
        share = [results.count(result) / len(some) for result in ("usable", "refused", "WRONG")]
        off = [abs(r["length_ft"] - length) for r in some if r.get("source") == "measured"]
        print(
            f"{level:5}{length:<7g}{view or kind:22}"
            f"{share[0]:8.0%}{share[1]:9.0%}{share[2]:7.0%}"
            f"{len(off):10}{max(off, default=0):5.1f} ft"
            f"  {np.mean([r['seconds'] for r in some]):.0f} s"
        )


if __name__ == "__main__":
    main()
