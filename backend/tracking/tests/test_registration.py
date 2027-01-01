"""Registration on synthetic film: a camera that turns and zooms over a drawn court."""

from itertools import pairwise
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from tracking.artifacts import tracks_writer
from tracking.calibration import G_PARAMS, PanoramaCamera, PinholeCamera, look_at_rvec
from tracking.config import DecodeConfig, RegistrationConfig
from tracking.court_model import court_spec
from tracking.registration import (
    Check,
    CourtFinder,
    CourtRegistration,
    _fill,
    _gaps,
    locate_saved,
    moved,
    pinhole_from_planar,
    register_video,
)
from tracking.schemas import CameraMotionFrame, CourtDimensions, CourtSolution, SolvedFrame
from tracking.tests.test_pipeline import write_video

W, H, FPS = 640, 360, 15
SPEC = court_spec("hs", 86.0)
SEAT = (-4.0, -62.0, 26.0)
FLOOR_COLOR = (120, 170, 205)
# Everywhere on the court, to compare cameras where players stand.
FLOOR_POINTS = np.array([[x, y] for x in range(-42, 43, 6) for y in range(-24, 25, 6)], float)


def camera(aim_x, zoom=700.0, seat=SEAT):
    return PinholeCamera(seat, look_at_rvec(seat, (aim_x, 0.0, 0.0)), zoom, (W, H))


def noise(shape, seed, sigma=2.0, spread=60):
    image = np.random.default_rng(seed).normal(0, 1, shape).astype(np.float32)
    image = cv2.GaussianBlur(image, (0, 0), sigma)
    return image / image.std() * spread


def draw_lines(image, view, color, thickness):
    for line in SPEC.lines():
        pixels = view.court_to_image(line.sample(0.1)[0])
        pixels = pixels[(np.abs(np.nan_to_num(pixels, nan=9e9)) < 9000).all(axis=1)]
        sixteenths = np.rint(16 * pixels).astype(np.int32)
        cv2.polylines(image, [sixteenths], False, color, thickness, cv2.LINE_AA, shift=4)


class Gym:
    """One huge picture taken from the camera's seat; what a turned camera sees is a warp of it."""

    def __init__(self, seat=SEAT, seed=0):
        width, height = 3600, 1200
        aim = look_at_rvec(seat, (0.0, 0.0, 0.0))
        self.wide = PinholeCamera(seat, aim, 1000.0, (width, height))
        image = np.full((height, width, 3), FLOOR_COLOR, np.float32)
        image += noise((height, width), seed, 1.5, 3)[..., None]
        xs, ys = np.meshgrid(np.arange(width), np.arange(height))
        floor = self.wide.image_to_court(np.column_stack((xs.ravel(), ys.ravel())))
        stands = ~(floor[:, 1] < SPEC.half_width + 8).reshape(height, width)
        image[stands] = 110 + noise((height, width, 3), seed + 1, 2.5)[stands]
        self.image = np.clip(image, 0, 255).astype(np.uint8)
        draw_lines(self.image, self.wide, (30, 30, 30), 3)

    def look(self, view):
        return cv2.warpPerspective(self.image, between(self.wide, view), (W, H))


def between(a, b):
    """Picture movement from one camera to another in the same seat."""
    M = b.planar().G @ np.linalg.inv(a.planar().G)
    return M / M[2, 2]


GYM = Gym()


def solution(view, timestamp_s, **changes):
    key = SolvedFrame(timestamp_s=timestamp_s, camera=view.to_dict(), alignment=0.9)
    values = {
        "solver_version": "test",
        "court": CourtDimensions(**SPEC.to_dict(), length_source="measured"),
        "image_size": (W, H),
        "camera_model": "planar",
        "frame_params": G_PARAMS,
        "line_style": "dark",
        "keyframes": [key],
    }
    return CourtSolution(**(values | changes))


def register(folder, images, steps, clicked, people=()):
    """Runs the stage on a film. ``steps``: movement into each frame, None after a cut."""
    times = [k / FPS for k in range(len(images))]
    write_video(folder / "film.mp4", images, times)
    header = {"video": {"width": W, "height": H, "fps": FPS}, "provenance": {}}
    rows = ",".join(f"[{x1},{y1},{x2},{y2},0.9,0]" for x1, y1, x2, y2 in people)
    with (folder / "detections.jsonl").open("w") as handle:
        for k in range(len(images)):
            handle.write(f'{{"frame_index": {k}, "detections": [{rows}]}}\n')
    motion = {**header, "schema_version": "1.0", "motion_version": "test", "overlay_boxes": []}
    with tracks_writer(folder / "motion.json", motion) as save:
        for k, step in enumerate(steps):
            save(
                CameraMotionFrame(
                    frame_index=k,
                    timestamp_s=times[k],
                    H=(np.eye(3) if step is None else step).tolist(),
                    ok=step is not None,
                    inliers=100,
                    reset=step is None,
                )
            )
    stats = register_video(
        folder / "film.mp4",
        folder / "detections.jsonl",
        folder / "motion.json",
        clicked,
        folder / "court.json",
        header,
        DecodeConfig(),
        RegistrationConfig(survey_step_s=1.0),
    )
    return CourtRegistration.load(folder / "court.json"), stats


def errors_ft(registration, views):
    """Per frame, the worst error where the picture shows the court; None if not mapped."""
    out = []
    for k, view in enumerate(views):
        found = registration.camera(k)
        if view is None or found is None:
            out.append(None)
            continue
        pixels = view.court_to_image(FLOOR_POINTS)
        seen = (pixels > 0).all(axis=1) & (pixels < (W, H)).all(axis=1)
        off = found.image_to_court(pixels[seen]) - FLOOR_POINTS[seen]
        out.append(float(np.linalg.norm(off, axis=1).max()))
    return out


def movements(views):
    """What the motion stage would measure on one take."""
    return [None] + [between(a, b) for a, b in pairwise(views)]


def test_a_moved_camera_is_the_one_that_fits_the_pixels():
    free = ("r0", "r1", "r2", "f")
    here, there = camera(-6.0), camera(4.0, 800.0)
    grid = np.array([[x, y] for x in (60.0, 320.0, 580.0) for y in (150.0, 250.0, 340.0)])
    found = moved(here, grid, there.court_to_image(here.image_to_court(grid)), free)
    assert found.f == pytest.approx(800.0, rel=0.002)
    assert found.rvec == pytest.approx(there.rvec, abs=1e-3)
    # A perspective term too small to see (a third of a pixel) must not turn the camera:
    # read off the matrix it would be 0.4 degrees, 5 pixels.
    M = np.eye(3)
    M[2, 0] = 1e-5
    points = np.column_stack((grid - (W / 2, H / 2), np.ones(len(grid)))) @ M.T
    after = moved(here, grid, points[:, :2] / points[:, 2:] + (W / 2, H / 2), free)
    shift = after.court_to_image(FLOOR_POINTS) - here.court_to_image(FLOOR_POINTS)
    assert np.nanmedian(np.abs(shift)) < 1.0


def test_the_seat_is_read_off_a_homography():
    view = camera(20.0, 820.0).with_vector(("k1",), (0.04,))
    found = pinhole_from_planar(view.planar(), SPEC, (W, H))
    assert found.position == pytest.approx(SEAT, abs=0.05)
    assert found.f == pytest.approx(820.0, rel=0.002)


@pytest.fixture(scope="module")
def cut_film(tmp_path_factory):
    """A pan with a zoom, a cut to a close-up, and a cut back to the other end of the court."""
    pan = [camera(-16 + 0.7 * k, 700 + 3 * k) for k in range(45)]
    back = [camera(24 - 0.3 * k, 760.0) for k in range(30)]
    close_up = np.clip(90 + noise((H, W, 3), 5, 12, 50), 0, 255).astype(np.uint8)
    views = pan + [None] * 30 + back
    images = [close_up if view is None else GYM.look(view) for view in views]
    steps = movements(pan) + [None] + [np.eye(3)] * 29 + movements(back)
    folder = tmp_path_factory.mktemp("cut")
    return views, *register(folder, images, steps, solution(pan[20].planar(), 20 / FPS))


def test_a_pan_and_the_return_after_a_cut_are_mapped(cut_film):
    views, registration, stats = cut_film
    errors = errors_ft(registration, views)
    # Before and after the clicked frame, and at the end of the court nobody clicked.
    for part in (errors[:20], errors[20:45], errors[75:]):
        assert None not in part and max(part) < 1.0 and np.median(part) < 0.5
    assert stats["frames"] == 105 and stats["mapped_frames"] == 75


def test_a_close_up_is_a_gap_with_its_reason(cut_film):
    _, registration, _ = cut_film
    assert all(registration.camera(k) is None for k in range(45, 75))
    (gap,) = registration.gaps
    assert (gap.start_s, gap.end_s) == pytest.approx((45 / FPS, 74 / FPS), abs=1e-3)
    assert gap.reason == "no_court_in_view"


@pytest.mark.parametrize(
    ("height", "reason"), [(80, "other_view"), (250, "no_court_in_view")], ids=["wide", "close"]
)
def test_a_replay_from_another_seat_is_not_mapped(tmp_path, height, reason):
    """Whether a new click could help is told by the size of the people."""
    seat = (52.0, -50.0, 12.0)
    replay = [camera(10 + 0.3 * k, 500.0, seat) for k in range(30)]
    pan = [camera(-6 + 0.5 * k) for k in range(30)]
    behind = Gym(seat, seed=7)
    images = [GYM.look(view) for view in pan] + [behind.look(view) for view in replay]
    steps = movements(pan) + movements(replay)
    clicked, person = solution(pan[5].planar(), 5 / FPS), (300, 60, 340, 60 + height)
    registration, _ = register(tmp_path, images, steps, clicked, [person])
    assert all(registration.camera(k) is not None for k in range(30))
    assert all(registration.camera(k) is None for k in range(30, 60))
    assert [gap.reason for gap in registration.gaps] == [reason]


def test_wrong_camera_motion_never_leads_to_a_wrong_court(tmp_path):
    """The motion stage reports a still camera while the picture pans, fast from second 1."""
    views = [camera(-20 + min(2.0 * max(k - 15, 0), 44)) for k in range(60)]
    steps = [None] + [np.eye(3)] * 59
    images = [GYM.look(view) for view in views]
    registration, _ = register(tmp_path, images, steps, solution(views[5].planar(), 5 / FPS))
    errors = errors_ft(registration, views)
    assert None not in errors[:12] and max(errors[:12]) < 1.0
    assert all(error is None or error < 3.0 for error in errors)
    assert None in errors and registration.gaps


def test_a_fit_alone_among_failed_looks_is_dropped():
    """On another camera's picture one chance fit is likelier than one view of the court."""
    view = camera(0.0)
    finder = CourtFinder(solution(view.planar(), 0.0), RegistrationConfig())
    steps = [
        CameraMotionFrame(
            frame_index=k,
            timestamp_s=k / FPS,
            H=np.eye(3).tolist(),
            ok=k > 0,
            inliers=100,
            reset=k == 0,
        )
        for k in range(30)
    ]
    motion, failed, fit = SimpleNamespace(frames=steps), Check(None), Check(view, 0.6)
    alone = _fill(motion, {5: failed, 15: fit, 25: failed}, finder)
    assert all(values is None for values in alone)
    twice = _fill(motion, {5: failed, 12: fit, 18: fit, 25: failed}, finder)
    assert [k for k, values in enumerate(twice) if values is not None] == list(range(12, 19))


@pytest.mark.parametrize(
    ("until", "reason"), [(14, "no_court_in_view"), (40, "drifted")], ids=["dissolve", "lost"]
)
def test_only_a_loss_that_lasts_asks_for_a_click(until, reason):
    steps = [SimpleNamespace(timestamp_s=k / FPS, reset=k == 0) for k in range(60)]
    params = [None if 10 <= k <= until else np.zeros(8) for k in range(60)]
    checks = {10: Check(None)}
    (gap,) = _gaps(SimpleNamespace(frames=steps), checks, params, 1.0)
    assert (gap.start_s, gap.end_s, gap.reason) == (10 / FPS, until / FPS, reason)


def test_players_over_the_lines_do_not_pull_the_camera(tmp_path):
    views = [camera(-8 + 0.4 * k) for k in range(30)]
    boxes = [(x, y, x + 60, y + 90) for x in range(30, 600, 80) for y in (90, 230)]
    images = [GYM.look(view) for view in views]
    for image, view in zip(images, views, strict=True):
        # The worst that players can wear: lines just beside the real ones.
        beside = np.full_like(image, FLOOR_COLOR)
        draw_lines(beside, view, (30, 30, 30), 2)
        beside = np.roll(beside, 4, axis=0)
        for x1, y1, x2, y2 in boxes:
            image[y1:y2, x1:x2] = beside[y1:y2, x1:x2]
    clicked = solution(views[0].planar(), 0.0)
    registration, _ = register(tmp_path, images, movements(views), clicked, boxes)
    errors = errors_ft(registration, views)
    assert None not in errors and max(errors) < 0.5


# ------------------------------------------------------------------ fixed panorama cameras
def crop(u0):
    seat = (-1.0, -36.0, 17.0)
    return PanoramaCamera(seat, look_at_rvec(seat, (0.0, 0.0, 0.0)), 320.0, u0, 150.0)


def panorama_picture(view, seed=0):
    # The texture belongs to the panorama, so it moves with the crop.
    left = 1000 - round(view.u0)
    texture = noise((H, 2000), seed, 2.0, 8)[:, left : left + W]
    image = np.clip(170 + texture, 0, 255).astype(np.uint8)
    draw_lines(image, view, 30, 1)
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


def panorama_solution(view, timestamp_s=0.0):
    return solution(view, timestamp_s, camera_model="panorama", frame_params=("u0",))


def test_a_moving_crop_is_followed(tmp_path):
    views = [crop(200 + 5.0 * k) for k in range(45)]
    steps = [None] + [np.array([[1, 0, 5.0], [0, 1, 0], [0, 0, 1]])] * 44
    images = [panorama_picture(view) for view in views]
    registration, _ = register(tmp_path, images, steps, panorama_solution(views[30], 30 / FPS))
    found = [registration.camera(k).u0 for k in range(45)]
    assert found == pytest.approx([view.u0 for view in views], abs=1.0)


def test_a_saved_court_is_found_in_another_game():
    saved = panorama_solution(crop(300.0))
    truth = {3.0: 120.0, 60.0: 330.0, 200.0: 500.0}
    found = locate_saved(saved, {t: panorama_picture(crop(u), 3) for t, u in truth.items()})
    assert {k.timestamp_s: k.camera["u0"] for k in found.keyframes} == pytest.approx(truth, abs=1.0)
    assert found.court == saved.court and not found.keyframes[0].landmarks


def test_a_saved_court_is_not_found_where_it_is_not():
    saved = panorama_solution(crop(300.0))
    elsewhere = GYM.look(camera(0.0))
    assert locate_saved(saved, {1.0: elsewhere, 9.0: GYM.look(camera(20.0))}) is None
    # Another picture size, and a camera that somebody sets up and turns by hand.
    assert locate_saved(saved, {1.0: panorama_picture(crop(300.0))[:300]}) is None
    assert locate_saved(solution(camera(0.0).planar(), 0.0), {1.0: elsewhere}) is None
