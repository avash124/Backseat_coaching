import math
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from tracking.calibration import (
    G_PARAMS,
    PANORAMA_PARAMS,
    CalibrationFile,
    Distortion,
    LineMatches,
    LinePoints,
    MatchStats,
    PanoramaCamera,
    PinholeCamera,
    PlanarCamera,
    ViewObservations,
    alignment,
    apply_h,
    camera_from_dict,
    click_errors,
    draw_court,
    error_summary,
    fit_views,
    held_out_errors,
    look_at_rvec,
    match_lines,
    measure_landmarks,
    panorama_from_observations,
    planar_from_landmarks,
    refine_camera,
    solution_problems,
    solve_calibration,
    views_from_file,
)
from tracking.court_model import SPECS, court_spec

W, H = 1280, 720
COURTS = Path(__file__).parents[1] / "courts"


def planar_camera(spec, k1=0.0, yaw_deg=0.0, height_ft=25.0, back_ft=40.0):
    """A pinhole camera above the near sideline at midcourt, looking across the court."""
    f = 700.0
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    position = np.array([0.0, -spec.half_width - back_ft, height_ft])
    target = (math.sin(math.radians(yaw_deg)) * 40, 0.0, 0.0)
    R = cv2.Rodrigues(np.asarray(look_at_rvec(position, target)))[0]
    G = K @ np.column_stack((R[:, 0], R[:, 1], -R @ position))
    return PlanarCamera(G / G[2, 2], Distortion.centered(W, H, k1))


def panorama_camera(spec, u0=W / 2):
    position = (0.0, -spec.half_width - 10.0, 16.0)
    return PanoramaCamera(position, look_at_rvec(position, (12.0, 0.0, 0.0)), 640.0, u0, H / 2)


def level_panorama_camera(spec):
    """Not tilted, and cropped to the floor: its horizon (v0) is above the image."""
    position = (3.0, -spec.half_width - 20.0, 19.0)
    return PanoramaCamera(position, look_at_rvec(position, (3.0, 0.0, 19.0)), 760.0, 330.0, -60.0)


def visible_landmarks(camera, spec, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for name, xy in spec.landmarks().items():
        p = camera.court_to_image(np.array([xy]))[0]
        if np.isfinite(p).all() and 5 < p[0] < W - 5 and 5 < p[1] < H - 5:
            out[name] = tuple(p + rng.normal(0, noise, 2)) if noise else tuple(p)
    return out


def line_points(camera, spec, names, step=2.0, noise=0.0, seed=1):
    rng = np.random.default_rng(seed)
    out = []
    for name in names:
        pts, _ = spec.line(name).sample(step)
        img = camera.court_to_image(pts)
        with np.errstate(invalid="ignore"):
            keep = np.isfinite(img).all(axis=1) & (img[:, 0] > 0) & (img[:, 0] < W)
            keep &= (img[:, 1] > 0) & (img[:, 1] < H)
        if keep.sum() >= 3:
            img = img[keep] + rng.normal(0, noise, (keep.sum(), 2))
            out.append(LinePoints(line=name, points=[tuple(p) for p in img]))
    return out


def synthetic_frame(camera, spec, line_value=30, floor=170):
    image = np.full((H, W), floor, np.uint8)
    for line in spec.lines():
        pts, _ = line.sample(0.1)
        img = camera.court_to_image(pts)
        with np.errstate(invalid="ignore"):
            good = np.isfinite(img).all(axis=1) & (np.abs(img) < 5000).all(axis=1)
        for run in np.split(np.arange(len(img)), np.flatnonzero(~good)):
            run = run[good[run]]
            if len(run) > 1:
                cv2.polylines(image, [np.rint(img[run]).astype(np.int32)], False, line_value, 2)
    return image


def max_court_error(camera, truth, points):
    return np.linalg.norm(camera.image_to_court(truth.court_to_image(points)) - points, axis=1).max()


TEST_POINTS = np.array([[10.0, 5.0], [30.0, -10.0], [-5.0, 15.0], [0.0, 0.0]])


def test_distortion_roundtrip_and_barrel_direction():
    d = Distortion.centered(W, H, k1=-0.25)
    pts = np.array([[10.0, 10.0], [W / 2, H / 2], [900.0, 650.0], [W - 1.0, 5.0]])
    und = d.undistort(pts)
    np.testing.assert_allclose(d.distort(und), pts, atol=1e-6)
    assert np.linalg.norm(und[0] - (W / 2, H / 2)) > np.linalg.norm(pts[0] - (W / 2, H / 2))
    d2 = Distortion.centered(W, H, k1=-0.2, k2=0.05)
    np.testing.assert_allclose(d2.distort(d2.undistort(pts)), pts, atol=1e-6)


def test_apply_h_marks_points_behind_the_horizon():
    G = np.array([[1.0, 0, 0], [0, 1, 0], [0, 0.01, 1]])
    out = apply_h(G, np.array([[0.0, 0.0], [0.0, -200.0]]))
    assert np.isfinite(out[0]).all() and np.isnan(out[1]).all()


@pytest.mark.parametrize("make", [planar_camera, panorama_camera])
def test_camera_roundtrip_vectors_and_serialization(make):
    spec = SPECS["hs"]
    cam = make(spec)
    pts = np.array([[0.0, 0.0], [20.0, -10.0], [35.0, 20.0]])
    np.testing.assert_allclose(cam.image_to_court(cam.court_to_image(pts)), pts, atol=1e-6)
    same = cam.with_vector(cam.PARAMS, cam.vector(cam.PARAMS))
    np.testing.assert_allclose(same.court_to_image(pts), cam.court_to_image(pts), atol=1e-6)
    back = camera_from_dict(cam.to_dict())
    np.testing.assert_allclose(back.court_to_image(pts), cam.court_to_image(pts), atol=1e-6)


def test_planar_fit_recovers_distortion_from_landmarks_and_lines():
    spec = SPECS["hs"]
    truth = planar_camera(spec, k1=-0.22, yaw_deg=25)
    obs = ViewObservations(
        landmarks=visible_landmarks(truth, spec, noise=0.5),
        lines=line_points(truth, spec, ("sideline_near", "halfcourt", "sideline_far"), noise=0.5),
    )
    start = planar_from_landmarks(spec, obs.landmarks, (W, H))
    cam = fit_views(spec, [obs], [start], G_PARAMS, ("k1",)).cameras[0]
    assert cam.distortion.k1 == pytest.approx(-0.22, abs=0.03)
    assert max_court_error(cam, truth, TEST_POINTS) < 0.5
    flat = fit_views(spec, [obs], [start], G_PARAMS).cameras[0]
    assert max_court_error(flat, truth, TEST_POINTS) > max_court_error(cam, truth, TEST_POINTS)


def pinhole_camera(spec, target=(10.0, 0.0, 0.0)):
    position = (3.0, -spec.half_width - 40.0, 25.0)
    return PinholeCamera(position, look_at_rvec(position, target), 700.0, (W, H), k1=-0.1)


def test_pinhole_is_a_planar_camera_with_positive_depth():
    camera = pinhole_camera(SPECS["hs"])
    planar = camera.planar()
    expected = camera.court_to_image(TEST_POINTS)
    assert np.isfinite(expected).all()
    np.testing.assert_allclose(planar.court_to_image(TEST_POINTS), expected, atol=1e-6)
    np.testing.assert_allclose(camera.image_to_court(expected), TEST_POINTS, atol=1e-3)


def test_length_is_fitted_with_the_camera_where_both_midcourt_and_an_end_show():
    truth = court_spec("hs", 85.75)
    camera = pinhole_camera(truth)
    seen = visible_landmarks(camera, truth, noise=0.5, seed=2)
    free = ("x", "y", "z", "r0", "r1", "r2", "f", "k1")
    ends = {n: p for n, p in seen.items() if n.startswith("right")}
    assert len(ends) >= 6 and len(ends) < len(seen)

    def fit(landmarks):
        obs = ViewObservations(landmarks=landmarks)
        start = pinhole_camera(truth, target=(12.0, 2.0, 0.0))
        return fit_views(SPECS["hs"], [obs], [start], free, fit_length=True)

    both = fit(seen)
    assert both.length_ft == pytest.approx(85.75, abs=0.5) and both.length_sigma_ft < 1.0
    assert fit(ends).length_sigma_ft > 10.0  # one end alone fits a court of any length


def test_unnamed_straight_lines_constrain_distortion():
    spec = SPECS["hs"]
    truth = planar_camera(spec, k1=-0.3, yaw_deg=10)
    lines = []
    for y in (-20.0, -10.0, 5.0, 15.0):  # e.g. volleyball lines parallel to the sidelines
        pts = np.column_stack((np.linspace(-35, 35, 15), np.full(15, y)))
        img = truth.court_to_image(pts)
        keep = np.isfinite(img).all(axis=1) & (img[:, 0] > 0) & (img[:, 0] < W)
        keep &= (img[:, 1] > 0) & (img[:, 1] < H)
        lines.append(LinePoints(line=None, points=[tuple(p) for p in img[keep]]))
    obs = ViewObservations(landmarks=visible_landmarks(truth, spec), lines=lines)
    start = planar_from_landmarks(spec, obs.landmarks, (W, H))
    cam = fit_views(spec, [obs], [start], G_PARAMS, ("k1",)).cameras[0]
    assert cam.distortion.k1 == pytest.approx(-0.3, abs=0.03)


def test_panorama_recovered_from_noisy_clicks_with_feet_accuracy():
    spec = SPECS["hs"]
    truth = panorama_camera(spec)
    obs = ViewObservations(
        landmarks=visible_landmarks(truth, spec, noise=1.0, seed=4),
        lines=line_points(truth, spec, ("sideline_near", "halfcourt", "center_circle"), noise=1.0),
    )
    assert len(obs.landmarks) >= 6
    cam = panorama_from_observations(spec, obs, (W, H))
    assert max_court_error(cam, truth, TEST_POINTS) < 0.6
    assert np.linalg.norm(np.asarray(cam.position) - truth.position) < 2.0


def test_panorama_pan_is_a_crop_shift():
    spec = SPECS["hs"]
    cam = panorama_camera(spec)
    shifted = cam.apply_motion(np.array([[1.0, 0, -300.0], [0, 1, 0], [0, 0, 1]]), ("u0",))
    assert shifted.u0 == pytest.approx(cam.u0 - 300.0)
    p = cam.court_to_image(np.array([[10.0, 0.0]]))[0]
    np.testing.assert_allclose(shifted.court_to_image(np.array([[10.0, 0.0]]))[0], p - (300, 0))


def test_match_and_refine_snap_a_perturbed_camera_back_onto_the_lines():
    spec = SPECS["hs"]
    truth = planar_camera(spec, yaw_deg=15)
    gray = synthetic_frame(truth, spec)
    good = alignment(gray, truth, spec, "dark")
    assert good.visible > 50 and good.alignment > 0.8
    wrong = truth.with_G(np.array([[1, 0, 9.0], [0, 1, -6.0], [0, 0, 1]]) @ truth.G)
    assert alignment(gray, wrong, spec, "dark").alignment < 0.3
    fixed, stats = refine_camera(gray, wrong, spec, "dark")
    assert stats.alignment > 0.8
    err = np.linalg.norm(fixed.court_to_image(TEST_POINTS) - truth.court_to_image(TEST_POINTS), axis=1)
    assert err.max() < 1.5


def test_refine_tracks_a_panorama_crop_shift():
    spec = SPECS["hs"]
    truth = panorama_camera(spec, u0=W / 2 - 150)
    gray = synthetic_frame(truth, spec)
    start = panorama_camera(spec)  # the crop before a 150 px pan
    fixed, stats = refine_camera(
        gray, start, spec, "dark", searches_px=(200, 120, 60, 30, 15, 8, 5, 4)
    )
    assert fixed.u0 == pytest.approx(truth.u0, abs=1.0) and stats.alignment > 0.8


def test_measured_landmarks_and_held_out_error():
    spec = SPECS["hs"]
    truth = planar_camera(spec, yaw_deg=20)
    gray = synthetic_frame(truth, spec)
    measured = measure_landmarks(gray, truth, spec, "dark")
    assert len(measured) >= 4
    for name, pixel in measured.items():
        expected = truth.court_to_image(np.array([spec.landmarks()[name]]))[0]
        assert np.linalg.norm(np.asarray(pixel) - expected) < 2.0
    rows = held_out_errors(gray, truth, spec, measured, "dark")
    summary = error_summary(r["error_ft"] for r in rows)
    assert summary["count"] == len(measured) and summary["median_ft"] < 0.5
    assert rows[0]["error_ft"] >= rows[-1]["error_ft"]  # worst first
    wrong = truth.with_G(np.array([[1, 0, 15.0], [0, 1, 0], [0, 0, 1]]) @ truth.G)
    stale = held_out_errors(gray, wrong, spec, measured, refit=False)
    assert error_summary(r["error_ft"] for r in stale)["median_ft"] > summary["median_ft"]


def test_mask_hides_samples_from_the_score():
    spec = SPECS["hs"]
    truth = planar_camera(spec)
    gray = synthetic_frame(truth, spec)
    _, stats = match_lines(gray, truth, spec, "dark", mask=np.zeros((H, W), np.uint8))
    assert stats.visible == 0 and stats.alignment == 0.0


def clicks_file(clicks, length_ft=None):
    return CalibrationFile(
        video="synthetic.mp4",
        image_size=(W, H),
        court={"length_ft": length_ft},
        camera_model="panorama",
        line_style="dark",
        keyframes=[{"frame_index": 0, "timestamp_s": 0.0, "landmarks": clicks}],
    )


@pytest.mark.parametrize("make", [panorama_camera, level_panorama_camera])
def test_solve_calibration_from_a_clicks_file(make):
    spec = SPECS["hs"]
    truth = make(spec)
    gray = synthetic_frame(truth, spec)
    clicks = visible_landmarks(truth, spec, noise=2.0, seed=7)
    [solution] = solve_calibration(clicks_file(clicks), {0: gray})
    assert solution.alignment > 0.8
    assert max_court_error(solution.camera, truth, TEST_POINTS) < 0.5
    assert solution.click_errors_ft.keys() == clicks.keys() and solution.problems == []


def test_a_wrong_camera_is_reported_with_problems():
    spec = SPECS["hs"]
    truth = panorama_camera(spec)
    gray = synthetic_frame(truth, spec)
    clicks = visible_landmarks(truth, spec, noise=2.0, seed=7)

    def problems(camera, clicks):
        stats = alignment(gray, camera, spec, "dark")
        return solution_problems(stats.alignment, click_errors(camera, spec, clicks))

    assert problems(truth, clicks) == []
    shifted = truth.with_vector(("u0", "v0"), (truth.u0 + 90, truth.v0 + 40))
    off_lines, off_clicks = problems(shifted, clicks)
    assert "painted lines" in off_lines and "median click error" in off_clicks
    # Left and right mixed up: the true camera is on the lines but not on the clicks, and the
    # solver finds a mirrored court that matches both.
    other_end = {"left": "right", "right": "left"}
    misnamed = {
        "_".join(other_end.get(part, part) for part in name.split("_")): pixel
        for name, pixel in clicks.items()
    }
    [off_clicks] = problems(truth, misnamed)
    assert "median click error" in off_clicks
    [solution] = solve_calibration(clicks_file(misnamed), {0: gray})
    assert solution.problems


def test_a_wrong_court_length_is_refused_by_the_lines_alone():
    """An 87 ft gym solved as the standard 84: the clicks still fit to within a foot."""
    spec = court_spec("hs", length_ft=87)
    truth = panorama_camera(spec)
    frames = {0: synthetic_frame(truth, spec)}
    clicks = visible_landmarks(truth, spec, noise=2.0, seed=7)
    [right] = solve_calibration(clicks_file(clicks, length_ft=87), frames)
    assert right.alignment > 0.8 and right.problems == []
    [wrong] = solve_calibration(clicks_file(clicks), frames)
    assert np.median(list(wrong.click_errors_ft.values())) < 1.0
    [problem] = wrong.problems
    assert "painted lines" in problem and "court length" in problem


def test_gate_limits():
    # Written out, not imported from calibration, so that moving a limit fails here.
    errors = {"center": 0.2, "halfcourt_near": 1.0, "halfcourt_far": 3.0}  # one bad click is fine
    assert solution_problems(0.60, errors) == []
    [off_lines] = solution_problems(0.599, errors)
    assert "painted lines" in off_lines
    [off_clicks] = solution_problems(0.60, {**errors, "halfcourt_near": 1.01})
    assert "2 of 3" in off_clicks


def test_line_snapping_widens_again_after_the_narrow_searches(monkeypatch):
    """After one coarse-to-fine round the real g001 camera scores 0.46; after two, 0.75.

    No synthetic frame shows that reliably, so this checks the order of the searches.
    """
    searches = []

    def record(gray, camera, spec, style, search_px, *args, **kwargs):
        searches.append(search_px)
        return LineMatches.empty(), MatchStats(0, 0, 0, None)

    monkeypatch.setattr("tracking.calibration.match_lines", record)
    spec = SPECS["hs"]
    cal = clicks_file(visible_landmarks(planar_camera(spec), spec))
    cal = cal.model_copy(update={"camera_model": "planar"})  # same snapping, no pose search
    solve_calibration(cal, {0: np.zeros((H, W), np.uint8)})
    *snaps, _alignment = searches
    again = snaps[snaps.index(min(snaps)) + 1 :]
    assert max(again, default=0) > 4 * min(snaps) and again[-1] < 2 * min(snaps)


def test_clicks_the_camera_cannot_see_count_as_failures():
    spec = SPECS["hs"]
    truth = panorama_camera(spec)
    clicks = visible_landmarks(truth, spec)
    above_horizon = {**clicks, "halfcourt_far": (W / 2, 1.0)}
    errors = click_errors(truth, spec, above_horizon)
    assert errors["halfcourt_far"] is None and errors["center"] < 0.01
    [problem] = solution_problems(1.0, errors)  # one is enough, whatever the median says
    assert "halfcourt_far" in problem
    x, y, z = truth.position
    turned_away = replace(truth, rvec=look_at_rvec(truth.position, (x, y - 40.0, z)))
    planar = planar_camera(spec)
    assert max(click_errors(planar, spec, visible_landmarks(planar, spec)).values()) < 0.01
    mirrored = planar.with_G(planar.G @ np.diag([-1.0, 1.0, 1.0]))
    for camera, seen in ((turned_away, clicks), (mirrored, visible_landmarks(mirrored, spec))):
        errors = click_errors(camera, spec, seen)
        assert set(errors.values()) == {None} and len(solution_problems(1.0, errors)) == 2
    assert solution_problems(1.0, {})  # no clicks: nothing vouches for the camera


def test_committed_calibration_files_load():
    paths = list(COURTS.glob("*.calibration.json"))
    assert paths
    for path in paths:
        assert CalibrationFile.load(path).keyframes


def test_committed_g001_clicks_agree_with_each_other():
    """One camera has to explain every click, so a misread pixel shows without the footage."""
    cal = CalibrationFile.load(COURTS / "g001.calibration.json")
    assert cal.court.length_ft is not None  # null means 84 ft, which this gym's lines rule out
    [view] = views_from_file(cal)
    camera = panorama_from_observations(cal.spec(), view, cal.image_size)
    errors = click_errors(camera, cal.spec(), view.landmarks)
    assert all(error is not None and error < 1.0 for error in errors.values()), errors


def test_draw_court_and_calibration_file_roundtrip(tmp_path):
    spec = court_spec("hs", length_ft=94)
    drawn = draw_court(np.zeros((H, W, 3), np.uint8), planar_camera(spec), spec)
    assert drawn.any()
    cal = CalibrationFile(
        video="clip.mp4",
        image_size=(W, H),
        court={"level": "hs", "length_ft": 94},
        keyframes=[{"frame_index": 0, "timestamp_s": 0.0, "landmarks": {"center": (1.0, 2.0)}}],
        ignore_regions=[(0.0, 0.9, 0.5, 1.0)],
    )
    path = tmp_path / "cal.json"
    path.write_text(cal.model_dump_json(), encoding="utf-8")
    loaded = CalibrationFile.load(path)
    assert loaded.spec().length_ft == 94
    assert loaded.per_frame_params() == G_PARAMS
    assert loaded.model_copy(update={"camera_model": "panorama"}).per_frame_params() == ("u0",)
    mask = loaded.ignore_mask()
    assert mask[H - 1, 0] == 0 and mask[0, 0] == 255 and mask[H - 1, W - 1] == 255
    assert set(PANORAMA_PARAMS) >= {"u0", "v0", "f"}
