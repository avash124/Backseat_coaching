"""The solver on drawn courts. court_simulation.py run by hand says how often it is right."""

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from tracking import court_solve
from tracking.court_model import court_spec
from tracking.court_solve import preview, solution_camera, solution_spec, solve_court
from tracking.schemas import CourtSolution
from tracking.tests.court_simulation import (
    H,
    W,
    court_errors,
    make_scene,
    visible_landmarks,
    with_mistake,
)

MIDCOURT = "midcourt and an end"
ODD = ("hs", 85.75, "planar", 1, MIDCOURT)  # a length no rulebook has
# name -> (scene, what the coach got wrong or typed in); the slowest first
CASES = {
    "typed 92": (ODD, {"length_ft": 92.0}),
    "wrong level": (("ncaa", 94.0, "planar", 2, MIDCOURT), {"level": "hs"}),
    "wrong level, 360p": (("hs", 84.0, "planar", 7, "both ends"), {"level": "ncaa"}),
    "typed 85.75": (ODD, {"length_ft": 85.75}),
    "both ends, 89": (("hs", 89.0, "planar", 1, "both ends"), {}),
    "midcourt, 84": (("hs", 84.0, "planar", 1, MIDCOURT), {}),
    "midcourt, 85.75": (ODD, {}),
    "panorama": (("hs", 85.75, "panorama", 1, None), {}),
    "one end, 94": (("hs", 94.0, "planar", 1, "one end"), {}),
    "swapped": (ODD, "swapped"),
}


def solve_case(name):
    cv2.setNumThreads(1)  # the cases already fill the cores
    (level, length_ft, kind, seed, view), change = CASES[name]
    scene = make_scene(level, length_ft, kind, seed, view=view, noise_px=3.0)
    if isinstance(change, str):
        clicks = with_mistake(scene.clicks, change, 0)
    else:
        clicks = scene.clicks.model_copy(update=change)
    image = scene.image
    if name.endswith("360p"):
        image = cv2.resize(image, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        [frame] = clicks.keyframes
        half = {n: (x / 2, y / 2) for n, (x, y) in frame.landmarks.items()}
        frame = frame.model_copy(update={"landmarks": half})
        clicks = clicks.model_copy(update={"image_size": (W // 2, H // 2), "keyframes": [frame]})
    return scene, *solve_court(clicks, {1.0: image})


@pytest.fixture(scope="module")
def solved():
    """Name -> scene, solution, problems. A solve takes many seconds and no two cases share
    one, so they run side by side."""
    workers = min(4, os.cpu_count() or 1)
    spawn = multiprocessing.get_context("spawn")  # forking a process with threads can hang
    with ProcessPoolExecutor(workers, spawn) as pool:
        futures = {name: pool.submit(solve_case, name) for name in CASES}
        yield lambda name: futures[name].result()
        pool.shutdown(cancel_futures=True)


def errors_ft(scene, solution):
    camera, spec = solution_camera(solution, 0), solution_spec(solution)
    return court_errors(camera, spec, scene, solution.court.length_source == "standard")


# Every view and every length once; ``court_simulation --lengths`` runs all pairs.
@pytest.mark.parametrize(
    "name", ["one end, 94", "midcourt, 84", "midcourt, 85.75", "both ends, 89"]
)
def test_length_is_measured_where_the_film_shows_it_and_never_guessed(solved, name):
    scene, solution, problems = solved(name)
    length_ft = scene.spec.length_ft
    assert problems == []
    court = solution.court
    if name.startswith("one end"):
        assert (court.length_source, court.length_ft) == ("standard", 84.0)
    else:
        assert court.length_ft == pytest.approx(length_ft, abs=1.0)
        assert court.length_source == "measured" or length_ft == 84.0
    assert errors_ft(scene, solution).max() < 1.5


def test_panorama_is_recognized(solved):
    scene, solution, _ = solved("panorama")
    assert solution.camera_model == "panorama" and solution.frame_params == ("u0",)
    assert solution.court.length_ft == pytest.approx(85.75, abs=0.3)
    assert errors_ft(scene, solution).max() < 1.0


def test_solution_survives_json_and_keeps_the_clicks(solved):
    scene, solution, _ = solved("midcourt, 85.75")
    assert CourtSolution.model_validate_json(solution.model_dump_json()) == solution
    assert solution.camera_model == "planar" and len(solution.frame_params) == 8
    [frame] = solution.keyframes
    assert frame.landmarks == scene.clicks.keyframes[0].landmarks and frame.alignment > 0.7


def test_typed_in_length_is_used_or_contradicted(solved):
    _, right, problems = solved("typed 85.75")
    assert problems == [] and right.court.length_source == "given"
    assert right.court.length_ft == 85.75
    _, wrong, [problem, *_] = solved("typed 92")
    assert wrong is None and problem.code == "lines_do_not_fit"
    assert problem.detail.endswith("ft fits better than 92 ft")
    assert problem.better_length_ft == pytest.approx(85.75, abs=1.0)


def test_left_and_right_swapped_names_the_clicks(solved):
    _, solution, [problem] = solved("swapped")
    assert solution is None and problem.code == "landmark_misplaced"
    assert problem.landmarks and all("left" in n or "right" in n for n in problem.landmarks)


def test_wrong_level_names_the_right_one(solved):
    _, solution, [problem] = solved("wrong level")
    assert solution is None
    assert (problem.code, problem.better_level) == ("wrong_level", "ncaa")


def test_small_picture_doesnt_hide_the_wrong_level(solved):
    """Here a camera stretched to the college court passes every check on its own."""
    _, solution, [problem] = solved("wrong level, 360p")
    assert solution is None
    assert (problem.code, problem.better_level) == ("wrong_level", "hs")
    assert problem.detail.startswith("hs scores")  # found by solving for the other level


def test_levels_that_fit_equally_well_are_refused_without_naming_one(solved, monkeypatch):
    scene, *_ = solved("wrong level")
    views = [view_of(scene.image, visible_landmarks(scene.camera, scene.spec))]
    camera = court_solve._pinhole_from_clicks(scene.spec, views[0])
    fit = court_solve._Fit(scene.spec, [camera], score=0.7)
    for rival, answer in ((0.55, None), (0.72, (None,)), (0.85, ("hs",))):
        found = replace(fit, score=rival)
        fits = {"hs": found}
        monkeypatch.setattr(court_solve, "_best_fit", lambda level, *_, f=fits, **__: f.get(level))
        problem = court_solve._rival_level(scene.clicks, views, fit)
        assert (problem and (problem.better_level,)) == answer


@pytest.mark.parametrize(
    ("length_ft", "sigma_ft", "problems", "answer"),
    [
        (82.7, 0.08, [], (84.0, "standard", False)),  # 360p: 84 ft is inside the spread
        (82.7, 0.05, [], (82.7, "measured", True)),  # 1080p: it isn't
        (83.2, 0.08, [], (84.0, "standard", False)),
        (82.7, 0.08, ["a line is missing"], (82.7, "", False)),  # the lines rule 84 ft out
        (86.5, 0.3, [], (86.5, "measured", True)),  # so far off that even 360p shows it
    ],
)
def test_small_picture_neither_invents_a_length_nor_argues_with_a_typed_one(
    solved, monkeypatch, length_ft, sigma_ft, problems, answer
):
    camera = SimpleNamespace(kind="pinhole")
    free = court_solve._Fit(
        court_spec("hs", length_ft), [camera], length_sigma_ft=sigma_ft, by_line={}, score=0.85
    )
    usual = replace(free, spec=court_spec("hs"), score=0.7)  # by far the worse score
    stubs = {
        "_best_fit": lambda _, views, length_ft, *a, **k: {None: free, 84.0: usual}.get(length_ft),
        "_snap": lambda fit, *_: replace(fit, length_sigma_ft=np.inf),
        "_length_doubt_ft": lambda *_: 0.5,  # the profile alone would say "measured"
        "_problems": lambda fit, _: problems if fit.score == usual.score else [],
    }
    for name, stub in stubs.items():
        monkeypatch.setattr(court_solve, name, stub)
    fit, source = court_solve._solve_level("hs", [], None)
    scene, *_ = solved("midcourt, 85.75")

    def contradicted(typed_ft):
        clicks = scene.clicks.model_copy(update={"length_ft": typed_ft})
        return court_solve._better_length(clicks, []) is not None

    assert (fit.spec.length_ft, source, contradicted(84.0)) == answer
    assert contradicted(length_ft + 3.5) == (problems == [])  # no spread is that wide


# The checks that have the last word, each on its own: in a whole solve another one often steps in
# first, and then nobody notices that this one is gone.
def view_of(image, landmarks):
    return court_solve._View(1.0, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None, landmarks)


def right_pinhole(scene):
    seen = visible_landmarks(scene.camera, scene.spec)
    return court_solve._pinhole_from_clicks(scene.spec, view_of(scene.image, seen))


def test_right_clicks_are_not_enough_when_half_the_lines_are_missing(solved):
    scene, *_ = solved("panorama")
    fit = court_solve._Fit(scene.spec, [scene.camera])
    landmarks = scene.clicks.keyframes[0].landmarks
    views = [view_of(scene.image, landmarks)]
    assert court_solve._problems(court_solve._score(fit, views), views) == []

    worn = scene.image.copy()
    stripes = np.arange(W) // 20 % 2 == 0  # a bit of every line stays
    worn[:, stripes] = cv2.GaussianBlur(worn, (0, 0), 12)[:, stripes]
    views = [view_of(worn, landmarks)]
    fit = court_solve._score(fit, views)
    assert 0.4 < fit.support < 0.55
    assert [p.code for p in court_solve._problems(fit, views)] == ["lines_do_not_fit"]


@pytest.mark.parametrize(("doubt_ft", "told"), [(3.0, 85.8), (np.inf, None)])
def test_length_the_solver_is_not_sure_of_is_told_to_the_coach(solved, doubt_ft, told):
    scene, *_ = solved("midcourt, 85.75")
    views = [view_of(scene.image, scene.clicks.keyframes[0].landmarks)]
    fit = court_solve._score(court_solve._Fit(scene.spec, [right_pinhole(scene)]), views)
    [problem] = court_solve._problems(replace(fit, length_doubt_ft=doubt_ft), views)
    assert (problem.code, problem.better_length_ft) == ("lines_do_not_fit", told)


def test_slip_that_leaves_the_length_open_is_named(solved):
    scene, *_ = solved("midcourt, 85.75")
    seen = visible_landmarks(scene.camera, scene.spec)
    landmarks = {name: tuple(seen[name]) for name in sorted(seen)[:7]}
    slipped = next(iter(landmarks))
    landmarks[slipped] = (landmarks[slipped][0], landmarks[slipped][1] + 200.0)
    views = [view_of(scene.image, landmarks)]
    fit = court_solve._score(court_solve._Fit(scene.spec, [right_pinhole(scene)]), views)
    assert court_solve._problems(fit, views) == []  # one in 7 changes nothing
    [problem] = court_solve._problems(replace(fit, length_doubt_ft=np.inf), views)
    assert (problem.code, problem.landmarks) == ("landmark_misplaced", [slipped])


def test_many_pictures_are_not_all_solved_again_for_every_click(solved, monkeypatch):
    scene, *_ = solved("midcourt, 85.75")
    seen = visible_landmarks(scene.camera, scene.spec)
    landmarks = {name: tuple(seen[name]) for name in sorted(seen)[:7]}
    views = [view_of(scene.image, landmarks) for _ in range(7)]
    slipped = next(iter(landmarks))
    x, y = landmarks[slipped]
    views.append(view_of(scene.image, {**landmarks, slipped: (x, y + 200.0)}))
    fit = court_solve._score(court_solve._Fit(scene.spec, [right_pinhole(scene)] * 8), views)
    tried = []
    monkeypatch.setattr(court_solve, "_best_fit", lambda _, views, *a, **k: tried.append(views))
    assert court_solve._without_one_click(scene.clicks, views, fit) is None
    assert len(tried) == court_solve.MAX_LEFT_OUT
    assert slipped not in tried[0][-1].landmarks  # the worst one first


def test_small_picture_is_not_trusted_with_the_length_a_large_one_shows(solved):
    scene, *_ = solved("midcourt, 85.75")

    def doubt_ft(scale):
        """Starting from the right camera, so that only the length is in question."""
        seen = visible_landmarks(scene.camera, scene.spec)
        landmarks = {name: tuple(scale * p) for name, p in seen.items()}
        small = cv2.resize(scene.image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        views = [view_of(small, landmarks)]
        camera = court_solve._pinhole_from_clicks(scene.spec, views[0])
        fit = court_solve._Fit(scene.spec, [camera])
        fit = court_solve._snap(fit, views, court_solve.SCHEDULES[2], True)
        # The residuals alone would trust both.
        assert fit.length_sigma_ft < court_solve.MAX_LENGTH_SIGMA_FT
        return court_solve._length_doubt_ft(fit, views)

    assert doubt_ft(1.0) <= court_solve.MAX_LENGTH_DOUBT_FT < doubt_ft(0.5)


def test_well_fitting_camera_with_the_wrong_three_point_line_is_refused(solved, monkeypatch):
    scene, *_ = solved("wrong level")
    views = [view_of(scene.image, visible_landmarks(scene.camera, scene.spec))]
    camera = court_solve._pinhole_from_clicks(scene.spec, views[0])  # the right one
    views = [view_of(scene.image, scene.clicks.keyframes[0].landmarks)]
    # as if enough other lines had matched for the fit to be accepted
    monkeypatch.setattr(court_solve, "_problems", lambda *_: [])
    monkeypatch.setattr(court_solve, "_without_one_click", lambda *_: None)
    for level, codes in (("hs", [("wrong_level", "ncaa")]), ("ncaa", [])):
        fit = court_solve._Fit(court_spec(level, scene.spec.length_ft), [camera])
        fit = court_solve._score(fit, views)
        monkeypatch.setattr(court_solve, "_solve_level", lambda *_, fit=fit: (fit, "measured"))
        clicks = scene.clicks.model_copy(update={"level": level})
        _, problems = solve_court(clicks, {1.0: scene.image})
        assert [(p.code, p.better_level) for p in problems] == codes


def test_unusable_clicks_are_refused_before_solving(solved):
    scene, *_ = solved("midcourt, 85.75")
    names = court_spec("hs").landmarks()

    def code(landmarks, images=None):
        [frame] = scene.clicks.keyframes
        frame = frame.model_copy(update={"landmarks": landmarks})
        clicks = scene.clicks.model_copy(update={"keyframes": [frame]})
        solution, [problem] = solve_court(clicks, images or {1.0: scene.image})
        assert solution is None and problem.timestamp_s == 1.0
        return problem.code

    clicked = scene.clicks.keyframes[0].landmarks
    assert code(clicked, {2.0: scene.image}) == "frame_not_found"
    assert code(clicked, {1.0: scene.image[:360, :640]}) == "frame_not_found"
    assert code(dict(list(clicked.items())[:3])) == "too_few_landmarks"
    assert code(dict(list(clicked.items())[:5])) == "too_few_landmarks"
    baseline = {n: (300.0, 9.0 * i) for i, n in enumerate(names) if names[n][0] == -42.0}
    assert len(baseline) >= 4 and code(baseline) == "landmarks_bunched"


def test_preview_stays_in_the_picture_and_on_the_lines(solved):
    scene, solution, _ = solved("midcourt, 85.75")
    [frame] = preview(solution)
    assert {"halfcourt", "sideline_far"} <= {line.name for line in frame.lines}
    points = np.array([p for line in frame.lines for p in line.points])
    assert (points >= 0).all() and (points <= (W, H)).all()
    halfcourt = next(line for line in frame.lines if line.name == "halfcourt")
    court = scene.camera.image_to_court(np.array(halfcourt.points))
    assert np.abs(court[:, 0]).max() < 1.0
