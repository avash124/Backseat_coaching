import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from tracking import court_solve
from tracking.calibration import Distortion, PlanarCamera
from tracking.court import CourtConfig, CourtFilter, MappedCourtFilter, people_masks, solve_clicks
from tracking.court_model import court_spec
from tracking.schemas import CourtClicks
from tracking.tests.test_pipeline import write_video


def test_feet_filter_keeps_boundary_and_margin_but_removes_spectators():
    court = CourtFilter(
        CourtConfig(polygon=((0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)), margin=0.02),
        width=200,
        height=100,
    )
    boxes = np.array(
        [
            [70, 0, 90, 40, 0.9, 0],  # Torso center at edge, feet inside.
            [70, 60, 90, 80, 0.9, 0],  # Exactly on boundary.
            [70, 60, 90, 81, 0.9, 0],  # Within two-pixel margin.
            [70, 60, 90, 95, 0.99, 0],  # Center inside, spectator's feet outside.
            [0, 30, 20, 60, 0.99, 0],  # Outside to the left.
        ],
        dtype=np.float32,
    )
    np.testing.assert_array_equal(court.filter(boxes), boxes[:3])
    assert court.filter(np.empty((0, 6), np.float32)).shape == (0, 6)


@pytest.mark.parametrize(
    "polygon",
    [
        ((0, 0), (1, 1)),
        ((0, 0), (0.5, 0.5), (1, 1)),
        ((0, 0), (1, 0), (0, 1), (0, 0)),
        ((0, 0), (1, 0.8), (0, 1), (0.8, 0)),
        ((0, 0), (float("nan"), 0), (1, 1)),
        ((0, 0), (2, 0), (1, 1)),
    ],
)
def test_invalid_polygon_is_rejected(polygon):
    with pytest.raises(ValidationError):
        CourtConfig(polygon=polygon)


def looking_across(spec) -> PlanarCamera:
    """From behind the near sideline; the horizon is at y = 100 of 720."""
    court = np.array([[-20, -25], [20, -25], [20, 25], [-20, 25]], np.float32)
    picture = np.array([[240, 700], [1040, 700], [840, 300], [440, 300]], np.float32)
    G = cv2.getPerspectiveTransform(court, picture)
    return PlanarCamera(G, Distortion.centered(1280, 720))


@pytest.mark.parametrize("length", [74, 84, 85.75, 94])
def test_the_mapped_court_decides_who_is_on_it(length):
    spec = court_spec("hs", length)
    camera = looking_across(spec)
    registration = SimpleNamespace(spec=spec, camera=lambda index: camera if index == 0 else None)
    people = MappedCourtFilter(registration, margin_ft=3)
    end = length / 2
    feet = [(0, 0), (end + 2, 0), (end + 4, 0), (-end - 4, 10), (0, 27), (0, 29), (5, -27)]
    points = camera.court_to_image(np.array(feet, float))
    boxes = np.column_stack(
        (points[:, 0] - 20, points[:, 1] - 90, points[:, 0] + 20, points[:, 1], np.ones((7, 2)))
    )
    assert people.contains(boxes, 0).tolist() == [True, True, False, False, True, False, True]
    # Someone in the stands, with feet above the horizon, is nowhere on the floor.
    stands = np.array([[600, 10, 640, 60, 0.9, 0]])
    assert people.contains(stands, 0).tolist() == [False]
    # Court lost: nobody is dropped.
    assert people.contains(np.vstack((boxes, stands)), 1).all()
    assert people.contains(np.empty((0, 6)), 0).shape == (0,)


@pytest.fixture
def film(tmp_path):
    write_video(
        tmp_path / "film.mp4", [np.zeros((48, 64, 3), np.uint8)] * 10, [i / 10 for i in range(10)]
    )
    return tmp_path / "film.mp4"


def clicks(*times, size=(64, 48)) -> CourtClicks:
    return CourtClicks(
        level="hs",
        image_size=size,
        keyframes=[{"timestamp_s": time, "landmarks": {"center": (1, 1)}} for time in times],
    )


def test_clicks_are_solved_on_their_pictures_without_people(film, tmp_path, monkeypatch):
    detections = tmp_path / "detections.jsonl"
    rows = {3: [[10, 10, 20, 30, 0.9, 0]], 4: [[40, 10, 50, 30, 0.9, 0]]}
    detections.write_text(
        "".join(
            json.dumps({"frame_index": i, "timestamp_s": i / 10, "detections": rows.get(i, [])})
            + "\n"
            for i in range(10)
        )
    )
    seen = []
    monkeypatch.setattr(court_solve, "solve_court", lambda *args: seen.append(args) or ("ok", []))
    assert solve_clicks(film, clicks(0.4, 0.7)) == ("ok", [])
    assert solve_clicks(film, clicks(0.4, 0.7), detections) == ("ok", [])
    (_, images, no_masks), (_, _, masks) = seen
    assert images.keys() == masks.keys() == {0.4, 0.7} and no_masks is None
    assert masks[0.4][20, 45] == 0 and masks[0.4][20, 15] == 255  # frame 4, not frame 3
    assert (masks[0.7] == 255).all()
    # Detections of the first half second say nothing about 0.7.
    detections.write_text("".join(detections.read_text().splitlines(True)[:5]))
    assert people_masks(detections, images) is None


def test_clicks_on_pictures_the_film_does_not_have(film):
    solution, problems = solve_clicks(film, clicks(0.4, 30))
    assert solution is None
    assert [(p.code, p.timestamp_s) for p in problems] == [("frame_not_found", 30)]
    _, problems = solve_clicks(film, clicks(0.4, size=(1920, 1080)))
    assert [p.code for p in problems] == ["frame_not_found"] and "1920" in problems[0].detail
