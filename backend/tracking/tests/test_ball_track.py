import numpy as np
import pytest

from tracking.ball_track import (
    BallKalman,
    People,
    Tracklet,
    carry_distance,
    select_tracklets,
    track_ball,
)
from tracking.config import BallTrackConfig
from tracking.schemas import BallArtifact

FPS = 30.0
H = 100.0  # player box height in pixels; gravity = 9.81 / 1.9 * 100 ~ 516 px/s^2
G = 9.81 / 1.9 * H


def ball_box(x, y, score=0.6, d=12.0):
    return [x - d / 2, y - d / 2, x + d / 2, y + d / 2, score]


def crowd(*boxes, ids=None, roles=None):
    ids = list(range(len(boxes))) if ids is None else ids
    roles = tuple(roles or ["player"] * len(boxes))
    return People(np.asarray(ids, int), np.asarray(boxes, float).reshape(-1, 4), roles)


# Two players far apart, standing still: A on the left, B on the right.
A = [100, 400, 140, 500]
B = [800, 400, 840, 500]


def scene(n, candidates_at, people_at=None):
    frames = [(k, k / FPS, np.asarray(candidates_at(k), float).reshape(-1, 5)) for k in range(n)]
    people = [people_at(k) if people_at else crowd(A, B) for k in range(n)]
    return frames, people


def test_carry_distance_is_zero_in_hands_and_scales_with_box_height():
    assert carry_distance((120, 450), A) == 0
    # A's carry region starts at y = 400 + 15; a ball at y = 350 is 65 px above it.
    assert carry_distance((120, 450 - 100), A) == pytest.approx(65 / 100)
    big = [100, 400, 140, 600]
    assert carry_distance((300, 500), big) < carry_distance((300, 450), A)


def test_kalman_prediction_follows_gravity():
    kf = BallKalman((0, 0), 0.0, 1.0, 1.0)
    kf.x[2:] = [100.0, -300.0]
    kf.predict(0.5, gravity=G, accel_std=1.0)
    assert kf.position == pytest.approx([50.0, -150 + 0.5 * G * 0.25])


def test_interval_selection_maximizes_total_weight():
    def make(i, first, last, weight):
        tr = Tracklet(i, BallKalman((0, 0), 0, 1, 1))
        tr.positions = list(range(first, last + 1))
        tr.boxes = [np.array([0, 0, 1, 1, weight / len(tr.positions)])] * len(tr.positions)
        return tr

    tracklets = [make(0, 0, 10, 5.0), make(1, 5, 20, 4.0), make(2, 11, 30, 3.0)]
    assert select_tracklets(tracklets) == [0, 2]  # 8 > 4
    tracklets[1] = make(1, 5, 20, 9.0)
    assert select_tracklets(tracklets) == [1]


def test_pass_in_flight_is_tracked_and_a_hidden_stretch_is_filled_ballistically():
    # Ball leaves A at frame 0 toward B on a gravity arc; frames 12-17 are not detected.
    vx, vy0 = 660.0 / 1.0, -0.5 * G * 1.0  # reaches B's hands (same height) at t = 1 s

    def truth(k):
        t = k / FPS
        return 140 + vx * t, 450 + vy0 * t + 0.5 * G * t * t

    def candidates(k):
        if 12 <= k <= 17:
            return []
        x, y = truth(k)
        return [ball_box(x, y)]

    frames, people = scene(31, candidates)
    result = track_ball(frames, people, set(), 720, BallTrackConfig())
    states = result.frames
    assert result.stats["selected_tracklets"] == 1
    assert all(states[k].state == "observed" for k in range(31) if not 12 <= k <= 17)
    for k in range(12, 18):
        assert states[k].state == "interpolated" and states[k].method == "ballistic"
        assert np.allclose(states[k].xy, truth(k), atol=2.0)


def test_static_false_positive_is_rejected_and_ball_wins():
    # A scoreboard ball icon fires every frame; the real ball is dribbled by player A.
    def candidates(k):
        icon = ball_box(600, 680, score=0.7)
        ball = ball_box(120, 440 + 40 * abs(np.sin(k / 4)), score=0.4)
        return [icon, ball]

    frames, people = scene(90, candidates)
    result = track_ball(frames, people, set(), 720, BallTrackConfig())
    assert result.stats["static_tracklets"] >= 1
    observed = [s for s in result.frames if s.state == "observed"]
    assert len(observed) >= 85
    assert all(abs(s.xy[0] - 120) < 1 for s in observed)


def test_ball_held_still_by_a_player_is_not_called_static():
    frames, people = scene(90, lambda k: [ball_box(120, 450, 0.5)])
    result = track_ball(frames, people, set(), 720, BallTrackConfig())
    assert result.stats["static_tracklets"] == 0
    assert result.stats["frames_observed"] == 90


def test_held_gap_follows_the_holder():
    # Player A walks right at 60 px/s holding the ball; the ball is hidden for frames 10-19.
    def player(k):
        x = 100 + 2 * k
        return crowd([x, 400, x + 40, 500], B)

    def candidates(k):
        return [] if 10 <= k <= 19 else [ball_box(100 + 2 * k + 30, 450)]

    frames, people = scene(30, candidates, player)
    result = track_ball(frames, people, set(), 720, BallTrackConfig())
    filled = result.frames[15]
    assert filled.state == "interpolated" and filled.method == "held" and filled.holder_hint == 0
    assert filled.xy == pytest.approx((100 + 30 + 30, 450), abs=1.0)


def test_no_fill_across_a_camera_cut_or_a_too_long_gap():
    def candidates(k):
        return [] if 10 <= k <= 14 else [ball_box(120, 450)]

    frames, people = scene(30, candidates)
    cut = track_ball(frames, people, {12}, 720, BallTrackConfig())
    assert all(cut.frames[k].state == "missing" for k in range(10, 15))
    short = track_ball(frames, people, set(), 720, BallTrackConfig(max_gap_s=0.1))
    assert all(short.frames[k].state == "missing" for k in range(10, 15))


def test_implausible_sizes_and_isolated_blips_never_become_the_ball():
    def candidates(k):
        rows = [ball_box(120, 450, d=80)]  # as big as a torso
        if k == 7:
            rows.append(ball_box(500, 200, score=0.9))  # one-frame blip
        return rows

    frames, people = scene(20, candidates)
    result = track_ball(frames, people, set(), 720, BallTrackConfig())
    assert result.stats["rejected_size"] == 20
    assert result.stats["frames_observed"] == 0


def test_artifact_payload_validates():
    from tracking.ball_track import ball_artifact

    frames, people = scene(20, lambda k: [] if k in (5, 6) else [ball_box(120, 450)])
    result = track_ball(frames, people, set(), 720, BallTrackConfig())
    payload = ball_artifact(result, {"width": 1280, "height": 720, "fps": 30.0}, {}, "1.0",
                            BallTrackConfig())
    artifact = BallArtifact.model_validate(payload)
    assert [f.state for f in artifact.frames[4:8]] == ["observed", "interpolated",
                                                        "interpolated", "observed"]
    assert sum(t.selected for t in artifact.tracklets) == 1
