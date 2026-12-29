import numpy as np
import pytest

from tracking.config import TrackerConfig
from tracking.motion import apply_homography, shift_and_zoom
from tracking.track import TRACKER_KINDS, PlayerTracker, uses_reid


class FakeReID:
    """Stands in for an OSNet backend: embeddings depend only on box position."""

    def __init__(self):
        self.calls = 0

    def get_features(self, boxes, image):
        self.calls += 1
        boxes = np.asarray(boxes, np.float32)
        return np.column_stack((np.ones(len(boxes)), boxes[:, 0] / 100)).astype(np.float32)


def test_short_gap_keeps_id_but_expired_track_gets_new_id():
    tracker = PlayerTracker(TrackerConfig(max_age=3, min_hits=1), confidence=0.25)
    image = np.zeros((100, 100, 3), np.uint8)
    box = np.array([[20, 10, 40, 80, 0.9, 0]], np.float32)
    empty = np.empty((0, 6), np.float32)
    initial_id = tracker.update(box, image)[0].track_id
    tracker.update(box, image)
    assert tracker.update(empty, image) == []
    assert tracker.update(box, image)[0].track_id == initial_id
    for _ in range(5):
        tracker.update(empty, image)
    tracker.update(box, image)
    assert tracker.update(box, image)[0].track_id != initial_id


def test_each_video_starts_a_new_tracker():
    image = np.zeros((100, 100, 3), np.uint8)
    box = np.array([[20, 10, 40, 80, 0.9, 0]], np.float32)
    first = PlayerTracker(TrackerConfig(min_hits=1), confidence=0.25)
    assert first.update(box, image)[0].track_id == 0
    second = PlayerTracker(TrackerConfig(min_hits=1), confidence=0.25)
    assert second.update(box, image)[0].track_id == 0


def test_weak_detection_recovers_existing_track_but_cannot_start_one():
    tracker = PlayerTracker(TrackerConfig(min_hits=1, track_threshold=0.5), confidence=0.1)
    image = np.zeros((100, 100, 3), np.uint8)
    strong = np.array([[20, 10, 40, 80, 0.9, 0]], np.float32)
    weak = np.array([[20, 10, 40, 80, 0.15, 0]], np.float32)
    assert tracker.update(weak, image) == []
    tracker.update(strong, image)
    initial_id = tracker.update(strong, image)[0].track_id
    recovered = tracker.update(weak, image)
    assert recovered[0].track_id == initial_id
    assert recovered[0].confidence == pytest.approx(0.15)
    assert recovered[0].observed
    # An unrelated weak box must not create another player.
    unrelated = np.array([[70, 10, 90, 80, 0.2, 0]], np.float32)
    assert tracker.update(unrelated, image) == []


def test_confirmed_track_returns_immediately_after_missed_frame():
    tracker = PlayerTracker(TrackerConfig(min_hits=3), confidence=0.1)
    image = np.zeros((100, 100, 3), np.uint8)
    box = np.array([[20, 10, 40, 80, 0.9, 0]], np.float32)
    empty = np.empty((0, 6), np.float32)
    assert tracker.update(box, image) == []
    assert tracker.update(box, image) == []
    initial_id = tracker.update(box, image)[0].track_id
    assert tracker.update(empty, image) == []
    assert tracker.update(box, image)[0].track_id == initial_id


def test_intermittent_tentative_track_is_not_confirmed():
    tracker = PlayerTracker(TrackerConfig(min_hits=3), confidence=0.1)
    image = np.zeros((100, 100, 3), np.uint8)
    box = np.array([[20, 10, 40, 80, 0.9, 0]], np.float32)
    empty = np.empty((0, 6), np.float32)
    for _ in range(5):
        assert tracker.update(box, image) == []
        assert tracker.update(empty, image) == []


def test_detection_floor_cannot_exceed_track_threshold():
    with pytest.raises(ValueError, match="track_threshold"):
        PlayerTracker(TrackerConfig(track_threshold=0.3), confidence=0.5)


def test_tentative_observations_are_recorded_until_confirmation():
    tracker = PlayerTracker(TrackerConfig(min_hits=3), confidence=0.1)
    image = np.zeros((100, 100, 3), np.uint8)
    box = np.array([[20, 10, 40, 80, 0.9, 0]], np.float32)
    assert tracker.update(box, image) == []
    assert [(t.track_id, t.confirmed, t.detection_index) for t in tracker.tentative] == [
        (0, False, 0)
    ]
    assert tracker.update(box, image) == []
    assert len(tracker.tentative) == 1
    confirmed = tracker.update(box, image)
    assert confirmed[0].confirmed and tracker.tentative == []


def test_class_agnostic_association_keeps_id_when_class_flips():
    tracker = PlayerTracker(TrackerConfig(min_hits=1), confidence=0.1)
    image = np.zeros((100, 100, 3), np.uint8)
    ids = set()
    for frame in range(6):
        class_id = frame % 2  # player, referee, player, ...
        detections = np.array([[20 + frame, 10, 40 + frame, 80, 0.8, class_id]], np.float32)
        tracked = tracker.update(detections, image)
        assert tracked[0].class_id == class_id
        ids.add(tracked[0].track_id)
    assert ids == {0}


def test_reset_starts_new_ids_that_never_collide():
    tracker = PlayerTracker(TrackerConfig(min_hits=1), confidence=0.1)
    image = np.zeros((100, 100, 3), np.uint8)
    boxes = np.array([[20, 10, 40, 80, 0.9, 0], [60, 10, 80, 80, 0.9, 0]], np.float32)
    before = {t.track_id for t in tracker.update(boxes, image)}
    tracker.reset()
    after = {t.track_id for t in tracker.update(boxes, image)}
    assert before == {0, 1} and after == {2, 3}


def test_reported_box_is_the_detection_box():
    tracker = PlayerTracker(TrackerConfig(min_hits=1), confidence=0.1)
    image = np.zeros((100, 100, 3), np.uint8)
    for frame in range(4):
        detections = np.array(
            [[70, 0, 90, 60, 0.3, 1], [20 + 2 * frame, 10, 40 + 2 * frame, 80, 0.9, 0]],
            np.float32,
        )
        for item in tracker.update(detections, image):
            row = detections[item.detection_index]
            assert item.bbox_xyxy == pytest.approx(tuple(row[:4]))
            assert item.confidence == pytest.approx(row[4])


@pytest.mark.parametrize("kind", TRACKER_KINDS)
def test_every_supported_boxmot_tracker_runs_with_shared_reid_model(kind):
    reid = FakeReID()
    config = TrackerConfig(kind=kind, min_hits=2)
    tracker = PlayerTracker(config, confidence=0.1, reid_model=reid)
    image = np.zeros((200, 300, 3), np.uint8)
    seen = []
    for frame in range(8):
        detections = np.array(
            [[20 + frame, 10, 40 + frame, 80, 0.9, 0], [150 + frame, 30, 175 + frame, 110, 0.8, 1]],
            np.float32,
        )
        seen.append({t.track_id for t in tracker.update(detections, image)})
    assert seen[-1] == seen[-2] and len(seen[-1]) == 2
    assert (reid.calls > 0) == uses_reid(config)


def test_appearance_tracker_requires_reid_model():
    with pytest.raises(ValueError, match="ReID"):
        PlayerTracker(TrackerConfig(kind="deepocsort"), confidence=0.1)
    # Motion-only variants do not need one.
    PlayerTracker(TrackerConfig(kind="botsort", appearance=False), confidence=0.1)


def shifting_camera(k):
    """A window that moves 25 pixels per frame over a fixed panorama."""
    return np.array([[1, 0, -25.0 * k], [0, 1, 0], [0, 0, 1]])


def turning_camera(k):
    """Turns 1.5 degrees per frame and zooms in, seeing 640 pixels in 50 degrees at first."""
    turn, focal = np.radians(1.5 * k), 320 / np.tan(np.radians(25))
    first = np.array([[focal, 0, 320], [0, focal, 180], [0, 0, 1]])
    now = np.array([[focal * (1 + k / 160), 0, 320], [0, focal * (1 + k / 160), 180], [0, 0, 1]])
    rotation = [[np.cos(turn), 0, -np.sin(turn)], [0, 1, 0], [np.sin(turn), 0, np.cos(turn)]]
    return now @ np.array(rotation) @ np.linalg.inv(first)


def follow_standing_people(camera, correct):
    """80 frames of people who stand still while the camera pans. Returns the track IDs each
    of them got, and every (detection, reported box) pair."""
    rng = np.random.default_rng(1)
    tracker = PlayerTracker(TrackerConfig(min_hits=1), confidence=0.1)
    image = np.zeros((360, 640, 3), np.uint8)
    # Directions seen from the camera, all around it; a person is a point plus a size.
    if camera is shifting_camera:
        people = np.column_stack((np.arange(20, 2700, 70), np.full(39, 200), np.ones(39)))
    else:
        focal, angles = 320 / np.tan(np.radians(25)), np.radians(np.arange(-24, 150, 6))
        people = np.column_stack(
            (focal * np.sin(angles) + 320 * np.cos(angles), 180 * np.cos(angles) + 10,
             np.cos(angles))
        )
    view, previous = np.eye(3), camera(0)
    ids, boxes = {}, []
    for k in range(80):
        now = camera(k)
        view = shift_and_zoom(now @ np.linalg.inv(previous), 640, 360) @ view
        previous = now
        points = people @ now.T
        points = np.where(points[:, 2:] > 0.01, points, np.nan)  # the rest is behind it
        x, y = points[:, 0] / points[:, 2], points[:, 1] / points[:, 2]
        seen = np.flatnonzero((x > 0) & (x < 640))
        # Boxes stick out of the picture at its sides, as a detector's can.
        rows = np.array(
            [[x[p] - 12, y[p] - 40, x[p] + 12, y[p] + 40, 0.9, 0] for p in seen], np.float32
        )
        rows[:, :4] += rng.normal(0, 0.5, (len(rows), 4))
        for item in tracker.update(rows, image, view if correct else None):
            ids.setdefault(int(seen[item.detection_index]), set()).add(item.track_id)
            boxes.append((rows[item.detection_index], item.bbox_xyxy))
    return ids, boxes


@pytest.mark.parametrize("camera", [shifting_camera, turning_camera])
def test_people_keep_their_id_through_a_long_pan(camera):
    ids, boxes = follow_standing_people(camera, correct=True)
    assert len(ids) > 20
    assert all(len(own) == 1 for own in ids.values())
    assert len(set.union(*ids.values())) == len(ids)
    # The output is the detector's box, clipped where this frame ends, not the first view.
    for row, box in boxes:
        assert box == tuple(np.clip(row[:4], 0, [640, 360, 640, 360]).tolist())
    without, _ = follow_standing_people(camera, correct=False)
    assert sum(len(own) > 1 for own in without.values()) > 10


def test_the_whole_homography_would_turn_boxes_upside_down():
    # Why the view is chained from shifts and zooms: this pan has passed 90 degrees.
    top, bottom = apply_homography(np.linalg.inv(turning_camera(75)), [[300, 100], [300, 200]])
    assert top[1] > bottom[1]


def test_a_reset_starts_from_the_new_view():
    tracker = PlayerTracker(TrackerConfig(min_hits=1), confidence=0.1)
    image = np.zeros((360, 640, 3), np.uint8)
    box = np.array([[300, 100, 330, 180, 0.9, 0]], np.float32)
    far = np.array([[1, 0, -5000.0], [0, 1, 0], [0, 0, 1]])
    before = {tracker.update(box, image, far)[0].track_id for _ in range(3)}
    tracker.reset()
    after = {tracker.update(box, image, np.eye(3))[0].track_id for _ in range(3)}
    assert len(before) == len(after) == 1 and before != after


def test_a_track_without_its_detection_is_an_error():
    # The tracker's own box may lie in another view, so it must never be reported.
    tracker = PlayerTracker(TrackerConfig(min_hits=1), confidence=0.1)
    tracker.tracker.update = lambda *_: np.array([[20, 10, 40, 80, 0, 0.9, 0, -1]], np.float32)
    box = np.array([[20, 10, 40, 80, 0.9, 0]], np.float32)
    with pytest.raises(ValueError, match="without its detection"):
        tracker.update(box, np.zeros((100, 100, 3), np.uint8))


@pytest.mark.parametrize("kind", [kind for kind in TRACKER_KINDS if kind != "ocsort"])
def test_pan_correction_is_refused_for_other_trackers(kind):
    with pytest.raises(ValueError, match="ocsort"):
        TrackerConfig(kind=kind, pan_correction=True)
