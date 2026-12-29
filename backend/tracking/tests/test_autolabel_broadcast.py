"""Broadcast labelling on synthetic measurements and frames only."""

import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from tracking.autolabel import batch, broadcast
from tracking.footage import load_footage
from tracking.labeling import frame_stem
from tracking.review.frames import FramesApp
from tracking.review.serve import BadRequest, save_json


def sample(skip=()):
    return {
        "roles": {"0": []},
        "people": [],
        "cuts": [],
        "balls": {
            str(dt): [[] if dt in skip else [[120 + dt, 40, 132 + dt, 52, 0.83]]]
            for dt in range(-6, 7)
        },
    }


def test_two_scales_merge_and_logo_dropped():
    boxes = broadcast.ball_candidates(
        [[[582, 9, 628, 54, 0.99], [15, 10, 25, 20, 0.4]], [[14, 10, 25, 20, 0.75]]]
    )
    np.testing.assert_allclose(boxes, [[14, 10, 25, 20, 0.75]])


def test_ball_requires_observation_and_motion():
    box, hint = broadcast.select_ball(sample())
    assert box["cls"] == 2 and hint is None
    assert box["xyxy"] == [120, 40, 132, 52]
    box, hint = broadcast.select_ball(sample(skip=[0]))
    assert box is None and abs(hint[0] - 126) < 1
    gap = sample(skip=[0])
    gap["cuts"] = [0]
    assert broadcast.select_ball(gap) == (None, None)
    isolated = sample(skip=set(range(-6, 7)) - {0})
    assert broadcast.select_ball(isolated) == (None, None)


def hd_sample():
    record = sample()
    record["balls"] = {
        str(dt): [[[1300 + 2 * dt, 550, 1336 + 2 * dt, 586, 0.86]]] for dt in range(-12, 13, 2)
    }
    return record


def test_hd_motion_uses_source_pixels_and_elapsed_time():
    record = hd_sample()
    # A 36 px diameter and this location are both outside the 360p profile.
    assert broadcast.select_ball(record) == (None, None)
    ball, hint = broadcast.select_ball(record, broadcast.HD)
    assert ball["xyxy"] == [1300, 550, 1336, 586] and hint is None
    # Four steps over eight source frames are 133 ms, within the 170 ms gap limit.
    for dt in (-2, 0, 2):
        record["balls"][str(dt)] = [[]]
    ball, hint = broadcast.select_ball(record, broadcast.HD)
    assert ball is None and abs(hint[0] - 1318) < 1 and hint[1] > 360
    record["cuts"] = [0]
    assert broadcast.select_ball(record, broadcast.HD) == (None, None)


def test_hd_seek_uses_timestamps_and_keeps_windows_inside_training(monkeypatch):
    profile = broadcast.HD
    group = load_footage().groups["g006-a"]
    image = np.zeros((profile.height, profile.width, 3), np.uint8)
    info = {
        "group_id": group.id,
        "video": {"path": "mock", "width": 1920, "height": 1080, "sha256": group.video_sha256},
    }
    monkeypatch.setattr(broadcast, "sha256_file", lambda _: group.video_sha256)
    film = broadcast.Broadcast(info)
    film.stream = SimpleNamespace(time_base=0.001)
    start, skip = 0, None

    def decode(stream):
        for i in range(start, start + 40):
            if i != skip:
                yield SimpleNamespace(
                    time=round(i / profile.fps, 3),
                    width=1920,
                    height=1080,
                    to_ndarray=lambda format: image,
                )

    film.container = SimpleNamespace(seek=lambda *args, **kwargs: None, decode=decode)
    assert list(film.window(0, image)) == list(range(0, 13, 2))
    start = 165410
    assert list(film.window(165434, image)) == list(range(-12, 1, 2))
    skip = 165430
    with pytest.raises(ValueError, match="Cannot decode broadcast frame 165430"):
        film.window(165434, image)
    with pytest.raises(ValueError, match="outside"):
        film.window(165435, image)
    with pytest.raises(ValueError, match="No broadcast training profile"):
        broadcast.Broadcast({**info, "group_id": "g006-b"})
    with pytest.raises(ValueError, match="Wrong source"):
        broadcast.Broadcast({**info, "video": {**info["video"], "width": 640}})


def test_recovered_person_needs_same_shot_support():
    record = sample()
    record["people"] = [[20, 30, 50, 120, 0.85]]
    record["roles"] = {str(i): [[20, 30, 50, 120, 0.7, 1]] for i in (-1, 0, 1)}
    empty = np.empty((0, 5))
    kept, excluded = broadcast.select_people(record, empty)
    assert not excluded and kept[0]["cls"] == 1 and "recovered" in kept[0]["flags"]
    record["cuts"] = [1]
    kept, excluded = broadcast.select_people(record, empty)
    assert not kept and excluded[0]["reason"] == "weak_role"
    record["people"] = []
    kept, _ = broadcast.select_people(record, np.array([[0, 20, 30, 50, 120]]))
    assert kept[0]["cls"] == 0


def test_window_respects_exclusive_end_and_checks_decoded_frame():
    film = object.__new__(broadcast.Broadcast)
    film.group = load_footage().groups[broadcast.GROUP]
    image = np.zeros((360, 640, 3), np.uint8)

    class Capture:
        def set(self, prop, i):
            self.i = i
            return True

        def read(self):
            assert 0 <= self.i < 71928
            self.i += 1
            return True, image

    film.cap = Capture()
    assert list(film.window(0, image)) == list(range(7))
    assert list(film.window(71927, image)) == list(range(-6, 1))
    with pytest.raises(ValueError, match="outside"):
        film.window(71928, image)
    with pytest.raises(ValueError, match="does not match"):
        film.window(10, image + 32)


@pytest.mark.parametrize("group_id", ["g002-a", "g006-a"])
@pytest.mark.parametrize("blind", [0, 1])
def test_source_is_two_class_replay_is_scoped_and_hint_is_never_a_label(
    tmp_path, monkeypatch, group_id, blind
):
    root, cache = tmp_path / "source", tmp_path / "cache"
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    group = load_footage().groups[group_id]
    profile = broadcast.PROFILES[group_id]
    width, height = profile.width, profile.height
    stem = frame_stem(group.id, 300)
    info = {
        "kind": "labeling_batch",
        "group_id": group.id,
        "video": {"sha256": group.video_sha256, "width": width, "height": height, "path": "mock"},
        "frames": [{"image": stem + ".jpg", "frame_index": 300, "timestamp_s": 300 / profile.fps}],
    }
    save_json(root / "batch.json", info)
    (root / "data.yaml").write_text("names: [player, referee]\n", "utf-8")
    (root / "labels" / (stem + ".txt")).write_text("0 0.5 0.5 0.1 0.2\n", "utf-8")
    pixels = np.zeros((height, width, 3), np.uint8)
    assert cv2.imwrite(str(root / "images" / (stem + ".jpg")), pixels)
    save_json(cache / "provenance.json", {"input_sha256": batch.source(root)[1]})
    record = hd_sample() if profile == broadcast.HD else sample()
    record["balls"]["0"] = [[]]
    save_json(cache / "observations" / (stem + ".json"), record)
    with pytest.raises(ValueError, match="panorama"):
        batch.export(root, cache, context=True)
    draft = batch.export(root, cache)
    assert "basketball" not in (root / "data.yaml").read_text()
    assert "basketball" in (draft / "data.yaml").read_text()
    # The Harvard-Duke replay never shows an estimate: a hidden ball counts as missing there.
    hinted = group_id != broadcast.acc.GROUP
    counts = json.loads((draft / "summary.json").read_text())["counts"]
    assert (counts["ball_hints"], counts["ball_missing"]) == ((1, 0) if hinted else (0, 1))
    monkeypatch.setattr(broadcast, "sha256_file", lambda _: group.video_sha256)
    monkeypatch.setattr(broadcast.Broadcast, "__enter__", lambda self: self)
    monkeypatch.setattr(broadcast.Broadcast, "__exit__", lambda *args: None)
    monkeypatch.setattr(
        broadcast.Broadcast,
        "window",
        lambda *args: {i * profile.step: pixels + (i + 6) for i in range(-6, 7)},
    )
    app = FramesApp(root, auto=draft, blind=blind)
    with app.lock:
        page = app.get("batch", {})["frames"][0]
        assert not page["confirmed"] and all(b["cls"] != 2 for b in page["boxes"])
        with pytest.raises(BadRequest):
            app.get("replay", {"stem": "g006-b_0167233"})
        if blind:
            assert "ball_hint" not in page and "offsets" not in page
            with pytest.raises(BadRequest):
                app.get("replay", {"stem": stem})
        else:
            assert bool(page["ball_hint"]) == hinted
            assert page["offsets"] == [i * profile.step for i in range(-6, 7)]

            def image(endpoint):
                data, mime = app.get(endpoint, {"stem": stem})
                assert mime == "image/png"
                return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)

            np.testing.assert_array_equal(image("image"), image("replay")[6 * height : 7 * height])
