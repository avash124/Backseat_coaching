import json
from itertools import pairwise

import numpy as np
import pytest

from tracking import ball_detect
from tracking.ball_detect import (
    BallCandidates,
    BallDetector,
    inference_scale,
    merge_candidates,
    read_ball_detections,
    tile_origins,
)
from tracking.config import BallDetectConfig, DecodeConfig


def test_tiles_cover_the_frame_with_overlap():
    origins = tile_origins(1920, 640, 0.25)
    assert origins[0] == 0 and origins[-1] == 1920 - 640
    assert all(b - a <= 640 * 0.75 for a, b in pairwise(origins))
    assert tile_origins(500, 640, 0.25) == [0]


def test_low_resolution_frames_are_upsampled_never_downsampled():
    config = BallDetectConfig(min_height=1080)
    assert inference_scale(360, config) == pytest.approx(3.0)
    assert inference_scale(1080, config) == 1.0
    assert inference_scale(2160, config) == 1.0


def test_duplicate_candidates_from_tile_overlaps_merge():
    boxes = np.array(
        [[100, 100, 110, 110, 0.4], [101, 101, 111, 111, 0.6], [300, 300, 310, 310, 0.2]],
        np.float32,
    )
    merged = merge_candidates(boxes, top_k=5)
    assert merged[:, 4].tolist() == pytest.approx([0.6, 0.2])
    assert len(merge_candidates(boxes, top_k=1)) == 1
    assert merge_candidates(np.empty((0, 5)), 3).shape == (0, 5)


def _bare_detector(config, predict):
    detector = object.__new__(BallDetector)
    detector.config = config
    detector.ball_id, detector.hoop_id = 0, 1
    detector.class_ids = [0, 1]
    detector.class_names = {0: "basketball", 1: "hoop"}
    detector._predict = predict
    return detector


def test_tiled_boxes_map_back_to_original_pixels():
    config = BallDetectConfig(mode="tiled", min_height=720, tile_size=320, tile_overlap=0.0)
    calls = []

    def predict(images, imgsz):
        calls.append((len(images), imgsz))
        out = []
        for k, _ in enumerate(images):
            if k == 3:  # tile (x=320, y=320) of the 2x-upsampled 640x640 frame... see below
                out.append((np.array([[10, 20, 30, 40]], np.float32), np.array([0.9]),
                            np.array([0])))
            else:
                out.append((np.empty((0, 4)), np.empty(0), np.empty(0, int)))
        return out

    frame = np.zeros((360, 320, 3), np.uint8)  # upsampled 2x -> 640 x 720
    result = _bare_detector(config, predict).detect_batch([frame])[0]
    # Tiles: xs = [0, 320], ys = [0, 320, 400]; image index 3 = (x=320, y=320).
    assert calls == [(6, 320)]
    np.testing.assert_allclose(result.balls[0, :4], [(320 + 10) / 2, (320 + 20) / 2,
                                                      (320 + 30) / 2, (320 + 40) / 2])
    assert result.hoops.shape == (0, 5)


def test_full_mode_rescales_through_imgsz_and_splits_hoops():
    config = BallDetectConfig(mode="full", min_height=1080)
    seen = []

    def predict(images, imgsz):
        seen.append(imgsz)
        return [(np.array([[5, 5, 9, 9], [50, 10, 90, 60]], np.float32), np.array([0.3, 0.8]),
                 np.array([0, 1]))]

    result = _bare_detector(config, predict).detect_batch([np.zeros((360, 640, 3), np.uint8)])[0]
    assert seen == [1920]  # 640 x 3, rounded up to a multiple of 32
    assert result.balls.shape == (1, 5) and result.hoops.shape == (1, 5)


def test_detect_video_writes_one_line_per_frame(tmp_path, monkeypatch):
    from tracking.tests.test_pipeline import write_video

    video = tmp_path / "clip.mp4"
    write_video(video, [np.zeros((64, 64, 3), np.uint8)] * 5, [0, 0.033, 0.067, 0.1, 0.133])
    weights = tmp_path / "w.pt"
    weights.write_bytes(b"x")

    class Fake:
        def __init__(self):
            self.class_names = {0: "basketball"}

        def detect_batch(self, images):
            return [BallCandidates(np.array([[1, 2, 5, 6, 0.5]], np.float32),
                                   np.empty((0, 5), np.float32)) for _ in images]

    summary = ball_detect.detect_video(video, weights, tmp_path, BallDetectConfig(batch_size=2),
                                       DecodeConfig(), detector=Fake())
    rows = list(read_ball_detections(tmp_path / "ball_detections.jsonl"))
    assert summary["frames"] == summary["frames_with_candidate"] == len(rows) == 5
    assert [r[0] for r in rows] == [0, 1, 2, 3, 4]
    np.testing.assert_allclose(rows[0][2], [[1, 2, 5, 6, 0.5]])
    assert json.loads((tmp_path / "ball_detections.jsonl").read_text().splitlines()[0])["hoops"] == []


def test_weights_resolution_prefers_explicit_then_promoted(tmp_path, monkeypatch):
    explicit = tmp_path / "ball.pt"
    explicit.write_bytes(b"x")
    assert ball_detect.resolve_ball_weights(explicit) == explicit
    with pytest.raises(FileNotFoundError):
        ball_detect.resolve_ball_weights(tmp_path / "missing.pt")
    from tracking import registry

    promoted = tmp_path / "promoted.pt"
    monkeypatch.setattr(registry, "promoted_weights", lambda role: promoted)
    assert ball_detect.resolve_ball_weights() == promoted

    def none(role):
        raise KeyError(role)

    stock = tmp_path / "stock.pt"
    stock.write_bytes(b"x")
    monkeypatch.setattr(registry, "promoted_weights", none)
    monkeypatch.setattr(ball_detect, "ensure_stock_weights", lambda: stock)
    assert ball_detect.resolve_ball_weights() == stock
