import json
from fractions import Fraction

import av
import cv2
import numpy as np
import pytest

from tracking.config import DecodeConfig, MotionConfig, ShotConfig
from tracking.motion import (
    CameraMotion,
    _phase_shift,
    apply_homography,
    compute_camera_motion,
    detect_static_overlays,
    estimate_motion,
    motion_mask,
    plausible,
    sample_gray_frames,
    shift_and_zoom,
    turn_and_zoom,
)
from tracking.schemas import CameraMotionArtifact
from tracking.tests.test_decode import write_turned
from tracking.tests.test_pipeline import write_video


def texture(height=360, width=640, seed=0):
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 256, (height, width), dtype=np.uint8)
    blurred = cv2.GaussianBlur(noise, (0, 0), 2.0)
    return cv2.normalize(blurred, None, 0, 255, cv2.NORM_MINMAX)


def shift(image, dx, dy):
    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(image, matrix, image.shape[::-1], borderMode=cv2.BORDER_REFLECT)


def test_recovers_a_pan_as_a_translation_homography():
    prev = texture()
    estimate = estimate_motion(prev, shift(prev, 5.0, -3.0))
    assert estimate.ok and estimate.inliers >= 100
    assert estimate.H.shape == (3, 3) and estimate.H.dtype == np.float64
    assert estimate.H[2, 2] == pytest.approx(1.0)
    moved = apply_homography(estimate.H, [[320, 180], [100, 50]])
    assert moved == pytest.approx(np.array([[325, 177], [105, 47]]), abs=0.3)


def test_recovers_a_zoom_and_downscales_large_frames():
    prev = texture(1080, 1920, seed=1)
    zoom = np.array([[1.03, 0, -0.03 * 960], [0, 1.03, -0.03 * 540]], np.float32)
    current = cv2.warpAffine(prev, zoom, (1920, 1080), borderMode=cv2.BORDER_REFLECT)
    estimate = estimate_motion(prev, current, config=MotionConfig(max_side=640))
    assert estimate.ok
    corners = np.array([[200.0, 100.0], [1700.0, 950.0]])
    expected = corners * 1.03 - np.array([0.03 * 960, 0.03 * 540])
    assert apply_homography(estimate.H, corners) == pytest.approx(expected, abs=1.5)


def test_points_in_one_half_of_the_picture_still_give_the_other_half():
    """Where people hide the floor, a free homography guesses; a camera that turns doesn't."""
    size, focal = (640, 360), 900.0
    to_centre = np.array([[1, 0, -320], [0, 1, -180], [0, 0, 1.0]])
    turn = cv2.Rodrigues(np.array([0.002, 0.03, 0.001]))[0]
    lens = np.diag((focal, focal, 1.0))
    H = np.linalg.inv(to_centre) @ lens @ turn @ np.linalg.inv(lens) @ to_centre
    rng = np.random.default_rng(0)
    src = rng.uniform((0, 0), (640, 150), (300, 2))
    dst = apply_homography(H, src) + rng.normal(0, 0.3, (300, 2))
    corners = [[20, 350], [620, 350]]
    fitted, before, after = turn_and_zoom(src, dst, size, focal)
    assert after / before == pytest.approx(1.0, abs=0.01)
    error = apply_homography(fitted, corners) - apply_homography(H, corners)
    assert np.abs(error).max() < 0.3


@pytest.mark.parametrize("skew", [0.0, 0.03], ids=["turn and zoom", "something else"])
def test_noisy_pictures_seen_in_part_give_the_whole_movement(skew):
    scene = texture(900, 1500, seed=11)

    def look(tilt, pan, focal, skew, seed):
        turn = cv2.Rodrigues(np.array([tilt, pan, 0.0]))[0]
        lens = np.array([[focal, skew * focal, 320], [0, focal, 180], [0, 0, 1.0]])
        H = lens @ turn @ np.linalg.inv([[900, 0, 750], [0, 900, 450], [0, 0, 1.0]])
        picture = cv2.warpPerspective(scene, H, (640, 360)).astype(float)
        picture += np.random.default_rng(seed).normal(0, 25, picture.shape)
        return np.clip(picture, 0, 255).astype(np.uint8), H

    (prev, A), (current, B) = look(0, 0, 900, 0, 1), look(0.004, 0.02, 905, skew, 2)
    mask = np.zeros((360, 640), np.uint8)
    mask[:140] = 255
    estimate = estimate_motion(prev, current, mask)
    corners = [[20, 10], [620, 10], [20, 350], [620, 350]]
    error = apply_homography(estimate.H, corners) - apply_homography(B @ np.linalg.inv(A), corners)
    assert np.abs(error).max() < (2.0 if skew else 0.3)


def test_mask_keeps_a_large_moving_person_out_of_the_estimate():
    background = texture(seed=2)
    person = texture(200, 260, seed=3)
    prev, current = background.copy(), shift(background, 4.0, 0.0)
    prev[80:280, 200:460] = person
    current[80:280, 190:450] = person  # the person moves the other way
    box = (200, 80, 460, 280)
    estimate = estimate_motion(prev, current, motion_mask(prev.shape, [box]))
    assert estimate.ok
    assert apply_homography(estimate.H, [[100, 100]]) == pytest.approx(np.array([[104, 100]]), abs=0.3)


def test_flat_frames_fail_with_identity():
    flat = np.full((360, 640), 128, np.uint8)
    estimate = estimate_motion(flat, flat)
    assert not estimate.ok
    assert np.array_equal(estimate.H, np.eye(3))


def test_mask_and_frames_must_match_in_size():
    with pytest.raises(ValueError):
        estimate_motion(texture(), texture(180, 320))
    with pytest.raises(ValueError):
        estimate_motion(texture(), texture(), np.ones((10, 10), np.uint8))


def test_implausible_jumps_are_rejected():
    config = MotionConfig()
    assert plausible(np.eye(3), 640, 360, config)
    jump = np.eye(3)
    jump[0, 2] = 300  # 300 px in one frame on a 640 px image
    assert not plausible(jump, 640, 360, config)
    assert not plausible(np.diag((1.5, 1.5, 1.0)), 640, 360, config)


def test_a_shift_with_zoom_is_kept_and_a_turning_camera_becomes_one():
    exact = np.array([[1.02, 0, -31.0], [0, 1.02, 4.0], [0, 0, 1]])
    assert np.allclose(shift_and_zoom(exact, 1920, 1080), exact)
    # One degree of a camera that sees 640 pixels in 50 degrees.
    focal, turn = 320 / np.tan(np.radians(25)), np.radians(1)
    lens = np.array([[focal, 0, 320], [0, focal, 180], [0, 0, 1]])
    turned = [[np.cos(turn), 0, -np.sin(turn)], [0, 1, 0], [np.sin(turn), 0, np.cos(turn)]]
    step = lens @ np.array(turned) @ np.linalg.inv(lens)
    simple = shift_and_zoom(step, 640, 360)
    assert simple[0, 0] == simple[1, 1] == pytest.approx(1, abs=0.001)
    everywhere = np.array([[x, y] for x in (0, 320, 640) for y in (0, 180, 360)])
    error = apply_homography(simple, everywhere) - apply_homography(step, everywhere)
    assert simple[0, 2] < -12 and np.abs(error).max() < 3


@pytest.mark.parametrize("angle", [0, 90, 180, 270])
def test_overlay_samples_are_upright_like_the_frames(tmp_path, angle):
    image = np.zeros((96, 160, 3), np.uint8)
    image[:32, :64] = 255
    path = write_turned(tmp_path / "phone.mp4", [image] * 4, [k / 30 for k in range(4)], angle)
    samples = sample_gray_frames(path, 2)
    assert len(samples) == 2
    for sample in samples:
        assert sample.shape == (96, 160)
        assert np.abs(sample.astype(int) - image[..., 0]).mean() < 5


@pytest.mark.parametrize("name", ["late.mp4", "late.mkv"])
def test_overlay_samples_are_spread_over_a_film_that_starts_late(tmp_path, name):
    path = tmp_path / name
    images = [np.full((96, 160, 3), 10 * k, np.uint8) for k in range(24)]
    write_video(path, images, [100 + k / 30 for k in range(24)])
    grays = [sample.mean() for sample in sample_gray_frames(path, 4)]
    assert grays == pytest.approx([30, 90, 150, 210], abs=15)


def sharp_logo():
    logo = np.zeros((40, 120), np.uint8)
    cv2.putText(logo, "HOME 2", (4, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 2)
    return logo


def test_static_overlay_is_found_only_when_the_camera_moves():
    scene = texture(720, 1280, seed=4)
    logo = sharp_logo()
    frames = []
    for k in range(12):
        frame = scene[0:360, k * 50 : k * 50 + 640].copy()
        frame[300:340, 260:380] = logo
        frames.append(frame)
    boxes = detect_static_overlays(frames, MotionConfig())
    assert len(boxes) == 1
    x1, y1, x2, y2 = boxes[0]
    assert x1 <= 262 and y1 <= 302 and x2 >= 378 and y2 >= 338
    assert (x2 - x1) * (y2 - y1) < 3 * 120 * 40
    # Still found if the broadcast leaves it out of a replay.
    without = [scene[300:660, k * 50 : k * 50 + 640] for k in range(2)]
    replay_boxes = detect_static_overlays(frames + without, MotionConfig())
    assert len(replay_boxes) == 1
    assert replay_boxes[0] == pytest.approx(boxes[0], abs=8)
    # A fixed camera: everything is static, so nothing is reported.
    assert detect_static_overlays([frames[0]] * 12, MotionConfig()) == []


@pytest.mark.parametrize("logo", [None, sharp_logo()], ids=["scene", "scene and logo"])
def test_phase_shift_measures_a_pan_and_leaves_its_inputs_alone(logo):
    scene = texture(360, 700, seed=8).astype(np.float32)
    first, second = scene[:, :640].copy(), scene[:, 12:652].copy()
    if logo is not None:
        first[300:340, 260:380] = second[300:340, 260:380] = logo
    before = first.copy(), second.copy()
    assert _phase_shift(first, second) == pytest.approx(12.0, abs=0.5)
    # cv2.phaseCorrelate scales float32 images in place, and the caller reuses its frames.
    assert np.array_equal(first, before[0]) and np.array_equal(second, before[1])


def test_people_running_past_a_fixed_camera_are_not_a_pan():
    floor = texture(720, 1280, seed=9)
    rng = np.random.default_rng(3)
    people = [
        (rng.integers(0, 700), rng.integers(150, 570), texture(150, 60, seed=20 + k))
        for k in range(10)
    ]
    frames = []
    for k in range(12):  # a fast break: everyone moves 40 px the same way between samples
        frame = floor.copy()
        for x, y, person in people:
            frame[y : y + 150, x + 40 * k : x + 40 * k + 60] = person
        frames.append(frame)
    assert detect_static_overlays(frames, MotionConfig()) == []


def _write_video(path, frames, fps=30):
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width, stream.height = frames[0].shape[1], frames[0].shape[0]
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "12", "bf": "0"}
        for index, gray in enumerate(frames):
            frame = av.VideoFrame.from_ndarray(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), "bgr24")
            frame.pts, frame.time_base = index, Fraction(1, fps)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def test_camera_motion_artifact_chains_a_pan_and_resets_at_a_cut(tmp_path):
    wide = texture(360, 1400, seed=5)
    # A different shot: brighter and lower-contrast, so its value histogram differs.
    other = (texture(360, 640, seed=6) // 4 + 180).astype(np.uint8)
    frames = [wide[:, 3 * k : 3 * k + 640] for k in range(20)] + [other] * 10
    video = tmp_path / "pan.mp4"
    _write_video(video, frames)
    detections = tmp_path / "detections.jsonl"
    with detections.open("w") as handle:
        for index in range(len(frames)):
            rows = [[10, 10, 60, 160, 0.9, 0]] if index % 2 else []
            handle.write(
                json.dumps(
                    {
                        "frame_index": index,
                        "timestamp_s": index / 30,
                        "detections": rows,
                        "class_scores": [[0.9, 0.0]] * len(rows),
                    }
                )
                + "\n"
            )
    header = {"video": {"width": 640, "height": 360, "fps": 30.0}, "provenance": {}}
    output = tmp_path / "camera_motion.json"
    stats = compute_camera_motion(
        video,
        detections,
        output,
        header,
        DecodeConfig(),
        ShotConfig(threshold=0.2, min_shot_seconds=0.1),
        MotionConfig(detect_overlays=False),
    )
    assert stats["frames"] == 30 and stats["resets"] == 2
    assert stats["camera_moving"]
    motion = CameraMotion.load(output)
    assert isinstance(motion.artifact, CameraMotionArtifact)
    assert motion.is_reset(0) and motion.is_reset(20) and not motion.is_reset(5)
    step = motion.estimate(5)
    assert step.ok
    # Content moves left by 3 px per frame when the window slides right.
    assert apply_homography(step.H, [[320, 180]]) == pytest.approx(np.array([[317, 180]]), abs=0.3)
    cumulative = motion.cumulative()
    assert apply_homography(cumulative[19], [[400, 180]]) == pytest.approx(np.array([[343, 180]]), abs=1.5)
    assert np.allclose(cumulative[20], np.eye(3))
