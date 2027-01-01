import json
from fractions import Fraction
from types import MappingProxyType

import av
import cv2
import numpy as np
import pytest

from tracking import court_solve, pipeline
from tracking.artifacts import write_json
from tracking.calibration import Distortion, PlanarCamera
from tracking.config import (
    DEFAULT_WEIGHTS,
    DecodeConfig,
    DetectorConfig,
    PostprocessConfig,
    ShotConfig,
    TrackerConfig,
    TrajectoryConfig,
)
from tracking.court import CourtConfig
from tracking.court_model import court_spec
from tracking.motion import CameraMotion
from tracking.schemas import (
    CourtGap,
    CourtProblem,
    CourtSolution,
    RawTracksArtifact,
    RegisteredFrame,
    RegistrationArtifact,
    TracksArtifact,
    TrajectoriesArtifact,
)

NO_CLEANUP = PostprocessConfig(min_track_s=0, stitch_max_gap_s=0, interpolate_max_gap_s=0)


def write_video(path, images, timestamps, options=None):
    with av.open(str(path), "w", options=options or {}) as container:
        stream = container.add_stream("libx264", rate=30)
        stream.height, stream.width = images[0].shape[:2]
        stream.pix_fmt = "yuv420p"
        stream.codec_context.time_base = Fraction(1, 90000)
        for image, time in zip(images, timestamps):
            frame = av.VideoFrame.from_ndarray(image, format="bgr24")
            frame.pts = round(time * 90000)
            frame.time_base = Fraction(1, 90000)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


class FakeDetector:
    """Replaces YOLO: one moving player box per frame, none in frame 3."""

    starts = 0
    player_id = 0
    class_ids = (0, 1)
    class_names = MappingProxyType({0: "player", 1: "referee"})

    def __init__(self, *_):
        FakeDetector.starts += 1
        self.index = -1

    def detect_batch(self, images):
        return [self.detect(image) for image in images]

    def detect(self, image):
        self.index += 1
        if self.index == 3:
            return np.empty((0, 8), np.float32)
        x = 10 + self.index
        return np.array([[x, 10, x + 20, 50, 0.9, 0, 0.9, 0.2]], np.float32)


@pytest.fixture
def sample_run(tmp_path, monkeypatch):
    video = tmp_path / "input.mp4"
    timestamps = [0, 0.033, 0.067, 0.11, 0.15, 0.18, 0.22, 0.26]
    write_video(video, [np.zeros((64, 64, 3), np.uint8)] * len(timestamps), timestamps)
    weights = tmp_path / "weights.pt"
    weights.write_bytes(b"stub checkpoint; detector is replaced in this test")
    FakeDetector.starts = 0
    monkeypatch.setattr(pipeline, "PersonDetector", FakeDetector)
    return video, weights, tmp_path / "output", timestamps, FakeDetector


def test_pipeline_preserves_timestamps_and_writes_playable_preview(sample_run):
    video, weights, output, timestamps, _ = sample_run
    result = pipeline.run_pipeline(
        video,
        weights,
        output,
        tracker_config=TrackerConfig(min_hits=1),
        postprocess_config=NO_CLEANUP,
    )
    artifact = TracksArtifact.model_validate_json((output / "tracks.json").read_text())
    assert artifact.schema_version == "1.1"
    assert result["frames"] == 8
    assert result["detections"] == 7
    assert [frame.timestamp_s for frame in artifact.frames] == pytest.approx(timestamps, abs=1e-5)
    assert {track.track_id for frame in artifact.frames for track in frame.tracks} == {0}
    assert artifact.frames[3].tracks == []
    assert artifact.class_names == {0: "player", 1: "referee"}
    assert [info.role for info in artifact.track_info] == ["player"]
    with av.open(str(output / "annotated.mp4")) as preview:
        assert preview.streams.video[0].codec_context.name == "h264"
        assert [frame.time for frame in preview.decode(video=0)] == pytest.approx(
            timestamps, abs=1e-5
        )


def test_class_scores_reach_raw_tracks_and_gap_is_interpolated(sample_run):
    video, weights, output, _, _ = sample_run
    pipeline.run_pipeline(
        video,
        weights,
        output,
        tracker_config=TrackerConfig(min_hits=1),
        postprocess_config=PostprocessConfig(min_track_s=0),
    )
    detections = [json.loads(line) for line in (output / "detections.jsonl").open()]
    assert detections[0]["class_scores"] == [pytest.approx([0.9, 0.2])]
    raw = RawTracksArtifact.model_validate_json((output / "tracks_raw.json").read_text())
    assert raw.frames[0].tracks[0].class_scores == pytest.approx((0.9, 0.2))
    assert raw.frames[3].tracks == []
    artifact = TracksArtifact.model_validate_json((output / "tracks.json").read_text())
    filled = artifact.frames[3].tracks[0]
    assert not filled.observed and filled.confidence == 0
    expected_x = 12 + 2 * (0.11 - 0.067) / (0.15 - 0.067)
    assert filled.bbox_xyxy[0] == pytest.approx(expected_x, abs=1e-3)
    summary = json.loads((output / "tracking_summary.json").read_text())
    assert summary["proxy_metrics_raw"]["intra_track_gaps"] == 1
    assert summary["proxy_metrics"]["intra_track_gaps"] == 0
    assert summary["proxy_metrics"]["observed_intra_track_gaps"] == 1


def test_cache_reuse_and_tracker_only_rerun(sample_run):
    video, weights, output, _, detector = sample_run
    pipeline.run_pipeline(video, weights, output)
    second = pipeline.run_pipeline(video, weights, output)
    assert second["reused_detection"] and second["reused_tracking"]
    assert second["reused_postprocess"]
    third = pipeline.run_pipeline(video, weights, output, tracker_config=TrackerConfig(max_age=15))
    assert third["reused_detection"] and not third["reused_tracking"]
    assert not third["reused_postprocess"]
    shots = pipeline.run_pipeline(
        video,
        weights,
        output,
        tracker_config=TrackerConfig(max_age=15),
        shot_config=ShotConfig(threshold=0.9),
    )
    assert shots["reused_detection"] and not shots["reused_tracking"]
    assert detector.starts == 1


def test_postprocess_change_reuses_detection_and_tracking(sample_run):
    video, weights, output, _, detector = sample_run
    pipeline.run_pipeline(video, weights, output, postprocess_config=NO_CLEANUP)
    artifact = TracksArtifact.model_validate_json((output / "tracks.json").read_text())
    assert any(frame.tracks for frame in artifact.frames)
    raw = (output / "tracks_raw.json").read_bytes()
    result = pipeline.run_pipeline(
        video, weights, output, postprocess_config=PostprocessConfig(min_track_s=5)
    )
    assert result["reused_detection"] and result["reused_tracking"]
    assert not result["reused_postprocess"]
    assert (output / "tracks_raw.json").read_bytes() == raw
    artifact = TracksArtifact.model_validate_json((output / "tracks.json").read_text())
    assert all(not frame.tracks for frame in artifact.frames)
    assert detector.starts == 1
    no_preview = pipeline.run_pipeline(video, weights, output, preview=False)
    assert no_preview["reused_tracking"] and not no_preview["reused_postprocess"]
    assert not (output / "annotated.mp4").exists()


def test_batch_size_changes_detection_key(sample_run):
    video, weights, output, _, detector = sample_run
    pipeline.run_pipeline(video, weights, output, DetectorConfig(batch_size=3))
    repeat = pipeline.run_pipeline(video, weights, output, DetectorConfig(batch_size=3))
    assert repeat["reused_detection"]
    pipeline.run_pipeline(video, weights, output, DetectorConfig(batch_size=1))
    assert detector.starts == 2
    assert len((output / "detections.jsonl").read_text().splitlines()) == 8


def test_corrupt_artifacts_are_rebuilt(sample_run):
    video, weights, output, _, detector = sample_run
    pipeline.run_pipeline(video, weights, output)
    (output / "tracks.json").write_text("incomplete")
    result = pipeline.run_pipeline(video, weights, output)
    assert result["reused_detection"] and result["reused_tracking"]
    assert not result["reused_postprocess"]
    TracksArtifact.model_validate_json((output / "tracks.json").read_text())
    (output / "tracks_raw.json").write_text("incomplete")
    result = pipeline.run_pipeline(video, weights, output)
    assert result["reused_detection"] and not result["reused_tracking"]
    (output / "detections.jsonl").write_text("incomplete")
    result = pipeline.run_pipeline(video, weights, output)
    assert not result["reused_detection"]
    assert detector.starts == 2


def test_sampling_and_duration_limit_use_video_time(sample_run):
    video, weights, output, _, _ = sample_run
    pipeline.run_pipeline(
        video, weights, output, decode_config=DecodeConfig(stride=2, max_seconds=0.2)
    )
    payload = json.loads((output / "tracks.json").read_text())
    assert [frame["frame_index"] for frame in payload["frames"]] == [0, 2, 4]
    assert [frame["timestamp_s"] for frame in payload["frames"]] == pytest.approx([0, 0.067, 0.15])


def test_input_cannot_be_overwritten_by_output(sample_run):
    video, weights, _, _, _ = sample_run
    for name in ("annotated.mp4", "tracks_raw.json"):
        video = video.rename(video.with_name(name))
        with pytest.raises(ValueError, match="overwrite"):
            pipeline.run_pipeline(video, weights, video.parent)


def test_court_change_reuses_detections_and_removes_off_court_tracks(sample_run):
    video, weights, output, _, detector = sample_run
    pipeline.run_pipeline(video, weights, output)
    # Fake detector's feet are y=50 in a 64px image. Exclude that area.
    court = CourtConfig(polygon=((0, 0), (1, 0), (1, 0.5), (0, 0.5)), margin=0)
    result = pipeline.run_pipeline(video, weights, output, court_config=court)
    assert result["reused_detection"] and not result["reused_tracking"]
    assert detector.starts == 1
    artifact = TracksArtifact.model_validate_json((output / "tracks.json").read_text())
    assert all(not frame.tracks for frame in artifact.frames)
    summary = json.loads((output / "tracking_summary.json").read_text())
    assert summary["outside_court_detections"] == 7
    assert summary["unique_track_ids"] == 0
    repeat = pipeline.run_pipeline(video, weights, output, court_config=court)
    assert repeat["reused_tracking"]


@pytest.mark.skipif(not DEFAULT_WEIGHTS.is_file(), reason="Trained checkpoint not available")
def test_batched_detection_matches_single_frames():
    from tracking.detect import PersonDetector

    rng = np.random.default_rng(0)
    clip = DEFAULT_WEIGHTS.parent.parent / "runs" / "inputs" / "basketball-first30s.mp4"
    if clip.is_file():
        from tracking.decode import VideoReader

        with VideoReader(clip, DecodeConfig(max_frames=3)) as reader:
            images = [frame.image for frame in reader]
    else:
        images = [rng.integers(0, 255, (360, 640, 3), dtype=np.uint8) for _ in range(3)]
    detector = PersonDetector(DEFAULT_WEIGHTS, DetectorConfig(imgsz=640, batch_size=3))
    batched = detector.detect_batch(images)
    for image, rows in zip(images, batched):
        single = detector.detect(image)
        assert single.shape == rows.shape and single.shape[1] == 6 + len(detector.class_ids)
        np.testing.assert_array_equal(single[:, 5], rows[:, 5])
        # Batched CPU convolutions differ from single-image ones by float rounding only.
        np.testing.assert_allclose(single, rows, atol=1e-2)


def test_duplicate_class_rows_merge_into_one_person():
    from tracking.detect import merge_class_rows

    boxes = np.array([[0, 0, 10, 20], [5, 5, 15, 30], [0, 0, 10, 20]], np.float32)
    merged = merge_class_rows(boxes, np.array([0.3, 0.8, 0.6]), np.array([0, 0, 1]), [0, 1])
    np.testing.assert_allclose(
        merged, [[5, 5, 15, 30, 0.8, 0, 0.8, 0], [0, 0, 10, 20, 0.6, 1, 0.3, 0.6]], atol=1e-6
    )
    assert merge_class_rows(np.empty((0, 4)), [], [], [0, 1]).shape == (0, 8)


def test_reid_checkpoint_hash_is_part_of_the_tracking_key(sample_run, monkeypatch):
    from tracking.tests.test_track import FakeReID

    video, weights, output, _, detector = sample_run
    loaded = []
    monkeypatch.setattr(
        pipeline, "load_reid_model", lambda path, device: loaded.append(path) or FakeReID()
    )
    checkpoint = video.parent / "reid" / "osnet_x0_25_msmt17.pt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"first checkpoint")
    config = TrackerConfig(kind="deepocsort", min_hits=1)
    first = pipeline.run_pipeline(
        video, weights, output, tracker_config=config, reid_weights=checkpoint
    )
    assert first["provenance"]["reid_weights_sha256"] and len(loaded) == 1
    repeat = pipeline.run_pipeline(
        video, weights, output, tracker_config=config, reid_weights=checkpoint
    )
    assert repeat["reused_tracking"] and len(loaded) == 1
    checkpoint.write_bytes(b"retrained checkpoint")
    changed = pipeline.run_pipeline(
        video, weights, output, tracker_config=config, reid_weights=checkpoint
    )
    assert changed["reused_detection"] and not changed["reused_tracking"]
    assert len(loaded) == 2 and detector.starts == 1
    with pytest.raises(ValueError, match="name"):
        pipeline.run_pipeline(
            video, weights, output, tracker_config=config, reid_weights=weights
        )


@pytest.fixture
def panning_run(tmp_path, monkeypatch):
    """40 frames of a camera that starts to pan at frame 5, 14 px per frame, then a cut to
    another view. People stand all along the floor, and the detector finds everyone in view."""
    rng = np.random.default_rng(0)

    def hall(width):
        noise = cv2.GaussianBlur(rng.integers(0, 256, (180, width, 3), np.uint8), (0, 0), 2)
        return cv2.normalize(noise, None, 0, 255, cv2.NORM_MINMAX)

    wide, other = hall(900), hall(320) // 4 + 180
    lefts = [14 * max(0, k - 5) for k in range(40)]
    images = [wide[:, left : left + 320].copy() for left in lefts] + [other] * 10
    rows = []
    for left in [*lefts, *[0] * 10]:
        x = np.arange(20, 900, 60) - left
        x = x[(x > 0) & (x < 300)]
        n = len(x)
        rows.append(
            np.column_stack(
                (x, np.full(n, 60), x + 20, np.full(n, 130), np.full(n, 0.9), np.zeros(n),
                 np.full(n, 0.9), np.zeros(n))
            ).astype(np.float32)
        )

    class Detector(FakeDetector):
        def detect(self, image):
            self.index += 1
            return rows[self.index]

    video, weights = tmp_path / "pan.mp4", tmp_path / "weights.pt"
    write_video(video, images, [k / 30 for k in range(50)])
    weights.write_bytes(b"stub")
    monkeypatch.setattr(pipeline, "PersonDetector", Detector)

    def run(name="run", shots=0.2, **tracker):
        output = tmp_path / name
        result = pipeline.run_pipeline(
            video,
            weights,
            output,
            tracker_config=TrackerConfig(min_hits=1, **tracker),
            shot_config=ShotConfig(threshold=shots, min_shot_seconds=0.5),
            preview=False,
        )
        return output, result

    return run, rows


def test_pan_correction_keeps_ids_and_reports_the_detected_boxes(panning_run):
    run, rows = panning_run

    def ids_per_person(output):
        frames = json.loads((output / "tracks_raw.json").read_text())["frames"][:40]
        people = {}
        for k, frame in enumerate(frames):
            for box in frame["tracks"]:
                place = round(box["bbox_xyxy"][0] + 14 * max(0, k - 5))
                people.setdefault(place, set()).add(box["track_id"])
        return people

    plain, _ = run("plain")
    assert not list(plain.glob("*motion*"))
    assert any(len(ids) > 1 for ids in ids_per_person(plain).values())

    output, result = run("corrected", pan_correction=True)
    assert result["provenance"]["camera_motion_sha256"]
    people = ids_per_person(output)
    assert len(people) >= 12 and all(len(ids) == 1 for ids in people.values())
    raw = RawTracksArtifact.model_validate_json((output / "tracks_raw.json").read_text())
    for frame, detected in zip(raw.frames, rows, strict=True):
        assert frame.tracks
        # Somebody who just walked in is reported from their second frame on.
        assert {box.bbox_xyxy for box in frame.tracks} <= {
            tuple(row[:4]) for row in detected.tolist()
        }
    # The tracker and the chain of camera movement start again at the same frame.
    motion = CameraMotion.load(output / "camera_motion.json")
    cuts = json.loads((output / "track_stats.json").read_text())["shot_cuts"]
    assert [cut["frame_index"] for cut in cuts] == [40]
    assert [f.frame_index for f in motion.frames if f.reset] == [0, 40]
    ids = [{box.track_id for box in frame.tracks} for frame in raw.frames]
    assert not set.union(*ids[:40]) & set.union(*ids[40:])


def test_camera_motion_is_cached_by_what_it_depends_on(panning_run, monkeypatch):
    run, _ = panning_run
    measured = []
    measure = pipeline.compute_camera_motion
    monkeypatch.setattr(
        pipeline, "compute_camera_motion", lambda *args: measured.append(1) or measure(*args)
    )
    run()
    assert not measured
    run(pan_correction=True)
    assert len(measured) == 1
    _, result = run(pan_correction=True)
    assert result["reused_tracking"] and len(measured) == 1
    # A tracker setting tracks again with the same motion; other cuts need another chain.
    _, result = run(pan_correction=True, max_age=10)
    assert not result["reused_tracking"] and len(measured) == 1
    run(pan_correction=True, shots=0.9)
    assert len(measured) == 2
    monkeypatch.setattr(pipeline, "MOTION_VERSION", "klt-next")
    _, result = run(pan_correction=True, shots=0.9)
    assert not result["reused_tracking"] and len(measured) == 3


# --- With a solved court ---

COURT_SIZE = (128, 96)


def seen_from_above(length_ft=84.0, shift=0.0, size=COURT_SIZE) -> CourtSolution:
    """A court of one pixel per foot in the middle of the picture, or ``shift`` px to the right."""
    width, height = size
    G = np.array([[1, 0, width / 2 + shift], [0, 1, height / 2], [0, 0, 1]], float)
    camera = PlanarCamera(G, Distortion.centered(width, height)).to_dict()
    spec = court_spec("hs", length_ft)
    return CourtSolution(
        solver_version="court-solver-test",
        court={**spec.to_dict(), "length_source": "measured"},
        image_size=size,
        camera_model="planar",
        frame_params=(),
        line_style="any",
        keyframes=[{"timestamp_s": 0, "camera": camera, "alignment": 1}],
    )


def fake_register_video(video, detections, motion, solution, output, header, decode, config):
    """Stands in for registration.py: the clicked camera everywhere, but lost from frame 30 on."""
    assert CameraMotion.load(motion).frames
    frames = [json.loads(line) for line in detections.open()]
    times = [frame["timestamp_s"] for frame in frames]
    artifact = RegistrationArtifact(
        **header,
        court=solution.court,
        base_camera=solution.keyframes[0].camera,
        frame_params=(),
        gaps=[CourtGap(start_s=times[30], end_s=times[-1], reason="drifted")],
        frames=[
            RegisteredFrame(
                frame_index=frame["frame_index"],
                timestamp_s=frame["timestamp_s"],
                params=() if i < 30 else None,
            )
            for i, frame in enumerate(frames)
        ],
    )
    write_json(output, artifact.model_dump(mode="json"))
    return {"mapped_fraction": 30 / len(frames), "frames": len(frames), "gaps": 1}


class PlayerAndSpectator(FakeDetector):
    """The court ends at y = 73; feet at 70, and at 90."""

    def detect(self, image):
        self.index += 1
        x = 50 + self.index / 4
        return np.array(
            [[x, 30, x + 10, 70, 0.9, 0, 0.9, 0.2], [100, 50, 110, 90, 0.9, 0, 0.9, 0.2]],
            np.float32,
        )


@pytest.fixture
def court_run(tmp_path, monkeypatch):
    video, weights = tmp_path / "game.mp4", tmp_path / "weights.pt"
    times = [i / 30 for i in range(40)]
    write_video(video, [np.zeros((96, 128, 3), np.uint8)] * 40, times)
    weights.write_bytes(b"stub")
    FakeDetector.starts = 0
    monkeypatch.setattr(pipeline, "PersonDetector", PlayerAndSpectator)
    calls = {"motion": 0, "court": 0, "trajectories": 0}

    def counted(name, function):
        def call(*args):
            calls[name] += 1
            return function(*args)

        return call

    for name, target, function in (
        ("motion", "compute_camera_motion", pipeline.compute_camera_motion),
        ("court", "register_video", fake_register_video),
        ("trajectories", "compute_trajectories", pipeline.compute_trajectories),
    ):
        monkeypatch.setattr(pipeline, target, counted(name, function))

    def run(solution=None, preview=False, **settings):
        return pipeline.run_pipeline(
            video,
            weights,
            tmp_path / "run",
            tracker_config=TrackerConfig(min_hits=1),
            postprocess_config=NO_CLEANUP,
            preview=preview,
            court_solution=solution,
            **settings,
        )

    return run, tmp_path / "run", calls


def test_a_solved_court_drops_spectators_and_places_players(court_run):
    run, output, _ = court_run
    result = run(seen_from_above(), preview=True)
    raw = json.loads((output / "tracks_raw.json").read_text())["frames"]
    # Where the court is lost, from frame 30 on, everybody stays. The tracker reports somebody new
    # from their second frame on.
    assert [len(frame["tracks"]) for frame in raw] == [1] * 31 + [2] * 9
    assert json.loads((output / "track_stats.json").read_text())["outside_court_detections"] == 30

    positions = TrajectoriesArtifact.model_validate_json(
        (output / "trajectories.json").read_text()
    )
    [player] = positions.tracks
    assert player.x_ft[0] == pytest.approx(55 - 64, abs=0.5)
    feet = 70 - TrajectoryConfig().foot_height * 40  # above the bottom of a 40 px box
    assert player.y_ft[0] == pytest.approx(feet - 48, abs=0.5)
    assert result["court"]["length_ft"] == 84 and result["court"]["length_source"] == "measured"
    assert 0 < result["court"]["mapped_fraction"] < 1
    [gap] = result["court"]["gaps"]
    assert gap == {
        "start_s": pytest.approx(1.0, abs=1e-3),
        "end_s": pytest.approx(39 / 30, abs=1e-3),
        "reason": "drifted",
    }
    assert result["provenance"]["registration_version"]
    assert result["provenance"]["court_solution_sha256"]

    # The preview shows the lines while the court is mapped: here the left baseline.
    with av.open(str(output / "annotated.mp4")) as preview:
        pictures = [frame.to_ndarray(format="bgr24") for frame in preview.decode(video=0)]
    line = [int(picture[60, 20:25, 1:].max()) for picture in pictures]
    assert min(line[:30]) > 120 and max(line[30:]) < 40


def test_a_new_calibration_reuses_detections_and_motion(court_run):
    run, output, calls = court_run
    run()  # The first analysis of a game has no court.
    assert calls == {"motion": 0, "court": 0, "trajectories": 0}
    before = {path.name for path in output.iterdir()}
    run(seen_from_above())
    made = {path.name for path in output.iterdir()} - before
    assert {*pipeline.MOTION_FILES, *pipeline.COURT_FILES, *pipeline.TRAJECTORY_FILES} <= made
    assert calls == {"motion": 1, "court": 1, "trajectories": 1}
    again = run(seen_from_above())
    assert again["reused_tracking"] and again["reused_postprocess"]
    assert calls == {"motion": 1, "court": 1, "trajectories": 1}

    moved = run(seen_from_above(shift=2))
    assert moved["reused_detection"] and not moved["reused_tracking"]
    assert calls == {"motion": 1, "court": 2, "trajectories": 2}
    run(seen_from_above(length_ft=85.75))
    assert calls == {"motion": 1, "court": 3, "trajectories": 3}
    assert FakeDetector.starts == 1

    # Back without a court: the spectator is tracked again.
    result = run()
    assert "court" not in result and "trajectories" not in result
    raw = json.loads((output / "tracks_raw.json").read_text())["frames"]
    assert [len(frame["tracks"]) for frame in raw] == [2] * 40


@pytest.mark.parametrize("name", ["REGISTRATION_VERSION", "TRAJECTORY_VERSION"])
def test_a_new_version_of_a_court_stage_runs_it_again(court_run, monkeypatch, name):
    run, _, calls = court_run
    run(seen_from_above())
    monkeypatch.setattr(pipeline, name, "next")
    result = run(seen_from_above())
    mapped_again = name == "REGISTRATION_VERSION"
    assert calls == {"motion": 1, "court": 1 + mapped_again, "trajectories": 2}
    assert result["reused_detection"]


def test_a_court_that_cannot_be_used_is_refused(court_run):
    run, _, calls = court_run
    outline = CourtConfig(polygon=((0, 0), (1, 0), (1, 1), (0, 1)))
    with pytest.raises(ValueError, match="not both"):
        run(seen_from_above(), court_config=outline)
    with pytest.raises(ValueError, match="pictures"):
        run(seen_from_above(size=(1920, 1080)))
    assert calls["court"] == 0


def test_saved_detections_are_recognized(sample_run):
    video, weights, output, _, _ = sample_run
    settings = DetectorConfig(device="cpu"), DecodeConfig()
    assert not pipeline.detections_saved(video, weights, output, *settings)
    pipeline.run_pipeline(video, weights, output, settings[0], decode_config=settings[1])
    assert pipeline.detections_saved(video, weights, output, *settings)
    # The device is part of the key too.
    gpu = DetectorConfig(device="0")
    assert not pipeline.detections_saved(video, weights, output, gpu, settings[1])
    (output / "detections.jsonl").write_text("half of i")
    assert not pipeline.detections_saved(video, weights, output, *settings)


def test_the_command_line_takes_a_solution_or_clicks(tmp_path, monkeypatch):
    solution = seen_from_above()
    path = tmp_path / "court.json"
    path.write_text(solution.model_dump_json())
    assert pipeline.load_calibration(path, tmp_path / "unused.mp4") == solution

    write_video(tmp_path / "game.mp4", [np.zeros((96, 128, 3), np.uint8)] * 4, [0, 0.1, 0.2, 0.3])
    clicks = {
        "schema_version": "court-clicks-1",
        "level": "hs",
        "image_size": COURT_SIZE,
        "keyframes": [{"timestamp_s": 0.2, "landmarks": {"center": [64, 48]}}],
    }
    path.write_text(json.dumps(clicks))
    problem = CourtProblem(code="too_few_landmarks", detail="1 of 6")
    answers = [(solution, []), (None, [problem])]
    monkeypatch.setattr(court_solve, "solve_court", lambda *_: answers.pop(0))
    assert pipeline.load_calibration(path, tmp_path / "game.mp4") == solution
    with pytest.raises(SystemExit, match="too_few_landmarks"):
        pipeline.load_calibration(path, tmp_path / "game.mp4")
