import json
import zipfile
from itertools import pairwise

import av
import cv2
import numpy as np
import pytest
import yaml

from tracking.config import DecodeConfig
from tracking.decode import VideoReader
from tracking.footage import FootageError, load_footage
from tracking.labeling import (
    CLASS_NAMES,
    TeacherSettings,
    boxes_to_yolo_lines,
    clip,
    corrected_import,
    export_tracks,
    frame_stem,
    import_cvat_mot,
    import_cvat_yolo,
    main,
    max_sample_count,
    midpoints,
    open_film,
    parse_frame_stem,
    parse_yolo_text,
    plan_samples,
    read_mot,
    read_yolo_labels,
    sample,
    select,
    sha256_file,
    teacher,
    write_corrected_labels,
    write_corrected_tracks,
)
from tracking.tests.test_decode import TIMES, scene, write_turned
from tracking.tests.test_pipeline import write_video

GAP_TOLERANCE = 1e-6


def test_frame_names_follow_the_shared_convention():
    assert frame_stem("g001-b", 6152) == "g001-b_0006152"
    assert parse_frame_stem("g001-b_0006152") == ("g001-b", 6152)
    for bad in ("G001", "g001_b", "", "g 1"):
        with pytest.raises(ValueError):
            frame_stem(bad, 1)
    with pytest.raises(ValueError):
        parse_frame_stem("det-vs-gsw-0022400919_001103")  # six digits: public data only
    assert parse_frame_stem("det-vs-gsw-0022400919_001103", strict=False) == (
        "det-vs-gsw-0022400919",
        1103,
    )


def test_class_ids_are_frozen():
    assert CLASS_NAMES[:2] == ("player", "referee")


@pytest.mark.parametrize(("gap", "expected"), [(4.0, 26), (2.0, 52), (1.0, 104)])
def test_max_density_sampling_keeps_spacing(gap, expected):
    times = np.arange(3106) / 30 + 205.0  # g001-b: 103.5 s at 30 fps
    picks = plan_samples(times, gap)
    assert len(picks) == expected == max_sample_count(times, gap)
    assert np.diff(times[picks]).min() >= gap - GAP_TOLERANCE
    assert times[picks][0] < 205.0 + gap and times[picks][-1] > times[-1] - gap


def test_sampling_with_slack_prefers_novel_frames():
    times = np.arange(601) / 10  # 60 s at 10 fps
    signatures = np.zeros((len(times), 18, 32), np.float32)
    distinct = (times >= 14.0) & (times <= 14.5)
    signatures[distinct] = 100
    plain = times[plan_samples(times, 4.0, None, [(0, None, 5)])]
    diverse = times[plan_samples(times, 4.0, signatures, [(0, None, 5)])]
    assert len(plain) == len(diverse) == 5
    assert not np.any((plain >= 14.0) & (plain <= 14.5))
    assert np.any((diverse >= 14.0) & (diverse <= 14.5))
    for picked in (plain, diverse):
        assert np.diff(picked).min() >= 4.0 - GAP_TOLERANCE
        assert picked[-1] > 45  # spread over the range, not front-loaded


def test_quotas_respect_spacing_across_ranges():
    times = np.arange(1001) / 10  # 100 s
    picks = times[plan_samples(times, 4.0, None, [(0, 50, 3), (50, None, None)])]
    first = picks[picks < 50]
    assert len(first) == 3
    assert np.diff(picks).min() >= 4.0 - GAP_TOLERANCE
    assert len(picks) - 3 == max_sample_count(times[times >= max(50, first[-1] + 4)], 4.0)


def test_yolo_lines_round_trip_and_clip():
    boxes = np.array([[0, 10, 20, 110, 220], [1, -5, 900, 50, 1200], [0, 5, 5, 5, 9]], float)
    lines = boxes_to_yolo_lines(boxes, 1920, 1080)
    assert len(lines) == 2  # the zero-width box is dropped, the overflowing one clipped
    assert all(0 <= float(v) <= 1 for line in lines for v in line.split()[1:])


def test_yolo_label_file_round_trip(tmp_path):
    boxes = np.array([[0, 10.5, 20.25, 110, 220], [1, 300, 400, 340, 500]], float)
    path = tmp_path / "x.txt"
    path.write_text("\n".join(boxes_to_yolo_lines(boxes, 1920, 1080)) + "\n")
    assert np.allclose(read_yolo_labels(path, 1920, 1080), boxes, atol=0.01)
    path.write_text("0 0.5 0.5 0 0.1\n")
    with pytest.raises(ValueError, match="zero-area"):
        read_yolo_labels(path, 1920, 1080)


def _write_video(path, frames=120, fps=10):
    """Each frame's gray level encodes its index."""
    images = [np.full((48, 64, 3), 2 * index, np.uint8) for index in range(frames)]
    write_video(path, images, [index / fps for index in range(frames)])


def _footage(tmp_path, **groups):
    """A registry of its own: ``group=(video, start_s, end_s, use)``, dashes as underscores."""
    entries = {
        name.replace("_", "-"): {"video": "clip", "video_sha256": sha256_file(video),
                                 "start_s": start, "end_s": end, "use": use}
        for name, (video, start, end, use) in groups.items()
    }
    held_out = [name for name, entry in entries.items() if entry["use"] == "evaluation"]
    groups_file, quarantine_file = tmp_path / "groups.yaml", tmp_path / "quarantine.yaml"
    groups_file.write_text(yaml.safe_dump({"groups": entries}))
    quarantine_file.write_text(yaml.safe_dump({"groups": held_out}))
    return load_footage(groups_file, quarantine_file)


class FakeDetector:
    def __init__(self):
        self.names = {0: "player", 1: "referee"}
        self.nms = False
        self.settings = {"imgsz": 64, "conf": 0.25, "device": "cpu", "max_det": 100}

    def __call__(self, paths):
        return [
            np.array([[4, 4, 20, 40, 0.9, 0], [30, 5, 40, 30, 0.6, 1]], np.float32)
            for _ in paths
        ]


def test_sample_writes_convention_named_frames_and_packages(tmp_path):
    video = tmp_path / "clip.mp4"
    _write_video(video)
    footage = _footage(tmp_path, t001_a=(video, 0.0, None, "training"))
    out = tmp_path / "batch"
    batch = sample(video, "t001-a", out, detector=FakeDetector(), footage=footage)
    assert batch["quarantined"] is False
    frames = batch["frames"]
    assert len(frames) == 3 == batch["selection"]["max_frames_at_gap_s"]["4"]
    assert batch["selection"]["max_frames_at_gap_s"]["1"] == 12
    assert np.diff([f["timestamp_s"] for f in frames]).min() >= 4.0 - GAP_TOLERANCE
    for frame in frames:
        stem = frame_stem("t001-a", frame["frame_index"])
        assert frame["image"] == f"{stem}.jpg"
        image = cv2.imread(str(out / "images" / frame["image"]))
        assert abs(image.mean() - 2 * frame["frame_index"]) < 4  # right decoded frame
        labels = (out / "labels" / f"{stem}.txt").read_text().splitlines()
        assert [line.split()[0] for line in labels] == ["0", "1"]
    data = yaml.safe_load((out / "data.yaml").read_text())
    assert data["names"] == ["player", "referee"] and data["nc"] == 2
    with zipfile.ZipFile(out / "cvat_yolo11_annotations.zip") as archive:
        names = set(archive.namelist())
        assert {"obj.names", "obj.data", "train.txt"} <= names
        assert archive.read("obj.names").decode().split() == ["player", "referee"]
        assert {f"obj_train_data/{f['image'][:-4]}.txt" for f in frames} <= names
    with zipfile.ZipFile(out / "cvat_images.zip") as archive:
        assert sorted(archive.namelist()) == sorted(f["image"] for f in frames)
    assert json.loads((out / "batch.json").read_text())["prelabel"]["status"] == "prelabel"
    with pytest.raises(FileExistsError):
        sample(video, "t001-a", out, detector=FakeDetector(), footage=footage)


def test_sample_stays_inside_the_registered_footage(tmp_path):
    video = tmp_path / "clip.mp4"
    _write_video(video)
    footage = _footage(tmp_path, t001_a=(video, 0.0, 5.0, "training"),
                       t001_b=(video, 6.0, None, "evaluation"))
    batch = sample(video, "t001-a", tmp_path / "a", min_gap_s=1.0, footage=footage)
    assert len(batch["frames"]) == 5 and batch["frames"][-1]["frame_index"] < 50
    batch = sample(video, "t001-b", tmp_path / "b", footage=footage)
    assert batch["quarantined"] is True
    assert min(f["frame_index"] for f in batch["frames"]) >= 60
    with pytest.raises(FootageError, match="isn't all in t001-a"):
        sample(video, "t001-a", tmp_path / "c", end_s=6.5, footage=footage)
    with pytest.raises(FootageError, match="isn't all in t001-a"):
        sample(video, "t001-a", tmp_path / "c", quotas=[(0, 2, 1), (4, 7, 1)], footage=footage)
    with pytest.raises(FootageError, match="not registered"):
        sample(video, "t009-z", tmp_path / "c", footage=footage)
    assert not (tmp_path / "c").exists()


@pytest.mark.parametrize("angle", [0, 90, 180, 270])
def test_sampled_frames_have_the_numbers_times_and_pictures_of_video_reader(tmp_path, angle):
    # A phone's film: stored turned, uneven times, and the picture starts after the sound.
    times = [time + 0.5 for time in TIMES]
    video = write_turned(tmp_path / "phone.mp4", [scene(i) for i in range(8)], times, angle)
    footage = _footage(tmp_path, t001_a=(video, 0.0, None, "training"))
    batch = sample(video, "t001-a", tmp_path / "a", min_gap_s=0.1, footage=footage)
    with VideoReader(video, DecodeConfig()) as reader:
        expected = {frame.index: frame for frame in reader}
    assert len(batch["frames"]) >= 2
    for frame in batch["frames"]:
        original = expected[frame["frame_index"]]
        assert frame["timestamp_s"] == pytest.approx(original.timestamp_s, abs=1e-6)
        image = cv2.imread(str(tmp_path / "a" / "images" / frame["image"]))
        assert image.shape == original.image.shape
        assert np.abs(image.astype(int) - original.image).mean() < 3  # JPEG
    height, width = original.image.shape[:2]
    assert (batch["video"]["width"], batch["video"]["height"]) == (width, height)


# ------------------------------------------------------------------ teacher, select, midpoints


class FakeTeacher:
    """One player, one referee and a ball. A brighter frame has more doubtful people in it."""

    def __call__(self, image):
        doubtful = int(image.mean()) // 40
        boxes = [[4, 4, 12, 40], [20, 4, 28, 40],
                 *([32 + 8 * k, 4, 38 + 8 * k, 40] for k in range(doubtful))]
        person = np.array([[*box, 0.9, 1, 0.9] for box in boxes], float)
        v1 = np.array([[*box, 0.9, 1 if k == 1 else 0] for k, box in enumerate(boxes)], float)
        v1[2:, 4] = 0.05
        person[2:, 4] = 0.3  # low_score
        return person, np.array([[50, 42, 53, 45, 0.6, 1, 0.6]], float), v1


@pytest.fixture
def film(tmp_path):
    """A film, its registry, and a batch of three frames from its training group."""
    video = tmp_path / "clip.mp4"
    _write_video(video)
    footage = _footage(tmp_path, t001_a=(video, 0.0, 10.0, "training"),
                       t001_b=(video, 10.0, None, "evaluation"))
    sample(video, "t001-a", tmp_path / "batch", footage=footage)
    weights = tmp_path / "weights.pt"
    weights.write_bytes(b"")
    settings = TeacherSettings(person_weights=weights, role_weights=weights)
    return video, footage, tmp_path / "batch", settings


@pytest.mark.parametrize("classes", [("player", "referee"), ("player", "referee", "basketball")])
def test_teacher_writes_a_new_batch_with_or_without_the_ball(tmp_path, film, classes):
    _, _, batch, settings = film
    result = teacher(batch, tmp_path / "taught", settings, models=FakeTeacher(), classes=classes)
    assert yaml.safe_load((tmp_path / "taught" / "data.yaml").read_text())["names"] == [*classes]
    for frame in result["frames"]:
        text = (tmp_path / "taught" / "labels" / f"{frame['image'][:-4]}.txt").read_text()
        assert {CLASS_NAMES[int(line[0])] for line in text.splitlines()} == set(classes)
    assert ("basketball" in result["prelabel"]["boxes"]) == ("basketball" in classes)
    assert result["prelabel"]["status"] == "pseudo-label"
    with pytest.raises(ValueError, match="Classes must be"):
        teacher(batch, tmp_path / "x", settings, models=FakeTeacher(), classes=("basketball",))


def test_select_takes_the_most_doubtful_frames(tmp_path, film):
    _, _, batch, settings = film
    taught = tmp_path / "taught"
    source = teacher(batch, taught, settings, models=FakeTeacher())
    out = tmp_path / "top"
    result = select(taught, out, 2)
    wanted = [f["image"] for f in source["frames"]][-2:]  # the brightest
    assert [f["image"] for f in result["frames"]] == wanted
    assert sorted(p.name for p in (out / "images").iterdir()) == wanted
    assert sorted(p.stem for p in (out / "labels").iterdir()) == [name[:-4] for name in wanted]
    lines = (out / "prelabels.jsonl").read_text().splitlines()
    assert sorted(json.loads(line)["image"] for line in lines) == wanted
    review = (out / "review.csv").read_text().splitlines()
    assert review == (taught / "review.csv").read_text().splitlines()[:3]
    assert yaml.safe_load((out / "data.yaml").read_text())["nc"] == 3
    assert result["prelabel"]["status"] == "pseudo-label"  # still not corrected
    with pytest.raises(ValueError, match="top must be"):
        select(taught, tmp_path / "more", 4)


def test_select_refuses_a_held_out_group(tmp_path):
    (tmp_path / "batch.json").write_text(json.dumps({"group_id": "g001-b"}))
    with pytest.raises(ValueError, match="held out"):
        select(tmp_path, tmp_path / "top", 1)


def test_midpoints_are_new_frames_of_the_same_training_group(tmp_path, film):
    video, footage, batch, _ = film
    old = [f["frame_index"] for f in json.loads((batch / "batch.json").read_text())["frames"]]
    result = midpoints(batch, tmp_path / "mid", footage=footage)
    new = [f["frame_index"] for f in result["frames"]]
    assert new == [(a + b) // 2 for a, b in pairwise(old)]
    for frame in result["frames"]:
        image = cv2.imread(str(tmp_path / "mid" / "images" / frame["image"]))
        assert abs(image.mean() - 2 * frame["frame_index"]) < 4
    sample(video, "t001-b", tmp_path / "held", min_gap_s=0.5, footage=footage)
    with pytest.raises(ValueError, match="held out"):
        midpoints(tmp_path / "held", tmp_path / "mid2", footage=footage)
    # The same frames under a training group's name are still held-out film.
    path = tmp_path / "held" / "batch.json"
    path.write_text(path.read_text().replace("t001-b", "t001-a"))
    with pytest.raises(FootageError, match="t001-b"):
        midpoints(tmp_path / "held", tmp_path / "mid2", footage=footage)


# ------------------------------------------------------------------ clip


def _busy_film(path, options=None):
    """Noise that moves, so that the encoder uses B-frames and no two pictures are alike."""
    noise = np.random.default_rng(0).integers(0, 255, (64, 400, 3), np.uint8)
    noise = cv2.GaussianBlur(noise, (0, 0), 3)
    images = [noise[:, 2 * i : 2 * i + 96] for i in range(150)]
    options = options or {"g": "30", "bf": "3", "sc_threshold": "0"}
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=30, options=options)
        stream.width, stream.height, stream.pix_fmt = 96, 64, "yuv420p"
        for image in images:
            frame = av.VideoFrame.from_ndarray(image.copy(), format="bgr24")
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    return path


@pytest.mark.parametrize("options", [
    {"g": "30", "bf": "3", "sc_threshold": "0"},
    {"g": "30", "bf": "3", "sc_threshold": "0", "x264-params": "open-gop=1"},
    {"g": "30", "bf": "0"},
])
def test_clip_shows_exactly_the_films_pictures(tmp_path, options):
    video = _busy_film(tmp_path / "film.mp4", options=options)
    footage = _footage(tmp_path, t001_a=(video, 0.0, None, "training"))
    out = tmp_path / "cut" / "clip.mp4"
    result = clip(video, "t001-a", 2.4, 3.5, out, footage)
    with VideoReader(video, DecodeConfig()) as reader:
        film = list(reader)
    with VideoReader(out, DecodeConfig()) as reader:
        frames = list(reader)
        assert reader.metadata.fps == 30
    first = round(result["film_start_s"] * 30)
    assert 0 < first <= 72 and 105 <= first + len(frames) <= 110
    assert frames[0].timestamp_s == 0
    for frame, original in zip(frames, film[first:]):
        assert np.array_equal(frame.image, original.image)
        assert frame.timestamp_s == pytest.approx(original.timestamp_s - first / 30, abs=1e-4)
    # The printed line registers the clip, so that its frames count as the film's.
    [entry] = yaml.safe_load(result["same_footage"])
    assert entry["video_sha256"] == sha256_file(out) and entry["of"] == sha256_file(video)
    data = yaml.safe_load((tmp_path / "groups.yaml").read_text()) | {"same_footage": [entry]}
    (tmp_path / "groups.yaml").write_text(yaml.safe_dump(data))
    known = load_footage(tmp_path / "groups.yaml", tmp_path / "quarantine.yaml")
    batch = sample(out, "t001-a", tmp_path / "batch", min_gap_s=0.5, footage=known)
    assert len(batch["frames"]) >= 2
    with pytest.raises(FileExistsError):
        clip(video, "t001-a", 2.4, 3.5, out, footage)


def test_clip_keeps_a_phones_rotation(tmp_path):
    times = [i / 30 for i in range(8)]
    video = write_turned(tmp_path / "phone.mp4", [scene(i) for i in range(8)], times, 90)
    footage = _footage(tmp_path, t001_a=(video, 0.0, None, "training"))
    clip(video, "t001-a", 0.0, 0.2, tmp_path / "clip.mp4", footage)
    with VideoReader(tmp_path / "clip.mp4", DecodeConfig()) as reader:
        assert np.abs(next(iter(reader)).image.astype(int) - scene(0)).mean() < 5


def test_clip_refuses_a_start_whose_keyframe_is_in_another_group(tmp_path):
    video = _busy_film(tmp_path / "film.mp4")
    footage = _footage(tmp_path, t001_a=(video, 0.0, 2.5, "training"),
                       t001_b=(video, 2.5, None, "evaluation"))
    with pytest.raises(FootageError, match="t001-a"):
        clip(video, "t001-b", 2.6, 3.5, tmp_path / "clip.mp4", footage)
    assert not (tmp_path / "clip.mp4").exists()


def test_open_film_gives_what_video_reader_gives(tmp_path):
    video = _busy_film(tmp_path / "film.mp4")
    with VideoReader(video, DecodeConfig()) as plain, open_film(video) as fast:
        for a, b in zip(plain, fast, strict=True):
            assert (a.index, a.timestamp_s) == (b.index, b.timestamp_s)
            assert np.array_equal(a.image, b.image)


# ------------------------------------------------------------------ tracks


def _tracks_artifact():
    def track(track_id, x, role=None, observed=True):
        payload = {"track_id": track_id, "bbox_xyxy": [x, 10.0, x + 20.0, 60.0],
                   "confidence": 0.9, "class_id": 0, "observed": observed}
        if role:
            payload["role"] = role
        return payload

    frames = [
        {"frame_index": i, "timestamp_s": i / 30,
         "tracks": [track(0, 10.0 + i, "player"), track(1, 200.0, "referee"),
                    track(2, 400.0 - i)]}
        for i in range(3)
    ]
    return {"schema_version": "1.1", "video": {"width": 640, "height": 360, "fps": 30.0},
            "provenance": {}, "frames": frames}


def test_export_tracks_writes_every_role(tmp_path):
    tracks = tmp_path / "tracks.json"
    artifact = _tracks_artifact()
    artifact["provenance"]["video_sha256"] = "ab" * 32
    tracks.write_text(json.dumps(artifact))
    seed = export_tracks(tracks, tmp_path / "seed", "t001-a")
    rows = read_mot(tmp_path / "seed" / "gt" / "gt.txt")
    assert seed["rows"] == len(rows) == 9
    assert seed["roles"] == {"player": 3, "referee": 3, "unknown": 3}
    assert seed["video_sha256"] == "ab" * 32
    assert set(rows[:, 0]) == {1, 2, 3}  # 1-based frames
    # track_id + 1 -> class: the referee is 2; player and unknown are 1
    assert {(row[1], row[7]) for row in rows} == {(1, 1), (2, 2), (3, 1)}
    first = rows[(rows[:, 0] == 1) & (rows[:, 1] == 1)][0]
    assert first.tolist() == [1, 1, 10, 10, 20, 50, 1, 1, 1]
    with zipfile.ZipFile(tmp_path / "seed" / "cvat_mot11.zip") as archive:
        assert set(archive.namelist()) == {"gt/gt.txt", "gt/labels.txt"}
        assert archive.read("gt/labels.txt").decode().split() == ["player", "referee"]


def test_export_tracks_refuses_another_video(tmp_path):
    video = tmp_path / "clip.mp4"
    _write_video(video, frames=3)
    artifact = _tracks_artifact()
    artifact["video"].update(width=64, height=48)
    tracks = tmp_path / "tracks.json"
    tracks.write_text(json.dumps(artifact))
    seed = export_tracks(tracks, tmp_path / "a", "t001-a", video)
    assert seed["video_sha256"] == sha256_file(video)
    artifact["provenance"]["video_sha256"] = "ab" * 32
    tracks.write_text(json.dumps(artifact))
    with pytest.raises(ValueError, match="was not made from"):
        export_tracks(tracks, tmp_path / "b", "t001-a", video)


@pytest.fixture
def seed(tmp_path):
    artifact = _tracks_artifact()
    artifact["provenance"]["video_sha256"] = "ab" * 32
    (tmp_path / "tracks.json").write_text(json.dumps(artifact))
    export_tracks(tmp_path / "tracks.json", tmp_path / "seed", "t001-a")
    return tmp_path / "seed"


def _cvat_mot(path, rows, labels="ball\nreferee\nplayer\n"):
    """A CVAT export: classes in the order of its own labels, ids counted anew, long numbers."""
    classes = {1: 3, 2: 2}
    ids = {3: 1, 2: 2, 1: 3}
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("gt/labels.txt", labels)
        archive.writestr("gt/gt.txt", "".join(
            f"{int(f)},{ids.get(i, int(i))},{x},{y},{w + 4e-15},{h},1,{classes[k]},1.0\n"
            for f, i, x, y, w, h, _, k, _ in rows
        ) + "1,99,5,5,4,4,1,1,1\n")
    return path


def test_import_cvat_mot_keeps_players_and_referees(tmp_path, seed):
    rows = read_mot(seed / "gt" / "gt.txt")
    export = _cvat_mot(tmp_path / "export.zip", rows[1:])  # the person deleted a box
    out = seed / "corrected" / "gt.txt"
    with pytest.raises(ValueError, match="ball"):
        import_cvat_mot(export, out, "t001-a", seed)
    record = import_cvat_mot(export, out, "t001-a", seed, ["ball"])
    assert corrected_import(out) == record
    assert record["boxes"] == {"player": 5, "referee": 3} and record["boxes_dropped"] == 1
    assert record["frame_range"] == [0, 2] and record["video_sha256"] == "ab" * 32
    imported = read_mot(out)
    assert sorted(imported[:, [0, 2, 3, 4, 5, 7]].tolist()) == sorted(
        rows[1:][:, [0, 2, 3, 4, 5, 7]].tolist())
    with pytest.raises(ValueError, match="is of group"):
        import_cvat_mot(export, out, "t009-z", seed, ["ball"])


def test_import_refuses_tracks_nobody_corrected(tmp_path, seed):
    rows = read_mot(seed / "gt" / "gt.txt")
    out = seed / "corrected" / "gt.txt"
    export = _cvat_mot(tmp_path / "export.zip", rows)
    with pytest.raises(ValueError, match="nobody corrected"):
        import_cvat_mot(export, out, "t001-a", seed, ["ball"])
    assert not out.exists()
    rows[(rows[:, 1] == 3) & (rows[:, 0] == 3), 1] = 7  # one identity split is a correction
    export = _cvat_mot(tmp_path / "export.zip", rows)
    assert import_cvat_mot(export, out, "t001-a", seed, ["ball"])["ids"] == 4


# ------------------------------------------------------------------ frame labels


@pytest.fixture
def batch(tmp_path):
    """Two frames, one of them with nobody in it."""
    directory = tmp_path / "batch"
    (directory / "images").mkdir(parents=True)
    (directory / "labels").mkdir()
    (directory / "batch.json").write_text(json.dumps({"group_id": "t001-a"}))
    for stem, text in (("t001-a_0000010", "1 0.5 0.5 0.1 0.2\n0 0.2 0.2 0.1 0.1\n"),
                       ("t001-a_0000050", "")):
        (directory / "images" / f"{stem}.jpg").write_bytes(b"")
        (directory / "labels" / f"{stem}.txt").write_text(text)
    return directory


def _cvat_yolo(path, first, second=""):
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("obj.names", "referee\nplayer\ncoach\n")
        archive.writestr("obj.data", "classes = 3\n")
        archive.writestr("obj_train_data/t001-a_0000010.txt", first)
        archive.writestr("obj_train_data/t001-a_0000050.txt", second)
    return path


def test_import_cvat_yolo_remaps_classes_by_name(tmp_path, batch):
    export = _cvat_yolo(tmp_path / "export.zip",
                        "0 0.5 0.5 0.1 0.2\n1 0.3 0.2 0.1 0.1\n2 0.8 0.8 0.1 0.1\n")
    out = batch / "corrected"
    with pytest.raises(ValueError, match="coach"):
        import_cvat_yolo(export, out, "t001-a", batch)
    record = import_cvat_yolo(export, out, "t001-a", batch, ["coach"])
    assert record["boxes"] == {"referee": 1, "player": 1} and record["boxes_dropped"] == 1
    assert record["export_names"] == ["referee", "player"]
    assert corrected_import(out / "labels") == record
    lines = (out / "labels" / "t001-a_0000010.txt").read_text().splitlines()
    assert [line.split()[0] for line in lines] == ["1", "0"]
    assert (out / "labels" / "t001-a_0000050.txt").read_text() == ""
    with pytest.raises(ValueError, match="is of group"):
        import_cvat_yolo(export, out, "t009-z", batch, ["coach"])
    (batch / "images" / "t001-a_0000090.jpg").write_bytes(b"")
    with pytest.raises(ValueError, match="Images without labels"):
        import_cvat_yolo(export, out, "t001-a", batch, ["coach"])


def test_import_refuses_labels_nobody_corrected(tmp_path, batch):
    same = "1 0.200002 0.2 0.1 0.1\n0 0.5 0.499998 0.1 0.2\n"  # other order, CVAT's rounding
    out = batch / "corrected"
    with pytest.raises(ValueError, match="nobody corrected"):
        import_cvat_yolo(_cvat_yolo(tmp_path / "a.zip", same), out, "t001-a", batch, ["coach"])
    assert not out.exists()
    # A box on the empty frame, or a changed class, is a correction.
    export = _cvat_yolo(tmp_path / "b.zip", same, "1 0.5 0.5 0.1 0.1\n")
    assert import_cvat_yolo(export, out, "t001-a", batch, ["coach"])["label_files"] == 2
    export = _cvat_yolo(tmp_path / "c.zip", same.replace("1 0.200002", "0 0.200002"))
    assert import_cvat_yolo(export, out, "t001-a", batch, ["coach"])["boxes"] == {"referee": 2}


def _check_reviewed_is_kept(record_file, run):
    run()
    run()  # a second import replaces the first one
    record_file.write_text(json.dumps(json.loads(record_file.read_text()) | {"kind": "review"}))
    before = {p: p.read_bytes() for p in record_file.parent.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="review page"):
        run()
    assert before == {p: p.read_bytes() for p in record_file.parent.rglob("*") if p.is_file()}


def test_import_never_replaces_frames_finished_on_the_review_page(tmp_path, batch):
    export = _cvat_yolo(tmp_path / "a.zip", "1 0.5 0.5 0.1 0.1\n")
    out = batch / "corrected"
    _check_reviewed_is_kept(
        out / "import.json", lambda: import_cvat_yolo(export, out, "t001-a", batch, ["coach"]))


def test_import_never_replaces_tracks_finished_on_the_review_page(tmp_path, seed):
    export = _cvat_mot(tmp_path / "a.zip", [(1, 1, 5, 5, 20, 40, 1, 1, 1)])
    out = tmp_path / "corrected" / "gt.txt"
    _check_reviewed_is_kept(
        out.with_name("import.json"),
        lambda: import_cvat_mot(export, out, "t001-a", seed, ["ball"]))


@pytest.mark.parametrize("arguments", [
    ["--format", "yolo", "--group", "t001-a"],
    ["--format", "mot", "--group", "t001-a"],
    ["--format", "yolo", "--batch", "B"],
])
def test_import_needs_the_group_and_what_was_corrected(arguments):
    with pytest.raises(SystemExit):
        main(["import-cvat", "--zip", "export.zip", "--out", "out", *arguments])


# ------------------------------------------------------------------ corrected labels

PLAYER = [0, 0.5, 0.5, 0.1, 0.2]


def _write_labels(out, rows, **changes):
    arguments = {"kind": "review", "names": ["player", "referee"], "group_id": "t001-a",
                 "source": {"minutes": 3}}
    return write_corrected_labels(out, rows, **arguments | changes)


def test_corrected_labels_count_until_a_file_changes(tmp_path):
    rows = {"t001-a_0000001": np.array([PLAYER, [1, 0.25, 0.5, 0.1, 0.2]]),
            "t001-a_0000002": np.zeros((0, 5))}
    record = _write_labels(tmp_path / "out", rows)
    labels = tmp_path / "out" / "labels"
    assert corrected_import(labels) == record
    assert record["boxes"] == {"player": 1, "referee": 1} and record["minutes"] == 3
    written = parse_yolo_text((labels / "t001-a_0000001.txt").read_text())
    assert np.allclose(written, rows["t001-a_0000001"], atol=1e-6)

    empty = labels / "t001-a_0000002.txt"
    empty.write_text("0 0.5 0.5 0.1 0.1\n")
    assert corrected_import(labels) is None
    empty.write_text("")
    assert corrected_import(labels) == record
    empty.rename(labels / "t001-a_0000003.txt")  # another frame's label
    assert corrected_import(labels) is None

    # Writing again replaces the lot.
    record = _write_labels(tmp_path / "out", {"t001-a_0000001": [PLAYER]})
    assert corrected_import(labels) == record
    assert [path.name for path in labels.iterdir()] == ["t001-a_0000001.txt"]


@pytest.mark.parametrize("change", [{"status": "prelabel"}, {"kind": "teacher"}])
def test_only_a_correction_by_a_known_tool_counts(tmp_path, change):
    record = _write_labels(tmp_path, {"t001-a_0000001": [PLAYER]})
    (tmp_path / "import.json").write_text(json.dumps(record | change))
    assert corrected_import(tmp_path / "labels") is None
    (tmp_path / "import.json").unlink()
    assert corrected_import(tmp_path / "labels") is None


@pytest.mark.parametrize(("rows", "changes", "message"), [
    ({"t001-a_0000001": [PLAYER]}, {"kind": "teacher"}, "kind"),
    ({"t001-b_0000001": [PLAYER]}, {}, "not in group"),
    ({"t001-a_0000001": [[2, 0.5, 0.5, 0.1, 0.2]]}, {}, "class 2"),
    ({"t001-a_0000001": [[0, 1.5, 0.5, 0.1, 0.2]]}, {}, "coordinates"),
    ({}, {}, "no label files"),
])
def test_bad_corrected_labels_are_refused_and_the_old_ones_stay(tmp_path, rows, changes, message):
    record = _write_labels(tmp_path, {"t001-a_0000001": [PLAYER]})
    with pytest.raises(ValueError, match=message):
        _write_labels(tmp_path, rows, **changes)
    assert corrected_import(tmp_path / "labels") == record


def test_the_models_own_labels_are_never_overwritten(tmp_path, batch, seed):
    with pytest.raises(ValueError, match="corrected"):
        _write_labels(batch, {"t001-a_0000010": [PLAYER]})
    with pytest.raises(ValueError, match="corrected"):
        _write_tracks(seed / "gt" / "gt.txt", [(1, 1, 5, 5, 10, 20, 1, 1, 1)])


def _write_tracks(gt, rows):
    return write_corrected_tracks(gt, rows, kind="review", group_id="t001-a",
                                  video_sha256="ab" * 32, frame_range=(0, 9), source={"by": "me"})


def test_corrected_tracks_count_until_the_file_changes(tmp_path):
    gt = tmp_path / "gt.txt"
    record = _write_tracks(gt, [(1, 1, 5, 5, 10, 20, 1, 1, 1), (10, 2, 5, 5, 10, 20, 1, 2, 1)])
    assert corrected_import(gt) == record
    assert record["boxes"] == {"player": 1, "referee": 1} and record["ids"] == 2
    assert record["frame_range"] == [0, 9] and record["by"] == "me"
    assert (tmp_path / "labels.txt").read_text().split() == ["player", "referee"]
    gt.write_text(gt.read_text().replace("10,2,", "9,2,"))
    assert corrected_import(gt) is None
    assert corrected_import(tmp_path / "missing" / "gt.txt") is None


@pytest.mark.parametrize(("row", "message"), [
    ((11, 1, 5, 5, 10, 20, 1, 1, 1), "range"),
    ((1, 1, 5, 5, 10, 20, 1, 3, 1), "classes"),
    ((1, 1, 5, 5, 0, 20, 1, 1, 1), "positive"),
])
def test_bad_corrected_tracks_are_refused(tmp_path, row, message):
    with pytest.raises(ValueError, match=message):
        _write_tracks(tmp_path / "gt.txt", [row])
    assert not (tmp_path / "gt.txt").exists()
