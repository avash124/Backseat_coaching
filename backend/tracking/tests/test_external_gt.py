"""external_gt.py on generated films: a grey panorama in which every person is a bright block."""

import json
from concurrent.futures import ThreadPoolExecutor
from types import MappingProxyType

import av
import numpy as np
import pytest
import yaml

from tracking import external_gt, pipeline
from tracking.decode import DecodeConfig, VideoReader
from tracking.external_gt import PANS
from tracking.labeling import load_quarantine, sha256_file

FPS, FRAMES, WIDTH, HEIGHT = 30, 90, 512, 64
PEOPLE = 3


def person_box(person, n):
    """(x, y, w, h) in frame ``n``: everybody runs to the right, 120 px/s, 40 px apart."""
    return 40 + 40 * person + 4 * n, 16, 16, 32


def write_film(path):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=FPS)
        stream.width, stream.height, stream.pix_fmt = WIDTH, HEIGHT, "yuv420p"
        # Several key frames, and pictures stored out of order: cutting has to cope with both.
        stream.options = {"g": "20", "bf": "2"}
        for n in range(FRAMES):
            image = np.full((HEIGHT, WIDTH, 3), 40, np.uint8)
            for person in range(PEOPLE):
                x, y, w, h = person_box(person, n)
                image[y : y + h, x : x + w] = 120 + 40 * person
            container.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="bgr24")))
        container.mux(stream.encode())


@pytest.fixture
def evalset(tmp_path):
    """``ext-demo``: two films with labels, written the way ``prepare-*`` writes them."""
    sequences = []
    for name in ("one", "two"):
        folder = tmp_path / "source" / name
        folder.mkdir(parents=True)
        video = folder / "film.mp4"
        write_film(video)
        rows = [
            (n + 1, person + 1, *person_box(person, n), 1, 1, 1)
            for n in range(FRAMES)
            for person in range(PEOPLE)
        ]
        source = folder / "source.txt"
        source.write_text("labels")
        external_gt.write_external_gt(
            rows, folder, sequence=name, source="demo", input_path=source, info={}, video=video
        )
        gt = folder / "gt" / "gt.txt"
        sequences.append({
            "name": name, "group": "ext-demo", "video": str(video), "gt": str(gt),
            "video_sha256": sha256_file(video), "gt_sha256": sha256_file(gt),
        })
    evalsets = tmp_path / "evalsets"
    evalsets.mkdir()
    (evalsets / "ext-demo.yaml").write_text(yaml.safe_dump({
        "name": "ext-demo", "kind": "tracking", "labels_status": "external",
        "groups": ["ext-demo"], "sequences": sequences,
    }))
    return evalsets


class FakeDetector:
    """Replaces YOLO: finds the bright blocks of the film in the picture it is given."""

    player_id = 0
    class_ids = (0, 1)
    class_names = MappingProxyType({0: "player", 1: "referee"})
    starts = 0

    def __init__(self, *_):
        FakeDetector.starts += 1

    def detect_batch(self, images):
        return [self.detect(image) for image in images]

    def detect(self, image):
        row = image[32, :, 0] > 80
        edges = np.flatnonzero(np.diff(np.concatenate([[False], row, [False]]).astype(int)))
        boxes = [[a, 16, b, 48, 0.9, 0, 0.9, 0.1] for a, b in edges.reshape(-1, 2)]
        return np.array(boxes, np.float32).reshape(-1, 8)


@pytest.fixture
def fake_detector(monkeypatch):
    FakeDetector.starts = 0
    monkeypatch.setattr(pipeline, "PersonDetector", FakeDetector)
    # One process: a worker of its own wouldn't see what the tests replace.
    monkeypatch.setattr(external_gt, "ProcessPoolExecutor", ThreadPoolExecutor)
    return FakeDetector


@pytest.fixture
def weights(tmp_path):
    path = tmp_path / "weights.pt"
    path.write_bytes(b"stub")
    return path


# ------------------------------------------------------------------------------ converters


def test_teamtrack_csv_becomes_mot_rows():
    text = "\n".join([
        "TeamID,0,0,0,0,1,1,1,1,BALL,BALL,BALL,BALL",
        "PlayerID,3,3,3,3,7,7,7,7,BALL,BALL,BALL,BALL",
        "Attributes," + ",".join(["bb_height,bb_left,bb_top,bb_width"] * 3),
        "frame" + "," * 12,
        "1.0,30,10,20,15,31,11,21,16,5,5,5,5",
        "2.0,30,12,20,15,,,,,5,5,5,5",
    ])
    rows, info = external_gt.parse_teamtrack_csv(text)
    assert rows == [
        (1, 1, 10, 20, 15, 30, 1, 1, 1), (1, 2, 11, 21, 16, 31, 1, 1, 1),
        (2, 1, 12, 20, 15, 30, 1, 1, 1),
    ]
    assert info["skipped"] == {"unlabeled": 1}
    with pytest.raises(ValueError, match="header"):
        external_gt.parse_teamtrack_csv("frame,1\n1,2\n")


def test_trackid3x3_rows_are_scaled_and_repaired():
    text = "1,1,10,20,30,40,-1,-1\n1,1,11,20,30,40\n2,0,10,20,30,40\n2,2,10,20,0,40\n"
    rows, info = external_gt.parse_trackid3x3_mot(text, scale=0.5)
    assert rows == [(1, 1, 5, 10, 15, 20, 1, 1, 1)]
    assert info["skipped"] == {"duplicate_frame_id": 1, "nonpositive_id": 1, "invalid_box": 1}


def test_external_labels_name_only_the_class_they_hold(evalset):
    # labeling.MOT_LABELS has the referee as well; these sets never label one.
    labels = evalset.parent / "source" / "one" / "gt" / "labels.txt"
    assert labels.read_text() == "player\n"


def test_public_sets_are_held_out():
    quarantine = load_quarantine(external_gt.QUARANTINE_FILE)
    manifests = sorted(external_gt.EVALSETS_DIR.glob("ext-*.yaml"))
    assert len(manifests) == 3
    for manifest in manifests:
        loaded = external_gt.load_tracking_evalset(manifest.stem)
        assert set(loaded.groups) <= quarantine
        assert len(external_gt.policy_reasons(loaded, quarantine)) == 1


# ------------------------------------------------------------------------------ derived sets


def test_camera_is_late_limited_and_stops():
    fps, width = 30, 6000
    # The play stays at 1500, runs to 4500 within 2 s, and stays there.
    centres = np.interp(np.arange(600) / fps, [0, 3, 5, 20], [1500, 1500, 4500, 4500])
    for pan in ("normal", "fast"):
        operator = PANS[pan]
        left = external_gt.follow_play(centres, fps, width, operator)
        assert left[0] == 1500 - 960
        speed = np.diff(left) * fps
        assert abs(speed).max() <= operator.max_speed + fps  # whole pixels
        accel = np.diff(np.convolve(speed, np.ones(15) / 15, "valid")) * fps
        assert abs(accel).max() <= 1.2 * operator.max_accel
        moving = np.flatnonzero(speed)
        assert moving[0] / fps > 3.2
        assert abs(left[-1] - (4500 - 960)) <= operator.dead_zone / 10
        assert not speed[-60:].any()
    slow, fast = (external_gt.follow_play(centres, fps, width, PANS[p]) for p in ("normal", "fast"))
    assert abs(np.diff(fast)).max() > 2 * abs(np.diff(slow)).max()


def test_camera_ignores_small_movements_and_the_control_never_turns():
    wobble = 3000 + 200 * np.sin(np.arange(300) / 20)
    assert len(set(external_gt.follow_play(wobble, 30, 6000, PANS["normal"]))) == 1
    run = np.linspace(1000, 5000, 300)
    assert len(set(external_gt.follow_play(run, 30, 6000, PANS["still"]))) == 1
    # At the end of the panorama the window stops with it.
    left = external_gt.follow_play(np.linspace(3000, 6000, 600), 30, 6000, PANS["fast"])
    assert left.max() <= 6000 - 1920


def test_labels_are_cut_to_the_window():
    rows = np.array([
        [1, 1, 1000, 5, 40, 90, 1, 1, 1],  # inside
        [1, 2, 85, 5, 40, 90, 1, 1, 1],  # 25 of 40 px inside
        [1, 3, 70, 5, 40, 90, 1, 1, 1],  # 10 of 40 px inside
        [2, 2, 85, 5, 40, 90, 1, 1, 1],  # the window moved on
        [2, 1, 2060, 5, 40, 90, 1, 1, 1],  # half inside, at the right edge
    ])
    kept, dropped = external_gt.window_labels(rows, np.array([100, 160]))
    assert kept == [
        (1, 1, 900, 5, 40, 90, 1, 1, 1),
        (1, 2, 0, 5, 25, 90, 1, 1, 1),
        (2, 1, 1900, 5, 20, 90, 1, 1, 1),
    ]
    assert dropped == 2


def read_labels(path):
    boxes = {}
    for row in np.loadtxt(path, delimiter=",", ndmin=2):
        boxes.setdefault(int(row[0]), {})[int(row[1])] = tuple(row[2:6])
    return boxes


def test_window_shows_the_people_where_the_labels_say(evalset, tmp_path, monkeypatch):
    monkeypatch.setattr(external_gt, "WINDOW", (160, HEIGHT))
    monkeypatch.setitem(PANS, "fast", external_gt.Operator(0.1, 10, 300, 3000))
    manifest = external_gt.make_windows("ext-demo", tmp_path / "out", "fast", evalset)
    derived = external_gt.load_tracking_evalset("ext-demo-fast", manifest.parent)
    assert external_gt.verify_evalset(derived) == []
    assert derived.groups == ("ext-demo",)
    sequence = derived.sequences[0]
    record = json.loads((sequence.gt.parent.parent / "conversion.json").read_text())
    assert len(set(record["window_left"])) > 30
    labels = read_labels(sequence.gt)
    checked = 0
    with VideoReader(sequence.video, DecodeConfig()) as reader:
        for frame in reader:
            assert frame.image.shape == (HEIGHT, 160, 3)
            for person, (x, y, w, h) in labels[frame.index + 1].items():
                inside = frame.image[int(y) + 2 : int(y + h) - 2, int(x) + 2 : int(x + w) - 2]
                assert abs(float(inside.mean()) - (80 + 40 * person)) < 12
                checked += 1
    assert frame.index == FRAMES - 1 and checked > 2 * FRAMES


def test_excerpts_keep_picture_and_labels_together(evalset, tmp_path):
    manifest = external_gt.make_excerpts("ext-demo", tmp_path / "out", 2, 1.0, evalset)
    derived = external_gt.load_tracking_evalset("ext-demo-excerpts", manifest.parent)
    assert [s.name for s in derived.sequences] == ["one-0", "one-1", "two-0", "two-1"]
    for sequence, first in zip(derived.sequences, (15, 45, 15, 45)):
        labels = read_labels(sequence.gt)
        assert sorted(labels) == list(range(1, 31))
        assert labels[1][1] == person_box(0, first)
        with VideoReader(sequence.video, DecodeConfig()) as reader:
            frames = list(reader)
        assert len(frames) == 30 and frames[0].timestamp_s == 0
        for frame in frames:
            # The left edge of the first person, in the picture.
            bright = np.flatnonzero(frame.image[32, :, 0] > 80)
            assert abs(bright[0] - labels[frame.index + 1][1][0]) <= 1


# ------------------------------------------------------------------------------ detect, compare


def detect(evalset, tmp_path, weights, **kwargs):
    return external_gt.detect_on_laptop(
        ["ext-demo"], tmp_path / "det", weights=weights, device="cpu", evalsets_dir=evalset,
        **kwargs,
    )


def compare(evalset, tmp_path, weights, **kwargs):
    kwargs.setdefault("variants", external_gt.VARIANTS[:1])
    return external_gt.compare(
        ["ext-demo"], tmp_path / "det", tmp_path / "work", tmp_path / "out", weights=weights,
        reid_weights=weights, evalsets_dir=evalset, **kwargs,
    )


def test_local_detection_is_resumable_and_stops_when_its_time_is_up(
    evalset, tmp_path, weights, fake_detector
):
    summary = detect(evalset, tmp_path, weights, max_minutes=1e-9)
    assert summary["done"] == {} and summary["left"] == ["ext-demo/one", "ext-demo/two"]
    assert list(detect(evalset, tmp_path, weights)["done"]) == ["ext-demo/one", "ext-demo/two"]
    assert fake_detector.starts == 2
    folder = tmp_path / "det" / "ext-demo" / "one"
    assert not (folder / "tracks.json").exists()
    run = json.loads((folder / "run.json").read_text())
    assert run["frames"] == FRAMES and run["detections"] == PEOPLE * FRAMES
    assert run["provenance"]["video_sha256"] == sha256_file(
        evalset.parent / "source" / "one" / "film.mp4"
    )
    detect(evalset, tmp_path, weights)
    assert fake_detector.starts == 2


def test_compare_scores_every_sequence_once(evalset, tmp_path, weights, fake_detector, monkeypatch):
    detect(evalset, tmp_path, weights)
    runs = []
    original = pipeline.run_pipeline
    monkeypatch.setattr(
        pipeline, "run_pipeline", lambda *a, **k: runs.append(a[0]) or original(*a, **k)
    )
    assert compare(evalset, tmp_path, weights, max_minutes=1e-9) is None
    summary = compare(evalset, tmp_path, weights)
    result = summary["results"]["ext-demo"]
    assert list(result) == ["ocsort/stitch0", "ocsort/stitch1"]
    metrics = result["ocsort/stitch0"]["standard"]["metrics"]
    assert metrics["IDF1"] == pytest.approx(1) and metrics["IDSW"] == 0
    assert result["ocsort/stitch0"]["frames"] == 2 * FRAMES
    assert len(runs) == 4  # two sequences, joining off and on
    assert "| ocsort/stitch0 | 1.000" in (tmp_path / "out" / "compare.md").read_text()

    assert compare(evalset, tmp_path, weights)["results"] == summary["results"]
    assert len(runs) == 4  # everything was done already

    # Other labels: that sequence is scored again, and the score notices.
    gt = evalset.parent / "source" / "two" / "gt" / "gt.txt"
    swapped = [line.split(",") for line in gt.read_text().splitlines()]
    for row in swapped:
        if int(row[0]) > FRAMES // 2:
            row[1] = {"1": "2", "2": "1"}.get(row[1], row[1])
    gt.write_text("".join(",".join(row) + "\n" for row in swapped))
    manifest = evalset / "ext-demo.yaml"
    data = yaml.safe_load(manifest.read_text())
    data["sequences"][1]["gt_sha256"] = sha256_file(gt)
    manifest.write_text(yaml.safe_dump(data))
    metrics = compare(evalset, tmp_path, weights)["results"]["ext-demo"]["ocsort/stitch0"][
        "standard"]["metrics"]
    assert len(runs) == 6 and metrics["IDSW"] == 2 and metrics["IDF1"] < 0.9


def test_known_pan_keeps_people_apart_that_the_pan_mixes_up(
    evalset, tmp_path, weights, fake_detector, monkeypatch
):
    monkeypatch.setattr(external_gt, "WINDOW", (192, HEIGHT))  # everybody stays inside
    # In the panorama everybody walks 4 px per frame. This camera jumps 40 px, the distance
    # between two people, every 10 frames: each then stands where the neighbour just was.
    jumps = 40 * (np.arange(FRAMES) // 10)
    monkeypatch.setattr(external_gt, "follow_play", lambda *_: jumps)
    evalsets = external_gt.make_windows("ext-demo", tmp_path / "out", "fast", evalset).parent
    external_gt.detect_on_laptop(
        ["ext-demo-fast"], tmp_path / "det", weights=weights, device="cpu", evalsets_dir=evalsets
    )
    variants = [v for v in external_gt.VARIANTS if v.name in ("ocsort", "ocsort-knownpan")]
    summary = external_gt.compare(
        ["ext-demo-fast"], tmp_path / "det", tmp_path / "work", tmp_path / "cmp", weights=weights,
        reid_weights=weights, evalsets_dir=evalsets, variants=variants, stitch_gaps=[0.0],
    )
    result = summary["results"]["ext-demo-fast"]
    lost, kept = (result[f"{name}/stitch0"]["standard"] for name in ("ocsort", "ocsort-knownpan"))
    assert kept["metrics"]["IDSW"] == 0 and kept["metrics"]["IDF1"] == pytest.approx(1)
    assert lost["metrics"]["IDSW"] > 0
    assert kept["spread"]["IDF1"]["difference_interval"][0] > 0
    assert kept["spread"]["IDF1"]["better_in_sequences"] == 2


def test_compare_refuses_detections_with_other_settings(evalset, tmp_path, weights, fake_detector):
    detect(evalset, tmp_path, weights)
    path = tmp_path / "det" / "ext-demo" / "two" / "run.json"
    run = json.loads(path.read_text())
    run["provenance"]["detector"]["imgsz"] = 640
    path.write_text(json.dumps(run))
    with pytest.raises(ValueError, match="imgsz"):
        compare(evalset, tmp_path, weights)
    path.unlink()
    with pytest.raises(FileNotFoundError, match="detect-local"):
        compare(evalset, tmp_path, weights)


# ------------------------------------------------------------------------------ spread


def tracks_file(path, ids):
    """A tracks.json with the true boxes of the film; ``ids(person, n)`` names the track."""
    path.write_text(json.dumps({
        "schema_version": "1.1", "video": {"width": WIDTH, "height": HEIGHT, "fps": FPS},
        "frames": [{
            "frame_index": n, "timestamp_s": n / FPS,
            "tracks": [{
                "track_id": ids(person, n), "role": "player", "observed": True, "confidence": 0.9,
                "bbox_xyxy": [x, y, x + w, y + h],
            } for person in range(PEOPLE) for x, y, w, h in [person_box(person, n)]],
        } for n in range(FRAMES)],
    }))
    return path


def test_spread_tells_a_real_difference_from_one_lucky_clip(evalset, tmp_path):
    gt = external_gt.load_tracking_evalset("ext-demo", evalset).sequences[0].gt

    def score(name, ids):
        return external_gt.score_sequence(gt, tracks_file(tmp_path / f"{name}.json", ids))

    good = score("good", lambda person, n: person)
    # A new id for everybody in the middle of the clip.
    bad = score("bad", lambda person, n: person + (10 if n >= 45 else 0))
    scores, default = [good, good, bad, good], [bad] * 4

    result = external_gt.spread(scores, default)
    combined = external_gt.combine_scores(scores)
    for key in external_gt.SPREAD_KEYS:
        where = "coverage" if key == "tracker_ids_per_gt_player" else "metrics"
        assert result[key]["value"] == pytest.approx(combined[where][key], abs=1e-12)
    low, high = result["IDF1"]["interval"]
    assert low < result["IDF1"]["value"] < high <= 1
    assert result["IDF1"]["better_in_sequences"] == 3

    clear = external_gt.spread([good] * 4, default)
    assert clear["HOTA"]["difference_interval"][0] > 0.1
    assert clear["tracker_ids_per_gt_player"]["difference_interval"] == [-1, -1]
    assert clear["idsw_per_player_minute"]["better_in_sequences"] == 4
    lucky = external_gt.spread([bad, bad, good, bad], default)
    assert lucky["HOTA"]["difference"] > 0 and lucky["HOTA"]["difference_interval"][0] == 0


