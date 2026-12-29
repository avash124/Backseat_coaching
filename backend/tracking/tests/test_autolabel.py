"""Offline tests. The labelled movie, model weights and Modal credentials are never required."""

import json
from contextlib import contextmanager

import cv2
import numpy as np
import pytest

from tracking.autolabel import batch, context, decide, evidence, pilot, teacher
from tracking.autolabel.audit import audit
from tracking.footage import load_footage
from tracking.labeling import corrected_import, frame_stem
from tracking.review.frames import FramesApp
from tracking.review.serve import save_json

BALL = "2 0.035123 0.320000 0.050000 0.060000"


def person(**kwargs):
    return {
        "xyxy": [20, 10, 40, 80],
        "score": 0.8,
        "views": 2,
        "nearby": 2,
        "outside_ft": -3,
        "court_ft": [5, 22],
        "role_views": [[0.8, 0], [0.6, 0]],
        "shirt": [190, 90, 10, 2],
        **kwargs,
    }


def test_registration_needs_widespread_static_consensus():
    background = [[x, 0, x - 413, 1] for x in range(0, 640, 32)]
    moving = [[x, 0, x, 10] for x in range(40)]
    assert evidence.crop_shift(background + moving) == (-413, 20)
    with pytest.raises(ValueError, match="stationary"):
        evidence.crop_shift(moving)
    with pytest.raises(ValueError, match="Ambiguous"):
        evidence.crop_shift([background[0]] * 30)


def test_detector_preserves_different_people_and_votes_once_per_view():
    one = [10, 10, 30, 60, 0.8, 0]
    nearby = [12, 10, 32, 60, 0.7, 0]
    other = [23, 10, 43, 60, 0.9, 0]
    rows = evidence.merge_people([[one, nearby, other], [nearby]])
    np.testing.assert_allclose(rows, [[*other[:5], 1], [*one[:5], 2]])
    assert evidence.merge_people([[], []]).shape == (0, 6)
    windows = list(evidence.tiles(np.zeros((1080, 1920), np.uint8)))
    assert windows[0][0] == 0
    assert windows[-1][0] + windows[-1][1].shape[1] == 1920
    assert windows[1][0] < windows[0][1].shape[1]


def test_association_is_one_to_one_after_pan():
    people = np.array([[2.0, 0, 12, 40], [5, 0, 15, 40]])
    neighbours = np.array([[102.0, 0, 112, 40]])
    a, b = evidence.associate(people, neighbours, 100)
    assert (a.tolist(), b.tolist()) == ([0], [0])
    assert not len(evidence.associate(people, neighbours, 0)[0])
    assert neighbours[0, 0] == 102


@pytest.mark.parametrize("index, samples", [(0, [5]), (5999, [5994])])
def test_temporal_support_stays_within_group(index, samples):
    film = object.__new__(evidence.Film)
    film.footage = load_footage()
    film.group = film.footage.groups["g001-a"]
    film.video = {"sha256": film.group.video_sha256}

    def read(i):
        assert 0 <= i <= 5999
        return np.full((4, 4, 3), i % 200, np.uint8)

    film._read = read
    assert [image[0, 0, 0] for image in film.neighbours(index, read(index))] == [
        i % 200 for i in samples
    ]
    with pytest.raises(ValueError, match="match"):
        film.neighbours(index, np.full((4, 4, 3), 100, np.uint8))


def test_repeated_positions_count_frames_without_penalizing_a_free_throw():
    frames = {
        str(i): {
            "registration": {"shift_px": i * 50},
            "people": [person(xyxy=[i * 50, 10, i * 50 + 10, 30])] * 2,
        }
        for i in range(8)
    }
    repeats = decide.repeated_positions(frames)
    assert set(repeats.values()) == {8}
    assert decide.decide(person(), 8)[0] == 0
    assert decide.decide(person(outside_ft=2), 8) == (None, ["stationary_sideline"])
    assert decide.decide(person(outside_ft=2), 1)[0] == 0
    assert decide.decide(person(outside_ft=2, context="other"), 1)[0] is None
    assert decide.decide(person(outside_ft=10, context="referee"), 1)[0] is None


def test_stripes_adjacent_votes_and_scene_support_officials():
    assert decide.decide(person(shirt=[50, 130, 30, 13]), 1)[0] == 1
    assert decide.decide(person(role_views=[[0, 0], [0, 0], [0, 0.5], [0, 0.6]]), 1)[0] == 1
    edge = person(shirt=[50, 120, 30, 0], court_ft=[12, -29], outside_ft=4)
    assert decide.decide(edge, 1)[0] is None
    assert decide.decide(dict(edge, context="referee"), 1)[0] == 1
    role, flags = decide.decide(person(context="referee", court_ft=[3, 2]), 1)
    assert role == 0 and "scene_doubt" in flags


def test_no_player_quota_and_no_weak_group_box():
    people = [person(xyxy=[20 * i, 10, 20 * i + 12, 80]) for i in range(11)]
    people.append(person(xyxy=[0, 10, 32, 80], score=0.5))
    kept, excluded = decide.select({"people": people}, [1] * 12)
    assert len(kept) == 11
    assert excluded == [{"index": 11, "reason": "merged_bodies", "xyxy": [0, 10, 32, 80]}]


def test_benchmark_separates_duplicates_misses_and_role_errors():
    truth = [[0, 0, 0, 5, 5], [1, 10, 10, 20, 20], [1, 0, 30, 10, 40], [2, 0, 0, 1, 1]]
    pred = [{"role": "player", "xyxy": row[1:]} for row in [truth[0], truth[0], truth[1]]]
    result = pilot.score([truth], [pred + [{"role": "unclear"}, {"role": "other"}]])
    assert result["referee"]["missed"] == result["referee"]["misclassified"] == 1
    assert result["player"]["extra"] == 1
    assert result["player"]["precision"] == pytest.approx(1 / 3)
    assert result["excluded"] == result["unclear"] == 1
    assert decide.compare([], []) == {}
    assert decide.compare(truth, []) == {"removed_player": 1, "removed_referee": 2}
    with pytest.raises(ValueError):
        pilot.score([truth], [])


def test_cloud_refuses_unapproved_bytes_before_modal(monkeypatch):
    monkeypatch.setattr(pilot, "build_app", lambda: pytest.fail("Attempted cloud access"))
    for item in ([], [b"jpeg"] * 20, ["filename"] * 20):
        with pytest.raises(ValueError, match="public benchmark"):
            pilot.cloud(item)
        with pytest.raises(ValueError, match="public benchmark"):
            teacher.run(item)


def test_worker_merges_prompts_and_requires_one_answer_per_box():
    from PIL import Image

    boxes = teacher.fuse([[-1, 0, 10, 20, 0.9], [0, 0, 10, 20, 0.8], [9, 0, 20, 20, 0.5]], (20, 20))
    assert boxes == [[0, 0, 10, 20, 0.9], [9, 0, 20, 20, 0.5]]

    def answer(pictures, prompt):
        assert len(pictures) == 3 and "referee" in prompt
        return '{"2":"player","1":"referee"}'

    results = teacher.classify(Image.new("RGB", (20, 20)), boxes, answer)
    assert [item["role"] for item in results] == ["referee", "player"]
    for bad in ('{"1":"player"}', '{"2":"player","1":"fan"}', "[]"):
        with pytest.raises(ValueError):
            teacher.parse_roles(bad, 2)
    with pytest.raises(ValueError):
        teacher.fuse([[0, 0, 12, 12, float("nan")]], (20, 20))


@pytest.fixture
def sample(tmp_path):
    root, cache = tmp_path / "source", tmp_path / "cache"
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    game = load_footage().groups["g001-a"]
    stem = frame_stem(game.id, 1)
    info = {
        "kind": "labeling_batch",
        "group_id": game.id,
        "video": {"sha256": game.video_sha256, "width": 160, "height": 90},
        "frames": [{"image": stem + ".jpg", "frame_index": 1, "timestamp_s": 1 / 30}],
    }
    save_json(root / "batch.json", info)
    save_json(root / "review" / "existing.json", {"edits": "keep"})
    (root / "data.yaml").write_text("names: [player, referee, basketball]\n", "utf-8")
    (root / "labels" / (stem + ".txt")).write_text(BALL + "\n", "utf-8")
    assert cv2.imwrite(str(root / "images" / (stem + ".jpg")), np.zeros((90, 160, 3), np.uint8))
    save_json(cache / "provenance.json", {"input_sha256": batch.source(root)[1]})
    save_json(
        cache / "observations" / (stem + ".json"),
        {
            "registration": {"shift_px": 0},
            "people": [person(), person(xyxy=[60, 10, 80, 80], outside_ft=4)],
        },
    )
    return root, cache, stem


def test_review_is_separate_resumable_and_keeps_ball(sample):
    root, cache, stem = sample

    def snapshot():
        return {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}

    original = snapshot()
    draft = batch.export(root, cache)
    with pytest.raises(ValueError, match="complete, verified"):
        audit(root, draft, draft / "labels")
    assert not (draft / "images").exists()
    assert (draft / "labels" / (stem + ".txt")).read_text().splitlines()[-1] == BALL
    assert batch.export(root, cache) == draft
    assert batch.validate_draft(root, draft)
    app = FramesApp(root, auto=draft)
    with app.lock:
        page = app.get("batch", {})["frames"][0]
        assert len(page["boxes"]) == 2 and len(page["filtered"]) == 1 and not page["confirmed"]
        assert app.images[stem].parent == root / "images"
        app.post(
            "save",
            dict(
                page, boxes=page["boxes"] + [{"from": None, "cls": 1, "box": page["filtered"][0]}]
            ),
        )
        assert app.summary()["confirmed"] == 0
        assert corrected_import(draft / "labels") is None
        assert not (draft / "corrected").exists()
    reopened = FramesApp(root, auto=draft)
    with reopened.lock:
        page = reopened.get("batch", {})["frames"][0]
        assert len(page["boxes"]) == 3
        reopened.post("save", dict(page, confirmed=True))
        assert corrected_import(draft / "corrected" / "labels")["kind"] == "review"
    report = audit(root, draft, draft / "corrected" / "labels")
    assert report["results"]["automatic"]["player"]["matched"] == 1
    assert report["results"]["original"]["player"]["missed"] == 1
    assert report["results"]["automatic"]["referee"]["missed"] == 1
    assert snapshot() == original


def test_blind_frame_has_no_proposals(sample):
    root, cache, _ = sample
    app = FramesApp(root, auto=batch.export(root, cache), blind=1)
    with app.lock:
        page = app.get("batch", {})["frames"][0]
        assert (
            "filtered" not in page and page["boxes"] == page["suggestions"] == page["hints"] == []
        )


def test_draft_hash_and_source_checks(sample):
    root, cache, stem = sample
    draft = batch.export(root, cache)
    (draft / "labels" / (stem + ".txt")).write_text("")
    with pytest.raises(ValueError, match="edited"):
        FramesApp(root, auto=draft)
    (root / "labels" / (stem + ".txt")).write_text("")
    with pytest.raises(ValueError, match="source changed"):
        batch.export(root, cache)
    with pytest.raises(ValueError, match="do not match"):
        batch.validate_draft(root, draft)


def test_partial_or_held_out_batch_rejected(sample):
    root, cache, stem = sample
    (cache / "observations" / (stem + ".json")).unlink()
    with pytest.raises(ValueError, match="whole batch"):
        batch.export(root, cache)
    info = json.loads((root / "batch.json").read_text())
    info.update(group_id="g001-b", frames=[{"frame_index": 6160, "timestamp_s": 6160 / 30}])
    save_json(root / "batch.json", info)
    with pytest.raises(ValueError, match="Held-out"):
        batch.source(root)


def test_scene_is_cached_and_invalid_answers_fail_closed(sample, monkeypatch):
    root, cache, _ = sample
    calls = []

    @contextmanager
    def local():
        def predict(data, prompt, schema):
            assert data.startswith(b"\xff\xd8") and schema["required"] == ["A", "B"]
            calls.append(1)
            return '{"B":"other","A":"player"}'

        yield predict

    monkeypatch.setattr(context, "local_model", local)
    draft = batch.export(root, cache, context=True)
    assert draft == batch.export(root, cache, context=True)
    assert calls == [1]
    assert draft != batch.export(root, cache)
    with pytest.raises(ValueError, match="Invalid scene"):
        context.scene(np.zeros((90, 160, 3), np.uint8), [person()], lambda *_: '{"A":"fan"}')
