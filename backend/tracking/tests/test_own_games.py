"""Multi-game own-footage builder: label and footage checks, time-block val, weights."""

import json
import random
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from tracking.datasets import own_games
from tracking.datasets.common import frame_stem, label_quality, read_manifest, verify_dataset
from tracking.datasets.splits import QuarantineError
from tracking.footage import FootageError
from tracking.labeling import write_corrected_labels

FILM_1, FILM_2 = "1" * 64, "2" * 64


def fake_batch(root: Path, group: str, frames: int = 10, fps: float = 30.0,
               status: str = "pseudo-label", names=("player", "referee", "basketball"),
               video: str | None = None, first: int = 0) -> Path:
    """A labeling batch as `labeling sample/teacher` writes it: images, labels, batch.json."""
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    rng = random.Random(group)
    entries = []
    for i in range(frames):
        index = first + int(i * 4 * fps)  # 4 s apart
        stem = frame_stem(group, index)
        Image.new("RGB", (32, 32), tuple(rng.randrange(256) for _ in range(3))).save(
            root / "images" / f"{stem}.jpg")
        (root / "labels" / f"{stem}.txt").write_text(
            "0 0.5 0.5 0.2 0.4\n1 0.2 0.2 0.1 0.3\n"
            + ("2 0.7 0.7 0.02 0.02\n" if "basketball" in names else ""), encoding="utf-8")
        entries.append({"frame_index": index, "timestamp_s": index / fps, "image": f"{stem}.jpg"})
    (root / "batch.json").write_text(json.dumps({
        "group_id": group, "video": {
            "fps": fps, "sha256": video or (FILM_1 if group.startswith("g001") else FILM_2)},
        "prelabel": {"status": status},
        "frames": entries}), encoding="utf-8")
    (root / "data.yaml").write_text(yaml.safe_dump({"names": list(names)}), encoding="utf-8")
    return root


def corrected(batch: Path, rows=((0, 0.5, 0.5, 0.2, 0.4),),
              names=("player", "referee", "basketball")) -> Path:
    """What the review page or `labeling import-cvat` leaves in <batch>/corrected."""
    group = json.loads((batch / "batch.json").read_text(encoding="utf-8"))["group_id"]
    write_corrected_labels(
        batch / "corrected", {p.stem: np.array(rows) for p in (batch / "labels").glob("*.txt")},
        kind="review", names=names, group_id=group, source={})
    return batch / "corrected"


@pytest.fixture
def batches(tmp_path):
    a = fake_batch(tmp_path / "g001-batch2" / "g001-a", "g001-a", frames=8)
    b = fake_batch(tmp_path / "g002-batch2" / "g002-a", "g002-a", frames=20)
    def group(video, start, end, use):
        return {"video_sha256": video, "start_s": start, "end_s": end,
                "frames": [start * 30, end * 30 - 1], "use": use}

    registry = {"groups_path": tmp_path / "groups.yaml",
                "quarantine_path": tmp_path / "quarantine.yaml"}
    registry["groups_path"].write_text(yaml.safe_dump({"groups": {
        "g001-a": group(FILM_1, 0, 200, "training"),
        "g001-b": group(FILM_1, 205, 300, "evaluation"),
        "g002-a": group(FILM_2, 0, 400, "training"),
        "g002-b": group(FILM_2, 430, 900, "evaluation")}}), encoding="utf-8")
    registry["quarantine_path"].write_text("groups: [g001-b, g002-b]\n", encoding="utf-8")
    return tmp_path, a, b, registry


def spec(a: Path, b: Path, **overrides) -> own_games.BuildSpec:
    data = {
        "license": "internal-only", "val_fraction": 0.25, "val_guard_s": 5.0,
        "inputs": [
            {"group": "g001-a", "weight": 3, "labels": [str(a / "corrected"), str(a)],
             "images": str(a / "images")},
            {"group": "g002-a", "labels": [str(b / "corrected"), str(b)],
             "images": str(b / "images")},
        ],
    }
    return own_games.BuildSpec.model_validate({**data, **overrides})


def test_refuses_uncorrected_labels_without_the_flag(batches):
    root, a, b, registry = batches
    with pytest.raises(own_games.LabelQualityError, match="allow-pseudo-labels"):
        own_games.build(spec(a, b), root / "out", **registry)
    assert not (root / "out").exists()


def test_refuses_quarantined_groups(batches):
    root, a, b, registry = batches
    held_out = fake_batch(root / "g002-batch2" / "g002-b", "g002-b", first=430 * 30)
    bad = spec(a, b, inputs=[
        {"group": "g002-b", "labels": [str(held_out)], "images": str(held_out / "images")}])
    with pytest.raises(QuarantineError, match="g002-b"):
        own_games.build(bad, root / "out", allow_pseudo_labels=True, **registry)
    # A frame whose stem names another group is refused even if the input says otherwise.
    mislabeled = spec(a, b, inputs=[
        {"group": "g001-a", "labels": [str(held_out)], "images": str(held_out / "images")}])
    with pytest.raises(QuarantineError, match="g002-b"):
        own_games.build(mislabeled, root / "out", allow_pseudo_labels=True, **registry)
    other = spec(a, b, inputs=[
        {"group": "g001-a", "labels": [str(b)], "images": str(b / "images")}])
    with pytest.raises(ValueError, match="belongs to group g002-a"):
        own_games.build(other, root / "out", allow_pseudo_labels=True, **registry)


@pytest.mark.parametrize("batch,match", [
    # Sampled from the held-out part, but named after the training group.
    ({"first": 210 * 30}, "held out"),
    # Another film, and a film nobody registered.
    ({"video": FILM_2}, "doesn't show g001-a"),
    ({"video": "3" * 64}, "same_footage"),
])
def test_refuses_held_out_or_foreign_film_under_a_training_name(batches, batch, match):
    root, a, b, registry = batches
    renamed = fake_batch(root / "renamed", "g001-a", **batch)
    corrected(renamed)
    bad = spec(a, b, inputs=[{"group": "g001-a", "labels": [str(renamed / "corrected")],
                              "images": str(renamed / "images")}])
    with pytest.raises(FootageError, match=match):
        own_games.build(bad, root / "out", **registry)
    assert not (root / "out").exists()


def test_refuses_a_file_renamed_inside_a_batch(batches):
    root, a, b, registry = batches
    for folder, suffix in (("images", "jpg"), ("labels", "txt")):
        path = a / folder / f"{frame_stem('g001-a', 0)}.{suffix}"
        path.rename(path.with_stem(frame_stem("g001-a", 7)))
    with pytest.raises(ValueError, match="g001-a_0000007 is not in"):
        own_games.build(spec(a, b), root / "out", allow_pseudo_labels=True, **registry)


def test_labels_changed_after_the_confirmation_are_not_corrected(batches):
    root, a, b, registry = batches
    label = next((corrected(a) / "labels").glob("*.txt"))
    corrected(b)
    label.write_text("", encoding="utf-8")
    with pytest.raises(own_games.LabelQualityError, match="changed after"):
        own_games.build(spec(a, b), root / "out", **registry)


def test_ball_boxes_are_dropped_by_name_and_unlabeled_balls_are_no_background(batches):
    root, a, _, registry = batches
    # The tools write canonical ids (2 = basketball), in whatever order they list the names.
    corrected(a, rows=((2, 0.7, 0.7, 0.02, 0.02), (1, 0.2, 0.2, 0.1, 0.3), (0, 0.5, 0.5, 0.2, 0.4)),
              names=("basketball", "referee", "player"))
    b = fake_batch(root / "no-ball" / "g002-a", "g002-a", frames=20, names=("player", "referee"))
    corrected(b, names=("player", "referee"))
    manifest = own_games.build(spec(a, b), root / "ds", **registry)
    assert manifest["names"] == ["player", "referee"]
    label = root / "ds" / "train" / "labels" / f"{frame_stem('g001-a', 0)}.txt"
    assert [line.split()[:2] for line in label.read_text().splitlines()] == [
        ["1", "0.200000"], ["0", "0.500000"]]
    assert manifest["boxes"]["train"] == {"player": 19, "referee": 5}
    # With the ball selected, frames in which nobody looked for it would teach "no ball here".
    with_ball = spec(a, b, classes=["player", "referee", "basketball"])
    with pytest.raises(ValueError, match="does not label .'basketball'."):
        own_games.build(with_ball, root / "ball", **registry)


def test_val_blocks_are_spread_over_the_game_and_guarded_on_both_sides():
    frames = [{"stem": f"g_{i:07d}", "group": "g", "timestamp_s": 4.0 * i} for i in range(40)]
    split = own_games.split_by_time(frames, 0.2, 8.0, blocks=4)
    kinds = "".join(split["assignment"][f["stem"]][0] for f in frames)
    assert kinds == "tttttttgvv" + "gttttttgvv" * 3
    assert split["val_spans_s"]["g"][0] == [32.0, 36.0]
    with pytest.raises(ValueError, match="need >= 44"):
        own_games.split_by_time(frames, 0.2, 8.0, blocks=11)


def test_spec_paths_may_start_at_home(monkeypatch, tmp_path):
    for variable in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(variable, str(tmp_path))
    assert own_games._resolve(Path("~/data/x"), Path("elsewhere")) == (
        tmp_path / "data" / "x").resolve()


def test_pseudo_label_build_is_recorded_unpromotable(batches):
    root, a, b, registry = batches
    manifest = own_games.build(spec(a, b), root / "ds", allow_pseudo_labels=True, **registry)
    verify_dataset(root / "ds")
    assert manifest["label_quality"]["overall"] == "pseudo-label"
    assert manifest["label_quality"]["promotable"] is False
    assert label_quality(read_manifest(root / "ds")) == "pseudo-label"
    # basketball boxes are dropped (player/referee dataset), not silently kept.
    assert manifest["names"] == ["player", "referee"]
    assert manifest["dropped_boxes"]["basketball"] > 0
    # Time-block val: the last quarter of each group, with a 5 s guard before it.
    g1 = manifest["frames_per_group"]["g001-a"]
    assert g1["val"] == 2 and g1["guard"] == 1 and g1["train"] == 5
    g2 = manifest["frames_per_group"]["g002-a"]
    assert g2["val"] == 5 and g2["guard"] == 1 and g2["train"] == 14
    val_stems = sorted(p.stem for p in (root / "ds" / "val" / "images").iterdir())
    assert val_stems[-1] == frame_stem("g002-a", 19 * 4 * 30)
    # Oversampling: g001-a's 5 train frames listed 3 times each in train.txt.
    lines = (root / "ds" / "train.txt").read_text(encoding="utf-8").split()
    assert sum("g001-a" in line for line in lines) == 15
    assert sum("g002-a" in line for line in lines) == 14
    assert manifest["train_share_per_group"] == {"g001-a": round(15 / 29, 4),
                                                 "g002-a": round(14 / 29, 4)}
    assert not (set(val_stems) & {Path(line).stem for line in lines})


def test_corrected_labels_take_priority_and_make_it_promotable(batches):
    root, a, b, registry = batches
    corrected(a)
    mixed = own_games.build(spec(a, b), root / "mixed", allow_pseudo_labels=True, **registry)
    assert mixed["label_quality"]["groups"] == {"g001-a": "corrected", "g002-a": "pseudo-label"}
    assert mixed["label_quality"]["promotable"] is False
    corrected(b)
    clean = own_games.build(spec(a, b), root / "clean", **registry)
    assert clean["label_quality"]["overall"] == "corrected"
    assert clean["label_quality"]["promotable"] is True
    assert all(entry["labels_dir"].endswith("corrected") for entry in clean["inputs"])
    assert clean["boxes"]["train"] == {"player": 19}  # the corrected labels, not the batch's


def test_unknown_provenance_is_refused_even_with_the_flag(batches):
    root, a, b, registry = batches
    (b / "batch.json").write_text(json.dumps({**json.loads((b / "batch.json").read_text()),
                                              "prelabel": None}), encoding="utf-8")
    with pytest.raises(own_games.LabelQualityError, match="provenance unknown"):
        own_games.build(spec(a, b), root / "out", allow_pseudo_labels=True, **registry)
