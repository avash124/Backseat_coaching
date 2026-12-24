"""Multi-game own-footage builder: label-quality gate, quarantine, time-block val, weights."""

import json
import random
from pathlib import Path

import pytest
import yaml
from PIL import Image

from tracking.datasets import own_games
from tracking.datasets.common import frame_stem, label_quality, read_manifest, verify_dataset
from tracking.datasets.splits import QuarantineError


def fake_batch(root: Path, group: str, frames: int = 10, fps: float = 30.0,
               status: str = "pseudo-label", names=("player", "referee", "basketball")) -> Path:
    """A labeling batch as `labeling sample/teacher` writes it: images, labels, batch.json."""
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    rng = random.Random(group)
    entries = []
    for i in range(frames):
        index = int(i * 4 * fps)  # 4 s apart
        stem = frame_stem(group, index)
        Image.new("RGB", (32, 32), tuple(rng.randrange(256) for _ in range(3))).save(
            root / "images" / f"{stem}.jpg")
        (root / "labels" / f"{stem}.txt").write_text(
            "0 0.5 0.5 0.2 0.4\n1 0.2 0.2 0.1 0.3\n2 0.7 0.7 0.02 0.02\n", encoding="utf-8")
        entries.append({"frame_index": index, "timestamp_s": index / fps, "image": f"{stem}.jpg"})
    (root / "batch.json").write_text(json.dumps({
        "group_id": group, "video": {"fps": fps}, "prelabel": {"status": status},
        "frames": entries}), encoding="utf-8")
    (root / "data.yaml").write_text(yaml.safe_dump({"names": list(names)}), encoding="utf-8")
    return root


def corrected(batch: Path) -> Path:
    """What `labeling import-cvat` leaves in <batch>/corrected after a human pass."""
    out = batch / "corrected"
    (out / "labels").mkdir(parents=True)
    for label in (batch / "labels").glob("*.txt"):
        (out / "labels" / label.name).write_text("0 0.5 0.5 0.2 0.4\n", encoding="utf-8")
    (out / "import.json").write_text(json.dumps({
        "kind": "cvat_import", "status": "corrected",
        "export_names": ["player", "referee", "basketball"]}), encoding="utf-8")
    return out


@pytest.fixture
def batches(tmp_path):
    a = fake_batch(tmp_path / "g001-batch2" / "g001-a", "g001-a", frames=8)
    b = fake_batch(tmp_path / "g002-batch2" / "g002-a", "g002-a", frames=20)
    quarantine = tmp_path / "quarantine.yaml"
    quarantine.write_text("groups: [g001-b, g002-b]\n", encoding="utf-8")
    return tmp_path, a, b, quarantine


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
    root, a, b, quarantine = batches
    with pytest.raises(own_games.LabelQualityError, match="allow-pseudo-labels"):
        own_games.build(spec(a, b), root / "out", quarantine_path=quarantine)
    assert not (root / "out").exists()


def test_refuses_quarantined_groups(batches):
    root, a, b, quarantine = batches
    held_out = fake_batch(root / "g002-batch2" / "g002-b", "g002-b")
    bad = spec(a, b, inputs=[
        {"group": "g002-b", "labels": [str(held_out)], "images": str(held_out / "images")}])
    with pytest.raises(QuarantineError, match="g002-b"):
        own_games.build(bad, root / "out", allow_pseudo_labels=True, quarantine_path=quarantine)
    # A frame whose stem names another group is refused even if the input says otherwise.
    mislabeled = spec(a, b, inputs=[
        {"group": "g001-a", "labels": [str(held_out)], "images": str(held_out / "images")}])
    with pytest.raises(ValueError, match="belongs to group g002-b"):
        own_games.build(mislabeled, root / "out", allow_pseudo_labels=True,
                        quarantine_path=quarantine)


def test_pseudo_label_build_is_recorded_unpromotable(batches):
    root, a, b, quarantine = batches
    manifest = own_games.build(spec(a, b), root / "ds", allow_pseudo_labels=True,
                               quarantine_path=quarantine)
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
    root, a, b, quarantine = batches
    corrected(a)
    mixed = own_games.build(spec(a, b), root / "mixed", allow_pseudo_labels=True,
                            quarantine_path=quarantine)
    assert mixed["label_quality"]["groups"] == {"g001-a": "corrected", "g002-a": "pseudo-label"}
    assert mixed["label_quality"]["promotable"] is False
    corrected(b)
    clean = own_games.build(spec(a, b), root / "clean", quarantine_path=quarantine)
    assert clean["label_quality"]["overall"] == "corrected"
    assert clean["label_quality"]["promotable"] is True
    assert all(entry["labels_dir"].endswith("corrected") for entry in clean["inputs"])
    assert clean["boxes"]["train"] == {"player": 19}  # the corrected labels, not the batch's


def test_unknown_provenance_is_refused_even_with_the_flag(batches):
    root, a, b, quarantine = batches
    (b / "batch.json").write_text(json.dumps({**json.loads((b / "batch.json").read_text()),
                                              "prelabel": None}), encoding="utf-8")
    with pytest.raises(own_games.LabelQualityError, match="provenance unknown"):
        own_games.build(spec(a, b), root / "out", allow_pseudo_labels=True,
                        quarantine_path=quarantine)
