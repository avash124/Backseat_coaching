"""Regression tests using synthetic observations and no cloud access."""

import io
import json
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest

from tracking.autolabel import broadcast, quality, teacher, vultr


def scene():
    return {
        "people": [[10, 10, 50, 100, 0.91], [26, 10, 66, 100, 0.87]],
        "roles": {
            str(i): [[10, 10, 50, 100, 0.8, 0], [26, 10, 66, 100, 0.9, 0]] for i in (-1, 0, 1)
        },
        "cuts": [],
    }


def test_overlap_requires_evidence_for_both_people():
    existing = np.array([[0, 10, 10, 50, 100]])
    observed = scene()
    kept, _ = broadcast.select_people(observed, existing)
    assert len(kept) == 2 and "recovered" in kept[1]["flags"]
    for rows in observed["roles"].values():
        rows.pop()
    kept, _ = broadcast.select_people(observed, existing)
    assert len(kept) == 1


def test_official_needs_three_independent_frames():
    observed = scene()
    observed["people"][1][-1] = 0.32
    for rows in observed["roles"].values():
        rows[1][-1] = 1
    existing = np.array([[0, 10, 10, 50, 100]])
    kept, _ = broadcast.select_people(observed, existing)
    assert len(kept) == 2 and kept[1]["cls"] == 1 and "role_ambiguous" in kept[1]["flags"]
    observed["cuts"] = [1]
    assert len(broadcast.select_people(observed, existing)[0]) == 1


def test_same_rect_different_visible_bodies():
    masks = np.eye(3, dtype=bool)
    boxes = [[0, 0, 20, 30, score] for score in (0.9, 0.8, 0.75)]
    fused = teacher.fuse(boxes, (20, 30), [masks, ~masks, masks])
    assert fused == boxes[:2]


def test_same_scale_paired_benchmark_and_no_double_count():
    native = np.zeros((720, 1280, 3), np.uint8)
    native[5, 1] = 255
    reduced, original = quality.paired_views(native)
    assert (
        original is native and reduced.shape == native.shape and not np.array_equal(native, reduced)
    )
    truth = [[0, 10, 0, 50, 80], [0, 20, 0, 60, 80], [1, 90, 0, 130, 80], [2, 0, 80, 10, 90]]
    counts = quality.measure(truth, [truth[0], truth[2]])
    assert counts["crowded_actual"] == 2 and counts["crowded_hits"] == 1
    assert counts["referee_hits"] == 1 and counts["ball_hits"] == 0


def test_no_ssh_on_wrong_images_or_host(monkeypatch):
    monkeypatch.setattr(vultr.subprocess, "run", lambda *a, **k: pytest.fail("SSH called"))
    with pytest.raises(ValueError, match="public benchmark"):
        vultr.execute("gpu", [b"wrong"] * 20)
    with pytest.raises(ValueError, match="alias"):
        vultr.execute("-t")
    with zipfile.ZipFile(io.BytesIO(vultr.package())) as z:
        assert set(z.namelist()) == {"__main__.py", "public_teacher.py"}


def test_only_fixed_images_sent_and_model_revisions_checked(monkeypatch):
    fake = [bytes([i]) for i in range(20)]

    def verify(images):
        assert images == fake

    monkeypatch.setattr(teacher, "verify_sample", verify)
    reply = {"sample": teacher.SAMPLE_SHA256, "sam": teacher.SAM, "qwen": teacher.QWEN}

    def remote(args, **kwargs):
        assert "StrictHostKeyChecking=yes" in args and args[-2] == "test-gpu"
        assert kwargs["timeout"] > 0
        with zipfile.ZipFile(io.BytesIO(kwargs["input"])) as z:
            assert len(z.namelist()) == 22
            assert [z.read(f"frames/{i:02}.jpg") for i in range(20)] == fake
        return SimpleNamespace(stdout=json.dumps(reply).encode())

    monkeypatch.setattr(vultr.subprocess, "run", remote)
    assert vultr.execute("test-gpu", fake)["sample"] == teacher.SAMPLE_SHA256
    reply["sam"] = ["other", "revision"]
    with pytest.raises(ValueError, match="models"):
        vultr.execute("test-gpu", fake)
