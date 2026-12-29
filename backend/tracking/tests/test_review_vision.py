import json
from contextlib import contextmanager

import cv2
import numpy as np
import pytest

from tracking.datasets.own_footage import detect_label_quality
from tracking.footage import FootageError, load_footage
from tracking.review import local_ollama, vision
from tracking.review.frames import FramesApp, ReviewError


@pytest.fixture
def batch(tmp_path, monkeypatch):
    monkeypatch.setattr(vision, "ROOT", tmp_path / "vision")
    root = tmp_path / "batch"
    (root / "labels").mkdir(parents=True)
    (root / "images").mkdir()
    (root / "data.yaml").write_text("names: [player, referee, basketball]", encoding="utf-8")
    info = {
        "kind": "labeling_batch",
        "group_id": "g001-a",
        "video": {
            "sha256": load_footage().groups["g001-a"].video_sha256,
            "width": 160,
            "height": 90,
        },
        "frames": [],
    }
    for index in (1, 2):
        stem = f"g001-a_{index:07d}"
        info["frames"].append(
            {"frame_index": index, "timestamp_s": index / 30, "image": stem + ".jpg"}
        )
        image = np.full((90, 160, 3), 70 * index, np.uint8)
        assert cv2.imwrite(str(root / "images" / f"{stem}.jpg"), image)
        (root / "labels" / f"{stem}.txt").write_text(
            "0 0.1 0.5 0.2 0.9\n1 0.8 0.4 0.1 0.2\n2 0.95 0.1 0.1 0.1\n", "utf-8"
        )
    (root / "batch.json").write_text(json.dumps(info), "utf-8")
    return root


@pytest.fixture
def replies(monkeypatch):
    calls = []

    @contextmanager
    def fake_model():
        def predict(jpeg, prompt, schema):
            assert jpeg.startswith(b"\xff\xd8")
            assert "g001" not in prompt
            keys = schema["required"]
            calls.append(keys)
            return '{"A":"referee","B":"other"}' if len(keys) == 2 else '{"A":"referee"}'

        yield predict

    monkeypatch.setattr(vision, "local_model", fake_model)
    return calls


def test_drafts_resume_and_never_approve_or_touch_the_source(batch, replies):
    original = {p: p.read_bytes() for p in batch.rglob("*") if p.is_file()}
    out, limited = vision.run(batch, 1)
    assert limited["frames"] == 1 and not (out / "labels").exists()
    with pytest.raises(ValueError, match="No complete vision draft"):
        FramesApp(batch, vision=True)
    _, summary = vision.run(batch)
    assert replies == [["A", "B"], ["A"]] * 2
    assert summary["people"] == 4 and summary["role_changes"] == 2
    assert summary["flagged"] == 4 and summary["status"] == "pseudo-label"
    assert detect_label_quality(out) == "pseudo-label"
    assert not (out / "import.json").exists()
    assert not any(p.suffix == ".jpg" for p in out.rglob("*"))
    assert {p: p.read_bytes() for p in batch.rglob("*") if p.is_file()} == original
    assert list(vision._rows(out, "g001-a_0000001")[:, 0]) == [1, 1, 2]
    app = FramesApp(batch, vision=True, blind=1)
    try:
        frames = app.get("batch", {})["frames"]
        blind, visible = sorted(frames, key=lambda f: not f["blind"])
        assert not blind["boxes"] and not blind["suggestions"] and not blind["hints"]
        assert visible["boxes"][0]["cls"] == 1
        assert visible["suggestions"][0]["score"] is None
        assert "Qwen suggests referee" in visible["suggestions"][0]["doubts"][0]
        assert all(not f["confirmed"] for f in frames)
        assert app.summary()["vision_id"] and not (batch / "corrected").exists()
    finally:
        app.lock.close()
    with pytest.raises(ReviewError, match="different suggestions"):
        FramesApp(batch)
    FramesApp(batch, vision=True).lock.close()
    assert len(replies) == 4


def test_changed_input_invalidates_predictions_and_review_stays_pinned(batch, replies):
    out, _ = vision.run(batch)
    FramesApp(batch, vision=True).lock.close()
    labels = batch / "labels" / "g001-a_0000001.txt"
    labels.write_text("", "utf-8")
    with pytest.raises(ValueError, match="No complete"):
        vision.review_draft(batch)
    new, summary = vision.run(batch)
    assert out != new and summary["people"] == 2
    with pytest.raises(ReviewError, match="different suggestions"):
        FramesApp(batch, vision=True)


def test_regular_review_cannot_switch_to_machine_draft(batch, replies):
    FramesApp(batch).lock.close()
    vision.run(batch)
    with pytest.raises(ReviewError, match="Leave out"):
        FramesApp(batch, vision=True)


def test_finished_draft_is_available_offline_and_preview_keeps_full_summary(
    batch, replies, monkeypatch
):
    out, summary = vision.run(batch)
    monkeypatch.setattr(vision, "local_model", lambda: pytest.fail("started Ollama"))
    assert vision.run(batch, 1)[1]["frames"] == 1
    assert json.loads((out / "summary.json").read_text("utf-8")) == summary
    assert vision.run(batch) == (out, summary)


def test_interruption_never_publishes_partial_labels(batch, monkeypatch):
    @contextmanager
    def interrupted():
        def predict(*args):
            if (out / "predictions" / "g001-a_0000001.json").exists():
                raise TimeoutError
            return '{"A":"player","B":"referee"}'

        yield predict

    monkeypatch.setattr(vision, "local_model", interrupted)
    out = vision._source(batch)[2]
    with pytest.raises(TimeoutError):
        vision.run(batch)
    assert len(list((out / "predictions").glob("*.json"))) == 1
    assert not (out / "labels").exists() and not (out / "batch.json").exists()
    assert not (batch / "review").exists()


@pytest.mark.parametrize("problem", ["held", "time", "index", "name"])
def test_rejects_held_out_and_misidentified_frames_before_inference(batch, replies, problem):
    path = batch / "batch.json"
    info = json.loads(path.read_text("utf-8"))
    if problem == "held":
        info["group_id"] = "g001-b"
        info["frames"] = [
            {"frame_index": 6152, "timestamp_s": 205.07, "image": "g001-b_0006152.jpg"}
        ]
    elif problem == "time":
        info["frames"][0]["timestamp_s"] = 205.1
    elif problem == "index":
        info["frames"][0]["frame_index"] = 6152
    else:
        info["frames"][0]["image"] = "../g001-a_0000001.jpg"
    path.write_text(json.dumps(info), "utf-8")
    with pytest.raises((FootageError, ValueError), match="held out|not from|Invalid"):
        vision.run(batch)
    assert not replies and not vision.ROOT.exists()


def test_no_change_on_conflicting_votes_or_uncertainty():
    rows = np.array([[0], [1], [0], [2]])
    classes, notes = vision._draft(
        rows, [["referee", "player"], ["unclear", None], ["other", None], None]
    )
    assert classes == [0, 1, 0, 2] and set(notes) == {0, 1, 2}


@pytest.mark.parametrize(
    "answer", ["not JSON", "[]", "{}", '{"A":"ref"}', '{"A":"referee","B":"player"}']
)
def test_bad_reply_is_never_a_label(answer):
    with pytest.raises(ValueError):
        vision.classify(
            np.zeros((90, 160, 3), np.uint8),
            np.array([[0, 0.1, 0.2, 0.2, 0.4]]),
            lambda *args: answer,
        )


@pytest.mark.parametrize("change", ["remote_host", "remote_model", "digest", "vision"])
def test_local_worker_refuses_remote_wrong_or_nonvision_models(monkeypatch, change):
    model = {"name": local_ollama.MODEL, "digest": local_ollama.DIGEST}
    info = {"capabilities": ["vision"]}
    if change == "digest":
        model[change] = "another version"
    elif change == "vision":
        info["capabilities"] = []
    else:
        info[change] = "cloud"
    monkeypatch.setattr(
        local_ollama,
        "_api",
        lambda port, name, *args: {"models": [model]} if name == "tags" else info,
    )
    with pytest.raises(local_ollama.LocalModelError):
        local_ollama._check_model(1234)


def test_local_api_ignores_proxy_and_never_redirects(monkeypatch):
    calls = []

    class Redirect:
        status = 307

        def __init__(self, host, port, timeout):
            calls.append((host, port))

        def request(self, method, path, body, headers):
            calls.append((method, path))

        def getresponse(self):
            return self

        def close(self):
            calls.append("closed")

    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid")
    monkeypatch.setattr(local_ollama.http.client, "HTTPConnection", Redirect)
    with pytest.raises(local_ollama.LocalModelError, match="307"):
        local_ollama._api(1234, "generate", {"images": []})
    assert calls == [("127.0.0.1", 1234), ("POST", "/api/generate"), "closed"]


def test_worker_is_local_only_and_rejects_truncated_answers(monkeypatch):
    events = []

    class Server:
        def __init__(self, command, *, env, **kwargs):
            assert command == ["ollama", "serve"]
            assert env["OLLAMA_HOST"].startswith("127.0.0.1:")
            assert env["OLLAMA_NO_CLOUD"] == "1"

        def poll(self):
            return None

        def terminate(self):
            events.append("terminated")

        def wait(self, timeout):
            pass

    def api(port, endpoint, data=None, timeout=None):
        if endpoint == "version":
            return {}
        if endpoint == "tags":
            return {"models": [{"name": local_ollama.MODEL, "digest": local_ollama.DIGEST}]}
        if endpoint == "show":
            return {"capabilities": ["vision"]}
        assert endpoint == "generate" and data["model"] == local_ollama.MODEL
        if data.get("keep_alive") == 0:
            events.append("unloaded")
            return {}
        assert data["images"] == ["YWJj"] and "[img-0]" in data["prompt"]
        assert data["raw"] and not data["stream"]
        events.append(timeout)
        return {
            "done": True,
            "done_reason": "length" if len(events) > 1 else "stop",
            "response": '{"A":"player"}',
        }

    monkeypatch.setattr(local_ollama.shutil, "which", lambda exe: exe)
    monkeypatch.setattr(local_ollama.subprocess, "Popen", Server)
    monkeypatch.setattr(local_ollama, "_api", api)
    monkeypatch.setenv("OLLAMA_HOST", "https://other.invalid")
    with local_ollama.local_model() as predict:
        assert predict(b"abc", "classify", {}) == '{"A":"player"}'
        with pytest.raises(local_ollama.LocalModelError, match="Incomplete"):
            predict(b"abc", "classify", {})
    assert events == [300, 90, "unloaded", "terminated"]
