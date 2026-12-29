import http.client
import json
import os
import shutil
import subprocess
import sys
import threading

import numpy as np
import pytest

from tracking.labeling import BACKEND_DIR, corrected_import
from tracking.review import frames, serve
from tracking.review.frames import FramesApp, ReviewError
from tracking.review.serve import (
    App,
    BadRequest,
    FolderInUse,
    Server,
    lock_folder,
    save_json,
)


class Client:
    """Requests as a browser sends them, with every header under the test's control."""

    def __init__(self, port):
        self.port = port

    def request(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            connection.request(method, path, body, headers or {})
            response = connection.getresponse()
            return response.status, response.headers, response.read()
        finally:
            connection.close()

    def get(self, path, **headers):
        return self.request("GET", path, headers=headers)

    def post(self, path, data, **headers):
        status, _, body = self.request(
            "POST", path, json.dumps(data), {"X-Review": "1", **headers}
        )
        return status, json.loads(body)


@pytest.fixture
def start():
    servers = []

    def run(app):
        server = Server(app, 0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return Client(server.server_port)

    yield run
    for server in servers:
        server.shutdown()
        server.server_close()


# --------------------------------------------------------------------------- server


class EchoApp(App):
    page = "frames.html"

    def __init__(self):
        self.posts = []

    def get(self, path, query):
        if path == "picture":
            return b"\xff\xd8", "image/jpeg"
        if path == "broken":
            raise RuntimeError("disk on fire")
        if path == "locked":
            os.replace("C:/work/a.json.tmp", "C:/work/a.json")
        return {"path": path, "query": query}

    def post(self, path, body):
        if path == "refuse":
            raise BadRequest("not like this")
        self.posts.append((path, body))
        return {"ok": True}


def test_server_passes_requests_to_the_app(start):
    app = EchoApp()
    client = start(app)
    status, headers, body = client.get("/api/a/b?x=1&y=")
    assert (status, json.loads(body)) == (200, {"path": "a/b", "query": {"x": "1", "y": ""}})
    assert "default-src 'self'" in headers["Content-Security-Policy"]
    assert headers["Cross-Origin-Resource-Policy"] == "same-origin"
    assert headers["Cache-Control"] == "no-store"
    status, headers, body = client.get("/api/picture")
    assert (status, headers["Content-Type"], body) == (200, "image/jpeg", b"\xff\xd8")
    assert client.post("/api/save", {"a": 1}) == (200, {"ok": True})
    assert app.posts == [("save", {"a": 1})]


def test_server_reports_refusals_and_crashes_to_the_page(start, capsys, monkeypatch):
    def locked(source, target):
        raise PermissionError(13, "used by another process", source, None, target)

    monkeypatch.setattr(os, "replace", locked)
    client = start(EchoApp())
    answer = client.get("/api/locked")
    assert (answer[0], json.loads(answer[2])) == (
        500, {"error": "Another program has a.json open"},
    )
    assert client.post("/api/refuse", {}) == (400, {"error": "not like this"})
    assert client.post("/api/save", [1])[0] == 400
    assert client.request("POST", "/api/save", "{", {"X-Review": "1"})[0] == 400
    status, _, body = client.get("/api/broken")
    assert status == 500 and "disk on fire" in json.loads(body)["error"]
    assert "disk on fire" in capsys.readouterr().err


def test_server_refuses_other_websites(start):
    app = EchoApp()
    client = start(app)
    for host in ("evil.example", f"evil.example:{client.port}", "127.0.0.1", "127.0.0.1:1"):
        assert client.get("/api/picture", Host=host)[0] == 403
        assert client.get("/", Host=host)[0] == 403
        assert client.post("/api/save", {}, Host=host)[0] == 403
    assert client.get("/api/x", Host=f"localhost:{client.port}")[0] == 200
    assert client.request("POST", "/api/save", "{}", {"Content-Type": "text/plain"})[0] == 403
    # The question a browser asks before it sends our header from another site.
    status, headers, _ = client.request("OPTIONS", "/api/save", headers={"Origin": "http://x"})
    assert status >= 400 and "Access-Control-Allow-Origin" not in headers
    assert app.posts == []


def test_server_serves_only_page_files(start):
    client = start(EchoApp())
    status, headers, _ = client.get("/common.js")
    assert (status, headers["Content-Type"]) == (200, "text/javascript; charset=utf-8")
    for path in ("/serve.py", "/../review/common.js", "/..%2Fconfig.py", "/%2e%2e/config.py",
                 "/..\\config.py", "/C:/Windows/win.ini", "//common.js/../serve.py", "/nothing.js"):
        assert client.get(path)[0] == 404, path


def test_save_json_waits_for_a_locked_file_and_never_leaves_half(tmp_path, monkeypatch):
    monkeypatch.setattr(serve, "RETRY_DELAYS_S", (0, 0))
    target = tmp_path / "review" / "a.json"
    save_json(target, {"n": 1})
    real, failures = os.replace, [PermissionError("locked"), PermissionError("locked")]

    def locked(source, destination):
        if failures:
            raise failures.pop()
        real(source, destination)

    monkeypatch.setattr(os, "replace", locked)
    save_json(target, {"n": 2})
    assert json.loads(target.read_text("utf-8")) == {"n": 2}
    failures.extend([PermissionError("locked")] * 3)
    with pytest.raises(PermissionError):
        save_json(target, {"n": 3})
    assert json.loads(target.read_text("utf-8")) == {"n": 2}
    with pytest.raises(ValueError):
        save_json(target, {"n": float("nan")})
    assert json.loads(target.read_text("utf-8")) == {"n": 2}


HOLD = """
import sys, time
from pathlib import Path
from tracking.review.serve import lock_folder
handle = lock_folder(Path(sys.argv[1]))
print("locked", flush=True)
time.sleep(60)
"""


def test_a_folder_belongs_to_one_process_until_it_ends(tmp_path):
    folder = tmp_path / "review"
    other = subprocess.Popen([sys.executable, "-c", HOLD, str(folder)], cwd=BACKEND_DIR,
                             stdout=subprocess.PIPE, text=True)
    try:
        assert other.stdout.readline() == "locked\n"
        with pytest.raises(FolderInUse, match="already open") as refusal:
            lock_folder(folder)
        assert str(folder) in str(refusal.value)
    finally:
        other.kill()  # as in a crash: nothing gets to clean up
        other.communicate()
    lock_folder(folder).close()
    lock_folder(folder).close()


def test_a_second_server_on_the_same_port_is_refused(start, monkeypatch):
    client = start(EchoApp())
    monkeypatch.setattr(Server, "serve_forever", lambda self: pytest.fail("a second server"))
    with pytest.raises(SystemExit, match="already running"):
        serve.serve(EchoApp(), client.port, open_browser=False)


# --------------------------------------------------------------------------- frames

# Numbers that a detour through pixels would change in the last digits.
LABELS = [
    "0 0.170940 0.385205 0.054098 0.148695",
    "1 0.704621 0.723203 0.088392 0.164201",
    "0 0.500001 0.333333 0.035351 0.137037",
]


@pytest.fixture
def make_batch(tmp_path):
    """A batch of ``count`` frames with the same three boxes. No real pictures: not decoded."""

    def make(count=4, group="g001-a", classes=("player", "referee"), labels=None, name="batch"):
        batch = tmp_path / name
        (batch / "images").mkdir(parents=True)
        (batch / "labels").mkdir()
        lines = labels or [LABELS] * count
        for i in range(count):
            (batch / "images" / f"{group}_{i:07d}.jpg").write_bytes(b"jpeg %d" % i)
            text = "".join(f"{line}\n" for line in lines[i])
            (batch / "labels" / f"{group}_{i:07d}.txt").write_text(text, "utf-8")
        (batch / "data.yaml").write_text(f"names: [{', '.join(classes)}]\n", "utf-8")
        video = {"sha256": "ab" * 32, "width": 1920, "height": 1080}
        (batch / "batch.json").write_text(json.dumps({"group_id": group, "video": video}), "utf-8")
        return batch

    return make


def stem(i, group="g001-a"):
    return f"{group}_{i:07d}"


def page_frame(app, name):
    return next(f for f in app.get("batch", {})["frames"] if f["stem"] == name)


def save(app, name, tab="t1", **change):
    frame = page_frame(app, name)
    body = {key: frame[key] for key in ("stem", "rev", "boxes", "confirmed", "seconds")}
    return app.post("save", {**body, "tab": tab, **change})


def restart(app):
    """The same batch in a new process, as far as the page can tell."""
    app.lock.close()
    return FramesApp(app.batch)


def confirm_all(app, **change):
    for name in app.order:
        save(app, name, confirmed=True, **change)


def test_untouched_boxes_are_written_as_they_came(make_batch, start):
    batch = make_batch(3)
    before = {p: p.read_bytes() for p in batch.rglob("*") if p.is_file()}
    client = start(FramesApp(batch))
    for frame in json.loads(client.get("/api/batch")[2])["frames"]:
        status, reply = client.post(
            "/api/save", {**{k: frame[k] for k in ("stem", "rev")},
                          "boxes": [] if frame["stem"] == stem(2) else frame["boxes"],
                          "confirmed": True, "seconds": 3.5, "tab": "t"},
        )
        assert (status, reply["rev"]) == (200, 1)
    for name in (stem(0), stem(1)):
        written = (batch / "corrected" / "labels" / f"{name}.txt").read_text("utf-8")
        assert written.splitlines() == LABELS
    record = corrected_import(batch / "corrected" / "labels")
    assert (record["kind"], record["group_id"], record["batch"]) == ("review", "g001-a", "batch")
    assert {p: p.read_bytes() for p in before} == before


def test_corrected_exists_only_while_every_frame_is_confirmed(make_batch):
    batch = make_batch(3)
    app = FramesApp(batch)
    corrected = batch / "corrected"
    save(app, stem(0), confirmed=True)
    save(app, stem(1), confirmed=True)
    assert not corrected.exists()
    save(app, stem(2), confirmed=True, boxes=[])
    assert corrected_import(corrected / "labels")["label_files"] == 3

    save(app, stem(1), confirmed=True, seconds=9)  # the same again changes nothing
    assert corrected_import(corrected / "labels")
    save(app, stem(1), confirmed=False)  # reopened
    assert not corrected.exists()
    save(app, stem(1), confirmed=True, boxes=[])
    assert (corrected / "labels" / f"{stem(1)}.txt").read_text("utf-8") == ""
    boxes = page_frame(app, stem(0))["boxes"]
    # Changed and confirmed again before the page sent the change: one save, new labels.
    save(app, stem(0), boxes=boxes[1:], confirmed=True)
    written = (corrected / "labels" / f"{stem(0)}.txt").read_text("utf-8")
    assert written.splitlines() == LABELS[1:]
    save(app, stem(0), boxes=boxes[:2], confirmed=False)  # changed
    assert not corrected.exists()


def test_work_goes_on_after_a_restart_or_a_crash(make_batch):
    batch = make_batch(3)
    app = FramesApp(batch, blind=1)
    boxes = page_frame(app, app.order[0])["boxes"]
    save(app, app.order[0], confirmed=True, boxes=boxes[1:], seconds=12.0)
    again = restart(app)
    assert again.get("batch", {}) == app.get("batch", {})
    assert (again.blind, again.stats) == (app.blind, app.stats)
    confirm_all(again)
    labels = batch / "corrected" / "labels"
    written = corrected_import(labels)["labels_sha256"]

    # Killed while corrected/ was written or removed: the record is gone, some labels too.
    (batch / "corrected" / "import.json").unlink()
    (labels / f"{stem(0)}.txt").write_text("", "utf-8")
    (labels / f"{stem(1)}.txt").unlink()
    restart(again)
    assert corrected_import(labels)["labels_sha256"] == written


def contents(folder):
    return {p: p.read_bytes() for p in folder.rglob("*") if p.is_file() and p.name != "lock"}


@pytest.mark.parametrize("change", ["older frame", "other boxes", "label edited", "no record"])
def test_finished_labels_that_differ_from_the_work_are_never_deleted(make_batch, change):
    batch = make_batch(3)
    app = FramesApp(batch)
    box = {"cls": 0, "box": [0.5, 0.5, 0.1, 0.1], "from": None}
    confirm_all(app, boxes=[box])
    app.lock.close()
    path = batch / "review" / "frames" / f"{stem(0)}.json"
    frame = json.loads(path.read_text("utf-8"))
    if change in ("older frame", "no record"):
        save_json(path, {**frame, "confirmed": False})
    if change == "other boxes":
        save_json(path, {**frame, "boxes": [{**box, "box": [0.5, 0.5001, 0.1, 0.1]}]})
    if change == "label edited":
        label = batch / "corrected" / "labels" / f"{stem(1)}.txt"
        label.write_text(LABELS[0] + "\n", "utf-8")
    if change == "no record":
        (batch / "corrected" / "import.json").unlink()
    before = contents(batch)
    with pytest.raises(ReviewError, match="move .*corrected"):
        FramesApp(batch)
    assert contents(batch) == before
    # Moved away on purpose: the page goes on with the work as it is.
    (batch / "corrected").rename(batch / "kept")
    FramesApp(batch)


def test_a_second_page_on_the_same_batch_is_refused(make_batch):
    batch = make_batch(2)
    app = FramesApp(batch)
    save(app, stem(0), confirmed=True, boxes=[])
    with pytest.raises(FolderInUse, match="already open"):
        FramesApp(batch)
    restart(app)


@pytest.mark.parametrize("left", ["nothing", "an empty folder", "the plan only"])
def test_opening_without_review_history_preserves_finished_labels(make_batch, left):
    batch = make_batch(2)
    app = FramesApp(batch)
    confirm_all(app, boxes=[])
    original = corrected_import(app.corrected / "labels")
    assert original
    app.lock.close()
    app.review.rename(batch / "backup")
    if left != "nothing":
        app.review.mkdir()
    if left == "the plan only":
        shutil.copy(batch / "backup" / "review.json", app.review)
    before = contents(batch)
    with pytest.raises(ReviewError, match="move .*corrected"):
        FramesApp(batch)
    assert contents(batch) == before
    assert app.review.exists() == (left != "nothing")  # so that the real one can be put back
    if app.review.exists():
        shutil.rmtree(app.review)
    (batch / "backup").rename(app.review)
    FramesApp(batch)
    assert corrected_import(app.corrected / "labels") == original


def test_blind_frames_alone_cannot_certify_untouched_suggestions(make_batch):
    app = FramesApp(make_batch(4), blind=1)
    for name in app.order:
        result = save(app, name, confirmed=True)
    assert "unchanged" in result["notice"]
    assert not app.corrected.exists()
    assert len(app.stats) == 3
    first = next(stem for stem in app.order if stem not in app.blind)
    save(app, first, boxes=[], confirmed=True)
    confirm_all(app)
    assert corrected_import(app.corrected / "labels")


def test_an_old_tab_cannot_overwrite_newer_work(make_batch):
    batch = make_batch(1)
    app = FramesApp(batch)
    boxes = page_frame(app, stem(0))["boxes"]
    save(app, stem(0), tab="new", boxes=boxes[:1])
    with pytest.raises(BadRequest, match="another tab"):
        save(app, stem(0), tab="old", rev=0, boxes=boxes)
    assert len(page_frame(app, stem(0))["boxes"]) == 1
    # The answer got lost, for example because the server was stopped: the same tab repeats.
    app = restart(app)
    assert save(app, stem(0), tab="new", rev=0, boxes=boxes[:2])["rev"] == 2
    save(app, stem(0), tab="old", boxes=boxes)  # with the present revision, after a reload


def test_bad_saves_are_refused_and_change_nothing(make_batch, start):
    batch = make_batch(2)
    app = FramesApp(batch, blind=1)
    client = start(app)
    (seen,), (blind,) = [s for s in app.order if s not in app.blind], app.blind
    good = {"cls": 0, "box": [0.5, 0.5, 0.1, 0.1], "from": None}
    bad = [
        {**good, "box": [0.04, 0.5, 0.1, 0.1]}, {**good, "box": [0.5, 0.97, 0.1, 0.1]},
        {**good, "box": [0.5, 0.5, 0, 0.1]}, {**good, "box": [0.5, 0.5, 0.1, 1e-7]},
        {**good, "box": [0.5, 0.5, -0.1, 0.1]}, {**good, "box": [0.5, 0.5, 0.1]},
        {**good, "box": [float("nan"), 0.5, 0.1, 0.1]}, {**good, "box": ["1", 0.5, 0.1, 0.1]},
        {**good, "cls": 2}, {**good, "cls": -1}, {**good, "cls": True}, {**good, "from": 3},
        {"cls": 0}, 5,
    ]
    before = app.get("batch", {})
    base = {"stem": seen, "rev": 0, "tab": "t", "confirmed": True, "seconds": 1}
    for box in bad:
        assert client.post("/api/save", {**base, "boxes": [box]})[0] == 400, box
    twice = [{**good, "from": 0}, {**good, "from": 0}]
    for change in (
        {"boxes": twice}, {"boxes": None}, {"boxes": [], "stem": "g001-a_0000009"},
        {"boxes": [], "stem": "../batch"}, {"boxes": [], "stem": [1]},
        {"boxes": [], "seconds": -1}, {"boxes": [], "seconds": None},
        {"boxes": [{**good, "from": 0}], "stem": blind},
    ):
        assert client.post("/api/save", {**base, **change})[0] == 400, change
    assert app.get("batch", {}) == before
    assert list((batch / "review").glob("frames/*")) == []


def test_pictures_come_only_from_the_batch(make_batch, start):
    batch = make_batch(1)
    client = start(FramesApp(batch))
    assert client.get(f"/api/image?stem={stem(0)}")[2] == b"jpeg 0"
    for name in ("", "g001-a_0000001", "../batch", "..%2Fbatch.json", f"../images/{stem(0)}",
                 f"{stem(0)}.jpg", str(batch / "images" / stem(0))):
        assert client.get(f"/api/image?stem={name}")[0] == 400, name
    assert client.get("/api/image")[0] == 400


def test_blind_frames_show_nothing_of_the_model(make_batch):
    app = FramesApp(make_batch(20), blind=4)
    page = [f for f in app.get("batch", {})["frames"] if f["blind"]]
    assert len(page) == 4
    for frame in page:
        assert (frame["boxes"], frame["suggestions"], frame["hints"]) == ([], [], [])
    places = [app.order.index(name) for name in sorted(app.blind, key=app.order.index)]
    assert places == [2, 7, 12, 17]


def test_held_out_groups_get_blind_frames_by_default(make_batch, monkeypatch):
    monkeypatch.setattr(frames, "load_quarantine", lambda: frozenset({"g009"}))
    assert len(FramesApp(make_batch(8, group="g009", name="a")).blind) == 5
    assert len(FramesApp(make_batch(3, group="g009", name="b")).blind) == 3
    assert len(FramesApp(make_batch(8, name="c")).blind) == 0
    batch = make_batch(8, group="g009", name="d")
    again = restart(FramesApp(batch, blind=2))
    assert len(again.blind) == 2
    again.lock.close()
    with pytest.raises(ReviewError, match="2 blind frames"):
        FramesApp(batch, blind=3)
    with pytest.raises(ReviewError, match="between 0 and 8"):
        FramesApp(make_batch(8, name="e"), blind=9)


def pixels(line):
    _, cx, cy, w, h = map(float, line.split())
    return [(cx - w / 2) * 1920, (cy - h / 2) * 1080, (cx + w / 2) * 1920, (cy + h / 2) * 1080]


def test_doubtful_frames_come_first_with_their_reasons(make_batch):
    labels = [LABELS, LABELS, LABELS[:1], LABELS]  # the third has far fewer people
    batch = make_batch(4, labels=[*labels[:2], [], labels[3]])
    with (batch / "prelabels.jsonl").open("w", encoding="utf-8") as handle:
        for i, scores in enumerate([(0.9, 0.9, 0.9), (0.9, 0.3, 0.9), (), (0.9, 0.9, 0.9)]):
            rows = [[*pixels(line), score, int(line[0])] for line, score in zip(LABELS, scores)]
            handle.write(json.dumps({"image": f"{stem(i)}.jpg", "boxes_xyxy_conf_cls": rows}))
            handle.write("\n")
    app = FramesApp(batch)
    assert app.order == [stem(2), stem(1), stem(0), stem(3)]
    assert page_frame(app, stem(2))["hints"] == ["0 people suggested, usually 3"]
    doubts = [(s["score"], s["doubts"]) for s in page_frame(app, stem(1))["suggestions"]]
    assert doubts == [(0.9, []), (0.3, ["low score"]), (0.9, [])]


def test_teacher_batches_keep_their_ranking_and_reasons(make_batch):
    classes = ("player", "referee", "basketball")
    ball = "2 0.400000 0.400000 0.010000 0.018000"
    batch = make_batch(2, classes=classes, labels=[LABELS, [*LABELS, ball]])
    flags = [["role_ambiguous", "small", "low_score"], ["referee"], ["v1_only"], ["ball_low"]]
    with (batch / "prelabels.jsonl").open("w", encoding="utf-8") as handle:
        for i, lines in enumerate([LABELS, [*LABELS, ball]]):
            boxes = [{"cls": int(line[0]), "xyxy": pixels(line), "score": 0.4, "flags": f}
                     for line, f in zip(lines, flags)]
            handle.write(json.dumps({"image": f"{stem(i)}.jpg", "boxes": boxes}) + "\n")
    (batch / "review.csv").write_text(
        f"rank,image,review_score\n1,{stem(1)}.jpg,9\n2,{stem(0)}.jpg,1\n", "utf-8"
    )
    app = FramesApp(batch)
    assert app.order == [stem(1), stem(0)]
    assert [s["doubts"] for s in page_frame(app, stem(1))["suggestions"]] == [
        ["player or referee?", "low score"], [], ["seen by one model only"], ["low score"],
    ]
    assert page_frame(app, stem(0))["hints"] == ["No ball suggested"]
    moved = page_frame(app, stem(0))["boxes"]
    moved[0] = {**moved[0], "box": [0.2, 0.4, 0.05, 0.15]}
    save(app, stem(0), boxes=moved)
    confirm_all(app)
    record = corrected_import(batch / "corrected" / "labels")
    assert record["export_names"] == list(classes)
    assert record["boxes"] == {"player": 4, "referee": 2, "basketball": 1}


def test_summary_counts_the_changes_and_compares_blind_frames(make_batch):
    app = FramesApp(make_batch(4), blind=2)
    seen = [name for name in app.order if name not in app.blind]
    first, second, third = page_frame(app, seen[0])["boxes"]
    drawn = {"cls": 0, "box": [0.9, 0.9, 0.1, 0.1], "from": None}
    shifted = {**second, "box": [second["box"][0] + 0.01, *second["box"][1:]]}
    save(app, seen[0], confirmed=True, seconds=10, boxes=[{**first, "cls": 1}, shifted, drawn])
    save(app, seen[1], confirmed=False, seconds=50, boxes=[])  # not confirmed: doesn't count
    # The person finds two of the model's three boxes, and one that the model missed.
    alone = [{**box, "from": None} for box in (first, third)]
    for name in app.blind:
        save(app, name, confirmed=True, seconds=30, boxes=[*alone, drawn])
    summary = json.loads((app.review / "summary.json").read_text("utf-8"))
    assert (summary["frames"], summary["confirmed"]) == (4, 3)
    assert summary["seconds"]["median_per_frame"] == 30
    assert summary["boxes"] == {
        "suggested": 3, "unchanged": 0, "added": 1, "deleted": 1, "moved": 1, "reclassed": 1,
    }
    blind = summary["blind_comparison"]["blind"]
    assert (blind["frames"], blind["boxes_per_frame"], blind["seconds_per_frame"]) == (2, 3, 30)
    assert blind["model_boxes_confirmed"] == blind["labels_the_model_had"] == 0.6667
    assert blind["mean_iou"] == 1
    other = summary["blind_comparison"]["with_suggestions"]
    assert (other["model_boxes_confirmed"], other["frames"]) == (0.3333, 1)


def test_finished_labels_carry_how_carefully_they_were_checked(make_batch):
    app = FramesApp(make_batch(4), blind=1)
    seen = [name for name in app.order if name not in app.blind]
    first, second, third = page_frame(app, seen[0])["boxes"]
    # One box moved and given another class, one deleted: 1 of 3 is left as it was.
    changed = {**second, "cls": 0, "box": [second["box"][0] + 0.01, *second["box"][1:]]}
    assert second["cls"] != 0
    save(app, seen[0], confirmed=True, seconds=20, boxes=[first, changed])
    for name in seen[1:]:
        save(app, name, confirmed=True, seconds=0.3)
    save(app, *app.blind, confirmed=True, seconds=30, boxes=[{**third, "from": None}])
    record = corrected_import(app.corrected / "labels")
    assert record["review"] == app.summary()
    assert record["review"]["boxes"]["unchanged"] == 1 + 3 + 3
    assert sum(record["boxes"].values()) == 2 + 3 + 3 + 1
    assert record["review"]["seconds"]["median_per_frame"] == pytest.approx(10.2, abs=0.11)
    assert record["blind_frames"] == sorted(app.blind) and record["review_seconds"] == 50.6


def test_time_left_goes_by_the_recent_pace(make_batch, monkeypatch):
    monkeypatch.setattr(frames, "PACE_FRAMES", 10)
    app = FramesApp(make_batch(30))
    for i, name in enumerate(app.order[:20]):
        assert app.get("batch", {})["seconds_left"] is None
        save(app, name, confirmed=True, seconds=100 if i < 10 else 6)
        app.frames[name]["confirmed_utc"] = f"2026-01-01T00:00:{i:02d}+00:00"
    assert app.get("batch", {})["seconds_left"] == 60


def test_batches_that_cannot_be_reviewed_say_why(make_batch, tmp_path):
    with pytest.raises(ReviewError, match="not a labeling batch"):
        FramesApp(tmp_path)
    batch = make_batch(2)
    (batch / "data.yaml").rename(batch / "x")
    with pytest.raises(ReviewError, match="teacher"):
        FramesApp(batch)
    (batch / "x").rename(batch / "data.yaml")
    (batch / "corrected").mkdir()
    record = batch / "corrected" / "import.json"
    record.write_text('{"kind": "cvat_import"}', "utf-8")
    with pytest.raises(ReviewError, match="another tool"):
        FramesApp(batch)
    assert record.exists()
    record.unlink()
    FramesApp(batch).lock.close()
    (batch / "images" / f"{stem(1)}.jpg").unlink()
    with pytest.raises(ReviewError, match="not the ones"):
        FramesApp(batch)


def test_matching_is_one_to_one_and_by_class():
    box = [0.5, 0.5, 0.2, 0.2]
    suggested = np.array([[0, *box], [0, *box], [1, 0.1, 0.1, 0.1, 0.1]])
    labels = np.array([[0, *box], [0, 0.1, 0.1, 0.1, 0.1]])
    assert frames.match(suggested, labels) == [pytest.approx(1)]
    assert frames.match(suggested[:0], labels) == []
