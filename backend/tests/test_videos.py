"""The coach's games: the list, deleting, re-analyzing, and the links on the results page."""

import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import pytest
from botocore.exceptions import ClientError
from sqlalchemy import event, select, text

from app import outcomes, storage
from app.db import Base, SessionLocal, engine
from app.models import Artifact, Play, User, Video
from tracking.remote import job as gpu_job

BOB = {"x-test-user": "bob"}
MP4 = b"\x00\x00\x00\x14ftypisom\x00\x00\x02\x00isom"


@pytest.fixture
def game(client, s3, gpu, finish):
    """Brings a new game into a status the way the app does, and returns its id."""

    def make(status: str, data: bytes = MP4) -> str:
        body = {"filename": f"{status}.mp4", "size_bytes": len(data)}
        vid = client.post("/uploads", json=body).json()["video_id"]
        part = client.post(f"/uploads/{vid}/parts", json={"part_numbers": [1]}).json()["parts"][0]
        s3.put(part["url"], data)
        if status == "uploading":
            return vid
        if status == "cancelled":
            assert client.delete(f"/uploads/{vid}").status_code == 204
            return vid
        confirmed = client.post(f"/uploads/{vid}/confirm")
        if status == "rejected":
            assert confirmed.status_code == 422
            return vid
        # The GPU job has uploaded its files. While "processing" it just hasn't reported yet.
        outcome = finish(gpu.requests[-1])
        if status == "failed":
            outcome.update(status="failed", error="RuntimeError: no frames")
        if status != "processing":
            _report(outcome)
        return vid

    return make


def _report(outcome: dict) -> None:
    with SessionLocal() as db:
        outcomes.apply_outcome(db, outcome)


def _games(client, **kwargs) -> list[dict]:
    resp = client.get("/videos", **kwargs)
    assert resp.status_code == 200, resp.text
    return resp.json()["videos"]


def _rows() -> dict[str, list[str]]:
    """Every row of every table."""
    tables = Base.metadata.sorted_tables
    with engine.connect() as conn:
        return {t.name: sorted(map(repr, conn.execute(select(t)))) for t in tables}


class Gate:
    """Wraps a function so that a call stops at the door until the test opens it."""

    def __init__(self, function):
        self.function = function
        self.reached, self.opened = threading.Event(), threading.Event()

    def __call__(self, *args):
        self.reached.set()
        assert self.opened.wait(10)
        return self.function(*args)


def _wait_until_blocked() -> None:
    """Returns once some session is waiting for another one's row lock."""
    waiting = text(
        "SELECT count(*) FROM pg_stat_activity"
        " WHERE datname = current_database() AND wait_event_type = 'Lock'"
    )
    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
        for _ in range(500):
            if conn.scalar(waiting):
                return
            time.sleep(0.01)
    raise AssertionError("nobody is waiting for a lock")


# --- GET /videos ---


def test_list_is_newest_first(client, db):
    alice = User(external_auth_id="alice")
    db.add(alice)
    db.flush()
    now = datetime.now(UTC)
    for days_ago in (2, 0, 1):
        db.add(
            Video(
                user_id=alice.id,
                filename=f"{days_ago} days ago.mp4",
                storage_key="",
                status="done",
                created_at=now - timedelta(days=days_ago),
            )
        )
    db.commit()

    assert [g["filename"] for g in _games(client)] == [
        "0 days ago.mp4", "1 days ago.mp4", "2 days ago.mp4"
    ]


def test_list_contents(client, game):
    done, uploading = game("done"), game("uploading")

    newest, oldest = _games(client)
    assert datetime.fromisoformat(newest.pop("created_at")) <= datetime.now(UTC)
    assert newest == {
        "id": uploading,
        "filename": "uploading.mp4",
        "status": "uploading",
        "duration_s": None,
        "job_id": None,
        "can_retry": False,
    }
    assert (oldest["id"], oldest["status"], oldest["duration_s"]) == (done, "done", 60.0)
    assert client.get(f"/jobs/{oldest['job_id']}").json()["video_id"] == done


def test_list_leaves_out_uploads_that_never_became_a_game(client, game):
    game("cancelled")
    game("rejected", data=b"this is not a video at all")
    failed = game("failed")  # it was analyzed, so the coach can look at it and try again

    assert [g["id"] for g in _games(client)] == [failed]


def test_list_offers_another_try_only_if_it_could_help(client, game, gpu, finish):
    """A film that can't be read fails every time. The words are the real job's."""
    crashed, unreadable = game("failed"), game("processing")
    error = f"{gpu_job.UNREADABLE}: moov atom not found"
    _report(finish(gpu.requests[-1], status="failed", error=error))

    assert [(g["id"], g["status"], g["can_retry"]) for g in _games(client)] == [
        (unreadable, "failed", False), (crashed, "failed", True)
    ]


def test_list_shows_the_newest_job_after_a_reanalysis(client, game):
    vid = game("done")
    (before,) = _games(client)
    job_id = client.post(f"/videos/{vid}/reprocess").json()["job_id"]

    (after,) = _games(client)
    assert (after["status"], after["job_id"]) == ("processing", job_id)
    assert before["job_id"] != job_id


def test_list_does_not_run_a_query_per_game(client, game):
    for _ in range(3):
        game("done")
    statements = []

    def record(_conn, _cursor, statement, *_):
        statements.append(statement)

    event.listen(engine, "before_cursor_execute", record)
    try:
        assert len(_games(client)) == 3
    finally:
        event.remove(engine, "before_cursor_execute", record)
    assert len(statements) == 2  # the user, then the games with their newest jobs


def test_nobody_sees_another_coachs_game(client, s3, gpu, game):
    vid = game("done")
    before = (dict(s3.objects), _rows()["videos"])

    assert _games(client, headers=BOB) == []
    assert client.get(f"/videos/{vid}/results", headers=BOB).status_code == 404
    assert client.post(f"/videos/{vid}/reprocess", headers=BOB).status_code == 404
    assert client.delete(f"/videos/{vid}", headers=BOB).status_code == 404

    assert (s3.objects, _rows()["videos"]) == before
    assert len(gpu.requests) == 1


def test_unknown_game_is_404(client):
    vid = uuid.uuid4()
    assert client.get(f"/videos/{vid}/results").status_code == 404
    assert client.post(f"/videos/{vid}/reprocess").status_code == 404
    assert client.delete(f"/videos/{vid}").status_code == 404


# --- DELETE /videos/{id} ---


@pytest.mark.parametrize(
    ("status", "cancelled"),
    [
        ("uploading", []),
        ("processing", ["fc-2"]),
        ("done", []),
        ("failed", []),
        ("cancelled", []),
    ],
)
def test_delete_removes_the_game_and_only_that_game(client, s3, gpu, game, status, cancelled):
    game("done")  # another game of the same coach
    before = (dict(s3.objects), dict(s3.uploads), _rows())
    vid = game(status)
    with SessionLocal() as db:  # nothing writes plays yet, but they must go too
        db.add(Play(video_id=vid, stage_version="v1", start_s=0, end_s=9))
        db.commit()

    resp = client.delete(f"/videos/{vid}")

    assert (resp.status_code, resp.content) == (204, b"")
    assert (s3.objects, s3.uploads, _rows()) == before
    assert gpu.cancelled == cancelled
    assert client.delete(f"/videos/{vid}").status_code == 404


def test_delete_after_a_reanalysis_removes_the_files_of_every_version(
    client, s3, gpu, game, finish
):
    vid = game("done")
    client.post(f"/videos/{vid}/reprocess")
    outcome = finish(gpu.requests[-1])
    for artifact in outcome["artifacts"]:
        artifact["stage_version"] += "-next"
    _report(outcome)
    client.post(f"/videos/{vid}/reprocess")
    finish(gpu.requests[-1])  # a third analysis has uploaded its files but not reported

    assert client.delete(f"/videos/{vid}").status_code == 204
    assert s3.objects == {}
    assert gpu.cancelled == ["fc-3"]


def test_delete_when_storage_already_dropped_the_upload(client, s3, game):
    vid = game("uploading")
    s3.uploads.clear()  # a bucket lifecycle rule aborted it

    assert client.delete(f"/videos/{vid}").status_code == 204
    assert _games(client) == []


def test_delete_can_be_repeated_after_a_storage_failure(client, s3, game, monkeypatch):
    vid = game("done")
    rows = _rows()

    def fail_halfway(keys):
        s3.delete_objects(keys[:2])
        raise ClientError({"Error": {"Code": "SlowDown"}}, "DeleteObjects")

    monkeypatch.setattr(storage, "delete_objects", fail_halfway)
    with pytest.raises(ClientError):
        client.delete(f"/videos/{vid}")
    assert s3.objects  # files are left, so the rows that name them must be too
    assert _rows() == rows

    monkeypatch.setattr(storage, "delete_objects", s3.delete_objects)
    assert client.delete(f"/videos/{vid}").status_code == 204
    assert s3.objects == {}
    assert _games(client) == []


def test_delete_waits_for_an_outcome_that_is_being_applied(
    client, s3, gpu, game, finish, monkeypatch
):
    """Otherwise the files it publishes after the delete would stay in storage forever."""
    vid = game("processing")
    copy = Gate(s3.copy_object)
    monkeypatch.setattr(storage, "copy_object", copy)

    with ThreadPoolExecutor() as pool:
        reported = pool.submit(_report, finish(gpu.requests[-1]))
        assert copy.reached.wait(10)
        deleted = pool.submit(client.delete, f"/videos/{vid}")
        _wait_until_blocked()
        copy.opened.set()
        reported.result(10)
        assert deleted.result(10).status_code == 204

    assert s3.objects == {}
    assert _rows()["videos"] == _rows()["artifacts"] == []


def test_outcome_that_arrives_during_a_delete_publishes_nothing(
    client, s3, gpu, game, finish, monkeypatch
):
    vid = game("processing")
    delete = Gate(s3.delete_objects)
    monkeypatch.setattr(storage, "delete_objects", delete)

    with ThreadPoolExecutor() as pool:
        deleted = pool.submit(client.delete, f"/videos/{vid}")
        assert delete.reached.wait(10)
        reported = pool.submit(_report, finish(gpu.requests[-1]))
        _wait_until_blocked()
        delete.opened.set()
        assert deleted.result(10).status_code == 204
        reported.result(10)

    assert s3.objects == {}
    assert _rows()["videos"] == _rows()["artifacts"] == []


def test_delete_during_a_launch_does_not_leave_the_job_running(
    client, s3, gpu, game, monkeypatch
):
    """The delete can't cancel a job without a call id yet. Its lock on the job makes the
    launcher wait, find the job gone, and cancel it."""
    vid = game("done")
    spawn, delete = Gate(gpu._spawn), Gate(s3.delete_objects)
    monkeypatch.setattr(gpu, "_spawn", spawn)
    monkeypatch.setattr(storage, "delete_objects", delete)

    with ThreadPoolExecutor() as pool:
        launched = pool.submit(client.post, f"/videos/{vid}/reprocess")
        assert spawn.reached.wait(10)
        deleted = pool.submit(client.delete, f"/videos/{vid}")
        assert delete.reached.wait(10)
        spawn.opened.set()
        _wait_until_blocked()
        delete.opened.set()
        assert deleted.result(10).status_code == 204
        launched.result(10)

    assert gpu.cancelled == ["fc-2"]
    assert s3.objects == {}


# --- POST /videos/{id}/reprocess ---


@pytest.mark.parametrize("status", ["done", "failed"])
def test_reprocess_starts_a_new_job_for_the_stored_video(client, gpu, game, status):
    vid = game(status)
    resp = client.post(f"/videos/{vid}/reprocess")

    assert resp.status_code == 200, resp.text
    first, second = gpu.requests
    assert (second["job_id"], second["video_id"]) == (resp.json()["job_id"], vid)
    assert second["video_url"] == first["video_url"]
    assert first["job_id"] != second["job_id"]


@pytest.mark.parametrize("status", ["uploading", "processing"])
def test_reprocess_is_refused_while_the_game_is_busy(client, gpu, game, status):
    vid = game(status)
    launched = len(gpu.requests)

    assert client.post(f"/videos/{vid}/reprocess").status_code == 409
    assert len(gpu.requests) == launched


@pytest.mark.parametrize("status", ["done", "failed", "cancelled"])
def test_reprocess_is_refused_when_the_file_is_gone(client, s3, gpu, game, status):
    vid = game(status)
    s3.objects.pop(storage.raw_key(vid), None)
    launched = len(gpu.requests)

    assert client.post(f"/videos/{vid}/reprocess").status_code == 409
    assert len(gpu.requests) == launched
    with SessionLocal() as db:
        assert db.get(Video, uuid.UUID(vid)).status != "processing"


def test_double_clicking_reprocess_starts_one_job(client, s3, gpu, game, monkeypatch):
    vid = game("done")
    check = Gate(s3.object_exists)
    monkeypatch.setattr(storage, "object_exists", check)

    with ThreadPoolExecutor() as pool:
        first = pool.submit(client.post, f"/videos/{vid}/reprocess")
        assert check.reached.wait(10)
        second = pool.submit(client.post, f"/videos/{vid}/reprocess")
        _wait_until_blocked()
        check.opened.set()
        assert (first.result(10).status_code, second.result(10).status_code) == (200, 409)
    assert len(gpu.requests) == 2  # the first analysis and one more


# --- overlay_url in GET /videos/{id}/results ---


def test_results_have_no_overlay_before_the_first_analysis(client, game):
    results = client.get(f"/videos/{game('processing')}/results").json()
    assert results["status"] == "processing"
    assert results["overlay_url"] is None


def test_results_link_the_overlay(client, db, game):
    vid = game("done")
    key = db.scalar(select(Artifact.storage_key).where(Artifact.type == "overlay"))

    results = client.get(f"/videos/{vid}/results").json()
    assert results == {
        "video_id": vid,
        "status": "done",
        "video_url": f"https://s3.test/videos/{vid}/raw.mp4",
        "overlay_url": f"https://s3.test/{key}",
        "plays": [],
    }


def test_results_link_the_newest_of_several_overlays(client, db, game):
    vid, other = game("processing"), game("processing")
    now = datetime.now(UTC)
    for video_id, stage_version, type_, hours_ago in (
        (vid, "v1", "overlay", 3),
        (vid, "v3", "overlay", 1),
        (vid, "v2", "overlay", 2),
        (vid, "v3", "tracks", 0),
        (other, "v4", "overlay", 0),
    ):
        db.add(
            Artifact(
                video_id=video_id,
                stage="overlay",
                stage_version=stage_version,
                type=type_,
                storage_key=f"{stage_version}/{type_}.json",
                created_at=now - timedelta(hours=hours_ago),
            )
        )
    db.commit()

    results = client.get(f"/videos/{vid}/results").json()
    assert results["overlay_url"] == "https://s3.test/v3/overlay.json"
