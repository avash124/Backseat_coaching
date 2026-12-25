"""Applying what the GPU job reports: against real Postgres, with an in-memory bucket."""

import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from unittest.mock import ANY

import pytest
from botocore.exceptions import ClientError, EndpointConnectionError
from sqlalchemy import event, select, text
from sqlalchemy.exc import OperationalError

from app import launcher, outcomes, storage
from app.db import Base, SessionLocal, engine
from app.models import Artifact, Job, Track, User, Video

# The versions that conftest's `finish` reports.
TRACKING = "decode1.detect1.track1.post1"
OVERLAY = f"{TRACKING}.overlay-1"
STARTED = datetime(2026, 1, 2, tzinfo=UTC)


@pytest.fixture
def video(db, s3) -> Video:
    """Alice's uploaded game."""
    user = User(external_auth_id="alice")
    db.add(user)
    db.flush()
    video = Video(user_id=user.id, storage_key="", filename="game.mp4", size_bytes=4)
    db.add(video)
    db.flush()
    video.storage_key = storage.raw_key(str(video.id))
    db.commit()
    s3.objects[video.storage_key] = b"film"
    return video


@pytest.fixture
def analyze(finish):
    """Start a job on a video and let the GPU finish it. Returns the outcome, not applied yet."""

    def _analyze(video: Video, **changes) -> dict:
        with SessionLocal() as db:
            db.get(Video, video.id).status = "processing"
            job = Job(
                video_id=video.id, status="processing", modal_call_id="fc-1", started_at=STARTED
            )
            db.add(job)
            db.commit()
        uploads = {
            name: {"url": storage.presigned_put(storage.staging_key(str(job.id), name), headers)}
            for name, headers in launcher.ARTIFACTS.items()
        }
        request = {"job_id": str(job.id), "video_id": str(video.id), "uploads": uploads}
        return finish(request, **changes)

    return _analyze


def _apply(outcome: dict) -> None:
    """In a session of its own, as each request has."""
    with SessionLocal() as db:
        outcomes.apply_outcome(db, outcome)


def _rows(model) -> list[dict]:
    with engine.connect() as conn:
        rows = [dict(row) for row in conn.execute(select(model.__table__)).mappings()]
    return sorted(rows, key=lambda row: str(row["id"]))


def _row(model, row_id) -> dict:
    return next(row for row in _rows(model) if str(row["id"]) == str(row_id))


def _status(outcome: dict) -> tuple[str, str]:
    job = _row(Job, outcome["job_id"])
    return job["status"], _row(Video, job["video_id"])["status"]


def _database() -> dict:
    return {mapper.class_.__name__: _rows(mapper.class_) for mapper in Base.registry.mappers}


def _staged(outcome: dict) -> set[str]:
    return {storage.staging_key(outcome["job_id"], name) for name in launcher.ARTIFACTS}


def _published(s3) -> set[str]:
    """Every file that belongs to a video, apart from the film itself."""
    return {k for k in s3.objects if not k.startswith("staging/") and not k.endswith("/raw.mp4")}


def _overlays_newest_first() -> list[str]:
    overlays = [row for row in _rows(Artifact) if row["type"] == "overlay"]
    overlays.sort(key=lambda row: row["created_at"], reverse=True)
    return [row["stage_version"] for row in overlays]


def _wait_for_blocked_session() -> None:
    """Return once some session of this database is waiting for a row lock."""
    waiting = text(
        "SELECT count(*) FROM pg_stat_activity"
        " WHERE datname = current_database() AND wait_event_type = 'Lock'"
    )
    deadline = time.monotonic() + 10
    with engine.connect() as conn:
        # Within one transaction, pg_stat_activity would keep showing its first answer.
        conn.execution_options(isolation_level="AUTOCOMMIT")
        while not conn.scalar(waiting):
            assert time.monotonic() < deadline, "no session is waiting for a lock"
            time.sleep(0.01)


# --- Succeeded -----------------------------------------------------------------------------


def test_success_writes_every_file_row_and_column(s3, video, analyze):
    outcome = analyze(video)
    job_id = outcome["job_id"]
    job_before, video_before = _row(Job, job_id), _row(Video, video.id)
    applied_after = datetime.now(UTC)

    _apply(outcome)

    folder = f"videos/{video.id}"
    tracks_key = f"{folder}/postprocess/{TRACKING}/tracks.json"
    summary_key = f"{folder}/postprocess/{TRACKING}/tracking_summary.json"
    overlay_key = f"{folder}/overlay/{OVERLAY}/overlay.json"
    # Everything in the bucket: published under its version, and nothing staged is left.
    assert s3.objects == {
        f"{folder}/raw.mp4": b"film",
        tracks_key: b"new tracks.json",
        summary_key: b"new tracking_summary.json",
        overlay_key: b"new overlay.json",
    }

    def artifact(stage, version, kind, key, size):
        return {
            "id": ANY, "created_at": ANY, "video_id": video.id, "stage": stage,
            "stage_version": version, "type": kind, "storage_key": key,
            "meta": {"bytes": size, "job_id": job_id},
        }  # fmt: skip

    artifacts = _rows(Artifact)
    assert sorted(artifacts, key=lambda row: row["type"]) == [
        artifact("overlay", OVERLAY, "overlay", overlay_key, 16),
        artifact("postprocess", TRACKING, "tracking_summary", summary_key, 25),
        artifact("postprocess", TRACKING, "tracks", tracks_key, 15),
    ]
    assert all(row["created_at"] >= applied_after for row in artifacts)

    def track(track_id, kind, start_s, end_s):
        return {
            "id": ANY, "video_id": video.id, "stage_version": TRACKING, "track_id": track_id,
            "kind": kind, "start_s": start_s, "end_s": end_s,
            "team": None, "jersey_number": None, "player_name": None,
        }  # fmt: skip

    assert sorted(_rows(Track), key=lambda row: row["track_id"]) == [
        track(0, "player", 0.0, 41.5),
        track(3, "referee", 2.0, 60.0),
    ]

    assert _row(Video, video.id) == {
        **video_before,
        "status": "done",
        "width": 1920,
        "height": 1080,
        "fps": 30.0,
        "duration_s": 60.0,
    }
    job = _row(Job, job_id)
    assert job == {
        **job_before,
        "status": "done",
        "pipeline_version": OVERLAY,
        "error": None,
        "stage_seconds": {"download": 1.2, "detect": 36.0, "track": 14.0, "upload": 0.8},
        "gpu_seconds": 54.0,
        "est_cost_usd": 0.0159,
        "finished_at": ANY,
    }
    assert applied_after <= job["finished_at"] <= datetime.now(UTC)


def test_a_job_that_reports_before_its_launch_is_recorded_still_counts(db, video, analyze):
    outcome = analyze(video)
    db.get(Job, uuid.UUID(outcome["job_id"])).status = "queued"
    db.commit()
    _apply(outcome)
    assert _status(outcome) == ("done", "done")


def test_files_go_to_the_jobs_own_video(db, s3, video, analyze):
    """Whatever the outcome says: the job row knows which video it was started for."""
    other = Video(storage_key="videos/other/raw.mp4", status="done")
    db.add(other)
    db.commit()
    other_before = _row(Video, other.id)

    outcome = analyze(video, video_id=str(other.id))
    _apply(outcome)

    assert _status(outcome) == ("done", "done")
    assert {row["video_id"] for row in _rows(Artifact) + _rows(Track)} == {video.id}
    assert all(key.startswith(f"videos/{video.id}/") for key in _published(s3))
    assert _row(Video, other.id) == other_before


def test_a_film_with_nobody_in_it(video, analyze):
    outcome = analyze(video, tracks=[])
    _apply(outcome)
    assert _status(outcome) == ("done", "done")
    assert _rows(Track) == []
    assert len(_rows(Artifact)) == 3


def test_the_tracks_of_a_full_game_go_in_together(video, analyze):
    tracks = [
        {"track_id": n, "role": "player", "start_s": n / 2, "end_s": n / 2 + 5} for n in range(6000)
    ]
    outcome = analyze(video, tracks=tracks)
    batches = []

    def record(conn, cursor, statement, parameters, context, executemany):
        if statement.startswith("INSERT INTO tracks"):
            batches.append(len(parameters) if executemany else 1)

    event.listen(engine, "before_cursor_execute", record)
    try:
        _apply(outcome)
    finally:
        event.remove(engine, "before_cursor_execute", record)

    assert batches == [6000]
    assert len(_rows(Track)) == 6000


# --- Exactly once --------------------------------------------------------------------------


def test_the_same_outcome_again_changes_nothing(s3, video, analyze):
    outcome = analyze(video)
    _apply(outcome)
    database, bucket = _database(), dict(s3.objects)

    _apply(outcome)

    assert _database() == database
    assert s3.objects == bucket


def test_webhook_and_poll_at_the_same_moment_publish_once(s3, video, analyze, monkeypatch):
    outcome = analyze(video)
    copying, go_on = threading.Event(), threading.Event()
    copied = []

    def slow_copy(source_key, target_key):
        copied.append(target_key)
        copying.set()
        assert go_on.wait(10)
        s3.copy_object(source_key, target_key)

    monkeypatch.setattr(storage, "copy_object", slow_copy)
    with ThreadPoolExecutor(2) as pool:
        try:
            first = pool.submit(_apply, outcome)
            assert copying.wait(10)  # it has read "processing", and has committed nothing
            second = pool.submit(_apply, outcome)
            _wait_for_blocked_session()
        finally:
            go_on.set()
        first.result(10)
        second.result(10)

    assert len(copied) == 3
    assert _status(outcome) == ("done", "done")
    assert (len(_rows(Artifact)), len(_rows(Track))) == (3, 2)


def test_a_poll_that_loaded_the_job_earlier_sees_it_finished(video, analyze):
    """The poll's session still holds both rows as "processing" when the webhook wins."""
    outcome = analyze(video)
    with SessionLocal() as poll:
        job, game = poll.get(Job, uuid.UUID(outcome["job_id"])), poll.get(Video, video.id)
        assert (job.status, game.status) == ("processing", "processing")
        _apply(outcome)
        database = _database()

        outcomes.apply_outcome(poll, outcome)
        poll.commit()

        assert _database() == database
        assert (job.status, game.status) == ("done", "done")  # what the poll goes on to answer


def test_a_result_after_the_job_was_given_up_is_ignored(s3, video, analyze):
    """For example: Modal said that the job had crashed, and its webhook was only slow."""
    outcome = analyze(video)
    with SessionLocal() as db:
        outcomes.fail_job(db, uuid.UUID(outcome["job_id"]), "JobCrashed")
    database = _database()

    _apply(outcome)

    assert _database() == database
    assert _published(s3) == set()


# --- Failed --------------------------------------------------------------------------------


def test_failed_first_analysis(s3, video, analyze, caplog):
    error = "RuntimeError: Video download failed after 3 attempts"
    outcome = analyze(video, status="failed", error=error, stage_seconds={"download": 9.5})
    job_before, video_before = _row(Job, outcome["job_id"]), _row(Video, video.id)
    for key in ("pipeline_version", "artifacts", "tracks", "video", "counts", "provenance"):
        del outcome[key]  # a failed job doesn't report these

    _apply(outcome)

    assert _row(Video, video.id) == {**video_before, "status": "failed"}
    assert _row(Job, outcome["job_id"]) == {
        **job_before,
        "status": "failed",
        "error": error,
        "stage_seconds": {"download": 9.5},
        "gpu_seconds": 54.0,  # it failed, but it was still paid for
        "est_cost_usd": 0.0159,
        "finished_at": ANY,
    }
    assert _rows(Artifact) == _rows(Track) == []
    assert _published(s3) == set()
    assert error in caplog.text


def test_failed_reanalysis_keeps_the_earlier_result(s3, video, analyze):
    _apply(analyze(video))
    artifacts, tracks, files = _rows(Artifact), _rows(Track), _published(s3)

    outcome = analyze(video, status="failed", error="RuntimeError: out of memory")
    assert _status(outcome) == ("processing", "processing")
    _apply(outcome)

    assert _status(outcome) == ("failed", "done")
    assert (_rows(Artifact), _rows(Track), _published(s3)) == (artifacts, tracks, files)


def test_another_games_result_does_not_hide_a_failure(db, video, analyze):
    other = Video(storage_key="videos/other/raw.mp4")
    db.add(other)
    db.commit()
    _apply(analyze(other))

    outcome = analyze(video, status="failed", error="RuntimeError: out of memory")
    _apply(outcome)

    assert _status(outcome) == ("failed", "failed")


def test_fail_job(video, analyze, caplog):
    job_id = uuid.UUID(analyze(video)["job_id"])
    job_before = _row(Job, job_id)
    with SessionLocal() as db:
        outcomes.fail_job(db, job_id, "Modal said \0 no \ud800")
    assert _row(Job, job_id) == {
        **job_before,
        "status": "failed",
        "error": "Modal said  no ?",  # Postgres can't store the other two characters
        "finished_at": ANY,
    }
    assert _row(Video, video.id)["status"] == "failed"
    assert "Modal said" in caplog.text


def test_fail_job_leaves_a_finished_job_alone(video, analyze):
    outcome = analyze(video)
    _apply(outcome)
    database = _database()
    with SessionLocal() as db:
        outcomes.fail_job(db, uuid.UUID(outcome["job_id"]), "too late")
        outcomes.fail_job(db, uuid.uuid4(), "no such job")
    assert _database() == database


# --- Analyzed again ------------------------------------------------------------------------


def test_same_versions_replace_the_earlier_result(s3, video, analyze):
    _apply(analyze(video))
    earlier = {row["type"]: row for row in _rows(Artifact)}

    tracks = [{"track_id": 3, "role": "player", "start_s": 1.0, "end_s": 9.0}]
    outcome = analyze(video, tracks=tracks)
    for key in _staged(outcome):
        s3.objects[key] = b"second run"
    _apply(outcome)

    assert _status(outcome) == ("done", "done")
    later = {row["type"]: row for row in _rows(Artifact)}
    assert {kind: row["id"] for kind, row in later.items()} == {
        kind: row["id"] for kind, row in earlier.items()
    }
    for kind, row in later.items():
        assert row["created_at"] > earlier[kind]["created_at"]
        assert row["meta"]["job_id"] == outcome["job_id"]
        assert s3.objects[row["storage_key"]] == b"second run"
    assert [(row["track_id"], row["kind"], row["end_s"]) for row in _rows(Track)] == [
        (3, "player", 9.0)
    ]


def test_new_versions_are_kept_beside_the_old(s3, video, analyze):
    _apply(analyze(video))
    first_files = _published(s3)

    outcome = analyze(video, pipeline_version="new.overlay-1")
    for artifact in outcome["artifacts"]:
        artifact["stage_version"] = {"postprocess": "new", "overlay": "new.overlay-1"}[
            artifact["stage"]
        ]
    _apply(outcome)

    assert _row(Job, outcome["job_id"])["pipeline_version"] == "new.overlay-1"
    assert _published(s3) - first_files == {
        f"videos/{video.id}/postprocess/new/tracks.json",
        f"videos/{video.id}/postprocess/new/tracking_summary.json",
        f"videos/{video.id}/overlay/new.overlay-1/overlay.json",
    }
    assert first_files < _published(s3)
    assert len(_rows(Artifact)) == 6
    assert sorted((row["stage_version"], row["track_id"]) for row in _rows(Track)) == [
        (TRACKING, 0), (TRACKING, 3), ("new", 0), ("new", 3)
    ]  # fmt: skip
    assert _overlays_newest_first() == ["new.overlay-1", OVERLAY]

    # Back to the first versions, say after a rollback: that row is old, its file is not.
    _apply(analyze(video))
    assert _overlays_newest_first() == [OVERLAY, "new.overlay-1"]


# --- The video was deleted -----------------------------------------------------------------


def test_outcome_of_a_deleted_video_only_cleans_up(db, s3, video, analyze):
    outcome = analyze(video)
    other = analyze(video)  # some other job's staged files must stay
    db.delete(video)
    db.commit()
    s3.objects["staging/other/tracks.json"] = b"not ours"
    assert _staged(outcome) < set(s3.objects)

    _apply(outcome)

    assert set(s3.objects) == {video.storage_key, "staging/other/tracks.json", *_staged(other)}
    assert _rows(Artifact) == _rows(Track) == []


def test_rows_are_locked_in_the_order_a_delete_locks_them(video, analyze):
    """The video, then its jobs. The other way round, each could hold what the other waits for."""
    outcome = analyze(video)
    with ThreadPoolExecutor(1) as pool, SessionLocal() as deleting:
        deleting.get(Video, video.id, with_for_update=True)
        applying = pool.submit(_apply, outcome)
        _wait_for_blocked_session()
        deleting.get(Job, uuid.UUID(outcome["job_id"]), with_for_update=True)
        deleting.rollback()  # it was only a test: the game stays
        applying.result(10)
    assert _status(outcome) == ("done", "done")


@pytest.mark.parametrize("first", ["outcome", "delete"])
def test_deleting_a_game_while_its_outcome_arrives(client, s3, video, analyze, monkeypatch, first):
    """Neither may deadlock, and whichever comes first, no file may be left behind."""
    outcome = analyze(video)
    monkeypatch.setattr(launcher, "cancel", lambda call_id: None)
    working, go_on = threading.Event(), threading.Event()

    def pausing(name):
        """Hold whoever makes this storage call in the middle of its transaction."""
        real = getattr(s3, name)

        def call(*args):
            working.set()
            assert go_on.wait(10)
            return real(*args)

        monkeypatch.setattr(storage, name, call)

    def delete():
        assert client.delete(f"/videos/{video.id}").status_code == 204

    if first == "outcome":
        pausing("copy_object")
        steps = [lambda: _apply(outcome), delete]
    else:
        pausing("delete_objects")
        steps = [delete, lambda: _apply(outcome)]
    with ThreadPoolExecutor(2) as pool:
        try:
            leading = pool.submit(steps[0])
            assert working.wait(10)
            trailing = pool.submit(steps[1])
            _wait_for_blocked_session()
        finally:
            go_on.set()
        leading.result(10)
        trailing.result(10)

    assert s3.objects == {}
    assert _rows(Video) == _rows(Job) == _rows(Artifact) == _rows(Track) == []


# --- Outcomes that make no sense -----------------------------------------------------------


def _set(*path, value):
    """An outcome change: _set("video", "fps", value=None)."""

    def change(outcome):
        for step in path[:-1]:
            outcome = outcome[step]
        outcome[path[-1]] = value

    return change


def _drop(*path):
    def change(outcome):
        for step in path[:-1]:
            outcome = outcome[step]
        del outcome[path[-1]]

    return change


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        # What the job reported before M1.
        (_drop("tracks"), "tracks"),
        (_drop("video", "duration_s"), "duration_s"),
        (_drop("status"), "status"),
        (_set("status", value="partial"), "partial"),
        (_set("status", value=["succeeded"]), "status"),
        (_set("status", value="\ud800"), "status"),  # half a character: valid JSON, not valid text
        (_set("status", value="failed"), "error"),  # failed, but doesn't say why
        (_set("pipeline_version", value=None), "pipeline_version"),
        (_set("video", value=None), "video"),
        (_set("video", "width", value="wide"), "width"),
        (_set("video", "height", value=2**31), "height"),
        (_set("video", "fps", value=float("nan")), "fps"),
        (_set("stage_seconds", "detect", value=float("inf")), "detect"),
        (_set("stage_seconds", value={"de\0tect": 1.0}), "stage_seconds"),
        (_set("gpu_seconds", value="a lot"), "gpu_seconds"),
        (_drop("est_cost_usd"), "est_cost_usd"),
        (_set("tracks", value={"0": "player"}), "tracks"),
        (_set("tracks", 1, value=None), "tracks"),
        (_set("tracks", value=[{}] * 100), "tracks"),  # hundreds of problems in one message
        (_set("tracks", 1, "track_id", value=0), "twice"),
        (_set("tracks", 1, "track_id", value=2**31), "track_id"),
        (_set("tracks", 1, "role", value="ref\0eree"), "role"),
        (_set("artifacts", value=None), "artifacts"),
        (_set("artifacts", value=[]), "overlay.json"),
        (_drop("artifacts", 2), "overlay.json"),
        (_set("artifacts", 1, "name", value="tracks.json"), "expected one each"),
        (_set("artifacts", 1, "type", value="tracks"), "same stage"),
        (_set("artifacts", 0, "bytes", value=None), "bytes"),
        # Names and stages that would write somewhere they shouldn't.
        (_set("artifacts", 0, "name", value="raw.mp4"), "expected one each"),
        (_set("artifacts", 0, "name", value="../../tracks.json"), "expected one each"),
        *(
            (_set("artifacts", 2, field, value=value), field)
            for field in ("stage", "stage_version")
            for value in ("", ".", "..", "../v1", "a/b", "/v1", "v 1", "v1\n", "v\0", "é", 1, None)
        ),
    ],
)
def test_unusable_outcome_fails_the_job(s3, video, analyze, caplog, change, problem):
    outcome = analyze(video)
    change(outcome)

    _apply(outcome)  # raising would make every later poll raise too

    assert _status(outcome) == ("failed", "failed")
    error = _row(Job, outcome["job_id"])["error"]
    assert "Can't read the outcome" in error
    assert problem in error
    assert len(error) <= 2000
    assert "Can't read the outcome" in caplog.text
    assert _rows(Artifact) == _rows(Track) == []
    assert _published(s3) == set()


@pytest.mark.parametrize("job_id", [None, "", "job-1", 7, ["x"]])
def test_outcome_that_names_no_job_is_ignored(s3, video, analyze, caplog, job_id):
    outcome = analyze(video)
    outcome["job_id"] = job_id
    database, bucket = _database(), dict(s3.objects)
    _apply(outcome)
    assert (_database(), s3.objects) == (database, bucket)
    assert "names no job" in caplog.text


# --- Storage trouble -----------------------------------------------------------------------


@pytest.mark.parametrize("name", list(launcher.ARTIFACTS))
def test_a_staged_file_that_is_gone_fails_the_job(s3, video, analyze, name):
    outcome = analyze(video)
    del s3.objects[storage.staging_key(outcome["job_id"], name)]

    _apply(outcome)

    assert _status(outcome) == ("failed", "failed")
    job = _row(Job, outcome["job_id"])
    assert job["error"] == f"Staged files are gone: {name}"
    assert job["est_cost_usd"] == 0.0159
    assert _rows(Artifact) == _rows(Track) == []
    assert _published(s3) == set()  # not even the files that were there


@pytest.mark.parametrize(
    ("broken", "error"),
    [
        ("object_exists", EndpointConnectionError(endpoint_url="http://s3.test")),
        ("copy_object", ClientError({"Error": {"Code": "SlowDown"}}, "CopyObject")),
    ],
)
def test_passing_storage_trouble_raises_and_a_retry_succeeds(
    db, s3, video, analyze, monkeypatch, broken, error
):
    outcome = analyze(video)
    database, staged = _database(), {key: s3.objects[key] for key in _staged(outcome)}
    calls = []

    def third_call_fails(*args):
        calls.append(args)
        if len(calls) == 3:
            raise error
        return getattr(s3, broken)(*args)

    monkeypatch.setattr(storage, broken, third_call_fails)

    with pytest.raises(type(error)):
        outcomes.apply_outcome(db, outcome)
    db.commit()  # even if the caller goes on to commit, no half-made change slips in
    assert _database() == database
    assert staged.items() <= s3.objects.items()

    _apply(outcome)
    assert _status(outcome) == ("done", "done")
    assert (len(_rows(Artifact)), len(_rows(Track)), len(_published(s3))) == (3, 2, 3)
    assert not _staged(outcome) & set(s3.objects)


def test_the_staged_files_outlive_a_failed_commit(db, s3, video, analyze, monkeypatch):
    outcome = analyze(video)
    database = _database()

    def lost_connection():
        raise OperationalError("COMMIT", {}, Exception("server closed the connection"))

    monkeypatch.setattr(db, "commit", lost_connection)
    with pytest.raises(OperationalError):
        outcomes.apply_outcome(db, outcome)
    db.rollback()
    assert _database() == database
    assert _staged(outcome) < set(s3.objects)

    _apply(outcome)
    assert _status(outcome) == ("done", "done")


def test_trouble_deleting_staged_files_is_only_logged(s3, video, analyze, monkeypatch, caplog):
    def broken(keys):
        raise ClientError({"Error": {"Code": "InternalError"}}, "DeleteObjects")

    monkeypatch.setattr(storage, "delete_objects", broken)
    outcome = analyze(video)
    _apply(outcome)
    assert _status(outcome) == ("done", "done")
    assert "Could not delete the staged files" in caplog.text
    assert _staged(outcome) < set(s3.objects)  # the bucket's rule expires them
