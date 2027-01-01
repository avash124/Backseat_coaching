"""GET /jobs/{id}: what the coach sees, and what a poll repairs."""

import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import modal
import pytest
from sqlalchemy import func, text, update

from app import launcher, outcomes
from app.db import SessionLocal
from app.models import Job, User, Video
from app.routers import jobs
from tracking.remote import job as gpu_job

BOB = {"x-test-user": "bob"}


def _new_game(db) -> Video:
    """One of Alice's, fully uploaded."""
    alice = User(external_auth_id="alice")
    db.add(alice)
    db.flush()
    video = Video(user_id=alice.id, storage_key="videos/v1/raw.mp4")
    db.add(video)
    db.commit()
    return video


def _change(job, **values) -> None:
    """Changes the stored job, as time or another process would."""
    with SessionLocal() as db:
        db.execute(update(Job).where(Job.id == job.id).values(**values))
        db.commit()


def _stored(job) -> Job:
    with SessionLocal() as db:
        return db.get(Job, job.id)


def _poll(client, job) -> dict:
    resp = client.get(f"/jobs/{job.id}")
    assert resp.status_code == 200, resp.text
    return resp.json()


@pytest.fixture
def job(db, s3) -> Job:
    """Launched as fc-1 and still running."""
    return launcher.start_job(db, _new_game(db))


@pytest.fixture
def orphan(db, s3, monkeypatch) -> Job:
    """Created 10 minutes ago by an API process that died before the launch."""
    with monkeypatch.context() as patch:
        patch.setattr(launcher, "launch", lambda *_: None)
        job = launcher.start_job(db, _new_game(db))
    _change(job, created_at=func.now() - timedelta(seconds=601))
    return job


def test_a_job_that_never_answers_fails_once_its_links_have_expired(client, job):
    _change(job, started_at=func.now() - timedelta(hours=23))
    assert _poll(client, job)["status"] == "processing"

    _change(job, started_at=func.now() - timedelta(hours=25), last_checked_at=None)
    assert _poll(client, job)["status"] == "failed"
    assert _stored(job).error == "No result 1 day, 0:00:00 after the launch"


def test_a_result_that_is_there_is_collected_however_late(client, gpu, job, finish):
    """The webhook was lost, and nobody looked for a day and a half."""
    gpu.results["fc-1"] = finish(gpu.requests[0])
    _change(job, started_at=func.now() - timedelta(hours=36))
    assert _poll(client, job)["status"] == "done"


@pytest.fixture
def asked(monkeypatch) -> list[str]:
    """The call ids Modal was asked about."""
    asked = []
    fetch = launcher.fetch_outcome

    def fetch_outcome(call_id):
        asked.append(call_id)
        return fetch(call_id)

    monkeypatch.setattr(launcher, "fetch_outcome", fetch_outcome)
    return asked


@pytest.fixture
def during_the_poll(monkeypatch):
    """Runs a function in another session while the poll waits for Modal's answer."""

    def _during_the_poll(action) -> None:
        def fetch_outcome(call_id):
            with SessionLocal() as other:
                # If the poll holds a lock meanwhile, fail instead of waiting for it forever.
                other.execute(text("SET LOCAL lock_timeout = '5s'"))
                action(other)
                other.commit()

        monkeypatch.setattr(launcher, "fetch_outcome", fetch_outcome)

    return _during_the_poll


@pytest.fixture
def poll_twice_at_once(client, monkeypatch):
    """Two polls that have both read the job before either of them acts on it."""

    def _poll_twice_at_once(job) -> list[dict]:
        both_have_read = threading.Barrier(2, timeout=10)
        claim = jobs._claim

        def _claim(*args):
            both_have_read.wait()
            return claim(*args)

        monkeypatch.setattr(jobs, "_claim", _claim)
        with ThreadPoolExecutor(2) as pool:
            return list(pool.map(lambda _: _poll(client, job), range(2)))

    return _poll_twice_at_once


# --- asking Modal ---


def test_a_running_job(client, job):
    assert _poll(client, job) == {
        "id": str(job.id),
        "video_id": str(job.video_id),
        "status": "processing",
        "kind": "analysis",
        "pipeline_version": None,
        "error": None,
        "can_retry": False,
    }


def test_a_poll_collects_a_result_whose_webhook_never_came(client, gpu, job, finish):
    gpu.results["fc-1"] = outcome = finish(gpu.requests[0])
    done = _poll(client, job)
    assert (done["status"], done["error"]) == ("done", None)
    assert done["pipeline_version"] == outcome["pipeline_version"]


def test_the_response_shows_what_changed_during_the_poll(
    client, gpu, job, finish, during_the_poll
):
    """The webhook gets through while this poll is still waiting for Modal."""
    during_the_poll(lambda other: outcomes.apply_outcome(other, finish(gpu.requests[0])))
    assert _poll(client, job)["status"] == "done"


def test_modal_is_asked_at_most_every_15_seconds(client, job, asked):
    for _ in range(3):
        _poll(client, job)
    assert asked == ["fc-1"]

    _change(job, last_checked_at=func.now() - timedelta(seconds=14))
    _poll(client, job)
    assert asked == ["fc-1"]

    _change(job, last_checked_at=func.now() - timedelta(seconds=16))
    _poll(client, job)
    assert asked == ["fc-1", "fc-1"]


def test_simultaneous_polls_ask_modal_once(job, asked, poll_twice_at_once):
    assert [p["status"] for p in poll_twice_at_once(job)] == ["processing", "processing"]
    assert asked == ["fc-1"]


@pytest.mark.parametrize("status", ["done", "failed"])
def test_a_finished_job_is_left_alone(client, gpu, job, asked, status):
    _change(job, status=status)
    assert _poll(client, job)["status"] == status
    assert asked == []


def test_trouble_reaching_modal_changes_nothing(client, gpu, job):
    gpu.results["fc-1"] = modal.exception.ConnectionError("Could not connect to the Modal server.")
    running = _poll(client, job)
    assert (running["status"], running["error"]) == ("processing", None)


# --- failures ---


@pytest.mark.parametrize("how", ["reported", "crashed", "never launched"])
def test_a_failure_is_explained_without_the_technical_detail(
    client, gpu, finish, request, how
):
    detail = "/root/tracking/decode.py: moov atom not found"
    if how == "never launched":
        job = request.getfixturevalue("orphan")
        gpu.launch_error = modal.exception.ServiceError(detail)
    else:
        job = request.getfixturevalue("job")
        gpu.results["fc-1"] = (
            finish(gpu.requests[0], status="failed", error=f"RuntimeError: {detail}")
            if how == "reported"
            else modal.exception.RemoteError(detail)
        )

    failed = _poll(client, job)
    assert failed["status"] == "failed"
    assert (failed["error"], failed["can_retry"]) == (jobs.FAILED, True)
    assert detail in _stored(job).error  # kept for us


def test_a_film_that_cannot_be_read_needs_a_new_file(client, gpu, finish, job):
    """Trying again with the same file would fail every time. The words are the real job's."""
    error = f"{gpu_job.UNREADABLE}: moov atom not found"
    gpu.results["fc-1"] = finish(gpu.requests[0], status="failed", error=error)
    answer = _poll(client, job)
    assert (answer["error"], answer["can_retry"]) == (jobs.BAD_FILE, False)


@pytest.mark.parametrize("now", ["processing", "done"])
def test_an_old_failure_offers_no_retry_once_the_game_has_moved_on(
    client, gpu, finish, db, job, now
):
    gpu.results["fc-1"] = finish(gpu.requests[0], status="failed", error="RuntimeError: boom")
    assert _poll(client, job)["can_retry"]

    newer = launcher.start_job(db, db.get(Video, job.video_id, populate_existing=True))
    if now == "done":
        gpu.results["fc-2"] = finish(gpu.requests[1])
    assert _poll(client, newer)["status"] == now

    old = _poll(client, job)
    assert (old["status"], old["error"], old["can_retry"]) == ("failed", jobs.MOVED_ON, False)


# --- orphans ---


def test_an_orphan_is_launched_by_the_next_poll(client, gpu, orphan):
    assert _poll(client, orphan)["status"] == "processing"
    assert [r["job_id"] for r in gpu.requests] == [str(orphan.id)]
    assert _stored(orphan).modal_call_id == "fc-1"


@pytest.mark.parametrize("since", ["created_at", "last_checked_at"])
def test_a_job_that_may_still_be_launching_is_left_alone(client, gpu, orphan, since):
    """By the request that created it, or by an earlier poll."""
    _change(orphan, **{since: func.now() - timedelta(seconds=595)})
    assert _poll(client, orphan)["status"] == "queued"
    assert gpu.requests == []


def test_a_launch_that_was_only_slow_is_not_repeated(client, gpu, orphan, monkeypatch):
    """It succeeds after this poll has read the job."""
    claim = jobs._claim

    def _claim(*args):
        _change(orphan, status="processing", modal_call_id="fc-0")
        return claim(*args)

    monkeypatch.setattr(jobs, "_claim", _claim)
    assert _poll(client, orphan)["status"] == "processing"
    assert gpu.requests == []


def test_simultaneous_polls_launch_an_orphan_once(gpu, orphan, poll_twice_at_once):
    poll_twice_at_once(orphan)
    assert len(gpu.requests) == 1
    assert _stored(orphan).status == "processing"


def test_a_poll_during_the_relaunch_does_not_wait_for_it(client, gpu, orphan, monkeypatch):
    """Modal can take a minute to answer; no lock is held for that long."""
    second = []
    spawn = gpu._spawn
    with ThreadPoolExecutor(1) as pool:

        def slow_spawn(request):
            second.append(pool.submit(_poll, client, orphan).result(timeout=10))
            return spawn(request)

        monkeypatch.setattr(gpu, "_spawn", slow_spawn)
        assert _poll(client, orphan)["status"] == "processing"
    assert [p["status"] for p in second] == ["queued"]
    assert len(gpu.requests) == 1


def test_a_relaunch_never_waits_for_the_video(client, orphan):
    """Deleting a game and applying an outcome both lock the video, then the job. A launch that
    held the job and then needed the video would deadlock with them."""
    with ThreadPoolExecutor(1) as pool, SessionLocal() as other:
        other.get(Video, orphan.video_id, with_for_update=True)
        polled = pool.submit(_poll, client, orphan).result(timeout=5)
    assert polled["status"] == "processing"


# --- whose job it is ---


def test_someone_elses_job_is_404_and_untouched(client, gpu, orphan):
    assert client.get(f"/jobs/{orphan.id}", headers=BOB).status_code == 404
    assert gpu.requests == []
    assert client.get(f"/jobs/{uuid.uuid4()}").status_code == 404


def test_a_job_deleted_during_the_poll_is_404(client, job, during_the_poll):
    during_the_poll(lambda other: other.delete(other.get(Video, job.video_id)))
    assert client.get(f"/jobs/{job.id}").status_code == 404
