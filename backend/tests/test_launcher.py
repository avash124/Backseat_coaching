"""app.launcher: starting the GPU job, and what Modal's answers about it mean."""

from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import aiohttp
import grpclib
import modal
import pytest
from grpclib.exceptions import StreamTerminatedError
from sqlalchemy import func, select

from app import launcher, outcomes
from app.config import Settings
from app.db import SessionLocal
from app.models import Job, Video
from tracking.remote import job as gpu_job

CRASHED = [
    # The first two are subclasses of the TimeoutError that means "still running".
    modal.exception.FunctionTimeoutError("Task's current input hit its timeout of 28800s"),
    modal.exception.OutputExpiredError(),
    modal.exception.RemoteError("Runner ran out of memory"),
    modal.exception.InternalFailure("worker lost"),
    modal.exception.NotFoundError("no such call"),
    modal.exception.ExecutionError("Could not deserialize remote exception due to local error"),
    ImportError("cannot import name 'x'"),  # whatever the container raised is raised again here
]
NO_ANSWER = [
    modal.exception.ConnectionError("Could not connect to the Modal server."),
    modal.exception.ServiceError("deadline exceeded"),
    modal.exception.InternalError("server error"),
    modal.exception.AuthError("Token missing."),
    modal.exception.ResourceExhaustedError("rate limit"),
    modal.exception.ClientClosed(),
    grpclib.GRPCError(grpclib.Status.UNAVAILABLE),
    StreamTerminatedError("Connection lost"),
    aiohttp.ServerDisconnectedError(),
    modal.exception.ExecutionError("Get from url failed with status 503: SlowDown"),
    ConnectionResetError(),
]


def _name(value) -> str:
    return type(value).__name__


@pytest.fixture
def video(db) -> Video:
    video = Video(storage_key="videos/v1/raw.mp4")
    db.add(video)
    db.commit()
    return video


@pytest.fixture
def before_the_reply(gpu, monkeypatch):
    """Runs a function once Modal has the job, but before the launcher learns the call id."""

    def _before_the_reply(action) -> None:
        spawn = gpu._spawn

        def _spawn(request):
            call = spawn(request)
            action(request)
            return call

        monkeypatch.setattr(gpu, "_spawn", _spawn)

    return _before_the_reply


# --- the contract with tracking/remote/job.py, which this service can't import ---


def test_artifacts_match_what_the_job_publishes():
    assert set(launcher.COURT_ARTIFACTS) == set(gpu_job.COURT_FILES)
    files = launcher.ARTIFACTS | launcher.COURT_ARTIFACTS
    assert set(files) == set(gpu_job.PUBLISHED)
    assert {n for n, h in files.items() if h.get("Content-Encoding") == "gzip"} == gpu_job.GZIPPED


def test_the_job_accepts_the_request(db, gpu, video):
    """With links signed by the real storage code, not the fake."""
    launcher.start_job(db, video)
    request = gpu_job.JobRequest.model_validate(gpu.requests[0])

    assert request.max_seconds is None  # that one is for testing
    links = {request.video_url: "host"}
    for upload in request.uploads.values():
        links[upload.url] = ";".join(sorted([*(h.lower() for h in upload.headers), "host"]))
    assert launcher.URL_SECONDS > max(gpu_job.JOB_TIMEOUT_S, gpu_job.MAP_TIMEOUT_S)
    for link, signed_headers in links.items():
        query = parse_qs(urlsplit(link).query)
        assert query["X-Amz-Expires"] == [str(launcher.URL_SECONDS)]
        assert query["X-Amz-SignedHeaders"] == [signed_headers]


def test_the_names_are_those_of_the_real_jobs():
    defaults = {name: field.default for name, field in Settings.model_fields.items()}
    assert defaults["modal_app"] == gpu_job.app.name
    assert set(gpu_job.app.registered_functions) >= {
        defaults["modal_function"], launcher.MAP_FUNCTION, launcher.CHECK_FUNCTION
    }  # fmt: skip
    assert launcher.STAGES_VOLUME == gpu_job.stages_volume.name


# --- start_job and launch ---


def test_start_job(db, s3, gpu, video, settings):
    job = launcher.start_job(db, video)

    assert gpu.target == (settings.modal_app, settings.modal_function, settings.modal_environment)
    assert gpu.requests == [
        {
            "job_id": str(job.id),
            "video_id": str(video.id),
            "video_url": "https://s3.test/videos/v1/raw.mp4",
            "uploads": {
                name: {"url": f"https://s3.test/staging/{job.id}/{name}?put", "headers": headers}
                for name, headers in launcher.ARTIFACTS.items()
            },
            "callback_url": f"https://api.test/webhooks/modal?key={settings.webhook_key}",
        }
    ]
    with SessionLocal() as other:
        stored = other.get(Job, job.id)
        assert (stored.status, stored.modal_call_id) == ("processing", "fc-1")
        assert stored.started_at
        assert other.get(Video, video.id).status == "processing"


@pytest.mark.parametrize(
    ("public_url", "secret", "callback_url"),
    [
        ("https://api.test/", "secret", "https://api.test/webhooks/modal?key={key}"),
        ("", "secret", None),
        ("https://api.test", "", None),
    ],
)
def test_callback_url(
    db, s3, gpu, video, settings, monkeypatch, public_url, secret, callback_url
):
    monkeypatch.setattr(settings, "api_public_url", public_url)
    monkeypatch.setattr(settings, "webhook_secret", secret)
    launcher.start_job(db, video)
    expected = callback_url and callback_url.format(key=settings.webhook_key)
    assert gpu.requests[0]["callback_url"] == expected


def test_created_at_is_not_when_the_transaction_began(db, s3, video):
    """In that transaction, confirm may have waited minutes for S3. A job that starts out that
    old would be launched a second time by the next poll (routers/jobs.py)."""
    began = db.scalar(select(func.now()))
    assert launcher.start_job(db, video).created_at > began


@pytest.mark.parametrize(
    "error",
    [
        modal.exception.ConnectionError("Could not connect to the Modal server."),
        modal.exception.NotFoundError("Lookup failed for Function 'process_video'"),
        Exception("Could not create function call - the input queue seems to be full"),
    ],
    ids=_name,
)
def test_failed_launch_fails_the_job(db, s3, gpu, video, error):
    gpu.launch_error = error
    job = launcher.start_job(db, video)
    assert (job.status, job.modal_call_id, video.status) == ("failed", None, "failed")
    assert str(error) in job.error


def test_a_result_that_beats_the_launch_is_kept(db, gpu, video, finish, before_the_reply):
    """A job that can't download its video is over before Modal has answered the launch."""

    def report(request):
        with SessionLocal() as other:
            outcome = finish(request, status="failed", error="RuntimeError: Video download failed")
            outcomes.apply_outcome(other, outcome)

    before_the_reply(report)
    job = launcher.start_job(db, video)

    assert (job.status, job.modal_call_id) == ("failed", "fc-1")
    with SessionLocal() as other:
        stored = other.get(Job, job.id)
        assert (stored.status, stored.modal_call_id) == ("failed", "fc-1")
        assert other.get(Video, video.id).status == "failed"


def test_a_game_deleted_during_the_launch_is_not_analyzed(
    db, s3, gpu, video, before_the_reply
):
    """The delete found no call id to cancel."""

    def delete_game(request):
        with SessionLocal() as other:
            other.delete(other.get(Video, video.id))
            other.commit()

    before_the_reply(delete_game)
    launcher.start_job(db, video)
    assert gpu.cancelled == ["fc-1"]


# --- fetch_outcome ---


def test_fetch_outcome_returns_what_the_job_reported(gpu):
    gpu.results["fc-1"] = {"status": "succeeded"}
    assert launcher.fetch_outcome("fc-1") == {"status": "succeeded"}


@pytest.mark.parametrize("still_running", [modal.exception.TimeoutError(), TimeoutError()])
def test_a_running_job_has_no_outcome_yet(gpu, caplog, still_running):
    """modal 1.5.4 raises Python's own TimeoutError. That is an OSError, but not trouble."""
    gpu.results["fc-1"] = still_running
    assert launcher.fetch_outcome("fc-1") is None
    assert not caplog.records


@pytest.mark.parametrize("error", CRASHED, ids=_name)
def test_a_job_that_will_never_report_has_crashed(gpu, error):
    gpu.results["fc-1"] = error
    with pytest.raises(launcher.JobCrashed) as crash:
        launcher.fetch_outcome("fc-1")
    assert _name(error) in str(crash.value)
    assert str(error) in str(crash.value)


@pytest.mark.parametrize("error", NO_ANSWER, ids=_name)
def test_trouble_reaching_modal_is_not_a_crash(gpu, caplog, error):
    gpu.results["fc-1"] = error
    assert launcher.fetch_outcome("fc-1") is None
    assert "fc-1" in caplog.text
    assert _name(error) in caplog.text


# --- cancel ---


def test_cancel(gpu):
    launcher.cancel("fc-1")
    assert gpu.cancelled == ["fc-1"]


def test_cancel_never_raises(gpu, caplog):
    def from_id(call_id):
        raise modal.exception.ConnectionError("Could not connect to the Modal server.")

    gpu.FunctionCall = SimpleNamespace(from_id=from_id)
    launcher.cancel("fc-1")
    assert "fc-1" in caplog.text
