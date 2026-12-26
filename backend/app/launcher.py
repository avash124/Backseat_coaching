"""Starts the GPU job on Modal and asks it for its result.

The job (tracking/remote/job.py) runs from its own image, and this service's image has no
`tracking` package. So the names below repeat the job's contract, and tests/test_launcher.py
fails if the two drift apart.
"""

import logging
from datetime import UTC, datetime

import aiohttp
import grpclib
import modal
from grpclib.exceptions import StreamTerminatedError
from sqlalchemy import case, func, update
from sqlalchemy.orm import Session

from app import outcomes, storage
from app.config import get_settings
from app.models import Job, Video

logger = logging.getLogger(__name__)

# What the job is asked to upload -> the headers signed into each upload link. The job sends
# them verbatim; the overlay is the one file it compresses.
ARTIFACTS: dict[str, dict[str, str]] = {
    "tracks.json": {"Content-Type": "application/json"},
    "tracking_summary.json": {"Content-Type": "application/json"},
    "overlay.json": {"Content-Type": "application/json", "Content-Encoding": "gzip"},
}
# The links must outlive the job's 8 h limit plus any wait for a GPU.
URL_SECONDS = 24 * 60 * 60

# What the Modal client raises when it can't get an answer, which says nothing about the job.
NO_ANSWER = (
    modal.exception.ConnectionError,
    modal.exception.ClientClosed,
    grpclib.GRPCError,  # Modal's service, auth and other status errors extend it.
    StreamTerminatedError,
    aiohttp.ClientError,  # A result over 8 KiB is downloaded from blob storage.
    OSError,
)


class JobCrashed(Exception):
    """The job will never report: it crashed, hit its time limit, or its result expired."""


def start_job(db: Session, video: Video) -> Job:
    """Create a job for a fully uploaded video and launch it. Commits.

    The video becomes "processing". A failed launch doesn't raise (see launch): the upload
    itself worked, and the coach can try again without sending the file a second time.
    """
    # The column's default is the time this transaction began, which can be minutes ago if S3
    # was slow to assemble the upload. A poll would then take the job for an orphan.
    job = Job(video_id=video.id, created_at=func.clock_timestamp())
    db.add(job)
    video.status = "processing"
    # Before the launch, so that a crash leaves a job that the next poll can launch, and no
    # lock is held while Modal answers.
    db.commit()
    launch(db, job, video)
    return job


def launch(db: Session, job: Job, video: Video) -> None:
    """Start a queued job on Modal, store its call id, and mark it "processing". Commits.

    If Modal can't be reached, the job fails (outcomes.fail_job) instead of raising.
    A very short job can report back before this returns; that result must not be undone.
    """
    settings = get_settings()
    started_at = datetime.now(UTC)
    try:
        function = modal.Function.from_name(
            settings.modal_app, settings.modal_function, environment_name=settings.modal_environment
        )
        call = function.spawn(_request(job, video))
    except Exception as exc:  # noqa: BLE001 - whatever went wrong, the job isn't running.
        outcomes.fail_job(db, job.id, f"Launch failed: {exc!r}")
        return
    # `job` was read before the launch and may have finished since, so the stored status decides.
    # It has to be one UPDATE. After a second one in the same transaction, Postgres would check
    # the foreign key again, which locks the video. Deleting a game and applying an outcome lock
    # the video first and then the job, so the two could deadlock.
    db.execute(
        update(Job)
        .where(Job.id == job.id)
        .values(
            modal_call_id=call.object_id,
            started_at=started_at,
            status=case((Job.status == "queued", "processing"), else_=Job.status),
        )
    )
    db.commit()
    # Read again, so that `job` holds what is stored now.
    if db.get(Job, job.id, populate_existing=True) is None:
        cancel(call.object_id)  # The game was deleted during the launch.


def _request(job: Job, video: Video) -> dict:
    """What the job needs to know; JobRequest in tracking/remote/job.py validates it."""
    settings = get_settings()
    callback_url = None
    if settings.api_public_url and settings.webhook_secret:
        callback_url = f"{settings.api_public_url.rstrip('/')}/webhooks/modal?key={settings.webhook_key}"
    return {
        "job_id": str(job.id),
        "video_id": str(video.id),
        "video_url": storage.presigned_get(video.storage_key, expires=URL_SECONDS),
        "uploads": {
            name: {
                "url": storage.presigned_put(
                    storage.staging_key(str(job.id), name), headers, expires=URL_SECONDS
                ),
                "headers": headers,
            }
            for name, headers in ARTIFACTS.items()
        },
        "callback_url": callback_url,
    }


def fetch_outcome(call_id: str) -> dict | None:
    """What the job reported, or None while it is still waiting or running.

    Raises JobCrashed if it will never report. Trouble reaching Modal is not a crash: it is
    logged and returns None, so the next poll asks again.
    """
    try:
        return modal.FunctionCall.from_id(call_id).get(timeout=0)
    except (
        # Subclasses of the TimeoutError that means "still running", so they go first.
        modal.exception.FunctionTimeoutError,
        modal.exception.OutputExpiredError,
        # Also a gRPC error, but it is an answer: Modal has no such call, and never will.
        modal.exception.NotFoundError,
    ) as exc:
        raise JobCrashed(repr(exc)) from exc
    except (modal.exception.TimeoutError, TimeoutError):
        return None  # Still running. The installed client raises Python's own TimeoutError.
    except Exception as exc:
        # Only the text tells an HTTP error from blob storage, which passes, from a result that
        # can't be read, which doesn't: the client raises ExecutionError for both.
        download_failed = str(exc).startswith("Get from url failed")
        if not (isinstance(exc, NO_ANSWER) or download_failed):
            raise JobCrashed(repr(exc)) from exc
        logger.warning("Couldn't ask Modal about call %s: %r", call_id, exc)
        return None


def cancel(call_id: str) -> None:
    """Stop a job whose video is being deleted. Best effort: logs trouble, never raises."""
    try:
        # Ending the container too stops the GPU bill at once, whatever the job is doing.
        modal.FunctionCall.from_id(call_id).cancel(terminate_containers=True)
    except Exception as exc:  # noqa: BLE001 - the game is deleted either way.
        logger.warning("Couldn't cancel Modal call %s: %r", call_id, exc)
