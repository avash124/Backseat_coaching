"""Starts the jobs on Modal and asks them for their results.

There are three, all in tracking/remote/job.py. process_video analyzes a game on a GPU. map_court
only maps the court of a game that was analyzed before, without a GPU. Both report the same way,
and here both are a Job. check_court works out where the court is from the coach's clicks, which
is a Calibration here. It has no webhook: its result is there when the coach's page asks for it.

The jobs run from their own image, and this service's image has no `tracking` package. So the
names below repeat the jobs' contract, and tests/test_launcher.py
fails if the two drift apart.
"""

import logging
import uuid
from datetime import UTC, datetime

import aiohttp
import grpclib
import modal
from grpclib.exceptions import StreamTerminatedError
from sqlalchemy import case, func, select, update
from sqlalchemy.orm import Session

from app import outcomes, storage
from app.config import get_settings
from app.models import Calibration, Job, SavedCourt, Video

logger = logging.getLogger(__name__)

# What the job is asked to upload -> the headers signed into each upload link. The job sends
# them verbatim, and compresses the files whose headers say so.
ARTIFACTS: dict[str, dict[str, str]] = {
    "tracks.json": {"Content-Type": "application/json"},
    "tracking_summary.json": {"Content-Type": "application/json"},
    "overlay.json": {"Content-Type": "application/json", "Content-Encoding": "gzip"},
}
# What it is also asked for if the game has a court.
COURT_ARTIFACTS: dict[str, dict[str, str]] = {
    "trajectories.json": {"Content-Type": "application/json", "Content-Encoding": "gzip"},
    "topdown.json": {"Content-Type": "application/json", "Content-Encoding": "gzip"},
}
MAP_FUNCTION = "map_court"
CHECK_FUNCTION = "check_court"
# Where the jobs keep what they have worked out, in one folder per video.
STAGES_VOLUME = "nextup-stages"
# The links must outlive the jobs' time limits (up to 16 h) plus any wait for a machine.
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


def artifacts(job: Job) -> dict[str, dict[str, str]]:
    """The files this job is asked for, and the headers of their upload links."""
    return ARTIFACTS | COURT_ARTIFACTS if job.calibration_id else ARTIFACTS


def staged_keys(job_id: uuid.UUID) -> list[str]:
    """Every key that a job may have uploaded to, whatever it was asked for."""
    return [storage.staging_key(str(job_id), name) for name in ARTIFACTS | COURT_ARTIFACTS]


def applied_calibration(db: Session, video_id: uuid.UUID) -> Calibration | None:
    """The one the game is, or is being, mapped with.

    A job that failed doesn't count: the results are still those of the job before it.
    """
    return db.scalar(
        select(Calibration)
        .join(Job, Job.calibration_id == Calibration.id)
        .where(Job.video_id == video_id, Job.status != "failed")
        .order_by(Job.created_at.desc())
        .limit(1)
    )


def start_job(
    db: Session, video: Video, kind: str = "analysis", calibration: Calibration | None = None
) -> Job:
    """Create a job for a fully uploaded video and launch it. Commits.

    The caller has locked the video, and has seen that no other job is running.

    The video becomes "processing". A failed launch doesn't raise (see launch): the upload
    itself worked, and the coach can try again without sending the file a second time.
    """
    # The column's default is the time this transaction began, which can be minutes ago if S3
    # was slow to assemble the upload. A poll would then take the job for an orphan.
    job = Job(
        video_id=video.id,
        kind=kind,
        calibration_id=calibration.id if calibration else None,
        created_at=func.clock_timestamp(),
    )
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
    calibration = db.get(Calibration, job.calibration_id) if job.calibration_id else None
    db.commit()  # Give the connection back: Modal can take minutes to answer.
    function = MAP_FUNCTION if job.kind == "court" else get_settings().modal_function
    started_at = datetime.now(UTC)
    try:
        call = _spawn(function, _request(job, video, calibration))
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


def _spawn(function: str, request: dict) -> modal.FunctionCall:
    settings = get_settings()
    return modal.Function.from_name(
        settings.modal_app, function, environment_name=settings.modal_environment
    ).spawn(request)


def _request(job: Job, video: Video, calibration: Calibration | None) -> dict:
    """What the job needs to know; JobRequest in tracking/remote/job.py validates it."""
    settings = get_settings()
    callback_url = None
    if settings.api_public_url and settings.webhook_secret:
        callback_url = f"{settings.api_public_url.rstrip('/')}/webhooks/modal?key={settings.webhook_key}"
    # Left out if there is none: a job from before court mapping refuses fields it doesn't know.
    court = {"court": calibration.solution} if calibration else {}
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
            for name, headers in artifacts(job).items()
        },
        "callback_url": callback_url,
        **court,
    }


def start_check(
    db: Session, video: Video, clicks: dict, saved_court: SavedCourt | None
) -> Calibration:
    """Have the coach's clicks checked. Commits. A failed launch doesn't raise, as in launch.

    The caller has locked the video. So of two checks at once the second one waits, and then
    replaces the first: only the newest is of any use, and each one costs money.
    """
    replaced = db.scalars(
        update(Calibration)
        .where(Calibration.video_id == video.id, Calibration.status == "checking")
        .values(status="failed", error="Replaced by a newer check")
        .returning(Calibration.modal_call_id)
    ).all()
    calibration = Calibration(
        video_id=video.id,
        clicks=clicks,
        saved_court_id=saved_court.id if saved_court else None,
        # As in start_job. This one may have waited for the check it replaces.
        created_at=func.clock_timestamp(),
    )
    db.add(calibration)
    db.commit()

    for call_id in replaced:
        if call_id:
            cancel(call_id)
    try:
        call = _spawn(
            CHECK_FUNCTION,
            {
                "calibration_id": str(calibration.id),
                "video_id": str(video.id),
                "video_url": storage.presigned_get(video.storage_key),
                "clicks": clicks if clicks["keyframes"] else None,
                "saved": saved_court.solution if saved_court else None,
            },
        )
    except Exception as exc:  # noqa: BLE001 - whatever went wrong, the check isn't running.
        outcomes.fail_check(db, calibration.id, f"Launch failed: {exc!r}")
        return calibration
    still_wanted = db.scalar(
        update(Calibration)
        .where(Calibration.id == calibration.id, Calibration.status == "checking")
        .values(modal_call_id=call.object_id)
        .returning(Calibration.id)
    )
    db.commit()
    if still_wanted is None:
        cancel(call.object_id)  # It was replaced, or the game deleted, during the launch.
    return calibration


def fetch_outcome(call_id: str) -> dict | None:
    """What a job or a check reported, or None while it is still waiting or running.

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
    """Stop a job or a check that nobody needs any more. Best effort: logs trouble, never raises."""
    try:
        # Ending the container too stops the GPU bill at once, whatever the job is doing.
        modal.FunctionCall.from_id(call_id).cancel(terminate_containers=True)
    except Exception as exc:  # noqa: BLE001 - the game is deleted either way.
        logger.warning("Couldn't cancel Modal call %s: %r", call_id, exc)


def delete_stages(video_id: uuid.UUID) -> None:
    """Delete what the jobs have kept of a video. Best effort: logs trouble, never raises.

    Call it after the film is deleted: a job that is still running then sees that the film is
    gone, and deletes what it wrote after this. Whatever is left behind expires after 60 days.
    """
    try:
        volume = modal.Volume.from_name(
            STAGES_VOLUME, environment_name=get_settings().modal_environment
        )
        volume.remove_file(f"/{video_id}", recursive=True)
    except FileNotFoundError:
        pass  # No job got far enough to keep anything.
    except Exception as exc:  # noqa: BLE001 - the game is deleted either way.
        logger.warning("Couldn't delete the saved stages of video %s: %r", video_id, exc)
