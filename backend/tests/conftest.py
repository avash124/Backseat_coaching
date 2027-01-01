"""API test setup.

Tests run against a disposable Postgres database named by TEST_DATABASE_URL (it must end in
`_test`): its schema is rebuilt from the Alembic migrations and every table is truncated
before each test. Object storage and Modal are replaced with in-memory fakes, so no test
touches the network.
"""

import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

from sqlalchemy.engine import make_url

from app.config import Settings, get_settings

TEST_DATABASE_URL = os.environ.get(
    "TEST_DATABASE_URL", "postgresql+psycopg://nextup:nextup@localhost:5432/nextup_test"
)
if not (make_url(TEST_DATABASE_URL).database or "").endswith("_test"):
    raise RuntimeError("TEST_DATABASE_URL must name a database ending in _test")

# The settings are read when app.db is imported, so this has to run before the imports below. Every
# setting starts from its default: neither backend/.env nor the shell may decide what is tested.
Settings.model_config["env_file"] = None
for name in (
    *Settings.model_fields,
    "RAILWAY_ENVIRONMENT_NAME",
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
    "SENTRY_DSN",
):
    os.environ.pop(name.upper(), None)
os.environ.update(
    DATABASE_URL=TEST_DATABASE_URL,
    S3_ENDPOINT_URL="http://s3.test",
    S3_ACCESS_KEY="test",
    S3_SECRET_KEY="test",
    S3_BUCKET="test-bucket",
    API_PUBLIC_URL="https://api.test",
    WEBHOOK_SECRET="test-webhook-secret",
)

import modal
import pytest
from alembic import command
from alembic.config import Config
from botocore.exceptions import ClientError
from fastapi import Header
from fastapi.testclient import TestClient
from sqlalchemy import text

from app import launcher, outcomes, storage
from app.auth import current_user_id
from app.db import Base, SessionLocal, engine
from app.main import app

BACKEND = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def alembic_cfg() -> Config:
    cfg = Config()
    cfg.set_main_option("script_location", str(BACKEND / "alembic"))
    return cfg


@pytest.fixture(scope="session", autouse=True)
def schema(alembic_cfg):
    # If something imported app.* before this file set DATABASE_URL, the engine points at the
    # developer's database, and the next line would empty it.
    assert engine.url.database.endswith("_test"), "refusing to wipe a non-test database"
    with engine.begin() as conn:
        Base.metadata.drop_all(conn)
        conn.execute(text("DROP TABLE IF EXISTS alembic_version"))
    command.upgrade(alembic_cfg, "head")
    yield
    engine.dispose()


@pytest.fixture(autouse=True)
def clean_tables():
    tables = ", ".join(t.name for t in Base.metadata.sorted_tables)
    with engine.begin() as conn:
        conn.execute(text(f"TRUNCATE {tables} CASCADE"))


@pytest.fixture
def db():
    with SessionLocal() as session:
        yield session


class FakeS3:
    """In-memory stand-in for the object-storage functions in app.storage."""

    def __init__(self):
        self.uploads: dict[str, dict[int, bytes]] = {}  # upload_id -> {part_number: bytes}
        self.objects: dict[str, bytes] = {}
        self.signed_headers: dict[str, dict[str, str]] = {}  # key -> headers of its upload link
        self.created = 0

    def create_multipart_upload(self, key, content_type):
        self.created += 1
        upload_id = f"upload-{self.created}"
        self.uploads[upload_id] = {}
        return upload_id

    def presigned_upload_parts(self, key, upload_id, part_numbers):
        return [f"https://s3.test/{key}?uploadId={upload_id}&partNumber={n}" for n in part_numbers]

    def put(self, url, data: bytes):
        """What the browser does with a presigned part URL."""
        q = parse_qs(urlsplit(url).query)
        self._parts(q["uploadId"][0])[int(q["partNumber"][0])] = data

    def _parts(self, upload_id):
        if upload_id not in self.uploads:
            raise ClientError({"Error": {"Code": "NoSuchUpload"}}, "ListParts")
        return self.uploads[upload_id]

    def list_parts(self, key, upload_id):
        parts = self._parts(upload_id)
        return [
            {"part_number": n, "size_bytes": len(d), "etag": f'"etag-{n}"'}
            for n, d in sorted(parts.items())
        ]

    def complete_multipart_upload(self, key, upload_id, parts):
        stored = self._parts(upload_id)
        assert [p["etag"] for p in parts] == [f'"etag-{n}"' for n in sorted(stored)]
        self.objects[key] = b"".join(stored[p["part_number"]] for p in parts)
        del self.uploads[upload_id]

    def abort_multipart_upload(self, key, upload_id):
        self._parts(upload_id)
        del self.uploads[upload_id]

    def read_head(self, key, n):
        return self.objects[key][:n]

    def presigned_get(self, key, expires=3600):
        return f"https://s3.test/{key}"

    def presigned_put(self, key, headers, expires=3600):
        self.signed_headers[key] = headers
        return f"https://s3.test/{key}?put"

    def object_exists(self, key):
        return key in self.objects

    def copy_object(self, source_key, target_key):
        if source_key not in self.objects:
            raise ClientError({"Error": {"Code": "NoSuchKey"}}, "CopyObject")
        self.objects[target_key] = self.objects[source_key]

    def delete_object(self, key):
        del self.objects[key]

    def delete_objects(self, keys):
        for key in keys:
            self.objects.pop(key, None)


@pytest.fixture
def s3(monkeypatch) -> FakeS3:
    fake = FakeS3()
    for name in (
        "create_multipart_upload",
        "presigned_upload_parts",
        "list_parts",
        "complete_multipart_upload",
        "abort_multipart_upload",
        "read_head",
        "presigned_get",
        "presigned_put",
        "object_exists",
        "copy_object",
        "delete_object",
        "delete_objects",
    ):
        monkeypatch.setattr(storage, name, getattr(fake, name))
    return fake


class FakeModal:
    """Stand-in for the parts of the `modal` module that app.launcher uses.

    Call ids are fc-1, fc-2, ... in launch order, whatever the function. A call is still running
    until the test puts its outcome, or an exception to raise, in `results`.
    """

    exception = modal.exception

    def __init__(self):
        self.requests: list[dict] = []
        self.functions: list[str] = []  # the function that each of the requests went to
        self.results: dict[str, dict | Exception] = {}
        self.cancelled: list[str] = []
        self.launch_error: Exception | None = None
        self.target: tuple | None = None  # (app, function, environment) of the last launch
        self.Function = SimpleNamespace(from_name=self._function)
        self.FunctionCall = SimpleNamespace(from_id=self._call)
        self.stages: set[str] = set()  # the folders on the volume "nextup-stages"
        self.volume_error: Exception | None = None
        self.Volume = SimpleNamespace(from_name=self._volume)

    def _function(self, app_name, name, *, environment_name=None):
        self.target = (app_name, name, environment_name)
        return SimpleNamespace(spawn=self._spawn)

    def _volume(self, name, *, environment_name=None):
        assert (name, environment_name) == ("nextup-stages", "main")
        return SimpleNamespace(remove_file=self._remove_file)

    def _remove_file(self, path, recursive=False):
        if self.volume_error:
            raise self.volume_error
        if path not in self.stages:
            raise FileNotFoundError(path)
        assert recursive, "it is a folder"
        self.stages.remove(path)

    def _spawn(self, request):
        if self.launch_error:
            raise self.launch_error
        self.functions.append(self.target[1])
        self.requests.append(request)
        return self._call(f"fc-{len(self.requests)}")

    def _call(self, call_id):
        return SimpleNamespace(
            object_id=call_id,
            get=lambda timeout=None: self._get(call_id),
            cancel=lambda **_: self.cancelled.append(call_id),
        )

    def _get(self, call_id):
        # The real client raises Python's own TimeoutError here, not Modal's.
        result = self.results.get(call_id, TimeoutError())
        if isinstance(result, Exception):
            raise result
        return result


@pytest.fixture(autouse=True)
def gpu(monkeypatch) -> FakeModal:
    """Always on, so no test can start a real, paid job."""
    fake = FakeModal()
    monkeypatch.setattr(launcher, "modal", fake)
    return fake


@pytest.fixture
def finish(s3):
    """What the GPU job does with a request: upload its files, then report. Returns the outcome."""

    def _finish(request: dict, **changes) -> dict:
        for name, upload in request["uploads"].items():
            s3.objects[urlsplit(upload["url"]).path.lstrip("/")] = f"new {name}".encode()
        court = "court" in request
        # With a court, people outside of it aren't tracked, so its version is part of the others.
        tracking = "decode1.detect1.reg1.track1.post1" if court else "decode1.detect1.track1.post1"
        mapped = {
            "artifacts": [
                {"name": f"{stage}.json", "stage": stage, "stage_version": f"{tracking}.{stage}-1",
                 "type": stage, "bytes": 20, "raw_bytes": 200, "content_encoding": "gzip"}
                for stage in ("trajectories", "topdown")
            ],
            "court": {
                "mapped_fraction": 0.9, "length_ft": 85.5, "length_source": "measured",
                "gaps": [{"start_s": 10.0, "end_s": 16.0, "reason": "drifted"}],
            },
        }  # fmt: skip
        return {
            "job_id": request["job_id"],
            "video_id": request["video_id"],
            "status": "succeeded",
            "error": None,
            "pipeline_version": f"{tracking}.overlay-1",
            "artifacts": [
                {"name": "tracks.json", "stage": "postprocess", "stage_version": tracking,
                 "type": "tracks", "bytes": 15, "content_encoding": None},
                {"name": "tracking_summary.json", "stage": "postprocess",
                 "stage_version": tracking, "type": "tracking_summary", "bytes": 25,
                 "content_encoding": None},
                {"name": "overlay.json", "stage": "overlay",
                 "stage_version": f"{tracking}.overlay-1", "type": "overlay", "bytes": 16,
                 "raw_bytes": 160, "content_encoding": "gzip"},
                *(mapped["artifacts"] if court else []),
            ],
            **({"court": mapped["court"]} if court else {}),
            "tracks": [
                {"track_id": 0, "role": "player", "start_s": 0.0, "end_s": 41.5},
                {"track_id": 3, "role": "referee", "start_s": 2.0, "end_s": 60.0},
            ],
            "video": {"width": 1920, "height": 1080, "fps": 30.0, "frames": 1800,
                      "duration_s": 60.0, "timestamp_origin": "media_timeline"},
            "counts": {"detections": 21000, "overlay_boxes": 17000, "tracks": 2},
            "provenance": {"weights_sha256": "0" * 64},
            "stage_seconds": {"download": 1.2, "detect": 36.0, "track": 14.0, "upload": 0.8},
            "gpu_seconds": 54.0,
            "est_cost_usd": 0.0159,
            "usd_per_gpu_hour": 1.0581,
            **changes,
        }

    return _finish


# A solved high-school court, 85.5 ft long, as check_court reports it.
SOLUTION = {
    "schema_version": "court-solution-1",
    "solver_version": "court-solver-v1",
    "court": {
        "level": "hs", "length_ft": 85.5, "width_ft": 50.0, "length_source": "measured",
        "lane_width_ft": 12.0, "three_radius_ft": 19.75, "three_corner_ft": 19.75,
        "ft_line_from_baseline_ft": 19.0, "basket_from_baseline_ft": 5.25,
        "circle_radius_ft": 6.0, "restricted_radius_ft": None,
    },
    "image_size": [1920, 1080],
    "camera_model": "panorama",
    "frame_params": ["x0", "y0"],
    "line_style": "dark",
    "exclude_lines": [],
    "keyframes": [
        {"timestamp_s": 12.5, "camera": {"f": 1500.25}, "alignment": 0.9,
         "landmarks": {"center": [960.5, 540.0]}}
    ],
}  # fmt: skip


def checked(request: dict, **changes) -> dict:
    """What check_court answers when the clicks fit."""
    line = {"name": "halfcourt", "points": [[960.0, 300.0], [962.5, 900.0]]}
    return {
        "calibration_id": request["calibration_id"],
        "status": "solved",
        "error": None,
        "solution": SOLUTION,
        "problems": [],
        "preview": [{"timestamp_s": 12.5, "lines": [line]}],
        **changes,
    }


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
            with SessionLocal() as db:
                outcomes.apply_outcome(db, outcome)
        return vid

    return make


class Gate:
    """Wraps a function so that a call stops at the door until the test opens it."""

    def __init__(self, function):
        self.function = function
        self.reached, self.opened = threading.Event(), threading.Event()

    def __call__(self, *args):
        self.reached.set()
        assert self.opened.wait(10)
        return self.function(*args)


def wait_until_blocked() -> None:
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


@pytest.fixture
def settings():
    return get_settings()


def _user_from_header(x_test_user: str = Header()) -> str:
    return x_test_user


@pytest.fixture
def client(s3):
    """Requests as user "alice"; pass headers=BOB to act as someone else."""
    app.dependency_overrides[current_user_id] = _user_from_header
    yield TestClient(app, headers={"x-test-user": "alice"})
    app.dependency_overrides.clear()
