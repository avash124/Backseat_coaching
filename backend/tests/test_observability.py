"""What would leave the process for Sentry, captured from the real SDK.

Events quote the source lines around a crash, including this file's. So every secret here is
made up at run time: one written out in the code would always be found in the event.
"""

import json
import logging
import os
import subprocess
import sys
import uuid
from pathlib import Path

import pytest
import sentry_sdk
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from sentry_sdk.transport import Transport
from sqlalchemy.exc import SQLAlchemyError

from app import observability
from app.config import Settings
from app.db import SessionLocal
from app.models import Video
from app.observability import init_sentry

BACKEND = Path(__file__).resolve().parents[1]


def _secret() -> str:
    return uuid.uuid4().hex


class Outbox(Transport):
    def __init__(self):
        super().__init__()
        self.sent: list[str] = []

    def capture_envelope(self, envelope):
        self.sent += [json.dumps(item.payload.json) for item in envelope.items]


@pytest.fixture
def outbox(monkeypatch):
    monkeypatch.setenv("SENTRY_DSN", "https://public@sentry.test/1")
    init_sentry()
    outbox = sentry_sdk.get_client().transport = Outbox()
    yield outbox
    sentry_sdk.init()  # off again: without a DSN nothing is sent


def test_off_without_a_dsn(monkeypatch):
    monkeypatch.delenv("SENTRY_DSN", raising=False)
    init_sentry()
    assert not sentry_sdk.get_client().is_active()


def test_the_app_turns_it_on(tmp_path):
    """In a process of its own, because the app only does that when it is first imported."""
    code = "import app.main, sentry_sdk; assert sentry_sdk.get_client().is_active()"
    env = {
        **os.environ, "PYTHONPATH": str(BACKEND), "SENTRY_DSN": "https://public@sentry.test/1"
    }
    # Not in backend/, where the developer's .env would be read.
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, check=True)


def test_events_name_the_running_commit(monkeypatch, tmp_path, outbox):
    monkeypatch.setattr(observability, "COMMIT_FILE", tmp_path / "COMMIT")
    observability.COMMIT_FILE.write_text(f"{'c0' * 20}\n")
    init_sentry()
    assert sentry_sdk.get_client().options["release"] == "c0" * 20


def test_a_logged_error_is_reported_and_scrubbed(outbox):
    name, key, signature = _secret(), _secret(), _secret()
    coach = f"{name}@school.org"
    link = f"https://s3.test/raw.mp4?X-Amz-Credential={key}&X-Amz-Signature={signature}"
    logger = logging.getLogger("app.outcomes")
    logger.warning("%s opened %s", coach, link)
    logger.error("Job 1 failed for %s: %s", coach, link)
    sentry_sdk.flush()  # plain log lines would be sent in batches, some seconds later

    [event] = outbox.sent  # one event, and no copy of the log lines themselves
    assert "Job 1 failed" in event
    assert not [secret for secret in (name, key, signature) if secret in event]


def test_a_crash_reports_nothing_about_the_request(outbox):
    query, player, token, cookie = _secret(), _secret(), _secret(), _secret()
    app = FastAPI()

    @app.post("/uploads")
    def upload(body: dict):
        filename = body["filename"]
        raise RuntimeError(f"boom {len(filename)}")

    TestClient(app, raise_server_exceptions=False).post(
        f"/uploads?token={query}",
        json={"filename": f"{player}.mp4"},
        headers={"Authorization": f"Bearer {token}", "Cookie": f"session={cookie}"},
    )

    [event] = outbox.sent
    assert "boom 36" in event
    assert not [secret for secret in (query, player, token, cookie) if secret in event]


def test_an_error_does_not_bring_the_requests_before_it_along(outbox, monkeypatch):
    """The server's access log has the callers' addresses in it, and the key of the webhook's."""
    access = logging.getLogger("uvicorn.access")
    monkeypatch.setattr(access, "level", logging.INFO)
    address, key = _secret(), _secret()
    access.info('%s - "%s %s"', address, "POST", f"/webhooks/modal?key={key}")
    logging.getLogger("app").error("boom")

    [event] = outbox.sent
    assert "boom" in event
    assert not [secret for secret in (address, key) if secret in event]


def test_the_real_app_reports_a_crash_once(outbox, client, monkeypatch):
    """It answers crashes itself (app/main.py), but must not swallow them."""
    monkeypatch.setattr("app.main.running_commit", lambda: 1 / 0)
    with pytest.raises(ZeroDivisionError):  # what uvicorn sees, and logs
        client.get("/health")
    [event] = outbox.sent
    assert "ZeroDivisionError" in event


def test_an_outage_at_supabase_is_not_reported_by_every_request(outbox):
    """auth.py logs it once. Thousands of 503 events would use up the month's quota."""
    app = FastAPI()  # a new one: Sentry only hooks into an app that is set up after it was turned on

    @app.get("/")
    def unavailable():
        raise HTTPException(503)

    assert TestClient(app).get("/").status_code == 503
    assert outbox.sent == []


def test_refused_settings_leave_out_the_values(outbox, monkeypatch):
    values = {name: _secret() for name in ("DATABASE_URL", "S3_SECRET_KEY", "WEBHOOK_SECRET")}
    monkeypatch.setenv("RAILWAY_ENVIRONMENT_NAME", "production")
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(RuntimeError) as error:
        Settings()
    sentry_sdk.capture_exception(error.value)

    [event] = outbox.sent
    assert "AUTH_ENABLED must be true" in event
    assert not [value for value in values.values() if value in event]


def test_a_database_error_leaves_out_the_row(outbox):
    player = _secret()
    with SessionLocal() as db:
        db.add(Video(filename=f"{player}.mp4"))  # storage_key is required
        with pytest.raises(SQLAlchemyError) as error:
            db.commit()
    sentry_sdk.capture_exception(error.value)

    [event] = outbox.sent
    assert "storage_key" in event  # still says what went wrong
    assert player not in event
