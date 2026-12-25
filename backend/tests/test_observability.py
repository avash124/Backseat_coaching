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
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sentry_sdk.transport import Transport
from sqlalchemy.exc import SQLAlchemyError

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


def test_the_app_turns_it_on():
    """In a process of its own, because the app only does that when it is first imported."""
    code = "import app.main, sentry_sdk; assert sentry_sdk.get_client().is_active()"
    env = {**os.environ, "SENTRY_DSN": "https://public@sentry.test/1"}
    subprocess.run([sys.executable, "-c", code], cwd=BACKEND, env=env, check=True)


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
