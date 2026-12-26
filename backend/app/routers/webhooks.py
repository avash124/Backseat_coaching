"""POST /webhooks/modal: the GPU job reports that it has finished.

There is no signed-in user here. The job signs the raw body with a shared secret
(HMAC-SHA256, header X-Nextup-Signature: sha256=<hex>), and nothing in the body is parsed
before that signature has been checked. For that the whole body has to be in memory, so the
address that the job was given has a key in it, and without the key nothing is read at all.
"""

import hashlib
import hmac
import json

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from sqlalchemy.orm import Session

from app import outcomes
from app.config import get_settings
from app.db import get_db

router = APIRouter(prefix="/webhooks", tags=["webhooks"])

# An outcome has about 7 KB per minute of film, so a long game's is 1 or 2 MB.
MAX_BODY_BYTES = 10 * 1024 * 1024


async def _raw_body(request: Request, key: str = "") -> bytes:
    """The body exactly as sent. Counts what arrives: Content-Length can be missing or wrong."""
    if not hmac.compare_digest(get_settings().webhook_key.encode(), key.encode()):
        raise HTTPException(status_code=401, detail="Bad signature")
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_BODY_BYTES:
            raise HTTPException(status_code=413, detail="Body is too large")
    return bytes(body)


def _is_signed(body: bytes, signature: str) -> bool:
    secret = get_settings().webhook_secret
    if not secret:
        return False  # anyone can sign with an empty secret
    expected = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    # Bytes, because compare_digest raises on text that isn't ASCII, which a header can hold.
    return hmac.compare_digest(expected.encode(), signature.encode())


# Not async, so FastAPI runs it in a worker thread: it waits on the database and storage.
@router.post("/modal", status_code=204)
def modal_webhook(
    body: bytes = Depends(_raw_body),
    x_nextup_signature: str = Header(default=""),
    db: Session = Depends(get_db),
) -> None:
    if not _is_signed(body, x_nextup_signature):
        raise HTTPException(status_code=401, detail="Bad signature")
    try:
        outcome = json.loads(body)
    except ValueError:
        outcome = None
    if not isinstance(outcome, dict):
        raise HTTPException(status_code=422, detail="Expected a JSON object")
    outcomes.apply_outcome(db, outcome)
