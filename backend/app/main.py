import json

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from starlette.datastructures import MutableHeaders
from starlette.middleware.errors import ServerErrorMiddleware
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.auth import current_user_id
from app.config import get_settings
from app.observability import init_sentry, running_commit
from app.routers import courts, jobs, results, uploads, videos, webhooks

# On every answer, errors included. Many hold signed links to film, and whoever has such a link
# can watch it: no cache may keep one, and no search engine may list one.
PRIVATE = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "X-Robots-Tag": "noindex, nofollow",
}


class PrivateAnswers:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def send_private(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message).update(PRIVATE)
            await send(message)

        await self.app(scope, receive, send_private)


# The largest honest body is a court clicked in 12 frames, with every landmark in each: 25 KB.
MAX_BODY_BYTES = 64 * 1024


class SmallBodies:
    """Stops reading a body that is too large. FastAPI reads all of it into memory before it looks
    at the sign-in, so a few strangers with 200 MB each could take the server down."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        left = MAX_BODY_BYTES

        # Counts what arrives: a proxy may send a body on in pieces, without a Content-Length.
        async def receive_small() -> Message:
            nonlocal left
            message = await receive()
            left -= len(message.get("body", b""))
            if left < 0:
                raise HTTPException(413, "Body is too large")
            return message

        # Modal's reports are larger. That route has a limit of its own.
        is_webhook = scope.get("path") == "/webhooks/modal"
        await self.app(scope, receive if is_webhook else receive_small, send)


init_sentry()  # before FastAPI(), so the SDK can instrument it
settings = get_settings()
app = FastAPI(
    title="Next-Up API",
    # Without it, /docs and /redoc don't exist either.
    openapi_url=None if settings.deployed else "/openapi.json",
    # Behind Railway's proxy these would lead to http://, and the website never needs them.
    redirect_slashes=False,
)

# The last one added is the outermost. Starlette also has a ServerErrorMiddleware of its own, but
# outside all of these: its answer to a crash would lack their headers, and without CORS a browser
# tells the website that the network failed. Ours answers first and raises the error again, so it
# still reaches the log and Sentry.
app.add_middleware(ServerErrorMiddleware)
app.add_middleware(SmallBodies)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.frontend_origin],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(PrivateAnswers)


@app.exception_handler(RequestValidationError)
def unusable_request(request: Request, exc: RequestValidationError) -> Response:
    """FastAPI's own answer, without the input it quotes. That can be long, and it can hold what
    JSON has no words for, such as NaN: the answer would be a crash instead of a 422."""
    errors = [{key: error[key] for key in ("type", "loc", "msg")} for error in exc.errors()]
    return Response(json.dumps({"detail": errors}), 422, media_type="application/json")


# The sign-in is checked here too, so that it comes before the endpoints' own dependencies. When
# Supabase hangs, requests wait for its keys, and they must not hold a database turn meanwhile.
for router in (uploads.router, jobs.router, results.router, videos.router, courts.router):
    app.include_router(router, dependencies=[Depends(current_user_id)])
app.include_router(webhooks.router)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "commit": running_commit()}
