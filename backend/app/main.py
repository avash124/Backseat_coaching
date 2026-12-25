from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.observability import init_sentry
from app.routers import jobs, results, uploads, videos, webhooks

init_sentry()  # before FastAPI(), so the SDK can instrument it
app = FastAPI(title="Next-Up API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[get_settings().frontend_origin],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(uploads.router)
app.include_router(jobs.router)
app.include_router(results.router)
app.include_router(videos.router)
app.include_router(webhooks.router)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
