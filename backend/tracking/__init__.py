"""Phase 2 CV package: decode -> detect -> track -> versioned artifacts.

Deliberately free of FastAPI imports, so the GPU function on Modal (remote/job.py) runs
this package without dragging the API along. Nothing here imports `app`.
"""
