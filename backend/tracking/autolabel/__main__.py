"""Generate training suggestions locally. No cloud calls, uploads or automatic confirmations."""

import argparse
from pathlib import Path

from tracking.autolabel.batch import ROOT, collect, export
from tracking.review.local_ollama import LocalModelError
from tracking.review.serve import lock_folder, serve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--limit", type=int, help="Preview detections on the first N frames")
    parser.add_argument(
        "--context", action="store_true", help="Use local Qwen to check roles in the scene"
    )
    parser.add_argument(
        "--review", action="store_true", help="Open the separate draft in the review UI"
    )
    parser.add_argument("--port", type=int, default=8212)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and (args.review or args.context):
        parser.error("A preview cannot be reviewed or scored with --context")
    batch = args.batch.expanduser().resolve()
    try:
        cache = collect(batch, args.limit, args.device)
        if args.limit is None:
            if args.context:
                import gc
                import sys

                gc.collect()
                if "torch" in sys.modules and sys.modules["torch"].cuda.is_initialized():
                    sys.modules["torch"].cuda.empty_cache()
            with lock_folder(ROOT):
                out = export(batch, cache, context=args.context)
            print((out / "summary.json").read_text("utf-8"))
            print(
                f'python -m tracking.review.frames --batch "{batch}" --auto "{out}" --port {args.port}'
            )
            if args.review:
                from tracking.review.frames import FramesApp

                serve(FramesApp(batch, auto=out), args.port, not args.no_browser)
    except (ValueError, OSError, LocalModelError) as error:
        raise SystemExit(f"error: {error}") from None


if __name__ == "__main__":
    main()
