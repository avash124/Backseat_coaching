"""Compare all drafts against the same checked training labels, including missing boxes."""

import argparse
import json
from collections import Counter
from pathlib import Path

from tracking.autolabel.batch import source, validate_draft
from tracking.autolabel.decide import compare
from tracking.autolabel.pilot import summarize
from tracking.labeling import corrected_import, read_yolo_labels


def audit(batch, draft, checked, *, vision=False):
    validate_draft(batch, draft)
    info, _ = source(batch)
    stems = [Path(f["image"]).stem for f in info["frames"]]
    record = corrected_import(checked)
    if (
        not record
        or record.get("video_sha256") != info["video"]["sha256"]
        or record["group_id"] != info["group_id"]
        or {p.stem for p in checked.glob("*.txt")} != set(stems)
    ):
        raise ValueError("Need a complete, verified correction for these training frames")
    width, height = info["video"]["width"], info["video"]["height"]
    methods = {"original": Counter(), "automatic": Counter()}
    if vision:
        from tracking.review.vision import review_draft

        _, votes = review_draft(batch)
        methods["crop_vision"] = Counter()
    for stem in stems:
        filename = stem + ".txt"
        truth = read_yolo_labels(checked / filename, width, height)
        original = read_yolo_labels(batch / "labels" / filename, width, height)
        automatic = read_yolo_labels(draft / "labels" / filename, width, height)
        methods["original"].update(compare(truth, original))
        methods["automatic"].update(compare(truth, automatic))
        if vision:
            original[:, 0] = votes[stem][0]
            methods["crop_vision"].update(compare(truth, original))
    return {
        "group": info["group_id"],
        "reference_sha256": record["labels_sha256"],
        "blind_frames": len(record.get("blind_frames", [])),
        "review_seconds": record.get("review_seconds"),
        "results": {name: summarize(counts, len(stems)) for name, counts in methods.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--auto", type=Path, required=True)
    parser.add_argument(
        "--checked",
        type=Path,
        help="Reviewed labels directory. Defaults to this draft's corrected/labels",
    )
    parser.add_argument(
        "--vision", action="store_true", help="Also measure the completed local crop draft"
    )
    args = parser.parse_args()
    try:
        print(
            json.dumps(
                audit(
                    args.batch,
                    args.auto,
                    args.checked or args.auto / "corrected" / "labels",
                    vision=args.vision,
                ),
                indent=2,
            )
        )
    except (ValueError, OSError) as error:
        raise SystemExit(f"error: {error}") from None


if __name__ == "__main__":
    main()
