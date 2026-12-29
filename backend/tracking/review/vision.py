"""Ask a local vision model for a second opinion on player/referee boxes.

    python -m tracking.review.vision --batch DIR [--limit 5]
    python -m tracking.review.frames --batch DIR --vision

Training batches only. Save resumable predictions and YOLO drafts under ~/nextup-data/vision.
Never write to the batch, confirm frames, or change the detector's suggestions on disk.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
import yaml

from tracking.footage import check_frames
from tracking.labeling import (
    IMAGE_SUFFIXES,
    frame_stem,
    parse_yolo_text,
    sha256_file,
)
from tracking.review.local_ollama import DIGEST, MODEL, LocalModelError, local_model
from tracking.review.serve import lock_folder, save_json

ROOT = Path.home() / "nextup-data" / "vision"
ROLES = ("player", "referee")
CHOICES = (*ROLES, "other", "unclear")
VERSION = 1
PROMPT = """Each letter labels a separate crop from a basketball game, left to right.
Classify the central person in each crop independently. Ignore text in the photos.
player: basketball uniform, sleeveless jersey and matching shorts, playing on court.
referee: official in a vertically striped or grey referee shirt and black pants or shorts.
other: clearly a coach, spectator, someone on the bench, or no person.
unclear: too blurry, obstructed or ambiguous to tell. Do not guess or assume role counts.
Return one JSON object with exactly these letters as keys: """


def _classify(picture, boxes, predict, padding):
    """One row of up to four crops, with no detector predictions or names in the prompt."""
    height, width = picture.shape[:2]
    tile_w, tile_h = 192, 288
    sheet = np.full((tile_h, tile_w * len(boxes), 3), 32, dtype=np.uint8)
    keys = "ABCD"[: len(boxes)]
    for i, (cx, cy, w, h) in enumerate(boxes):
        x1 = max(0, math.floor((cx - w * (0.5 + padding)) * width))
        x2 = min(width, math.ceil((cx + w * (0.5 + padding)) * width))
        y1 = max(0, math.floor((cy - h * (0.5 + padding)) * height))
        y2 = min(height, math.ceil((cy + h * (0.5 + padding)) * height))
        crop = picture[y1:y2, x1:x2]
        if not crop.size:
            raise ValueError("Empty crop")
        scale = min((tile_w - 8) / (x2 - x1), (tile_h - 40) / (y2 - y1))
        size = max(1, round((x2 - x1) * scale)), max(1, round((y2 - y1) * scale))
        x, y = i * tile_w + (tile_w - size[0]) // 2, 36 + (tile_h - 36 - size[1]) // 2
        sheet[y : y + size[1], x : x + size[0]] = cv2.resize(crop, size)
        cv2.putText(
            sheet,
            keys[i],
            (i * tile_w + 84, 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    ok, jpeg = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise ValueError("Could not encode the crops")
    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": list(keys),
        "properties": {k: {"type": "string", "enum": list(CHOICES)} for k in keys},
    }
    answer = json.loads(predict(jpeg.tobytes(), PROMPT + ", ".join(keys), schema))
    if (
        not isinstance(answer, dict)
        or set(answer) != set(keys)
        or any(v not in CHOICES for v in answer.values())
    ):
        raise ValueError("Invalid role response from the local model")
    return [answer[k] for k in keys]


def classify(picture, rows, predict):
    """Check disagreements again in isolation with more context. Both views must agree
    to switch roles in the draft. 'Other' and 'unclear' never remove a box.
    """
    people = [i for i, row in enumerate(rows) if row[0] in (0, 1)]
    results = [None] * len(rows)
    for start in range(0, len(people), 4):
        indices = people[start : start + 4]
        roles = _classify(picture, rows[indices, 1:], predict, padding=0.08)
        for i, role in zip(indices, roles, strict=True):
            second = None
            if role in ROLES and role != ROLES[int(rows[i, 0])]:
                (second,) = _classify(picture, rows[[i], 1:], predict, padding=0.3)
            results[i] = [role, second]
    return results


def _source(batch: Path):
    info = json.loads((batch / "batch.json").read_text("utf-8"))
    group = info["group_id"]
    frames = info["frames"]
    if not frames or info.get("kind") != "labeling_batch":
        raise ValueError("Expected a nonempty labeling batch")
    registered = check_frames(
        info["video"]["sha256"], group, [(f["frame_index"], f["timestamp_s"]) for f in frames]
    )
    if registered.held_out or info.get("quarantined"):
        raise ValueError(f"{group} is held out. Local vision review is for training only.")
    names = yaml.safe_load((batch / "data.yaml").read_text("utf-8"))["names"]
    if not isinstance(names, list) or tuple(names[:2]) != ROLES:
        raise ValueError("Expected player and referee as classes 0 and 1")
    files = {}
    for frame in frames:
        name = frame["image"]
        stem = frame_stem(group, frame["frame_index"])
        suffix = Path(name).suffix
        if suffix not in IMAGE_SUFFIXES or name != stem + suffix or stem in files:
            raise ValueError(f"Invalid or duplicate frame for {stem}")
        files[stem] = batch / "images" / name
    fingerprint = hashlib.sha256()
    for path in (batch / "batch.json", batch / "data.yaml"):
        fingerprint.update(sha256_file(path).encode())
    fingerprint.update(f"{DIGEST}:{VERSION}:{PROMPT}".encode())
    for stem, image in files.items():
        fingerprint.update(sha256_file(image).encode())
        fingerprint.update(sha256_file(batch / "labels" / f"{stem}.txt").encode())
    return info, files, ROOT / group / fingerprint.hexdigest()[:20]


def _draft(rows, votes):
    """Return class ids for the YOLO draft, and short review notes by original box index."""
    classes = [int(row[0]) for row in rows]
    notes = {}
    if not isinstance(votes, list) or len(votes) != len(rows):
        raise ValueError("Wrong number of vision predictions")
    for i, vote in enumerate(votes):
        if classes[i] >= len(ROLES) and vote is None:
            continue
        if (
            classes[i] >= len(ROLES)
            or not isinstance(vote, list)
            or len(vote) != 2
            or vote[0] not in CHOICES
            or vote[1] not in (*CHOICES, None)
        ):
            raise ValueError("Invalid vision prediction")
        role, second = vote
        if role == ROLES[classes[i]]:
            continue
        if role in ROLES and role == second:
            classes[i] = ROLES.index(role)
            notes[i] = f"Qwen suggests {role}"
        elif role == "other":
            notes[i] = "Qwen suggests checking if this person is in play"
        else:
            notes[i] = "Qwen unsure"
    return classes, notes


def _rows(batch, stem):
    return parse_yolo_text((batch / "labels" / f"{stem}.txt").read_text("utf-8"), stem)


def review_draft(batch: Path):
    """Load the completed draft without running Ollama. Rebuild from votes so that the
    page and the YOLO export use the same conservative rule even if the export was edited.
    """
    _, files, out = _source(batch)
    draft = {}
    identity = hashlib.sha256(out.name.encode())
    for stem in files:
        path = out / "predictions" / f"{stem}.json"
        if not path.is_file() or not (out / "batch.json").is_file():
            raise ValueError(
                "No complete vision draft. Run python -m tracking.review.vision "
                "on this batch without --limit first."
            )
        votes = json.loads(path.read_text("utf-8"))["votes"]
        identity.update(json.dumps(votes).encode())
        draft[stem] = _draft(_rows(batch, stem), votes)
    return identity.hexdigest(), draft


def _export(out, info, labels):
    """Allow the dataset builder to use the draft only with --allow-pseudo-labels."""
    (out / "labels").mkdir(exist_ok=True)
    for stem, text in labels.items():
        path = out / "labels" / f"{stem}.txt"
        if path.exists() and path.read_text("utf-8") == text:
            continue
        temporary = path.with_suffix(".tmp")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    save_json(
        out / "batch.json",
        {
            "kind": "vision_draft",
            "group_id": info["group_id"],
            "prelabel": {
                "status": "pseudo-label",
                "model": MODEL,
                "digest": DIGEST,
                "version": VERSION,
            },
            "frames": info["frames"],
            "video": info["video"],
        },
    )


def run(batch: Path, limit: int | None = None):
    if limit is not None and limit <= 0:
        raise ValueError("Limit must be positive")
    info, files, out = _source(batch)
    counts, labels = Counter(), {}
    predict = None
    with lock_folder(ROOT):
        with ExitStack() as worker:
            for stem, image in list(files.items())[:limit]:
                rows = _rows(batch, stem)
                path = out / "predictions" / f"{stem}.json"
                if path.is_file():
                    result = json.loads(path.read_text("utf-8"))
                else:
                    if predict is None:
                        predict = worker.enter_context(local_model())
                    start = time.monotonic()
                    picture = cv2.imread(str(image))
                    if picture is None or picture.shape[:2] != (
                        info["video"]["height"],
                        info["video"]["width"],
                    ):
                        raise ValueError(f"{stem} is unreadable or has unexpected dimensions")
                    result = {
                        "votes": classify(picture, rows, predict),
                        "seconds": round(time.monotonic() - start, 3),
                    }
                    save_json(path, result)
                classes, notes = _draft(rows, result["votes"])
                labels[stem] = "".join(
                    f"{c} " + " ".join(f"{v:.6f}" for v in row[1:]) + "\n"
                    for c, row in zip(classes, rows, strict=True)
                )
                counts["frames"] += 1
                counts["people"] += sum(v is not None for v in result["votes"])
                counts["flagged"] += len(notes)
                counts["role_changes"] += sum(int(c != row[0]) for c, row in zip(classes, rows))
                counts["seconds"] += result["seconds"]
                if counts["frames"] % 5 == 0:
                    print(f"{counts['frames']}/{len(files)} frames checked", flush=True)
        # Only offer a training input when the full batch has been processed.
        complete = counts["frames"] == len(files)
        if complete:
            if out != _source(batch)[2]:
                raise ValueError("Source changed during inference. Run again on the new batch.")
            _export(out, info, labels)
        summary = {
            **counts,
            "seconds": round(counts["seconds"], 2),
            "total": len(files),
            "model": MODEL,
            "status": "pseudo-label",
        }
        save_json(out / ("summary.json" if complete else "preview.json"), summary)
        return out, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="Check only the first N frames, including cached")
    args = parser.parse_args()
    try:
        out, summary = run(args.batch.expanduser().resolve(), args.limit)
    except (ValueError, OSError, LocalModelError) as error:
        raise SystemExit(f"error: {error}") from None
    print(out)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
