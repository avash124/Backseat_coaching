"""Paired source-detail experiment on public 720p validation frames. No cloud access."""

import json
import os
from collections import Counter

import cv2
import numpy as np

from tracking.autolabel.batch import ROOT
from tracking.autolabel.broadcast import BALL
from tracking.autolabel.decide import match_boxes
from tracking.autolabel.pilot import PUBLIC
from tracking.config import DEFAULT_WEIGHTS
from tracking.labeling import box_iou, read_yolo_labels, sha256_file
from tracking.review.serve import lock_folder, save_json

FULL = PUBLIC.parents[1] / "full_v1" / "val"
NAMES = ("player", "referee", "ball")
OVERLAP = 0.15


def paired_views(image):
    if image.shape[:2] != (720, 1280):
        raise ValueError("Expected the native 720p validation images")
    reduced = cv2.resize(image, (640, 360), interpolation=cv2.INTER_AREA)
    return cv2.resize(reduced, (1280, 720), interpolation=cv2.INTER_LINEAR), image


def measure(truth, found):
    """Count correctly paired boxes by role. A merged pair can earn one hit at most."""
    truth = np.asarray(truth, float).reshape(-1, 5)
    found = np.asarray(found, float).reshape(-1, 5)
    result = Counter()
    for role, name in enumerate(NAMES):
        boxes = truth[truth[:, 0] == role, 1:]
        guesses = found[found[:, 0] == role, 1:]
        pairs = match_boxes(boxes, guesses)
        result[name + "_hits"] = len(pairs)
        result[name + "_actual"] = len(boxes)
        result[name + "_predicted"] = len(guesses)
        if role == 0:
            others = truth[truth[:, 0] == 1, 1:]
            all_people = np.vstack([boxes, others])
            overlap = box_iou(boxes, all_people)
            np.fill_diagonal(overlap, 0)
            crowded = (overlap >= OVERLAP).any(axis=1)
            result["crowded_actual"] = int(crowded.sum())
            result["crowded_hits"] = sum(int(crowded[i]) for i in pairs)
    return result


def main():
    from ultralytics import YOLO

    files = sorted((FULL / "images").glob("*.jpg"))
    if len(files) != 180:
        raise ValueError("Expected the E-BARD 180-frame validation split")
    weights = [DEFAULT_WEIGHTS, BALL]
    versions = [sha256_file(p) for p in weights]
    out = ROOT / "public" / "detail-v1"
    with lock_folder(ROOT):
        models = []
        totals = [Counter(), Counter()]
        for start in range(0, len(files), 2):
            subset = files[start : start + 2]
            key = [
                (sha256_file(p), sha256_file(FULL / "labels" / (p.stem + ".txt"))) for p in subset
            ]
            version = json.dumps([key, versions])
            path = out / "parts" / f"{start:03d}.json"
            saved = json.loads(path.read_text()) if path.exists() else {}
            if saved.get("version") != version:
                if not models:
                    models = [YOLO(str(p)) for p in weights]
                    if [models[0].names[i] for i in range(2)] != list(NAMES[:2]) or models[1].names[
                        0
                    ] != "basketball":
                        raise ValueError("Wrong label order")
                images = [img for p in subset for img in paired_views(cv2.imread(str(p)))]
                predictions = [[] for _ in images]
                for kind, model in enumerate(models):
                    results = model.predict(
                        images,
                        device="0",
                        imgsz=1280,
                        conf=0.25,
                        quantize=16,
                        classes=[0] if kind else [0, 1],
                        verbose=False,
                        max_det=100,
                    )
                    for rows, frame in zip(predictions, results, strict=True):
                        for x, y, r, b, _, cls in frame.boxes.data.cpu().tolist():
                            rows.append([2 if kind else int(cls), x, y, r, b])
                stats = []
                for i, rows in enumerate(predictions):
                    label = FULL / "labels" / (subset[i // 2].stem + ".txt")
                    stats.append(dict(measure(read_yolo_labels(label, 1280, 720), rows)))
                saved = {"version": version, "stats": stats}
                save_json(path, saved)
            for i, counts in enumerate(saved["stats"]):
                totals[i % 2].update(counts)
            if (start + 2) % 30 == 0:
                print(start + 2, flush=True)
        report = {
            "frames": len(files),
            "threshold": 0.25,
            "iou": 0.5,
            "overlap": OVERLAP,
            "weights": versions,
            "simulated_360p": dict(totals[0]),
            "native_720p": dict(totals[1]),
        }
        save_json(out / "result.json", report)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    main()
