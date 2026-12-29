"""Offline public benchmark by default. Only an explicit paid pilot starts Modal."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from tracking.autolabel import teacher
from tracking.autolabel.batch import ROOT
from tracking.autolabel.decide import compare
from tracking.labeling import read_yolo_labels
from tracking.review.serve import lock_folder, save_json

PUBLIC = Path(__file__).resolve().parents[3] / "datasets" / "ebard" / "players_v1" / "val"


def sample():
    files = sorted((PUBLIC / "images").glob("*.jpg"))
    if len(files) != 180:
        raise ValueError("Expected the original 180-frame public validation split")
    chosen = [files[i] for i in np.linspace(0, len(files) - 1, 20, dtype=int)]
    images = [path.read_bytes() for path in chosen]
    teacher.verify_sample(images)
    truth = []
    for file, data in zip(chosen, images, strict=True):
        height, width = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR).shape[:2]
        truth.append(read_yolo_labels(PUBLIC / "labels" / (file.stem + ".txt"), width, height))
    return images, truth


def build_app():
    import modal

    def worker(images):
        # Serialize by value, without importing the rest of tracking on Modal.
        import public_teacher

        return public_teacher.run(images)

    app = modal.App("nextup-public-label-pilot", include_source=False)
    image = (
        # The serialized function uses the invoking interpreter's bytecode.
        modal.Image.debian_slim(python_version=f"{sys.version_info.major}.{sys.version_info.minor}")
        .pip_install(
            "torch==2.8.0",
            "torchvision==0.23.0",
            index_url="https://download.pytorch.org/whl/cu128",
        )
        .pip_install("transformers==5.4.0", "accelerate==1.12.0", "pillow==11.3.0", "scipy==1.16.2")
        .add_local_file(Path(teacher.__file__), "/root/public_teacher.py")
    )
    remote = app.function(
        image=image,
        gpu="H100",
        cpu=2,
        memory=32768,
        max_containers=1,
        retries=0,
        timeout=2700,
        serialized=True,
        include_source=False,
        secrets=[modal.Secret.from_name("nextup-hf", required_keys=["HF_TOKEN"])],
    )(worker)
    return app, remote


def cloud(images):
    # Validate bytes in memory BEFORE any remote operation. Never send a path,
    # a dataset directory, the film, or the reference labels.
    teacher.verify_sample(images)
    app, remote = build_app()
    with app.run():
        return remote.remote(images)


def baseline(images):
    """Full-picture production detector without a court filter for these broadcast shots."""
    import os

    from tracking.config import DEFAULT_WEIGHTS, DetectorConfig
    from tracking.detect import PersonDetector

    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    config = DetectorConfig(device="0")
    model = PersonDetector(DEFAULT_WEIGHTS, config)
    output = []
    for data in images:
        detections = model.detect(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR))
        output.append(
            [
                {
                    "role": model.class_names[int(cls)],
                    "xyxy": box[:4].tolist(),
                    "score": float(box[4]),
                }
                for box, cls in zip(detections, detections[:, 5])
            ]
        )
    return output


def score(truth, predictions):
    counts = Counter()
    for expected, frame in zip(truth, predictions, strict=True):
        found = []
        for detection in frame:
            name = detection["role"]
            if name not in teacher.ROLES:
                raise ValueError("Invalid role returned")
            if name in ("other", "unclear"):
                counts[name] += 1
                continue
            box = detection["xyxy"]
            if len(box) != 4 or not np.isfinite(box).all() or box[2] <= box[0] or box[3] <= box[1]:
                raise ValueError("Invalid result box")
            found.append([teacher.ROLES.index(name), *box])
        counts.update(compare(expected, found))
    return summarize(counts, len(truth))


def summarize(counts, frames):
    result = {}
    for role in ("player", "referee"):
        other = "player" if role == "referee" else "referee"
        matched = counts["matched_" + role]
        missed = counts["removed_" + role]
        wrong = counts["reclassified_" + role]
        extra = counts["added_" + role]
        predicted = matched + extra + counts["reclassified_" + other]
        actual = matched + missed + wrong
        result[role] = {
            "matched": matched,
            "missed": missed,
            "misclassified": wrong,
            "extra": extra,
            "recall": matched / actual if actual else None,
            "precision": matched / predicted if predicted else None,
        }
    return {
        **result,
        "frames": frames,
        "unclear": counts["unclear"],
        "excluded": counts["other"],
        "iou": 0.5,
        "diagnostic": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--local-baseline", action="store_true")
    mode.add_argument(
        "--paid-public-pilot",
        action="store_true",
        help="Send only the fixed 20 public images to a billable Modal H100",
    )
    args = parser.parse_args()
    images, truth = sample()
    if not (args.local_baseline or args.paid_public_pilot):
        print(
            f"Checked {len(images)} public images and {sum(map(len, truth))} reference boxes offline."
        )
        return
    method = "sam3-qwen32" if args.paid_public_pilot else "players-v1"
    folder = ROOT / "public" / teacher.SAMPLE_SHA256[:12]
    with lock_folder(ROOT):
        path = folder / (method + ".json")
        if path.is_file():
            report = json.loads(path.read_text("utf-8"))
        else:
            predictions = cloud(images) if args.paid_public_pilot else baseline(images)
            report = {
                "method": method,
                "sample": teacher.SAMPLE_SHA256,
                "summary": score(truth, predictions),
                "predictions": predictions,
            }
            if args.paid_public_pilot:
                report.update(sam=teacher.SAM, qwen=teacher.QWEN)
            save_json(path, report)
        print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
