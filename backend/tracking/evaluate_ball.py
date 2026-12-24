"""Ball detection and possession evaluation (roadmap 2.3b).

Two surfaces, same honesty rules as evaluate.py:

1. Ball detection, on labeled frames (class `basketball`). A candidate matches a labeled
   ball when their centers are within max(min_px, tolerance x labeled diameter): on a
   10-20 px ball, IoU is dominated by one-pixel box jitter, so center distance is the
   honest test. Reported per score threshold: recall (some candidate >= t on the ball),
   top-1 precision (the best candidate >= t is the ball), false candidates per frame, and
   AP over all candidates.
   - `--evalset NAME` scores an eval-set manifest (evalsets/NAME.yaml). The report is
     DIAGNOSTIC unless every group is quarantined and labels_status is corrected, exactly
     as in evaluate.py. Today every own-footage set is `prelabel`: diagnostic.
   - `--images/--labels` scores any YOLO folder (e.g. E-BARD val); always diagnostic.
     `--downscale f` shrinks frames first to simulate our smaller ball.

2. Possession, against a ground-truth segments file the user fills while watching the
   annotated preview (format below). Reported: frame accuracy (state and holder), holder
   segment precision/recall/F1 (same holder, temporal IoU >= 0.5), and possession-change
   recall within a tolerance.

Possession ground truth (CSV, one row per segment, any order):

    start_s,end_s,state,track_id
    0.00,2.40,player,7
    2.40,2.90,in_air,
    2.90,6.10,player,12
    6.10,8.00,ignore,

`state` is player (track_id = the ID drawn in annotated.mp4), in_air (pass or shot in
flight), unknown (cannot tell), or ignore (frames excluded from scoring, e.g. dead ball,
replay). Times are video seconds as printed in the preview header. Track IDs only mean
something for one tracks.json: the file's sidecar `<name>.meta.json` records that file's
sha256, and scoring refuses a mismatch unless --allow-tracks-mismatch is given.
`python -m tracking.evaluate_ball seed-possession` writes a pre-filled CSV from
possession.json, so the user corrects rows instead of typing them.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np

from tracking.evaluate import (
    EvalPolicyError,
    _clean,
    _utc_now,
    evalset_policy_reasons,
    load_evalset,
    load_evalset_images,
    write_report,
)
from tracking.labeling import CLASS_NAMES, IMAGE_SUFFIXES, load_quarantine, read_yolo_labels

BALL_CLASS = CLASS_NAMES.index("basketball")
REPORT_VERSION = "1"
DEFAULT_THRESHOLDS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7)


@dataclass(frozen=True)
class BallTolerance:
    factor: float = 1.0  # x labeled ball diameter
    min_px: float = 4.0


DEFAULT_TOLERANCE = BallTolerance()


@dataclass(frozen=True)
class BallFrame:
    """Labeled balls (G, 4) xyxy and candidates (P, 5) xyxy+score, same pixel space."""

    gt: np.ndarray
    candidates: np.ndarray


def _centers(boxes: np.ndarray) -> np.ndarray:
    """Centers of (N, >=4) xyxy rows."""
    boxes = np.asarray(boxes, np.float64)
    return (boxes[:, :2] + boxes[:, 2:4]) / 2


def match_frame(frame: BallFrame, tolerance: BallTolerance) -> tuple[np.ndarray, np.ndarray]:
    """Greedy best-score-first matching. Returns (candidate -> gt index or -1, radii)."""
    gt = np.asarray(frame.gt, np.float64).reshape(-1, 4)
    candidates = np.asarray(frame.candidates, np.float64).reshape(-1, 5)
    owner = np.full(len(candidates), -1, int)
    if not len(gt) or not len(candidates):
        return owner, np.zeros(len(gt))
    diameters = np.maximum(gt[:, 2] - gt[:, 0], gt[:, 3] - gt[:, 1])
    radii = np.maximum(tolerance.min_px, tolerance.factor * diameters)
    distance = np.linalg.norm(_centers(candidates)[:, None] - _centers(gt)[None], axis=2)
    taken = np.zeros(len(gt), bool)
    for index in np.argsort(-candidates[:, 4], kind="stable"):
        free = np.where(~taken & (distance[index] <= radii))[0]
        if len(free):
            best = free[np.argmin(distance[index, free])]
            owner[index], taken[best] = best, True
    return owner, radii


def ball_detection_metrics(
    frames: Sequence[BallFrame],
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    tolerance: BallTolerance = DEFAULT_TOLERANCE,
) -> dict:
    total_gt = sum(len(np.asarray(f.gt).reshape(-1, 4)) for f in frames)
    frames_with_ball = sum(bool(len(np.asarray(f.gt).reshape(-1, 4))) for f in frames)
    scored = []  # (score, is_tp) over every candidate, for AP
    matches = []
    for frame in frames:
        owner, _ = match_frame(frame, tolerance)
        candidates = np.asarray(frame.candidates, np.float64).reshape(-1, 5)
        matches.append((owner, candidates))
        scored.extend(zip(candidates[:, 4].tolist(), (owner >= 0).tolist()))
    rows = []
    for threshold in thresholds:
        hit_gt = top_hits = top_count = false = 0
        for frame, (owner, candidates) in zip(frames, matches):
            keep = candidates[:, 4] >= threshold
            hit_gt += len({int(o) for o in owner[keep] if o >= 0})
            false += int((keep & (owner < 0)).sum())
            if keep.any():
                top = int(np.argmax(np.where(keep, candidates[:, 4], -1)))
                top_count += 1
                top_hits += int(owner[top] >= 0)
        rows.append(
            {
                "threshold": threshold,
                "recall": hit_gt / total_gt if total_gt else None,
                "top1_precision": top_hits / top_count if top_count else None,
                "top1_frame_recall": top_hits / frames_with_ball if frames_with_ball else None,
                "false_candidates_per_frame": false / len(frames) if frames else None,
                "frames_with_candidate": top_count,
            }
        )
    return {
        "frames": len(frames),
        "frames_with_ball": frames_with_ball,
        "balls": total_gt,
        "ap": average_precision(scored, total_gt),
        "tolerance": {"factor": tolerance.factor, "min_px": tolerance.min_px},
        "by_threshold": rows,
    }


def average_precision(scored: list[tuple[float, bool]], total: int) -> float | None:
    """Area under the all-point interpolated precision-recall curve (VOC style)."""
    if not total:
        return None
    if not scored:
        return 0.0
    order = sorted(scored, key=lambda item: -item[0])
    hits = np.cumsum([tp for _, tp in order])
    precision = hits / np.arange(1, len(order) + 1)
    recall = hits / total
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    previous, area = 0.0, 0.0
    for r, p in zip(recall, precision):
        area += (r - previous) * p
        previous = r
    return float(area)


# --------------------------------------------------------------------------- detection eval


def load_folder_frames(
    images: Path, labels: Path, class_id: int, downscale: float = 1.0
) -> list[tuple[Path, np.ndarray, float]]:
    """(image path, labeled balls in DOWNSCALED pixels, downscale) for a YOLO folder."""
    from PIL import Image

    records = []
    for path in sorted(p for p in Path(images).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES):
        label = Path(labels) / f"{path.stem}.txt"
        if not label.is_file():
            raise FileNotFoundError(f"Missing label for {path}")
        with Image.open(path) as image:
            width, height = image.size
        gt = read_yolo_labels(label, width, height)
        balls = gt[gt[:, 0] == class_id][:, 1:5] * downscale if len(gt) else np.empty((0, 4))
        records.append((path, balls.astype(np.float64), downscale))
    return records


def predict_frames(detector, records) -> list[BallFrame]:
    """Run a BallDetector on each image (resized by its downscale), one at a time."""
    import cv2

    frames = []
    for path, gt, downscale in records:
        image = cv2.imread(str(path))
        if downscale != 1:
            size = (round(image.shape[1] * downscale), round(image.shape[0] * downscale))
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        found = detector.detect_batch([image])[0]
        frames.append(BallFrame(gt, found.balls))
    return frames


def run_ball_detection_eval(
    detector,
    *,
    evalset: str | None = None,
    images: Path | None = None,
    labels: Path | None = None,
    downscale: float = 1.0,
    diagnostic: bool = False,
    tolerance: BallTolerance = DEFAULT_TOLERANCE,
) -> dict:
    reasons: list[str] = []
    meta: dict = {}
    if evalset:
        spec = load_evalset(evalset)
        if "basketball" not in spec.classes:
            reasons.append(
                f"eval set {evalset!r} declares classes {list(spec.classes)}: its frames are "
                "not ball-labeled, so unlabeled balls would count as false positives"
            )
        reasons += evalset_policy_reasons(spec, load_quarantine())
        if reasons and not diagnostic:
            raise EvalPolicyError(
                "Not a held-out ball evaluation:\n- " + "\n- ".join(reasons)
                + "\nPass --diagnostic to score it anyway (report marked diagnostic)."
            )
        image_records, hashes = load_evalset_images(spec)
        records = [
            (r.path, (r.gt[r.gt[:, 0] == BALL_CLASS][:, 1:5] * downscale).astype(np.float64),
             downscale)
            for r in image_records
        ]
        meta = {"evalset": evalset, "groups": list(spec.groups),
                "labels_status": spec.labels_status, **hashes}
    else:
        if images is None or labels is None:
            raise ValueError("Give --evalset, or both --images and --labels")
        reasons.append("ad-hoc image folder: not an eval-set manifest, never a gate")
        records = load_folder_frames(images, labels, BALL_CLASS, downscale)
        meta = {"images": str(images), "labels": str(labels)}
    if downscale != 1:
        reasons.append(f"frames downscaled by {downscale} to simulate a smaller ball")
    metrics = ball_detection_metrics(predict_frames(detector, records), tolerance=tolerance)
    return {
        "report_version": REPORT_VERSION,
        "kind": "ball-detection",
        "created_at": _utc_now(),
        "diagnostic": bool(reasons),
        "diagnostic_reasons": reasons,
        "weights": str(detector.weights),
        "detector_config": detector.config.model_dump(),
        "downscale": downscale,
        **meta,
        "metrics": metrics,
    }


# --------------------------------------------------------------------------- possession eval

GT_STATES = ("player", "in_air", "unknown", "ignore")


@dataclass(frozen=True)
class Segment:
    start_s: float
    end_s: float
    state: str
    track_id: int | None


def read_possession_gt(path: Path) -> list[Segment]:
    segments = []
    with Path(path).open(encoding="utf-8", newline="") as handle:
        for line, row in enumerate(csv.DictReader(handle), 2):
            state = (row.get("state") or "").strip()
            if state not in GT_STATES:
                raise ValueError(f"{path}:{line}: state must be one of {GT_STATES}")
            raw_id = (row.get("track_id") or "").strip()
            track_id = int(raw_id) if raw_id else None
            if (state == "player") != (track_id is not None):
                raise ValueError(f"{path}:{line}: track_id is required for, and only for, player")
            start, end = float(row["start_s"]), float(row["end_s"])
            if not end > start >= 0:
                raise ValueError(f"{path}:{line}: need 0 <= start_s < end_s")
            segments.append(Segment(start, end, state, track_id))
    segments.sort(key=lambda s: s.start_s)
    for first, second in pairwise(segments):
        if second.start_s < first.end_s - 1e-6:
            raise ValueError(f"{path}: segments overlap at {second.start_s}s")
    return segments


def write_possession_gt(path: Path, segments: Sequence[Segment], tracks_sha256: str | None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["start_s", "end_s", "state", "track_id"])
        for s in segments:
            writer.writerow([f"{s.start_s:.2f}", f"{s.end_s:.2f}", s.state,
                             "" if s.track_id is None else s.track_id])
    meta = {"tracks_sha256": tracks_sha256, "status": "seed",
            "note": "Model output. Correct every row while watching annotated/ball preview, "
                    "then set status to corrected."}
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", "utf-8")


def _label_at(segments: Sequence[Segment], t: float) -> Segment | None:
    for segment in segments:
        if segment.start_s <= t < segment.end_s:
            return segment
    return None


def possession_metrics(
    predicted: Sequence[dict],
    truth: Sequence[Segment],
    predicted_segments: Sequence[dict],
    change_tolerance_s: float = 0.5,
) -> dict:
    """`predicted`: possession.json frames; `predicted_segments`: its segments."""
    scored = correct = state_correct = 0
    for frame in predicted:
        label = _label_at(truth, frame["timestamp_s"])
        if label is None or label.state in ("ignore", "unknown"):
            continue
        scored += 1
        same_state = frame["state"] == label.state
        state_correct += same_state
        correct += same_state and (label.state != "player" or frame["track_id"] == label.track_id)
    true_holds = [s for s in truth if s.state == "player"]
    pred_holds = [s for s in predicted_segments if s["state"] == "player"]

    def iou(a: Segment, b: dict) -> float:
        inter = min(a.end_s, b["end_s"]) - max(a.start_s, b["start_s"])
        union = max(a.end_s, b["end_s"]) - min(a.start_s, b["start_s"])
        return max(0.0, inter) / union if union > 0 else 0.0

    used: set[int] = set()
    tp = 0
    for segment in true_holds:
        best = max(
            (i for i, p in enumerate(pred_holds)
             if i not in used and p["track_id"] == segment.track_id and iou(segment, p) >= 0.5),
            key=lambda i: iou(segment, pred_holds[i]),
            default=None,
        )
        if best is not None:
            used.add(best)
            tp += 1
    true_changes = [b.start_s for a, b in pairwise(true_holds)
                    if a.track_id != b.track_id]
    pred_changes = [b["start_s"] for a, b in pairwise(pred_holds)
                    if a["track_id"] != b["track_id"]]
    found = sum(any(abs(t - p) <= change_tolerance_s for p in pred_changes) for t in true_changes)
    return {
        "scored_frames": scored,
        "frame_accuracy": correct / scored if scored else None,
        "state_accuracy": state_correct / scored if scored else None,
        "holder_segments": {
            "true": len(true_holds),
            "predicted": len(pred_holds),
            "matched": tp,
            "precision": tp / len(pred_holds) if pred_holds else None,
            "recall": tp / len(true_holds) if true_holds else None,
            "f1": 2 * tp / (len(pred_holds) + len(true_holds))
            if pred_holds or true_holds else None,
        },
        "possession_changes": {
            "true": len(true_changes),
            "predicted": len(pred_changes),
            "recall_within_tolerance": found / len(true_changes) if true_changes else None,
            "tolerance_s": change_tolerance_s,
        },
    }


def run_possession_eval(possession: Path, truth: Path, *, allow_tracks_mismatch: bool = False,
                        diagnostic: bool = False) -> dict:
    payload = json.loads(Path(possession).read_text(encoding="utf-8"))
    meta_path = Path(truth).with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    reasons = []
    expected = meta.get("tracks_sha256")
    actual = payload.get("provenance", {}).get("tracks_sha256")
    if expected and actual and expected != actual:
        message = (f"ground truth was written for tracks.json {expected[:12]}, possession.json "
                   f"uses {actual[:12]}: track IDs may not correspond")
        if not allow_tracks_mismatch:
            raise EvalPolicyError(message + " (pass --allow-tracks-mismatch to score anyway)")
        reasons.append(message)
    if meta.get("status") != "corrected":
        reasons.append("ground truth is not marked corrected in its .meta.json")
    if reasons and not diagnostic:
        raise EvalPolicyError("Not a real possession evaluation:\n- " + "\n- ".join(reasons)
                              + "\nPass --diagnostic to score it anyway.")
    metrics = possession_metrics(payload["frames"], read_possession_gt(truth),
                                 payload["segments"])
    return {
        "report_version": REPORT_VERSION,
        "kind": "possession",
        "created_at": _utc_now(),
        "diagnostic": bool(reasons),
        "diagnostic_reasons": reasons,
        "possession": str(possession),
        "ground_truth": str(truth),
        "metrics": metrics,
    }


def seed_possession(possession: Path, out: Path) -> Path:
    payload = json.loads(Path(possession).read_text(encoding="utf-8"))
    segments = [
        Segment(s["start_s"], s["end_s"], s["state"], s.get("track_id"))
        for s in payload["segments"]
    ]
    write_possession_gt(out, segments, payload.get("provenance", {}).get("tracks_sha256"))
    return Path(out)


# --------------------------------------------------------------------------- CLI


def _headline(report: dict) -> str:
    tag = "DIAGNOSTIC " if report["diagnostic"] else ""
    if report["kind"] == "possession":
        m = report["metrics"]
        return (f"{tag}possession: frame accuracy {m['frame_accuracy']}, holder F1 "
                f"{m['holder_segments']['f1']}")
    m = report["metrics"]
    rows = {row["threshold"]: row for row in m["by_threshold"]}
    pick = rows.get(0.25) or m["by_threshold"][0]
    return (f"{tag}ball detection: {m['balls']} balls in {m['frames']} frames, AP {m['ap']}, "
            f"@{pick['threshold']}: recall {pick['recall']}, top-1 precision "
            f"{pick['top1_precision']}")


def main(argv: Sequence[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    detect = commands.add_parser("detect", help="Score a ball detector on labeled frames")
    detect.add_argument("--evalset")
    detect.add_argument("--images", type=Path)
    detect.add_argument("--labels", type=Path)
    detect.add_argument("--downscale", type=float, default=1.0)
    detect.add_argument("--weights", type=Path, help="Default: promoted ball-detector or COCO")
    detect.add_argument("--mode", choices=("full", "tiled"), default="full")
    detect.add_argument("--min-height", type=int, default=1080)
    detect.add_argument("--device", default="cpu")
    detect.add_argument("--diagnostic", action="store_true")
    detect.add_argument("--out", type=Path)
    possession = commands.add_parser("possession", help="Score possession.json vs a GT CSV")
    possession.add_argument("--possession", type=Path, required=True)
    possession.add_argument("--truth", type=Path, required=True)
    possession.add_argument("--allow-tracks-mismatch", action="store_true")
    possession.add_argument("--diagnostic", action="store_true")
    possession.add_argument("--out", type=Path)
    seed = commands.add_parser("seed-possession", help="possession.json -> editable GT CSV")
    seed.add_argument("--possession", type=Path, required=True)
    seed.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "seed-possession":
        print(seed_possession(args.possession, args.out))
        return None
    if args.command == "possession":
        report = run_possession_eval(args.possession, args.truth,
                                     allow_tracks_mismatch=args.allow_tracks_mismatch,
                                     diagnostic=args.diagnostic)
    else:
        from tracking.ball_detect import BallDetector, resolve_ball_weights
        from tracking.config import BallDetectConfig

        config = BallDetectConfig(mode=args.mode, min_height=args.min_height, device=args.device,
                                  confidence=0.05, top_k=10)
        detector = BallDetector(resolve_ball_weights(args.weights), config)
        report = run_ball_detection_eval(
            detector, evalset=args.evalset, images=args.images, labels=args.labels,
            downscale=args.downscale, diagnostic=args.diagnostic,
        )
    if args.out:
        write_report(args.out, report)
    print(_headline(report))
    return _clean(report)


if __name__ == "__main__":
    main()
