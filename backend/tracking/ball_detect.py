"""Ball detection: a separate small-object pass (roadmap 2.3b).

Not the player forward pass. In our film the ball is ~15 px at 1080p and 6-10 px at
360p, so this pass upsamples low-resolution frames (`BallDetectConfig.min_height`) and
either runs the whole rescaled frame (`mode="full"`) or overlapping native-scale tiles
(`mode="tiled"`). It keeps the top-k candidates per frame with their scores rather than
an argmax: ball_track.py chooses among them using motion, so recall matters here more
than precision.

Weights (``resolve_ball_weights``): an explicit path, else the registry's promoted
``ball-detector``, else stock COCO YOLO26 (``sports ball``, id 32) as the interim model.
A fine-tuned checkpoint may name the class ``basketball`` and add ``hoop``; hoop boxes
are recorded too (they locate the rim for shots and in-flight context).

Output, one JSON line per processed frame (ball_detections.jsonl):
    {"frame_index", "timestamp_s",
     "balls": [[x1, y1, x2, y2, score], ...],   # best first, at most top_k
     "hoops": [[x1, y1, x2, y2, score], ...]}   # empty for COCO weights
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from tracking.config import STOCK_BALL_WEIGHTS, BallDetectConfig

BALL_ROLE = "ball-detector"
BALL_CLASS_NAMES = ("basketball", "sports ball")
HOOP_CLASS_NAMES = ("hoop",)
MAX_HOOPS = 4


def ensure_stock_weights(path: Path = STOCK_BALL_WEIGHTS) -> Path:
    """Download stock COCO weights into `path` if they are missing."""
    path = Path(path)
    if not path.is_file():
        from ultralytics.utils.downloads import attempt_download_asset

        path.parent.mkdir(parents=True, exist_ok=True)
        attempt_download_asset(str(path))
    if not path.is_file():
        raise FileNotFoundError(f"Could not obtain stock ball weights at {path}")
    return path


def resolve_ball_weights(weights: Path | None = None) -> Path:
    """Explicit path > promoted registry `ball-detector` > stock COCO weights."""
    if weights is not None:
        weights = Path(weights)
        if not weights.is_file():
            raise FileNotFoundError(f"Ball weights not found: {weights}")
        return weights
    try:
        from tracking.registry import promoted_weights

        return promoted_weights(BALL_ROLE)
    except KeyError:
        return ensure_stock_weights()


def inference_scale(height: int, config: BallDetectConfig) -> float:
    """Upsampling factor so short frames reach `min_height`; never downsample."""
    return max(1.0, config.min_height / height)


def tile_origins(length: int, tile: int, overlap: float) -> list[int]:
    """Left/top offsets of tiles covering [0, length) with at least `overlap` overlap."""
    if length <= tile:
        return [0]
    step = max(1, int(tile * (1 - overlap)))
    origins = list(range(0, length - tile + 1, step))
    if origins[-1] != length - tile:
        origins.append(length - tile)
    return origins


def merge_candidates(boxes: np.ndarray, top_k: int) -> np.ndarray:
    """Greedy suppression of duplicate ball boxes (tile overlaps), best first.

    Two boxes are one ball when their centers are closer than the larger box's radius.
    """
    boxes = np.asarray(boxes, np.float32).reshape(-1, 5)
    if not len(boxes):
        return boxes
    boxes = boxes[np.argsort(-boxes[:, 4], kind="stable")]
    centers = (boxes[:, :2] + boxes[:, 2:4]) / 2
    radii = np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]) / 2
    kept: list[int] = []
    for index in range(len(boxes)):
        if all(
            np.hypot(*(centers[index] - centers[other])) > max(radii[index], radii[other])
            for other in kept
        ):
            kept.append(index)
            if len(kept) == top_k:
                break
    return boxes[kept]


@dataclass(frozen=True)
class BallCandidates:
    balls: np.ndarray  # (N, 5) x1, y1, x2, y2, score; best first
    hoops: np.ndarray  # (M, 5)

    def to_json(self, frame_index: int, timestamp_s: float) -> str:
        def rows(array):
            return [[round(float(v), 2) for v in row[:4]] + [round(float(row[4]), 4)]
                    for row in array]

        return json.dumps(
            {
                "frame_index": frame_index,
                "timestamp_s": timestamp_s,
                "balls": rows(self.balls),
                "hoops": rows(self.hoops),
            },
            allow_nan=False,
        )


class BallDetector:
    def __init__(self, weights: Path, config: BallDetectConfig):
        from ultralytics import YOLO

        self.weights = Path(weights)
        self.model = YOLO(str(self.weights))
        self.config = config
        by_name = {name: index for index, name in self.model.names.items()}
        balls = [by_name[name] for name in BALL_CLASS_NAMES if name in by_name]
        if len(balls) != 1:
            raise ValueError(
                f"Expected exactly one ball class {BALL_CLASS_NAMES}; got {self.model.names}"
            )
        self.ball_id = balls[0]
        hoops = [by_name[name] for name in HOOP_CLASS_NAMES if name in by_name]
        self.hoop_id = hoops[0] if hoops else None
        self.class_ids = [self.ball_id] + ([self.hoop_id] if self.hoop_id is not None else [])
        self.class_names = {index: self.model.names[index] for index in self.class_ids}

    def _predict(self, images: Sequence[np.ndarray], imgsz) -> list[tuple[np.ndarray, ...]]:
        out = []
        for start in range(0, len(images), self.config.batch_size):
            results = self.model.predict(
                source=list(images[start : start + self.config.batch_size]),
                classes=self.class_ids,
                imgsz=imgsz,
                conf=self.config.confidence,
                max_det=self.config.max_detections,
                device=self.config.device,
                # YOLO26's one-to-one head is NMS-free (as in detect.py); NMS here would
                # only cost time. merge_candidates removes tile-overlap duplicates.
                nms=False,
                verbose=False,
            )
            for result in results:
                boxes = result.boxes
                out.append(
                    (
                        boxes.xyxy.cpu().numpy().astype(np.float32),
                        boxes.conf.cpu().numpy().astype(np.float32),
                        boxes.cls.cpu().numpy().astype(int),
                    )
                )
        return out

    def _split(self, xyxy, conf, cls) -> tuple[np.ndarray, np.ndarray]:
        rows = np.column_stack((xyxy.reshape(-1, 4), conf.reshape(-1))).astype(np.float32)
        hoops = rows[cls == self.hoop_id] if self.hoop_id is not None else rows[:0]
        return rows[cls == self.ball_id], hoops

    def detect_batch(self, frames: Sequence[np.ndarray]) -> list[BallCandidates]:
        if not frames:
            return []
        height, width = frames[0].shape[:2]
        scale = inference_scale(height, self.config)
        if self.config.mode == "full":
            imgsz = 32 * math.ceil(max(height, width) * scale / 32)
            raw = self._predict(frames, imgsz)
            per_frame = [self._split(*item) for item in raw]
        else:
            per_frame = self._detect_tiled(frames, scale)
        return [
            BallCandidates(
                merge_candidates(balls, self.config.top_k), merge_candidates(hoops, MAX_HOOPS)
            )
            for balls, hoops in per_frame
        ]

    def _detect_tiled(self, frames, scale):
        import cv2

        height, width = frames[0].shape[:2]
        size = (round(width * scale), round(height * scale))
        tile = self.config.tile_size
        xs = tile_origins(size[0], tile, self.config.tile_overlap)
        ys = tile_origins(size[1], tile, self.config.tile_overlap)
        crops, owners = [], []
        for index, frame in enumerate(frames):
            image = frame if scale == 1 else cv2.resize(frame, size, interpolation=cv2.INTER_CUBIC)
            for y in ys:
                for x in xs:
                    crops.append(image[y : y + tile, x : x + tile])
                    owners.append((index, x, y))
        collected = [([], []) for _ in frames]
        for (index, x, y), (xyxy, conf, cls) in zip(owners, self._predict(crops, tile)):
            balls, hoops = self._split(xyxy, conf, cls)
            for rows, bucket in ((balls, 0), (hoops, 1)):
                if len(rows):
                    shifted = rows.copy()
                    shifted[:, :4] = (shifted[:, :4] + [x, y, x, y]) / scale
                    collected[index][bucket].append(shifted)
        return [
            tuple(
                np.concatenate(parts) if parts else np.empty((0, 5), np.float32)
                for parts in pair
            )
            for pair in collected
        ]


def detect_video(
    video: Path,
    weights: Path,
    output: Path,
    config: BallDetectConfig,
    decode_config,
    detector: BallDetector | None = None,
) -> dict:
    """Write ball_detections.jsonl and return a summary (written as ball_video.json)."""
    from tracking.artifacts import atomic_path, sha256_file
    from tracking.decode import VideoReader

    started = perf_counter()
    detector = detector or BallDetector(weights, config)
    frames = with_ball = 0
    with (
        VideoReader(video, decode_config) as reader,
        atomic_path(Path(output) / "ball_detections.jsonl") as temporary,
        temporary.open("w", encoding="utf-8") as handle,
    ):
        batch = []

        def flush():
            nonlocal frames, with_ball
            for frame, found in zip(batch, detector.detect_batch([f.image for f in batch])):
                handle.write(found.to_json(frame.index, frame.timestamp_s) + "\n")
                frames += 1
                with_ball += bool(len(found.balls))
            batch.clear()

        for frame in reader:
            batch.append(frame)
            if len(batch) >= config.batch_size:
                flush()
        flush()
        metadata = reader.metadata
    if not frames:
        raise ValueError("No frames decoded from this video")
    return {
        "video": metadata.model_dump(),
        "frames": frames,
        "frames_with_candidate": with_ball,
        "weights": str(weights),
        "weights_sha256": sha256_file(weights),
        "class_names": {str(k): v for k, v in detector.class_names.items()},
        "scale": inference_scale(metadata.height, config),
        "config": config.model_dump(),
        "seconds": round(perf_counter() - started, 3),
    }


def read_ball_detections(path: Path):
    """Yield (frame_index, timestamp_s, balls (N,5), hoops (M,5)) per line."""
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            yield (
                record["frame_index"],
                record["timestamp_s"],
                np.asarray(record["balls"], np.float32).reshape(-1, 5),
                np.asarray(record["hoops"], np.float32).reshape(-1, 5),
            )
