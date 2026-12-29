"""Labeling tools: sample frames, pre-label them, seed tracks, import what a person corrected.

Run from ``backend/``. Labels are corrected on our own pages (``tracking/review/``) or in CVAT
(steps in the docstring of ``tracking/evaluate.py``).

  python -m tracking.labeling sample --video V --group g001-c --out BATCH --no-prelabel
  python -m tracking.labeling teacher --batch BATCH --out BATCH2 [--classes player,referee]
  python -m tracking.labeling select --batch BATCH2 --top 200 --out BATCH3
  python -m tracking.labeling midpoints --batch BATCH --out BATCH4
  python -m tracking.labeling clip --video V --group g005 --start-s S --end-s S --out CLIP.mp4
  python -m tracking.labeling export-tracks --tracks RUN/tracks.json --group g005 --out SEED
  python -m tracking.labeling import-cvat --format yolo --zip EXPORT.zip --group g001-c \\
      --batch BATCH --out BATCH/corrected
  python -m tracking.labeling import-cvat --format mot --zip EXPORT.zip --group g005 \\
      --seed SEED --out SEED/corrected/gt.txt

Shared conventions (the dataset builder depends on these; change them only together)
-------------------------------------------------------------------------------------
- The split unit is a *group*: a game, or a game segment while we only have one game. Group
  ids match ``[a-z0-9-]+``. No underscores, so ``stem.rpartition("_")`` always recovers it.
  ``evalsets/groups.yaml`` ties each group to a stretch of film. ``sample``, ``midpoints`` and
  ``clip`` refuse a group that isn't listed, and film that isn't the group's.
- Frame images are ``{group_id}_{frame_index:07d}.jpg``. ``frame_index`` is the 0-based index
  of the decoded frame in the source video, enumerated exactly as ``tracking/decode.py`` does.
  Pictures are upright, and times are the file's own, as there. (Batches made before 2026-12-26
  count time from the first frame. That matters only for g003 and g004, by 0.007 s.)
- Labels are YOLO txt files with the same stem: ``class cx cy w h``, normalized to [0, 1].
  Canonical class ids are 0 player and 1 referee. 2 basketball and 3 hoop are reserved. The ids
  are frozen: reordering them silently corrupts every label file already written.
- Quarantine: ``tracking/evalsets/quarantine.yaml`` lists groups that never enter training.
- Tracking ground truth is MOTChallenge ``gt.txt``: ``frame,id,x,y,w,h,conf,class,visibility``
  with frame = frame_index + 1, pixel xywh, conf 1 (0 = ignore this box), class 1 = player and
  2 = referee. Identity scores read class 1 only.
- Labels count as corrected only with the ``import.json`` that ``write_corrected_labels`` or
  ``write_corrected_tracks`` leaves beside them. ``corrected_import`` checks it against the files.

Sampling heuristic (``sample``)
-------------------------------
Picks frames at least ``--min-gap-s`` apart (default 4 s). Frames closer than that are
near-duplicates: they inflate every metric and add little information. Two signals are used:

1. **Spacing and coverage.** The maximum count that fits a range is computed exactly by the
   greedy earliest-first rule. Unless ``--max-frames`` asks for fewer, that many frames are
   taken. Each next pick must land in a window from ``gap`` to ``remaining_span / remaining``
   seconds after the previous pick, and must leave room for the rest. This spreads the picks
   over the whole range.
2. **Diversity.** Every decoded frame gets a 32x18 grayscale thumbnail. Within the window,
   the frame chosen is the one whose thumbnail differs most (mean absolute difference) from
   every frame already chosen (farthest-point). Ties go to the frame nearest the window
   centre. At maximum density the window is about one frame wide, so the result is a
   regular grid. When there is slack, near-repeats such as dead-ball stretches are skipped.

``--quota START:END:COUNT`` (repeatable) samples each range separately. It enforces a minimum
number of frames from each part of the game, e.g. more frames from transition-heavy minutes.
The spacing rule also holds across range boundaries. Detection-count signals were left out
deliberately: they would require running the detector on every frame.

Pre-labels are written by the current weights at a low threshold (``--conf``, default 0.25).
They are a starting point for correction, never ground truth.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import zipfile
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path

import numpy as np
import yaml

from tracking.datasets.splits import load_quarantine
from tracking.footage import (
    QUARANTINE_FILE,  # noqa: F401 (imported from here by the evaluation modules)
    Footage,
    check_sampling,
)

TRACKING_DIR = Path(__file__).resolve().parent
BACKEND_DIR = TRACKING_DIR.parent
DEFAULT_WEIGHTS = TRACKING_DIR / "weights" / "players-v1.pt"

GROUP_ID_RE = re.compile(r"[a-z0-9-]+")
FRAME_STEM_RE = re.compile(r"(?P<group>[a-z0-9-]+)_(?P<frame>\d{7})")
# Public datasets use other zero-padding; accepted only where explicitly requested.
LOOSE_FRAME_STEM_RE = re.compile(r"(?P<group>[a-z0-9-]+)_(?P<frame>\d+)")
CLASS_NAMES = ("player", "referee", "basketball", "hoop")  # index = canonical id; frozen
LABEL_CLASSES = ("player", "referee")  # classes labeled today
MOT_LABELS = ("player", "referee")  # MOT class k = MOT_LABELS[k - 1]
MOT_PLAYER_CLASS = 1
MOT_REFEREE_CLASS = 2
IMPORT_KINDS = ("cvat_import", "review")  # who may write corrected labels: CVAT, our own pages
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
SPACING_TOLERANCE_S = 1e-6
THUMBNAIL_SIZE = (32, 18)


# --------------------------------------------------------------------------- conventions


def check_group_id(group_id: str) -> str:
    if not isinstance(group_id, str) or not GROUP_ID_RE.fullmatch(group_id):
        raise ValueError(f"Group id {group_id!r} must match [a-z0-9-]+ (no underscores)")
    return group_id


def frame_stem(group_id: str, frame_index: int) -> str:
    check_group_id(group_id)
    if not 0 <= int(frame_index) <= 9_999_999:
        raise ValueError(f"Frame index {frame_index} does not fit seven digits")
    return f"{group_id}_{int(frame_index):07d}"


def parse_frame_stem(stem: str, strict: bool = True) -> tuple[str, int]:
    match = (FRAME_STEM_RE if strict else LOOSE_FRAME_STEM_RE).fullmatch(stem)
    if not match:
        expected = "{group_id}_{frame_index:07d}" if strict else "{group_id}_{digits}"
        raise ValueError(f"File stem {stem!r} does not match {expected}")
    return match["group"], int(match["frame"])


def sha256_file(path: Path) -> str:
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- YOLO labels


def boxes_to_yolo_lines(boxes: np.ndarray, width: int, height: int) -> list[str]:
    """Convert (N, 5) ``[class_id, x1, y1, x2, y2]`` pixel boxes to YOLO label lines."""
    lines = []
    for class_id, x1, y1, x2, y2 in np.asarray(boxes, dtype=float).reshape(-1, 5):
        x1, x2 = np.clip([x1, x2], 0, width)
        y1, y2 = np.clip([y1, y2], 0, height)
        if x2 <= x1 or y2 <= y1:
            continue
        lines.append(
            f"{int(class_id)} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
            f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}"
        )
    return lines


def write_yolo_labels(path: Path, boxes: np.ndarray, width: int, height: int):
    lines = boxes_to_yolo_lines(boxes, width, height)
    Path(path).write_text("".join(line + "\n" for line in lines), encoding="utf-8")


def parse_yolo_text(text: str, source: str = "<labels>") -> np.ndarray:
    """Parse YOLO lines into (N, 5) ``[class_id, cx, cy, w, h]`` (normalized), validated."""
    rows = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"{source}:{number}: expected 5 fields, got {len(fields)}")
        try:
            class_id = int(fields[0])
            cx, cy, w, h = (float(value) for value in fields[1:])
        except ValueError as error:
            raise ValueError(f"{source}:{number}: {error}") from None
        values = (cx, cy, w, h)
        if class_id < 0 or not all(math.isfinite(v) and -1e-6 <= v <= 1 + 1e-6 for v in values):
            raise ValueError(f"{source}:{number}: invalid class or normalized coordinates")
        if w <= 0 or h <= 0:
            raise ValueError(f"{source}:{number}: zero-area box")
        rows.append((class_id, cx, cy, w, h))
    return np.asarray(rows, dtype=float).reshape(-1, 5)


def read_yolo_labels(path: Path, width: int, height: int) -> np.ndarray:
    """Read a YOLO label file as (N, 5) ``[class_id, x1, y1, x2, y2]`` in pixels."""
    rows = parse_yolo_text(Path(path).read_text(encoding="utf-8"), str(path))
    class_id, cx, cy, w, h = rows.T
    return np.column_stack(
        (
            class_id,
            (cx - w / 2) * width,
            (cy - h / 2) * height,
            (cx + w / 2) * width,
            (cy + h / 2) * height,
        )
    ).reshape(-1, 5)


# --------------------------------------------------------------------------- MOT files


def format_mot_rows(rows: Iterable[Sequence[float]]) -> str:
    """Rows are ``(frame, id, x, y, w, h, conf, class, visibility)`` with frame already 1-based."""
    ordered = sorted((tuple(row) for row in rows), key=lambda row: (int(row[0]), int(row[1])))
    return "".join(
        f"{int(f)},{int(i)},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{c:g},{int(k)},{v:g}\n"
        for f, i, x, y, w, h, c, k, v in ordered
    )


def write_mot(path: Path, rows: Iterable[Sequence[float]]) -> int:
    text = format_mot_rows(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text.count("\n")


def parse_mot_text(text: str, source: str = "<gt.txt>") -> np.ndarray:
    """Parse MOT lines into an (N, 9) float array; extra columns are ignored."""
    rows = []
    seen = set()
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        fields = [field.strip() for field in line.split(",")]
        if len(fields) < 9:
            raise ValueError(f"{source}:{number}: MOT ground truth needs 9 columns")
        try:
            row = [float(value) for value in fields[:9]]
        except ValueError as error:
            raise ValueError(f"{source}:{number}: {error}") from None
        if not all(math.isfinite(value) for value in row):
            raise ValueError(f"{source}:{number}: non-finite value")
        if row[0] < 1 or row[0] != int(row[0]) or row[1] != int(row[1]):
            raise ValueError(f"{source}:{number}: frame must be an integer >= 1, id an integer")
        if row[4] <= 0 or row[5] <= 0:
            raise ValueError(f"{source}:{number}: box width and height must be positive")
        key = (int(row[0]), int(row[1]))
        if key in seen:
            raise ValueError(f"{source}:{number}: duplicate id {key[1]} in frame {key[0]}")
        seen.add(key)
        rows.append(row)
    return np.asarray(rows, dtype=float).reshape(-1, 9)


def read_mot(path: Path) -> np.ndarray:
    return parse_mot_text(Path(path).read_text(encoding="utf-8"), str(path))


# --------------------------------------------------------------------------- corrected labels


def labels_digest(labels_dir: Path) -> str:
    """One hash over every label file of a folder, by stem."""
    digest = hashlib.sha256()
    for path in sorted(Path(labels_dir).glob("*.txt"), key=lambda path: path.stem):
        digest.update(f"{path.stem}\0{sha256_file(path)}\n".encode())
    return digest.hexdigest()


def corrected_import(path: Path) -> dict | None:
    """The record of a person's correction beside a labels folder or a ``gt.txt``, if it holds.

    None unless the record says "corrected", comes from a known tool, and its hash still fits
    the files. Labels changed by hand, or a record copied to other labels, don't count.
    """
    path = Path(path)
    if path.is_dir():
        record_path, key, content = path.parent / "import.json", "labels_sha256", labels_digest
    else:
        record_path, key, content = path.with_name("import.json"), "gt_sha256", sha256_file
    if not path.exists() or not record_path.is_file():
        return None
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if record.get("status") != "corrected" or record.get("kind") not in IMPORT_KINDS:
        return None
    return record if record.get(key) == content(path) else None


def _check_import_kind(kind: str):
    if kind not in IMPORT_KINDS:
        raise ValueError(f"Import kind {kind!r} must be one of {IMPORT_KINDS}")


def _check_not_reviewed(record_path: Path):
    """An import must not replace what a person finished on the review page."""
    if record_path.is_file() and (
        json.loads(record_path.read_text(encoding="utf-8")).get("kind") == "review"
    ):
        raise ValueError(f"{record_path.parent} holds labels finished on the review page. "
                         "Import to another folder")


def write_corrected_labels(
    out: Path,
    rows: dict[str, np.ndarray],
    *,
    kind: str,
    names: Sequence[str],
    group_id: str,
    source: dict,
) -> dict:
    """Write the labels a person corrected to ``out/labels`` and their record to ``out``.

    ``rows`` maps each frame's stem to (N, 5) ``[canonical class, cx, cy, w, h]``, normalized;
    a frame with nobody in it has an empty array. ``names`` are the classes that were labeled.
    ``source`` goes into the record as it is. Whatever ``out`` held before is replaced.
    """
    _check_import_kind(kind)
    out = Path(out).resolve()
    if (out / "batch.json").exists():
        raise ValueError(f"{out} is a batch: its labels are the model's. Write to a new folder, "
                         f"for example {out / 'corrected'}")
    if not rows:
        raise ValueError("There are no label files to write")
    boxes: Counter = Counter()
    texts = {}
    for stem, frame_rows in rows.items():
        if parse_frame_stem(stem)[0] != group_id:
            raise ValueError(f"{stem} is not in group {group_id}")
        text = "".join(f"{int(class_id)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n"
                       for class_id, cx, cy, w, h in np.asarray(frame_rows).reshape(-1, 5))
        for class_id in parse_yolo_text(text, stem)[:, 0].astype(int):
            if class_id >= len(CLASS_NAMES) or CLASS_NAMES[class_id] not in names:
                raise ValueError(f"{stem}: class {class_id} is not one of {list(names)}")
            boxes[CLASS_NAMES[class_id]] += 1
        texts[stem] = text
    # The record goes first and comes back last, so labels cut off halfway never count.
    (out / "import.json").unlink(missing_ok=True)
    labels_dir = out / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    for path in labels_dir.glob("*.txt"):
        if path.stem not in texts:
            path.unlink()
    for stem, text in texts.items():
        (labels_dir / f"{stem}.txt").write_text(text, encoding="utf-8")
    record = {
        "kind": kind,
        "format": "yolo",
        "status": "corrected",
        "created_utc": _utc_now(),
        "group_id": group_id,
        "export_names": list(names),
        "label_files": len(texts),
        "boxes": dict(boxes),
        "labels_sha256": labels_digest(labels_dir),
        **source,
    }
    _write_json(out / "import.json", record)
    return record


def write_corrected_tracks(
    gt: Path,
    rows: Iterable[Sequence[float]],
    *,
    kind: str,
    group_id: str,
    video_sha256: str,
    frame_range: Sequence[int],
    source: dict,
) -> dict:
    """Write the tracks a person corrected to ``gt``, with labels.txt and the record beside it.

    ``rows`` are as in ``format_mot_rows``: frame from 1, class 1 player or 2 referee.
    ``frame_range`` is the first and last frame that was checked, counted from 0. ``source``
    goes into the record as it is.
    """
    _check_import_kind(kind)
    check_group_id(group_id)
    gt = Path(gt).resolve()
    if gt.parent.name == "gt" and (gt.parents[1] / "seed.json").exists():
        raise ValueError(f"{gt} is the tracker's own output. Write to a new folder, for example "
                         f"{gt.parents[1] / 'corrected' / 'gt.txt'}")
    text = format_mot_rows(rows)
    checked = parse_mot_text(text, str(gt))
    if not len(checked):
        raise ValueError("There are no tracks to write")
    first, last = (int(frame) for frame in frame_range)
    frames, classes = checked[:, 0] - 1, checked[:, 7]
    if frames.min() < first or frames.max() > last:
        raise ValueError(f"Boxes on frames {int(frames.min())} to {int(frames.max())} leave the "
                         f"checked range {first} to {last}")
    if not np.isin(classes, (MOT_PLAYER_CLASS, MOT_REFEREE_CLASS)).all():
        raise ValueError(f"Track classes must be 1 to {len(MOT_LABELS)}: {MOT_LABELS}")
    gt.parent.mkdir(parents=True, exist_ok=True)
    # The record goes first and comes back last, so tracks cut off halfway never count.
    gt.with_name("import.json").unlink(missing_ok=True)
    gt.write_text(text, encoding="utf-8")
    gt.with_name("labels.txt").write_text("".join(f"{n}\n" for n in MOT_LABELS), "utf-8")
    record = {
        "kind": kind,
        "format": "mot",
        "status": "corrected",
        "created_utc": _utc_now(),
        "group_id": group_id,
        "video_sha256": video_sha256,
        "frame_range": [first, last],
        "labels": list(MOT_LABELS),
        "boxes": {name: int((classes == k).sum()) for k, name in enumerate(MOT_LABELS, 1)},
        "ids": len(np.unique(checked[:, 1])),
        "gt_sha256": sha256_file(gt),
        **source,
    }
    _write_json(gt.with_name("import.json"), record)
    return record


# --------------------------------------------------------------------------- tracks.json


def load_tracks(path: Path) -> dict:
    """Read tracks.json generically: extra fields and newer schema versions are tolerated."""
    artifact = json.loads(Path(path).read_text(encoding="utf-8"))
    frames = artifact.get("frames")
    if not isinstance(frames, list):
        raise TypeError(f"{path}: expected a 'frames' list")
    previous = -1
    for frame in frames:
        index = frame.get("frame_index")
        if not isinstance(index, int) or index <= previous:
            raise ValueError(f"{path}: frame_index must be integers increasing strictly")
        previous = index
        for track in frame.get("tracks", []):
            box = track.get("bbox_xyxy")
            if not isinstance(track.get("track_id"), int) or not box or len(box) != 4:
                raise ValueError(f"{path}: frame {index} has a track without id or bbox_xyxy")
    return artifact


def keep_track(track: dict, include_all_roles: bool = False, observed_only: bool = False) -> bool:
    """Default policy: tracks with a ``role`` count only when the role is "player"."""
    if observed_only and track.get("observed") is False:
        return False
    role = track.get("role")
    return include_all_roles or role is None or role == "player"


def tracks_to_mot_rows(
    artifact: dict,
    width: int,
    height: int,
    start_frame: int = 0,
    end_frame: int | None = None,
    observed_only: bool = False,
) -> tuple[list[tuple], Counter]:
    """MOT rows for tracks in ``[start_frame, end_frame]``, and how many boxes each role has.

    MOT id = track_id + 1. A track whose role is unknown is written as a player.
    """
    rows, roles = [], Counter()
    for frame in artifact["frames"]:
        index = frame["frame_index"]
        if index < start_frame or (end_frame is not None and index > end_frame):
            continue
        for track in frame.get("tracks", []):
            if not keep_track(track, include_all_roles=True, observed_only=observed_only):
                continue
            x1, y1, x2, y2 = (float(value) for value in track["bbox_xyxy"])
            x1, x2 = max(0.0, x1), min(float(width), x2)
            y1, y2 = max(0.0, y1), min(float(height), y2)
            if x2 <= x1 or y2 <= y1:
                continue
            role = track.get("role") or "unknown"
            roles[role] += 1
            mot_class = MOT_REFEREE_CLASS if role == "referee" else MOT_PLAYER_CLASS
            rows.append(
                (index + 1, track["track_id"] + 1, x1, y1, x2 - x1, y2 - y1, 1, mot_class, 1)
            )
    return rows, roles


# --------------------------------------------------------------------------- frame selection


def _capacity(times: np.ndarray, min_gap_s: float) -> tuple[np.ndarray, np.ndarray]:
    """next[j]: first index >= gap after j. capacity[j]: max picks starting with j (exact)."""
    following = np.searchsorted(times, times + min_gap_s - SPACING_TOLERANCE_S, side="left")
    capacity = np.ones(len(times), dtype=np.int64)
    for j in range(len(times) - 1, -1, -1):
        if following[j] < len(times):
            capacity[j] = 1 + capacity[following[j]]
    return following, capacity


def max_sample_count(times: Sequence[float], min_gap_s: float) -> int:
    times = np.asarray(times, dtype=float)
    return int(_capacity(times, min_gap_s)[1][0]) if len(times) else 0


def _select_range(times, signatures, chosen, min_gap_s, count):
    """Pick indices into ``times`` (sorted) per the module docstring's heuristic."""
    following, capacity = _capacity(times, min_gap_s)
    total = int(capacity[0]) if count is None else min(int(count), int(capacity[0]))
    picks = []
    last = times[0] - min_gap_s  # virtual previous pick: the first may sit at the range start
    low = 0
    for remaining in range(total, 0, -1):
        high = int(np.flatnonzero(capacity >= remaining)[-1])
        stride = (times[-1] - last) / remaining
        window_start, window_end = last + min_gap_s, last + max(stride, min_gap_s)
        candidates = np.arange(low, high + 1)
        in_window = candidates[
            (times[candidates] >= window_start - SPACING_TOLERANCE_S)
            & (times[candidates] <= window_end + SPACING_TOLERANCE_S)
        ]
        if len(in_window) == 0:
            in_window = candidates[:1]  # earliest feasible frame always keeps the plan valid
        centre = (window_start + window_end) / 2
        if signatures is not None and chosen:
            stacked = np.stack(chosen)
            novelty = np.array(
                [np.abs(stacked - signatures[j]).mean(axis=(1, 2)).min() for j in in_window]
            )
        else:
            novelty = np.zeros(len(in_window))
        order = np.lexsort((np.abs(times[in_window] - centre), -novelty))
        pick = int(in_window[order[0]])
        picks.append(pick)
        if signatures is not None:
            chosen.append(signatures[pick].astype(np.float32))
        last = times[pick]
        low = int(following[pick])
    return picks


def plan_samples(
    times: Sequence[float],
    min_gap_s: float = 4.0,
    signatures: np.ndarray | None = None,
    ranges: Sequence[tuple[float, float | None, int | None]] | None = None,
) -> list[int]:
    """Choose candidate indices at least ``min_gap_s`` apart.

    ``times`` must increase. ``ranges`` holds ``(start_s, end_s, count)`` entries; start is
    inclusive and end exclusive. ``end_s=None`` means the end of the video, and
    ``count=None`` means the maximum density. Without ranges, all times form one range.
    """
    times = np.asarray(times, dtype=float)
    if min_gap_s <= 0:
        raise ValueError("min_gap_s must be positive")
    if np.any(np.diff(times) <= 0):
        raise ValueError("Candidate times must increase strictly")
    ranges = list(ranges) if ranges else [(-math.inf, None, None)]
    chosen_signatures: list[np.ndarray] = []
    picks: list[int] = []
    for start, end, count in sorted(ranges, key=lambda item: item[0]):
        earliest = start if not picks else max(start, times[picks[-1]] + min_gap_s)
        mask = times >= earliest - SPACING_TOLERANCE_S
        if end is not None:
            mask &= times < end
        indices = np.flatnonzero(mask)
        if len(indices) == 0 or count == 0:
            continue
        local = _select_range(
            times[indices],
            None if signatures is None else signatures[indices],
            chosen_signatures,
            min_gap_s,
            count,
        )
        picks.extend(int(indices[j]) for j in local)
    return picks


# --------------------------------------------------------------------------- video access


@dataclass(frozen=True)
class VideoScan:
    width: int
    height: int
    fps: float
    decoded_frames: int
    frame_indices: np.ndarray
    timestamps: np.ndarray
    thumbnails: np.ndarray


def open_film(video: Path):
    """``VideoReader`` for a whole film, with the same frames, times and pictures, but faster."""
    from tracking.config import DecodeConfig
    from tracking.decode import VideoReader

    class Reader(VideoReader):
        def _decode(self):
            # Decode several frames at once: without this, a scan of 1080p film takes ages.
            self.stream.thread_type = "AUTO"
            return super()._decode()

    return Reader(video, DecodeConfig())


def _decoded_frames(video: Path):
    """Yield ``(frame_index, timestamp_s, frame, reader)`` with VideoReader's numbers and times.

    The frames aren't converted to pictures yet: that takes longer than decoding, and most frames
    are only looked at as a thumbnail. ``_picture`` does it.
    """
    with open_film(video) as reader:
        for index, frame in reader.frames:
            if (frame.width, frame.height) != reader.stored_size:
                raise ValueError(f"Frame dimensions change within {video}; transcode it first")
            timestamp = index / reader.metadata.fps if frame.time is None else frame.time
            yield index, timestamp, frame, reader


def _picture(frame, turn: int | None) -> np.ndarray:
    """The upright BGR picture, as VideoReader gives it. ``turn`` is the reader's."""
    import cv2

    image = frame.to_ndarray(format="bgr24")
    return image if turn is None else cv2.rotate(image, turn)


def scan_video(
    video: Path, start_s: float = 0.0, end_s: float | None = None, step: int = 1
) -> VideoScan:
    indices, timestamps, thumbnails = [], [], []
    decoded = 0
    width_px, height_px = THUMBNAIL_SIZE
    for index, timestamp, frame, reader in _decoded_frames(video):
        metadata = reader.metadata
        if end_s is not None and timestamp >= end_s:
            break
        decoded = index + 1
        if timestamp < start_s or index % step:
            continue
        thumbnail = frame.to_ndarray(
            width=width_px, height=height_px, format="gray", interpolation="AREA"
        )
        indices.append(index)
        timestamps.append(timestamp)
        thumbnails.append(thumbnail)
    if not indices:
        raise ValueError(f"No frames of {video} fall in [{start_s}, {end_s})")
    return VideoScan(
        metadata.width,
        metadata.height,
        metadata.fps,
        decoded,
        np.asarray(indices),
        np.asarray(timestamps),
        np.stack(thumbnails),
    )


def write_frames(
    video: Path, frame_indices: Iterable[int], directory: Path, group_id: str, quality: int = 95
) -> list[dict]:
    """Decode the video once more and save the selected frames as JPEG images."""
    import cv2

    wanted = sorted({int(index) for index in frame_indices})
    if not wanted:
        return []
    directory.mkdir(parents=True, exist_ok=True)
    written = []
    position = 0
    for index, timestamp, frame, reader in _decoded_frames(video):
        if index != wanted[position]:
            continue
        name = frame_stem(group_id, index) + ".jpg"
        image = _picture(frame, reader.turn)
        if not cv2.imwrite(str(directory / name), image, [cv2.IMWRITE_JPEG_QUALITY, quality]):
            raise OSError(f"Could not write {directory / name}")
        written.append({"frame_index": index, "timestamp_s": round(timestamp, 6), "image": name})
        position += 1
        if position == len(wanted):
            break
    if len(written) != len(wanted):
        raise ValueError("The video decoded fewer frames on the second pass than the first")
    return written


# --------------------------------------------------------------------------- detector


class Detector:
    """Load YOLO directly; return canonical-class boxes ``(N, 6) [x1, y1, x2, y2, conf, cls]``.

    Model class names are mapped to canonical ids by name. ``class_map`` adds aliases such
    as ``{"person": "player"}`` for stock COCO weights. Unmapped model classes are dropped.
    ``nms=False`` selects YOLO26's NMS-free one-to-one head, as tracking/detect.py does.
    """

    def __init__(
        self,
        weights: Path,
        imgsz: int = 1280,
        conf: float = 0.25,
        device: str = "cpu",
        max_det: int = 100,
        class_map: dict[str, str] | None = None,
        nms: bool = False,
    ):
        from ultralytics import YOLO

        weights = Path(weights).resolve()
        if not weights.is_file():
            raise FileNotFoundError(f"Weights not found: {weights}")
        self.weights = weights
        self.model = YOLO(str(weights))
        self.names = {int(key): value for key, value in self.model.names.items()}
        aliases = {name: name for name in CLASS_NAMES} | dict(class_map or {})
        self.class_lookup = {
            model_id: CLASS_NAMES.index(aliases[name])
            for model_id, name in self.names.items()
            if aliases.get(name) in CLASS_NAMES
        }
        if not self.class_lookup:
            raise ValueError(f"No canonical classes among the weights' names {self.names}")
        self.settings = {"imgsz": imgsz, "conf": conf, "device": device, "max_det": max_det}
        self.nms = nms

    def __call__(self, images: Sequence) -> list[np.ndarray]:
        outputs = []
        for start in range(0, len(images), 8):
            results = self.model.predict(
                source=[str(item) if isinstance(item, Path) else item for item in
                        images[start:start + 8]],
                classes=sorted(self.class_lookup),
                nms=self.nms,
                verbose=False,
                **self.settings,
            )
            for result in results:
                boxes = result.boxes
                classes = boxes.cls.cpu().numpy().astype(int)
                canonical = np.array([self.class_lookup[c] for c in classes], dtype=np.float32)
                outputs.append(
                    np.column_stack(
                        (boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), canonical)
                    ).astype(np.float32).reshape(-1, 6)
                )
        return outputs


# --------------------------------------------------------------------------- sample command


def _zip_files(target: Path, members: Iterable[tuple[str, Path | str]]):
    with zipfile.ZipFile(target, "w") as archive:
        for name, source in members:
            if isinstance(source, Path):
                compression = (
                    zipfile.ZIP_STORED if source.suffix.lower() in IMAGE_SUFFIXES
                    else zipfile.ZIP_DEFLATED
                )
                archive.write(source, name, compress_type=compression)
            else:
                archive.writestr(name, source, compress_type=zipfile.ZIP_DEFLATED)


def write_annotation_packages(directory: Path, names: Sequence[str] = LABEL_CLASSES) -> dict:
    """Write data.yaml and CVAT/Roboflow zips for ``directory/{images,labels}``."""
    images = sorted(p for p in (directory / "images").iterdir() if p.suffix in IMAGE_SUFFIXES)
    labels = [directory / "labels" / f"{image.stem}.txt" for image in images]
    if list(names) != list(CLASS_NAMES[: len(names)]):
        raise ValueError("Package names must be a prefix of the canonical CLASS_NAMES")
    (directory / "data.yaml").write_text(
        "# Next-Up labeling batch. Labels are model PRE-LABELS until a human corrects them.\n"
        "# Class ids are canonical (tracking/labeling.py CLASS_NAMES); do not reorder.\n"
        f"train: images\nval: images\nnc: {len(names)}\n"
        f"names: [{', '.join(repr(name) for name in names)}]\n",
        encoding="utf-8",
    )
    cvat_images = directory / "cvat_images.zip"
    _zip_files(cvat_images, ((image.name, image) for image in images))
    cvat_annotations = directory / "cvat_yolo11_annotations.zip"
    _zip_files(
        cvat_annotations,
        [
            ("obj.names", "".join(f"{name}\n" for name in names)),
            (
                "obj.data",
                (
                    f"classes = {len(names)}\ntrain = data/train.txt\n"
                    "names = data/obj.names\nbackup = backup/\n"
                ),
            ),
            ("train.txt", "".join(f"data/obj_train_data/{image.name}\n" for image in images)),
            *((f"obj_train_data/{label.name}", label) for label in labels),
        ],
    )
    yolo_dataset = directory / "yolo_dataset.zip"
    _zip_files(
        yolo_dataset,
        [
            ("data.yaml", directory / "data.yaml"),
            *((f"images/{image.name}", image) for image in images),
            *((f"labels/{label.name}", label) for label in labels),
        ],
    )
    return {
        "data_yaml": "data.yaml",
        "cvat_images_zip": cvat_images.name,
        "cvat_yolo11_annotations_zip": cvat_annotations.name,
        "yolo_dataset_zip": yolo_dataset.name,
    }


def sample(
    video: Path,
    group_id: str,
    out: Path,
    start_s: float | None = None,
    end_s: float | None = None,
    min_gap_s: float = 4.0,
    max_frames: int | None = None,
    quotas: Sequence[tuple[float, float | None, int | None]] | None = None,
    candidate_step: int = 1,
    detector: Detector | None = None,
    jpeg_quality: int = 95,
    overwrite: bool = False,
    density_gaps: Sequence[float] = (4.0, 2.0, 1.0),
    footage: Footage | None = None,
) -> dict:
    """Select frames, write images and pre-labels, and package them for annotation.

    ``start_s``/``end_s`` default to the group's registered span (evalsets/groups.yaml).
    """
    video, out = Path(video).resolve(), Path(out).resolve()
    video_sha256 = sha256_file(video)
    # The group's times as this file shows them, which matters if it is a copy or a cut.
    group = check_sampling(video_sha256, group_id, [], footage)
    start_s = group.start_s if start_s is None else start_s
    end_s = group.end_s if end_s is None else end_s
    if quotas:
        quotas = [(start, group.end_s if end is None else end, n) for start, end, n in quotas]
    spans = [(start, end) for start, end, _ in quotas] if quotas else [(start_s, end_s)]
    check_sampling(video_sha256, group_id, spans, footage)
    images_dir, labels_dir = out / "images", out / "labels"
    if not overwrite and any(path.exists() and any(path.iterdir())
                             for path in (images_dir, labels_dir)):
        raise FileExistsError(f"{out} already has images or labels; pass overwrite to replace")
    for directory in (images_dir, labels_dir):
        directory.mkdir(parents=True, exist_ok=True)
        if overwrite:
            for stale in directory.iterdir():
                if stale.is_file():
                    stale.unlink()
    scan_start = min([start_s, *(start for start, _ in spans)])
    scan_ends = [end_s, *(end for _, end in spans)]
    scan_end = None if None in scan_ends else max(scan_ends)
    scan = scan_video(video, scan_start, scan_end, candidate_step)
    ranges = list(quotas) if quotas else [(start_s, end_s, max_frames)]
    picks = plan_samples(scan.timestamps, min_gap_s, scan.thumbnails, ranges)
    selected = scan.frame_indices[picks]
    frames = write_frames(video, selected, images_dir, group_id, jpeg_quality)

    prelabel = None
    class_counts: Counter = Counter()
    if detector is not None:
        paths = [images_dir / frame["image"] for frame in frames]
        predictions = detector(paths)
        with (out / "prelabels.jsonl").open("w", encoding="utf-8") as handle:
            for frame, boxes in zip(frames, predictions):
                boxes = boxes[np.isin(boxes[:, 5], [CLASS_NAMES.index(n) for n in LABEL_CLASSES])]
                labels = np.column_stack((boxes[:, 5], boxes[:, :4])) if len(boxes) else boxes
                write_yolo_labels(
                    labels_dir / f"{Path(frame['image']).stem}.txt",
                    labels.reshape(-1, 5),
                    scan.width,
                    scan.height,
                )
                counts = Counter(CLASS_NAMES[int(c)] for c in boxes[:, 5])
                class_counts.update(counts)
                frame["prelabel_boxes"] = dict(counts)
                handle.write(
                    json.dumps(
                        {
                            "image": frame["image"],
                            "boxes_xyxy_conf_cls": np.round(boxes, 3).tolist(),
                        }
                    )
                    + "\n"
                )
        weights = getattr(detector, "weights", None)
        prelabel = {
            "status": "prelabel",
            "weights": str(weights) if weights else None,
            "weights_sha256": sha256_file(weights) if weights else None,
            "model_names": detector.names,
            "nms": detector.nms,
            **detector.settings,
            "boxes": dict(class_counts),
        }
    else:
        for frame in frames:
            (labels_dir / f"{Path(frame['image']).stem}.txt").write_text("", encoding="utf-8")

    timestamps = [frame["timestamp_s"] for frame in frames]
    in_range = scan.timestamps >= start_s
    if end_s is not None:
        in_range &= scan.timestamps < end_s
    batch = {
        "kind": "labeling_batch",
        "batch_version": 1,
        "created_utc": _utc_now(),
        "group_id": group_id,
        "quarantined": group.held_out,
        "video": {
            "path": str(video),
            "sha256": video_sha256,
            "width": scan.width,
            "height": scan.height,
            "fps": scan.fps,
            "frames_decoded_through_range": scan.decoded_frames,
        },
        "selection": {
            "start_s": start_s,
            "end_s": end_s,
            "quotas": [list(q) for q in quotas] if quotas else None,
            "min_gap_s": min_gap_s,
            "max_frames": max_frames,
            "candidate_step_frames": candidate_step,
            "heuristic": "max-density spacing windows + farthest-point thumbnail novelty",
            "selected": len(frames),
            "min_spacing_s": float(np.diff(timestamps).min()) if len(timestamps) > 1 else None,
            "max_frames_at_gap_s": {
                f"{gap:g}": max_sample_count(scan.timestamps[in_range], gap)
                for gap in density_gaps
            },
        },
        "prelabel": prelabel,
        "frames": frames,
    }
    batch["packages"] = write_annotation_packages(out)
    _write_json(out / "batch.json", batch)
    return batch


# --------------------------------------------------------------------------- teacher

# Batch-2 label set: the ball is labeled in the same correction pass (one tiny box per frame
# is cheap; own-footage ball labels are the scarcest data we have). Hoop is left out: no
# model pre-labels it, so it would be drawn from scratch on every frame.
TEACHER_CLASSES = ("player", "referee", "basketball")
COCO_PERSON, COCO_SPORTS_BALL = 0, 32
EXPECTED_ON_COURT = 12  # 10 players + 2-3 officials
REVIEW_WEIGHTS = {
    "role_ambiguous": 2.0, "teacher_only": 1.5, "v1_only": 1.5, "referee": 1.0,
    "low_score": 1.0, "small": 0.5, "boundary": 0.5, "ball_candidate_only": 1.0,
    "ball_low": 0.5, "count": 0.5,
}


@dataclass(frozen=True)
class TeacherSettings:
    """How stock COCO weights and players-v1 are combined into batch-2 pseudo-labels.

    Person boxes come from the large stock model over several passes (scale + flip TTA),
    fused WBF-style: a box seen in fewer passes scores lower. COCO `person` also fires on
    every spectator, coach and bench player, so a fused box is only kept with on-court
    evidence: players-v1 (trained on game footage) also sees it at >= support_conf, or it is
    very confident and its feet are inside a court polygon. A polygon fits only a camera that
    never moves, and all of ours pan, so the command has no option for one. Roles come from
    players-v1's player vs referee confidence on the matching box.
    """

    person_weights: Path = TRACKING_DIR / "weights" / "stock" / "yolo26x.pt"
    role_weights: Path = DEFAULT_WEIGHTS
    passes: tuple[tuple[int, bool], ...] = ((1280, False), (1920, False), (1920, True))
    role_imgsz: int = 1280
    device: str = "0"
    floor_conf: float = 0.05
    fuse_iou: float = 0.55
    support_iou: float = 0.5
    support_conf: float = 0.03
    keep_supported: float = 0.25
    keep_unsupported: float = 0.5
    v1_only_conf: float = 0.4
    referee_min: float = 0.1
    ambiguous_gap: float = 0.25
    low_score: float = 0.5
    small_height_1080p: float = 100.0
    court_margin: float = 0.03  # of image height, beyond the polygon (inbounders, jitter)
    ball_keep: float = 0.25
    ball_second: float = 0.5
    ball_review: float = 0.1


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU of (N, 4) and (M, 4) xyxy boxes."""
    a, b = np.asarray(a, dtype=float).reshape(-1, 4), np.asarray(b, dtype=float).reshape(-1, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def fuse_passes(per_pass: Sequence[np.ndarray], iou_threshold: float = 0.55) -> np.ndarray:
    """Weighted-box fusion across TTA passes of ONE class.

    ``per_pass[k]`` is (N, 5) ``[x1, y1, x2, y2, conf]``. Boxes are clustered greedily by
    confidence; a cluster takes at most one box per pass. Returns (M, 7)
    ``[x1, y1, x2, y2, score, agreement, max_conf]`` sorted by score, where score = sum of
    member confidences / number of passes (a box found in one pass of three scores a third)
    and agreement = fraction of passes that found it.
    """
    passes = len(per_pass)
    rows = [(float(c), k, b[:4]) for k, boxes in enumerate(per_pass)
            for b in np.asarray(boxes, dtype=float).reshape(-1, 5) for c in [b[4]]]
    rows.sort(key=lambda row: -row[0])
    clusters: list[dict] = []
    for conf, k, box in rows:
        best, best_iou = None, iou_threshold
        for cluster in clusters:
            if k in cluster["passes"]:
                continue
            overlap = float(box_iou(box, cluster["box"])[0, 0])
            if overlap >= best_iou:
                best, best_iou = cluster, overlap
        if best is None:
            clusters.append({"boxes": [box], "confs": [conf], "passes": {k}, "box": box})
        else:
            best["boxes"].append(box)
            best["confs"].append(conf)
            best["passes"].add(k)
            weights = np.asarray(best["confs"])
            best["box"] = (np.asarray(best["boxes"]) * weights[:, None]).sum(0) / weights.sum()
    fused = [
        [*c["box"], sum(c["confs"]) / passes, len(c["passes"]) / passes, max(c["confs"])]
        for c in clusters
    ]
    fused = np.asarray(fused, dtype=float).reshape(-1, 7)
    return fused[np.argsort(-fused[:, 4], kind="stable")]


def role_evidence(person: np.ndarray, v1: np.ndarray, iou_threshold: float = 0.5) -> np.ndarray:
    """Per person box: (N, 3) ``[p_player, p_referee, best_iou]`` from players-v1 boxes.

    ``v1`` is (M, 6) ``[x1, y1, x2, y2, conf, canonical_class]``. players-v1 often puts a
    player AND a referee box on the same person, so each class keeps its best matching conf.
    """
    person = np.asarray(person, dtype=float).reshape(-1, 4)
    v1 = np.asarray(v1, dtype=float).reshape(-1, 6)
    out = np.zeros((len(person), 3))
    if not len(person) or not len(v1):
        return out
    overlap = box_iou(person, v1[:, :4])
    for i in range(len(person)):
        hits = overlap[i] >= iou_threshold
        out[i, 2] = overlap[i].max()
        for column, class_id in ((0, 0), (1, 1)):
            mask = hits & (v1[:, 5] == class_id)
            out[i, column] = v1[mask, 4].max() if mask.any() else 0.0
    return out


def teacher_frame(
    person_fused: np.ndarray,
    ball_fused: np.ndarray,
    v1: np.ndarray,
    width: int,
    height: int,
    settings: TeacherSettings,
    on_court=None,
) -> dict:
    """Combine one frame's fused teacher boxes and players-v1 boxes into pseudo-labels.

    ``on_court(boxes_xyxy) -> (strict_mask, margin_mask)`` or None when the camera has no
    fixed court polygon. Returns kept boxes (class, xyxy, score, flags), dropped candidates
    and the frame's review score.
    """
    s = settings
    v1 = np.asarray(v1, dtype=float).reshape(-1, 6)
    evidence = role_evidence(person_fused[:, :4], v1, s.support_iou)
    support = np.maximum(evidence[:, 0], evidence[:, 1])
    if on_court is not None and len(person_fused):
        strict, loose = on_court(person_fused[:, :4])
    else:
        strict = loose = np.full(len(person_fused), on_court is None)
    kept, dropped = [], Counter()
    scale_1080 = 1080.0 / height
    for i, row in enumerate(person_fused):
        score = row[4]
        supported = support[i] >= s.support_conf
        if on_court is not None and not loose[i]:
            dropped["off_court"] += 1
            continue
        if supported and score >= s.keep_supported:
            flags = []
        elif not supported and score >= s.keep_unsupported and on_court is not None:
            flags = ["teacher_only"]
        else:
            dropped["unsupported" if not supported else "low_score"] += 1
            continue
        p_player, p_ref = evidence[i, 0], evidence[i, 1]
        referee = p_ref >= s.referee_min and p_ref > p_player
        if min(p_player, p_ref) >= s.referee_min and abs(p_player - p_ref) < s.ambiguous_gap:
            flags.append("role_ambiguous")
        if referee:
            flags.append("referee")
        if score < s.low_score:
            flags.append("low_score")
        if (row[3] - row[1]) * scale_1080 < s.small_height_1080p:
            flags.append("small")
        if on_court is not None and not strict[i]:
            flags.append("boundary")
        kept.append({"cls": 1 if referee else 0, "xyxy": row[:4].tolist(),
                     "score": round(float(score), 3), "agreement": round(float(row[5]), 2),
                     "p_player": round(float(p_player), 3), "p_referee": round(float(p_ref), 3),
                     "flags": flags})
    # players-v1 boxes the teacher missed entirely (any IoU < 0.5 with every fused box).
    if len(v1):
        overlap = (box_iou(v1[:, :4], person_fused[:, :4]).max(1) if len(person_fused)
                   else np.zeros(len(v1)))
        candidates = v1[(overlap < s.support_iou) & (v1[:, 4] >= s.v1_only_conf)]
        candidates = candidates[np.argsort(-candidates[:, 4])]
        taken = np.asarray([k["xyxy"] for k in kept]).reshape(-1, 4)
        for row in candidates:
            if len(taken) and box_iou(row[:4], taken).max() >= s.support_iou:
                continue  # a player + referee duplicate pair: keep one
            flags = ["v1_only"]
            if on_court is not None:
                strict_one, loose_one = on_court(row[None, :4])
                if not loose_one[0]:
                    dropped["off_court"] += 1
                    continue
                if not strict_one[0]:
                    flags.append("boundary")
            if int(row[5]) == 1:
                flags.append("referee")
            if (row[3] - row[1]) * scale_1080 < s.small_height_1080p:
                flags.append("small")
            kept.append({"cls": int(row[5]), "xyxy": row[:4].tolist(),
                         "score": round(float(row[4]), 3), "agreement": 0.0,
                         "p_player": round(float(row[4]) if row[5] == 0 else 0.0, 3),
                         "p_referee": round(float(row[4]) if row[5] == 1 else 0.0, 3),
                         "flags": flags})
            taken = np.vstack([taken, row[:4]])
    ball_kept, ball_candidates = [], []
    for j, row in enumerate(np.asarray(ball_fused, dtype=float).reshape(-1, 7)):
        if (j == 0 and row[4] >= s.ball_keep) or (j == 1 and row[4] >= s.ball_second):
            flags = ["ball_low"] if row[4] < s.low_score else []
            ball_kept.append({"cls": 2, "xyxy": row[:4].tolist(),
                              "score": round(float(row[4]), 3),
                              "agreement": round(float(row[5]), 2), "flags": flags})
        elif row[4] >= s.ball_review:
            ball_candidates.append({"xyxy": row[:4].tolist(), "score": round(float(row[4]), 3)})
    persons = len(kept)
    flags = Counter(flag for box in kept + ball_kept for flag in box["flags"])
    if not ball_kept and ball_candidates:
        flags["ball_candidate_only"] += 1
    count_off = max(0, abs(persons - EXPECTED_ON_COURT) - 2)
    if count_off:
        flags["count"] += count_off
    score = sum(REVIEW_WEIGHTS[name] * n for name, n in flags.items())
    return {"boxes": kept + ball_kept, "ball_candidates": ball_candidates,
            "dropped": dict(dropped), "review_flags": dict(flags),
            "review_score": round(score, 2), "persons": persons}


class TeacherModels:
    """The stock COCO model (TTA passes) + players-v1 (roles), loaded once."""

    def __init__(self, settings: TeacherSettings):
        from ultralytics import YOLO

        self.settings = settings
        self.person = YOLO(str(settings.person_weights))
        self.roles = Detector(settings.role_weights, settings.role_imgsz, settings.floor_conf / 5,
                              settings.device, max_det=300)
        self.half = settings.device != "cpu"

    def __call__(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        s = self.settings
        persons, balls = [], []
        width = image.shape[1]
        for imgsz, flip in s.passes:
            source = image[:, ::-1].copy() if flip else image
            boxes = self.person.predict(
                source, imgsz=imgsz, conf=s.floor_conf, classes=[COCO_PERSON, COCO_SPORTS_BALL],
                device=s.device, half=self.half, max_det=300, verbose=False,
            )[0].boxes
            xyxy = boxes.xyxy.cpu().numpy().astype(float)
            if flip:
                xyxy[:, [0, 2]] = width - xyxy[:, [2, 0]]
            conf = boxes.conf.cpu().numpy()
            cls = boxes.cls.cpu().numpy().astype(int)
            rows = np.column_stack((xyxy, conf)).reshape(-1, 5)
            persons.append(rows[cls == COCO_PERSON])
            balls.append(rows[cls == COCO_SPORTS_BALL])
        v1 = self.roles([image])[0]
        v1 = v1[np.isin(v1[:, 5], (0, 1))]
        return fuse_passes(persons, s.fuse_iou), fuse_passes(balls, s.fuse_iou), v1


def court_gate(court_path: Path, width: int, height: int, margin: float):
    """``boxes -> (strict, loose)`` foot-point masks for a fixed-camera court polygon."""
    from tracking.court import CourtConfig, CourtFilter

    config = CourtConfig.from_file(court_path)
    strict = CourtFilter(config, width, height)
    loose = CourtFilter(config.model_copy(update={"margin": margin}), width, height)
    return lambda boxes: (strict.contains(boxes), loose.contains(boxes))


def compare_labels(before: np.ndarray, after: np.ndarray, iou_threshold: float = 0.5) -> Counter:
    """Person-box differences between two label sets of (N, 5) ``[cls, x1, y1, x2, y2]``."""
    before = before[np.isin(before[:, 0], (0, 1))]
    after = after[np.isin(after[:, 0], (0, 1))]
    diff = Counter(before=len(before), after=len(after))
    if not len(before) or not len(after):
        diff["added"], diff["removed"] = len(after), len(before)
        return diff
    overlap = box_iou(after[:, 1:], before[:, 1:])
    matched_before = set()
    for i in np.argsort(-overlap.max(1)):
        j = int(overlap[i].argmax())
        if overlap[i, j] >= iou_threshold and j not in matched_before:
            matched_before.add(j)
            diff["kept"] += 1
            if after[i, 0] != before[j, 0]:
                diff["role_changed"] += 1
                diff["to_referee" if after[i, 0] == 1 else "to_player"] += 1
        else:
            diff["added"] += 1
    diff["removed"] = len(before) - len(matched_before)
    return diff


def teacher(
    batch: Path,
    out: Path,
    settings: TeacherSettings | None = None,
    court: Path | None = None,
    models: TeacherModels | None = None,
    classes: Sequence[str] = TEACHER_CLASSES,
) -> dict:
    """Re-label an existing batch's frames (same images, same split) with the teacher.

    ``classes`` without basketball leaves the ball out, for film where nobody will mark it.
    Writes ``out/`` as a batch-2 labeling batch: images (copied), labels, prelabels.jsonl
    (every box with its score, role evidence and review flags), review.csv (frames by review
    priority), batch.json (status pseudo-label) and the CVAT/Roboflow packages.
    """
    import shutil

    import cv2

    settings = settings or TeacherSettings()
    if tuple(classes) not in (LABEL_CLASSES, TEACHER_CLASSES):
        raise ValueError(f"Classes must be {LABEL_CLASSES} or {TEACHER_CLASSES}, not {classes}")
    batch, out = Path(batch).resolve(), Path(out).resolve()
    if out == batch:
        raise ValueError("Write the teacher batch to a new folder; never overwrite a batch")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    source = json.loads((batch / "batch.json").read_text(encoding="utf-8"))
    group_id = check_group_id(source["group_id"])
    width, height = int(source["video"]["width"]), int(source["video"]["height"])
    gate = court_gate(court, width, height, settings.court_margin) if court else None
    models = models or TeacherModels(settings)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(exist_ok=True)
    review_rows, totals, diffs, dropped = [], Counter(), Counter(), Counter()
    with (out / "prelabels.jsonl").open("w", encoding="utf-8") as handle:
        for frame in source["frames"]:
            image_path = batch / "images" / frame["image"]
            stem = Path(frame["image"]).stem
            if parse_frame_stem(stem)[0] != group_id:
                raise ValueError(f"{image_path} is not in group {group_id}")
            image = cv2.imread(str(image_path))
            if image is None or image.shape[:2] != (height, width):
                raise ValueError(f"{image_path} is unreadable or not {width}x{height}")
            person, ball, v1 = models(image)
            if "basketball" not in classes:
                ball = ball[:0]
            result = teacher_frame(person, ball, v1, width, height, settings, gate)
            shutil.copy2(image_path, out / "images" / frame["image"])
            rows = np.asarray([[b["cls"], *b["xyxy"]] for b in result["boxes"]],
                              dtype=float).reshape(-1, 5)
            write_yolo_labels(out / "labels" / f"{stem}.txt", rows, width, height)
            old_label = batch / "labels" / f"{stem}.txt"
            if old_label.is_file():
                diffs.update(compare_labels(read_yolo_labels(old_label, width, height), rows))
            totals.update(CLASS_NAMES[int(c)] for c in rows[:, 0])
            dropped.update(result["dropped"])
            handle.write(json.dumps({"image": frame["image"], **result}) + "\n")
            review_rows.append((result["review_score"], frame["image"], result))
    review_rows.sort(key=lambda row: (-row[0], row[1]))
    lines = ["rank,image,review_score,persons,referees,balls,flags"]
    for rank, (score, image, result) in enumerate(review_rows, 1):
        counts = Counter(box["cls"] for box in result["boxes"])
        flags = ";".join(f"{k}={v}" for k, v in sorted(result["review_flags"].items()))
        lines.append(f"{rank},{image},{score},{result['persons']},{counts[1]},{counts[2]},"
                     f"{flags}")
    (out / "review.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    flag_totals = Counter()
    for _, _, result in review_rows:
        flag_totals.update(result["review_flags"])
    prelabel = {
        "status": "pseudo-label",
        "method": "teacher: stock COCO person/sports-ball TTA (WBF) + players-v1 roles",
        "settings": {k: (str(v) if isinstance(v, Path) else v)
                     for k, v in settings.__dict__.items()},
        "person_weights_sha256": sha256_file(settings.person_weights),
        "role_weights_sha256": sha256_file(settings.role_weights),
        "court": str(Path(court).resolve()) if court else None,
        "boxes": dict(totals),
        "dropped_candidates": dict(dropped),
        "review_flags": dict(flag_totals),
        "vs_source_labels": dict(diffs),
    }
    result = {
        **{k: v for k, v in source.items() if k not in ("prelabel", "packages")},
        "batch_version": 2,
        "created_utc": _utc_now(),
        "source_batch": str(batch),
        "prelabel": prelabel,
    }
    result["packages"] = write_annotation_packages(out, classes)
    _write_json(out / "batch.json", result)
    return result


def select(batch: Path, out: Path, top: int) -> dict:
    """A smaller batch with the ``top`` most doubtful frames of a teacher batch (review.csv).

    For training groups only: a held-out set of nothing but hard frames would make every model
    look worse than it is.
    """
    import shutil

    batch, out = Path(batch).resolve(), Path(out).resolve()
    source = json.loads((batch / "batch.json").read_text(encoding="utf-8"))
    if source["group_id"] in load_quarantine():
        raise ValueError(f"{source['group_id']} is held out: label all of its frames, because "
                         f"scores on the hardest ones alone would be too low")
    header, *ranked = (batch / "review.csv").read_text(encoding="utf-8").splitlines()
    if not 0 < top <= len(ranked):
        raise ValueError(f"{batch} has {len(ranked)} frames, so top must be 1 to {len(ranked)}")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    ranked = ranked[:top]
    chosen = {line.split(",")[1] for line in ranked}
    frames = [frame for frame in source["frames"] if frame["image"] in chosen]
    for directory in ("images", "labels"):
        (out / directory).mkdir(parents=True, exist_ok=True)
    for name in chosen:
        shutil.copy2(batch / "images" / name, out / "images" / name)
        label = f"{Path(name).stem}.txt"
        shutil.copy2(batch / "labels" / label, out / "labels" / label)
    prelabels = (batch / "prelabels.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
    (out / "prelabels.jsonl").write_text(
        "".join(line for line in prelabels if json.loads(line)["image"] in chosen),
        encoding="utf-8",
    )
    (out / "review.csv").write_text("\n".join([header, *ranked]) + "\n", encoding="utf-8")
    result = {
        **source,
        "created_utc": _utc_now(),
        "source_batch": str(batch),
        "selection": {"heuristic": f"the most doubtful frames of {batch} by review.csv",
                      "selected": len(frames), "of": len(source["frames"])},
        "frames": frames,
    }
    names = yaml.safe_load((batch / "data.yaml").read_text(encoding="utf-8"))["names"]
    result["packages"] = write_annotation_packages(out, names)
    _write_json(out / "batch.json", result)
    return result


def midpoints(
    batch: Path, out: Path, video: Path | None = None, footage: Footage | None = None
) -> dict:
    """Unlabeled frames halfway between each pair of a batch's frames (training only).

    Doubles a sparse training group's density (4 s -> ~2 s spacing) without touching the
    original batch; label them with ``teacher``. Refuses held-out groups. ``video`` defaults to
    the path in batch.json.
    """
    batch, out = Path(batch).resolve(), Path(out).resolve()
    source = json.loads((batch / "batch.json").read_text(encoding="utf-8"))
    group_id = source["group_id"]
    video = Path(video or source["video"]["path"])
    video_sha256 = sha256_file(video)
    if video_sha256 != source["video"]["sha256"]:
        raise ValueError(f"{video} is not the batch's source video")
    indices = sorted(frame["frame_index"] for frame in source["frames"])
    wanted = sorted({(a + b) // 2 for a, b in pairwise(indices)} - set(indices))
    if not wanted:
        raise ValueError(f"{batch} has no two frames with a frame between them")
    # Every midpoint lies between two frames of the batch.
    times = [frame["timestamp_s"] for frame in source["frames"]]
    if check_sampling(video_sha256, group_id, [(min(times), max(times))], footage).held_out:
        raise ValueError(f"{group_id} is held out; extra frames are for training groups only")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    frames = write_frames(video, wanted, out / "images", group_id)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    for frame in frames:
        (out / "labels" / f"{Path(frame['image']).stem}.txt").write_text("", encoding="utf-8")
    result = {
        "kind": "labeling_batch",
        "batch_version": 1,
        "created_utc": _utc_now(),
        "group_id": group_id,
        "quarantined": False,
        "video": source["video"],
        "selection": {"heuristic": f"midpoints between consecutive frames of {batch}",
                      "selected": len(frames)},
        "prelabel": None,
        "frames": frames,
    }
    _write_json(out / "batch.json", result)
    return result


# --------------------------------------------------------------------------- clip


def _packets(film, stream, start_s: float, end_s: float) -> list:
    """The stored pictures that show ``start_s`` to ``end_s``, from a keyframe on, in file order.

    A picture can be stored before others that are shown earlier (B-frames), so neither end can
    be cut at a time. At the start, pictures shown before the keyframe go. At the end, a few more
    come along, until no picture shown earlier is missing.
    """
    reorder_s = 1.0  # far more than any encoder moves a picture ahead of its time
    film.seek(max(0, round((start_s - reorder_s) / stream.time_base)), stream=stream)
    packets = []
    for packet in film.demux(stream):
        if packet.pts is None or packet.dts * stream.time_base >= end_s + reorder_s:
            break
        if packet.is_keyframe and packet.pts * stream.time_base <= start_s:
            packets = []
        packets.append(packet)
    packets = [packet for packet in packets if packet.pts >= packets[0].pts]
    shown = sorted(packet.pts for packet in packets)
    last_wanted = max(pts for pts in shown if pts * stream.time_base < end_s)
    latest = shown[0]
    for count, packet in enumerate(packets, 1):
        latest = max(latest, packet.pts)
        if latest >= last_wanted and latest == shown[count - 1]:
            return packets[:count]
    raise ValueError(f"The film can't be cut near {end_s:g} s; choose another end")


def _check_clip(clip_path: Path, video: Path, at_s: float, frames: int) -> float:
    """Compare every picture and time of the clip with the film. Returns when the clip ends."""
    with open_film(clip_path) as cut, open_film(video) as film:
        film.container.seek(max(0, round(at_s / film.stream.time_base)), stream=film.stream)
        shown = (frame for frame in film.container.decode(film.stream)
                 if frame.time >= at_s - 1e-6)
        count = 0
        for frame, original in zip(cut, shown):
            moved = abs(original.time - at_s - frame.timestamp_s) > 1e-4
            if moved or not np.array_equal(frame.image, _picture(original, film.turn)):
                raise ValueError(f"Frame {count} of the clip is not the film's; cut elsewhere")
            count += 1
        if count != frames:
            raise ValueError(f"The clip shows {count} frames, but {frames} were cut")
        return frame.timestamp_s + 1 / cut.metadata.fps


def clip(
    video: Path,
    group_id: str,
    start_s: float,
    end_s: float,
    out: Path,
    footage: Footage | None = None,
) -> dict:
    """Cut a stretch out of a film without re-encoding, and prove that it shows the same.

    A film can only be cut where it stores a whole picture (a keyframe), so the clip begins at
    the last one at or before ``start_s``. Its own times start at 0, and it has no sound.
    ``same_footage`` in the result is the line that registers it in evalsets/groups.yaml.
    """
    import av

    video, out = Path(video).resolve(), Path(out).resolve()
    if out.exists():
        raise FileExistsError(f"{out} already exists")
    video_sha256 = sha256_file(video)
    check_sampling(video_sha256, group_id, [(start_s, end_s)], footage)
    with av.open(str(video)) as film:
        stream = film.streams.video[0]
        packets = _packets(film, stream, start_s, end_s)
        first = packets[0].pts
        frame_ticks = round(1 / (stream.average_rate * stream.time_base))
        if len(packets) > 1:
            # Close the gap that pictures dropped after the keyframe leave: it would count as film.
            packets[0].dts = max(packets[0].dts, packets[1].dts - frame_ticks)
        at_s = float(first * stream.time_base)
        after_s = float((max(packet.pts for packet in packets) + 1) * stream.time_base)
        # Again, because the clip may begin earlier and end later than asked for.
        check_sampling(video_sha256, group_id, [(at_s, after_s)], footage)
        out.parent.mkdir(parents=True, exist_ok=True)
        with av.open(str(out), "w") as container:
            target = container.add_stream_from_template(stream)
            for packet in packets:
                packet.pts -= first
                packet.dts -= first
                # The film may not say how long a picture is shown. Without it the last one gets
                # no time, and the clip's frame rate comes out too high.
                packet.duration = packet.duration or frame_ticks
                packet.stream = target
                container.mux(packet)
    try:
        length = _check_clip(out, video, at_s, len(packets))
    except Exception:
        out.unlink()
        raise
    clip_sha256 = sha256_file(out)
    return {
        "clip": str(out),
        "group_id": group_id,
        "frames": len(packets),
        "film_start_s": round(at_s, 6),
        "film_end_s": round(at_s + length, 6),
        "checked": "every picture and time equals the film's",
        "same_footage": f"- {{video_sha256: {clip_sha256}, start_s: 0.0, "
                        f"end_s: {length:.6f}, of: {video_sha256}, at_s: {at_s:.6f}}}",
    }


# --------------------------------------------------------------------------- export-tracks


def export_tracks(
    tracks: Path,
    out: Path,
    group_id: str,
    video: Path | None = None,
    start_frame: int = 0,
    end_frame: int | None = None,
    observed_only: bool = False,
) -> dict:
    """tracks.json -> MOT gt.txt seed + CVAT "MOT 1.1" zip, for correction rather than drawing."""
    check_group_id(group_id)
    tracks, out = Path(tracks).resolve(), Path(out).resolve()
    artifact = load_tracks(tracks)
    meta = artifact.get("video") or {}
    width, height, fps = meta.get("width"), meta.get("height"), meta.get("fps")
    video_sha256 = (artifact.get("provenance") or {}).get("video_sha256")
    if video is not None:
        given_sha256 = sha256_file(video)
        if video_sha256 not in (None, given_sha256):
            raise ValueError(f"{tracks} was not made from {video}")
        video_sha256 = given_sha256
        with open_film(video) as reader:
            shown = reader.metadata
        if width and (width, height) != (shown.width, shown.height):
            raise ValueError("tracks.json frame size does not match the video")
        width, height, fps = shown.width, shown.height, fps or shown.fps
    if not width or not height:
        raise ValueError("Frame size unknown: tracks.json has no video block; pass the video")
    frame_indices = [
        frame["frame_index"]
        for frame in artifact["frames"]
        if frame["frame_index"] >= start_frame and (end_frame is None
                                                     or frame["frame_index"] <= end_frame)
    ]
    if not frame_indices:
        raise ValueError("No tracks.json frames fall in the requested range")
    rows, roles = tracks_to_mot_rows(
        artifact, width, height, start_frame, end_frame, observed_only
    )
    gt_path = out / "gt" / "gt.txt"
    write_mot(gt_path, rows)
    (out / "gt" / "labels.txt").write_text("".join(f"{n}\n" for n in MOT_LABELS), "utf-8")
    first, last = frame_indices[0], frame_indices[-1]
    (out / "seqinfo.ini").write_text(
        "[Sequence]\n"
        f"name={group_id}_{first:07d}-{last:07d}\nimDir=img1\nframeRate={fps or 30:g}\n"
        f"seqLength={last + 1}\nimWidth={width}\nimHeight={height}\nimExt=.jpg\n",
        encoding="utf-8",
    )
    zip_path = out / "cvat_mot11.zip"
    _zip_files(zip_path, [("gt/gt.txt", gt_path), ("gt/labels.txt", out / "gt" / "labels.txt")])
    strides = Counter(np.diff(frame_indices).tolist())
    seed = {
        "kind": "tracking_gt_seed",
        "status": "seed",
        "note": "Uncorrected tracker output. Evaluating against it is a plumbing check only.",
        "created_utc": _utc_now(),
        "group_id": group_id,
        "tracks": str(tracks),
        "tracks_sha256": sha256_file(tracks),
        "tracks_schema_version": artifact.get("schema_version"),
        "video": str(Path(video).resolve()) if video else None,
        "video_sha256": video_sha256,
        "width": width,
        "height": height,
        "fps": fps,
        "frame_range": [first, last],
        "frames": len(frame_indices),
        "frame_stride": strides.most_common(1)[0][0] if strides else 1,
        "rows": len(rows),
        "ids": len({row[1] for row in rows}),
        "roles": dict(roles),
        "observed_only": observed_only,
        "gt_sha256": sha256_file(gt_path),
    }
    _write_json(out / "seed.json", seed)
    return seed


# --------------------------------------------------------------------------- import-cvat


def _zip_text(archive: zipfile.ZipFile, name: str) -> str:
    return archive.read(name).decode("utf-8-sig")


def _label_targets(labels: Sequence[str], known: Sequence[str], drop: Sequence[str]) -> list:
    """For each label of an export its index in ``known``, or None if it is to be dropped."""
    unknown = [label for label in labels if label not in known and label not in drop]
    if unknown:
        raise ValueError(f"Labels {unknown} are not in {known}; rename them or --drop-label")
    return [None if label in drop else known.index(label) for label in labels]


NOT_CORRECTED = "The export equals the model's suggestions everywhere, so nobody corrected it"


def _same_boxes(a: np.ndarray, b: np.ndarray, tolerance: float = 5e-4) -> bool:
    """Whether two label sets are equal in any order. CVAT's rounding moves a box a little."""
    if len(a) != len(b):
        return False
    close = (np.abs(a[:, None] - b[None]) <= tolerance).all(axis=2)
    return bool(close.any(axis=1).all() and close.any(axis=0).all())


def _tracks_text(rows: np.ndarray) -> str:
    """Equal for equal tracks, whatever their ids are: CVAT numbers them anew."""
    numbers: dict = {}
    ordered = sorted([f, *(round(v, 2) for v in box), k, i] for f, i, *box, _, k, _ in rows)
    return format_mot_rows(
        (f, numbers.setdefault(i, len(numbers) + 1), x, y, w, h, 1, k, 1)
        for f, x, y, w, h, k, i in ordered
    )


def import_cvat_yolo(
    zip_path: Path, out: Path, group_id: str, batch: Path, drop_labels: Sequence[str] = ()
) -> dict:
    """CVAT "YOLO 1.1" (or Ultralytics YOLO) export -> ``out/labels`` with canonical ids.

    ``batch`` is the folder the images were taken from: each needs one label file, and labels that
    all equal the batch's own are refused.
    """
    batch = Path(batch).resolve()
    batch_group = json.loads((batch / "batch.json").read_text(encoding="utf-8"))["group_id"]
    if batch_group != group_id:
        raise ValueError(f"{batch} is of group {batch_group}, not {group_id}")
    with zipfile.ZipFile(zip_path) as archive:
        members = archive.namelist()
        if "obj.names" in members:
            names = [line.strip() for line in _zip_text(archive, "obj.names").splitlines()
                     if line.strip()]
        elif "data.yaml" in members:
            raw = yaml.safe_load(_zip_text(archive, "data.yaml"))["names"]
            names = [raw[k] for k in sorted(raw)] if isinstance(raw, dict) else list(raw)
        else:
            raise ValueError("Export has neither obj.names nor data.yaml")
        targets = _label_targets(names, CLASS_NAMES, drop_labels)
        label_members = [
            m for m in members
            if m.endswith(".txt") and (
                re.match(r"(.*/)?obj_[^/]*_data/[^/]+\.txt$", m) or "labels/" in m
            )
        ]
        rows: dict[str, np.ndarray] = {}
        dropped = 0
        for member in sorted(label_members):
            stem = Path(member).stem
            if stem in rows:
                raise ValueError(f"Duplicate label file for {stem}")
            kept = []
            for class_id, *box in parse_yolo_text(_zip_text(archive, member), member):
                if class_id >= len(names):
                    raise ValueError(f"{member}: class {int(class_id)} not in the export names")
                target = targets[int(class_id)]
                if target is None:
                    dropped += 1
                else:
                    kept.append([target, *box])
            rows[stem] = np.asarray(kept, dtype=float).reshape(-1, 5)
    images = {p.stem for p in (batch / "images").iterdir() if p.suffix in IMAGE_SUFFIXES}
    missing, orphans = sorted(images - set(rows)), sorted(set(rows) - images)
    if missing or orphans:
        raise ValueError(f"Images without labels: {missing[:5]}; labels without images: "
                         f"{orphans[:5]}")
    if all(
        _same_boxes(boxes, parse_yolo_text(
            (batch / "labels" / f"{stem}.txt").read_text(encoding="utf-8"), stem))
        for stem, boxes in rows.items()
    ):
        raise ValueError(NOT_CORRECTED)
    _check_not_reviewed(Path(out) / "import.json")
    return write_corrected_labels(
        out,
        rows,
        kind="cvat_import",
        names=[name for name, target in zip(names, targets) if target is not None],
        group_id=group_id,
        source={
            "batch": str(batch),
            "source_zip": str(Path(zip_path).resolve()),
            "source_zip_sha256": sha256_file(zip_path),
            "boxes_dropped": dropped,
        },
    )


def import_cvat_mot(
    zip_path: Path, out: Path, group_id: str, seed: Path, drop_labels: Sequence[str] = ()
) -> dict:
    """CVAT "MOT 1.1" export -> our gt.txt (class 1 = player, 2 = referee).

    ``seed`` is the ``export-tracks`` folder that was corrected. It says which film and frames
    the tracks are of, and tracks that all equal the seed's are refused.
    """
    seed = Path(seed).resolve()
    seeded = json.loads((seed / "seed.json").read_text(encoding="utf-8"))
    if seeded["group_id"] != group_id:
        raise ValueError(f"{seed} is of group {seeded['group_id']}, not {group_id}")
    if not seeded.get("video_sha256"):
        raise ValueError(f"{seed} doesn't say which film it is of; run export-tracks again with "
                         f"--video")
    with zipfile.ZipFile(zip_path) as archive:
        members = archive.namelist()
        gt_name = next((m for m in members if m.endswith("gt/gt.txt") or m == "gt.txt"), None)
        if gt_name is None:
            raise ValueError("Export has no gt/gt.txt")
        labels_name = gt_name[: -len("gt.txt")] + "labels.txt"
        labels = (
            [line.strip() for line in _zip_text(archive, labels_name).splitlines() if line.strip()]
            if labels_name in members else list(MOT_LABELS)
        )
        rows = parse_mot_text(_zip_text(archive, gt_name), gt_name)
    targets = _label_targets(labels, MOT_LABELS, drop_labels)
    kept = []
    for row in rows:
        if not 1 <= row[7] <= len(labels):
            raise ValueError(f"{gt_name}: class {row[7]:g} is not in the labels {labels}")
        target = targets[int(row[7]) - 1]
        if target is not None:
            kept.append([*row[:7], target + 1, row[8]])
    if _tracks_text(kept) == _tracks_text(read_mot(seed / "gt" / "gt.txt")):
        raise ValueError(NOT_CORRECTED)
    _check_not_reviewed(Path(out).with_name("import.json"))
    return write_corrected_tracks(
        out,
        kept,
        kind="cvat_import",
        group_id=group_id,
        video_sha256=seeded["video_sha256"],
        frame_range=seeded["frame_range"],
        source={
            "seed": str(seed),
            "source_zip": str(Path(zip_path).resolve()),
            "source_zip_sha256": sha256_file(zip_path),
            "boxes_dropped": len(rows) - len(kept),
        },
    )


# --------------------------------------------------------------------------- CLI


def _parse_quota(text: str) -> tuple[float, float | None, int | None]:
    try:
        start, end, count = text.split(":")
        return float(start), float(end) if end else None, int(count) if count else None
    except ValueError:
        raise argparse.ArgumentTypeError("quota must be START:END:COUNT (seconds)") from None


def main(argv: Sequence[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    sample_cmd = commands.add_parser("sample", help="Pick frames and pre-label them")
    sample_cmd.add_argument("--video", type=Path, required=True)
    sample_cmd.add_argument("--group", required=True, help="Group id, e.g. g001-b")
    sample_cmd.add_argument("--out", type=Path, required=True)
    sample_cmd.add_argument("--start-s", type=float, help="Default: the group's registered start")
    sample_cmd.add_argument("--end-s", type=float, help="Default: the group's registered end")
    sample_cmd.add_argument("--min-gap-s", type=float, default=4.0)
    sample_cmd.add_argument("--max-frames", type=int, help="Default: maximum density")
    sample_cmd.add_argument("--quota", type=_parse_quota, action="append",
                            help="START:END:COUNT; repeatable; overrides start/end/max-frames")
    sample_cmd.add_argument("--candidate-step", type=int, default=1)
    sample_cmd.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    sample_cmd.add_argument("--conf", type=float, default=0.25, help="Pre-label threshold")
    sample_cmd.add_argument("--imgsz", type=int, default=1280)
    sample_cmd.add_argument("--device", default="cpu")
    sample_cmd.add_argument("--no-prelabel", action="store_true")
    sample_cmd.add_argument("--jpeg-quality", type=int, default=95)
    sample_cmd.add_argument("--overwrite", action="store_true")

    teacher_cmd = commands.add_parser(
        "teacher", help="Label a batch's frames again with bigger models (needs a GPU)"
    )
    teacher_cmd.add_argument("--batch", type=Path, required=True)
    teacher_cmd.add_argument("--out", type=Path, required=True, help="A new folder")
    teacher_cmd.add_argument("--classes", type=lambda text: tuple(text.split(",")),
                             default=TEACHER_CLASSES,
                             help="player,referee leaves the ball out. Default: with the ball")
    teacher_cmd.add_argument("--device", default=TeacherSettings.device)

    select_cmd = commands.add_parser(
        "select", help="A smaller batch with the most doubtful frames of a teacher batch"
    )
    select_cmd.add_argument("--batch", type=Path, required=True)
    select_cmd.add_argument("--top", type=int, required=True, help="How many frames")
    select_cmd.add_argument("--out", type=Path, required=True, help="A new folder")

    midpoints_cmd = commands.add_parser(
        "midpoints", help="More frames for a training batch, halfway between its own"
    )
    midpoints_cmd.add_argument("--batch", type=Path, required=True)
    midpoints_cmd.add_argument("--out", type=Path, required=True, help="A new folder")
    midpoints_cmd.add_argument("--video", type=Path, help="Default: the path in batch.json")

    clip_cmd = commands.add_parser("clip", help="Cut a stretch of film without re-encoding it")
    clip_cmd.add_argument("--video", type=Path, required=True)
    clip_cmd.add_argument("--group", required=True)
    clip_cmd.add_argument("--start-s", type=float, required=True,
                          help="The clip begins at the keyframe at or before this")
    clip_cmd.add_argument("--end-s", type=float, required=True)
    clip_cmd.add_argument("--out", type=Path, required=True, help="A new .mp4 file")

    export_cmd = commands.add_parser("export-tracks", help="tracks.json -> MOT GT seed")
    export_cmd.add_argument("--tracks", type=Path, required=True)
    export_cmd.add_argument("--out", type=Path, required=True)
    export_cmd.add_argument("--group", required=True)
    export_cmd.add_argument("--video", type=Path)
    export_cmd.add_argument("--start-frame", type=int, default=0)
    export_cmd.add_argument("--end-frame", type=int)
    export_cmd.add_argument("--observed-only", action="store_true")

    import_cmd = commands.add_parser("import-cvat", help="Corrected CVAT export -> conventions")
    import_cmd.add_argument("--format", choices=("yolo", "mot"), required=True)
    import_cmd.add_argument("--zip", type=Path, required=True)
    import_cmd.add_argument("--out", type=Path, required=True,
                            help="yolo: output directory; mot: path of gt.txt to write")
    import_cmd.add_argument("--group", required=True)
    import_cmd.add_argument("--batch", type=Path, help="yolo: the batch that was corrected")
    import_cmd.add_argument("--seed", type=Path,
                            help="mot: the export-tracks folder that was corrected")
    import_cmd.add_argument("--drop-label", action="append", default=[],
                            help="A label of the export to leave out; repeatable")

    args = parser.parse_args(argv)
    if args.command == "import-cvat":
        needed = "batch" if args.format == "yolo" else "seed"
        if getattr(args, needed) is None:
            parser.error(f"--format {args.format} needs --{needed}")
    if args.command == "sample":
        detector = None if args.no_prelabel else Detector(
            args.weights, args.imgsz, args.conf, args.device
        )
        result = sample(
            args.video, args.group, args.out, args.start_s, args.end_s, args.min_gap_s,
            args.max_frames, args.quota, args.candidate_step, detector, args.jpeg_quality,
            args.overwrite,
        )
    elif args.command == "teacher":
        result = teacher(args.batch, args.out, TeacherSettings(device=args.device),
                         classes=args.classes)
    elif args.command == "select":
        result = select(args.batch, args.out, args.top)
    elif args.command == "midpoints":
        result = midpoints(args.batch, args.out, args.video)
    elif args.command == "clip":
        result = clip(args.video, args.group, args.start_s, args.end_s, args.out)
    elif args.command == "export-tracks":
        result = export_tracks(
            args.tracks, args.out, args.group, args.video, args.start_frame, args.end_frame,
            args.observed_only,
        )
    elif args.format == "yolo":
        result = import_cvat_yolo(args.zip, args.out, args.group, args.batch, args.drop_label)
    else:
        result = import_cvat_mot(args.zip, args.out, args.group, args.seed, args.drop_label)
    if isinstance(result.get("frames"), list):  # a batch's: one entry per picture
        result = {**result, "frames": len(result["frames"])}
    same_footage = result.pop("same_footage", None)
    print(json.dumps(result, indent=2))
    if same_footage:
        print("\nRegister the clip: add this line to same_footage in evalsets/groups.yaml\n"
              f"  {same_footage}")


if __name__ == "__main__":
    main()
