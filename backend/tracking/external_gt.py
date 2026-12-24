"""External tracking ground truth: convert public MOT labels and score trackers against them.

Our own tracking ground truth does not exist yet, so the Phase 2 tracking gates (IDF1, HOTA,
ID switches per player-minute) are measured here on **other people's labels from other
cameras**: TeamTrack's fisheye university gym and TrackID3x3's 3x3 games. These numbers rank
trackers; they are not accuracy on our footage. Every report says so.

Run from ``backend/``::

    python -m tracking.external_gt prepare-teamtrack            # CSV -> MOT gt + manifest
    python -m tracking.external_gt prepare-trackid3x3 --subset indoor
    python -m tracking.external_gt prepare-trackid3x3 --subset outdoor --transcode-height 1080
    python -m tracking.external_gt check --evalset ext-teamtrack-fisheye
    python -m tracking.external_gt detect-modal --evalset ext-teamtrack-fisheye ...  # paid GPU
    python -m tracking.external_gt compare --evalset ext-teamtrack-fisheye ...       # CPU
    python -m tracking.external_gt score --evalset NAME --runs DIR --out FILE

Tracking eval-set manifests (``evalsets/ext-*.yaml``, ``kind: tracking``)
------------------------------------------------------------------------
``name`` (= file stem, prefix ``ext-``), ``kind: tracking``, ``labels_status: external``
(third-party human labels, never our own ``corrected`` labels), ``labels_source``, ``source``
(the sources.yaml entry), ``groups`` (quarantine ids), and ``sequences``: a list of
``{name, group, video, video_sha256, gt, gt_sha256}``. Paths are relative to ``backend/``.
``gt`` is MOTChallenge ``gt.txt`` in the conventions of ``tracking/labeling.py`` (frame =
decoded frame index + 1, pixel xywh, conf 1, class 1 = player).

Reports from these sets are always ``diagnostic``: the labels are external (another camera
and population), and until the groups are added to ``quarantine.yaml`` that is a second
reason. ``evaluate.py``'s own commands are unchanged; this module reuses its TrackEval glue.

Scoring
-------
Per sequence, exactly as ``evaluate.run_tracking_eval``: frames processed by the tracker
inside the GT range, TrackEval HOTA/CLEAR/Identity at IoU 0.5, ``role == "player"`` boxes
only. Sequences are combined with TrackEval's own ``combine_sequences`` (sums of TP/FN/FP and
IDTP..., HOTA's association terms weighted by HOTA_TP), as TrackEval does for a benchmark.
Two additions:

- ``coverage``: per scored frame, GT players are matched one-to-one to tracker boxes at
  IoU >= 0.5 (Hungarian, by IoU). ``under_tracked_frames`` counts frames where at least
  one GT player has no box (``_2plus``: two or more). ``tracker_ids_per_gt_player`` is the
  mean number of distinct tracker ids that covered one GT player over the sequence (1.0 =
  one id for the whole clip).
- ``labeled_only`` (``--drop-unlabeled-tracks``): neither dataset labels referees, benches
  or spectators, so tracking them correctly still counts as false positives. This view
  drops tracker ids that never match any GT player at IoU >= 0.5 in any frame, which
  isolates association quality. It is a diagnostic view, not a standard metric.

``compare`` tracks every sequence on CPU from cached Modal detections (``detect-modal``),
for each tracker variant x stitching on/off, with the pipeline's defaults otherwise, and
records the code state (stage versions, source hash, ``git diff --stat``) with the results.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import yaml

from tracking.evaluate import (
    box_iou,
    build_trackeval_data,
    load_gt_frames,
    load_tracker_frames,
)
from tracking.labeling import (
    BACKEND_DIR,
    GROUP_ID_RE,
    MOT_LABELS,
    MOT_PLAYER_CLASS,
    QUARANTINE_FILE,
    load_quarantine,
    load_tracks,
    sha256_file,
    write_mot,
)

TRACKING_DIR = Path(__file__).resolve().parent
EVALSETS_DIR = TRACKING_DIR / "evalsets"
REPO_DIR = BACKEND_DIR.parent
EXTERNAL_DIR = REPO_DIR / "datasets" / "external"
EXT_PREFIX = "ext-"
LABELS_EXTERNAL = "external"
CONVERSION_KIND = "external_mot_import"
REPORT_KIND = "external_tracking"
REPORT_VERSION = "1"
NAME_RE = re.compile(r"[a-z0-9-]+")
METRIC_KEYS = (
    "HOTA", "DetA", "AssA", "LocA", "DetRe", "DetPr", "AssRe", "AssPr", "HOTA(0)",
    "IDF1", "IDP", "IDR", "IDTP", "IDFN", "IDFP",
    "MOTA", "MOTP", "IDSW", "Frag", "MT", "PT", "ML", "CLR_TP", "CLR_FN", "CLR_FP",
)
OTHER_DOMAIN_WARNING = (
    "OTHER-DOMAIN NUMBERS: external human labels from another camera and population. They "
    "rank trackers; they are not accuracy on our footage and do not pass or fail Phase 2 gates."
)


def _utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _write_json(path: Path, payload) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(payload), indent=2, allow_nan=False) + "\n", "utf-8")


def _clean(value):
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    return value


def _rel(path: Path, base: Path = BACKEND_DIR) -> str:
    return Path(os.path.relpath(Path(path).resolve(), Path(base).resolve())).as_posix()


def _slug(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    if not NAME_RE.fullmatch(slug):
        raise ValueError(f"Cannot make a [a-z0-9-]+ name from {text!r}")
    return slug


# --------------------------------------------------------------------------- converters


def parse_teamtrack_csv(text: str, source: str = "<csv>") -> tuple[list[tuple], dict]:
    """TeamTrack SportsLabKit CSV -> MOT rows ``(frame, id, x, y, w, h, 1, 1, 1)``.

    The file has four header rows (``TeamID``, ``PlayerID``, ``Attributes``, ``frame``) and
    then one row per frame (1-based). Each object has four columns ``bb_height, bb_left,
    bb_top, bb_width``. ``BALL`` columns are skipped. GT ids are 1..n over the sorted
    ``(team, player)`` pairs; ``id_map`` in the info records the mapping. Empty cells mean
    the object is not labeled in that frame.
    """
    reader = list(csv.reader(io.StringIO(text)))
    if len(reader) < 5 or [row[0] for row in reader[:4]] != [
        "TeamID", "PlayerID", "Attributes", "frame"
    ]:
        raise ValueError(f"{source}: expected TeamID/PlayerID/Attributes/frame header rows")
    teams, players, attributes = reader[0][1:], reader[1][1:], reader[2][1:]
    if not len(teams) == len(players) == len(attributes):
        raise ValueError(f"{source}: header rows differ in length")
    columns: dict[tuple[str, str], dict[str, int]] = defaultdict(dict)
    for index, (team, player, attribute) in enumerate(zip(teams, players, attributes), 1):
        if team.upper() == "BALL":
            continue
        columns[(team, player)][attribute] = index
    needed = {"bb_height", "bb_left", "bb_top", "bb_width"}
    for key, found in columns.items():
        if set(found) != needed:
            raise ValueError(f"{source}: object {key} has attributes {sorted(found)}")

    def order(key):
        return tuple(int(part) if part.isdigit() else part for part in key)

    id_map = {key: number for number, key in enumerate(sorted(columns, key=order), 1)}
    rows, counts = [], Counter()
    frames = []
    for line_number, row in enumerate(reader[4:], 5):
        if not row or not row[0].strip():
            continue
        try:
            frame = int(float(row[0]))
        except ValueError:
            raise ValueError(f"{source}:{line_number}: bad frame {row[0]!r}") from None
        if frame < 1:
            raise ValueError(f"{source}:{line_number}: frame must be >= 1")
        frames.append(frame)
        for key, number in id_map.items():
            cells = {name: row[col].strip() if col < len(row) else ""
                     for name, col in columns[key].items()}
            if not any(cells.values()):
                counts["unlabeled"] += 1
                continue
            try:
                h, x, y, w = (float(cells[name]) for name in
                              ("bb_height", "bb_left", "bb_top", "bb_width"))
            except ValueError:
                counts["unparseable"] += 1
                continue
            if not all(math.isfinite(v) for v in (h, x, y, w)) or w <= 0 or h <= 0:
                counts["invalid_box"] += 1
                continue
            rows.append((frame, number, x, y, w, h, 1, MOT_PLAYER_CLASS, 1))
    if len(frames) != len(set(frames)):
        raise ValueError(f"{source}: duplicate frame rows")
    info = {
        "format": "teamtrack-sportslabkit-csv",
        "id_map": {f"team{team}-player{player}": number
                   for (team, player), number in id_map.items()},
        "csv_frames": len(frames),
        "frame_range": [min(frames), max(frames)] if frames else None,
        "skipped": dict(counts),
    }
    return rows, info


def parse_trackid3x3_mot(
    text: str, source: str = "<gt.txt>", scale: float = 1.0
) -> tuple[list[tuple], dict]:
    """TrackID3x3 MOT text -> MOT rows in our conventions.

    The source files are ``frame,id,x,y,w,h,conf,...`` (Indoor writes conf/class -1, Outdoor
    writes detector-like confidences in column 7). Rows are rewritten with conf 1 and class 1.
    Repaired, and counted in the info: rows with id <= 0 (dropped), non-positive boxes
    (dropped), and a repeated (frame, id) pair (the first row is kept). ``scale`` multiplies
    box coordinates, for a transcoded (downscaled) copy of the video.
    """
    if not scale > 0:
        raise ValueError("scale must be positive")
    rows, seen, counts = [], set(), Counter()
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        fields = [part.strip() for part in line.split(",")]
        if len(fields) < 6:
            raise ValueError(f"{source}:{line_number}: expected at least 6 columns")
        try:
            frame, track = float(fields[0]), float(fields[1])
            x, y, w, h = (float(value) * scale for value in fields[2:6])
        except ValueError:
            raise ValueError(f"{source}:{line_number}: non-numeric value") from None
        if frame != int(frame) or track != int(track) or frame < 1:
            raise ValueError(f"{source}:{line_number}: frame/id must be integers, frame >= 1")
        frame, track = int(frame), int(track)
        if track <= 0:
            counts["nonpositive_id"] += 1
            continue
        if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
            counts["invalid_box"] += 1
            continue
        if (frame, track) in seen:
            counts["duplicate_frame_id"] += 1
            continue
        seen.add((frame, track))
        rows.append((frame, track, x, y, w, h, 1, MOT_PLAYER_CLASS, 1))
    frames = sorted({row[0] for row in rows})
    info = {
        "format": "trackid3x3-mot",
        "scale": scale,
        "frame_range": [frames[0], frames[-1]] if frames else None,
        "skipped": dict(counts),
    }
    return rows, info


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    frames: int | None


def probe_video(path: Path, count_frames: bool = False) -> VideoInfo:
    """Frame size and nominal FPS; ``count_frames`` decodes every frame to count them."""
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        rate = stream.average_rate or stream.guessed_rate
        frames = None
        if count_frames:
            stream.thread_type = "AUTO"
            frames = sum(1 for _ in container.decode(stream))
        return VideoInfo(stream.width, stream.height, float(rate) if rate else 0.0, frames)


def write_external_gt(
    rows: Sequence[tuple],
    out_dir: Path,
    *,
    sequence: str,
    source: str,
    input_path: Path,
    info: dict,
    video: Path,
    video_info: VideoInfo | None = None,
    note: str = "",
) -> dict:
    """Write ``gt/gt.txt``, ``gt/labels.txt``, ``seqinfo.ini`` and ``conversion.json``."""
    out_dir = Path(out_dir)
    video_info = video_info or probe_video(video)
    gt_path = out_dir / "gt" / "gt.txt"
    count = write_mot(gt_path, rows)
    (out_dir / "gt" / "labels.txt").write_text("".join(f"{n}\n" for n in MOT_LABELS), "utf-8")
    frames = [int(row[0]) for row in rows]
    (out_dir / "seqinfo.ini").write_text(
        "[Sequence]\n"
        f"name={sequence}\nimDir=img1\nframeRate={video_info.fps:g}\n"
        f"seqLength={video_info.frames or (max(frames) if frames else 0)}\n"
        f"imWidth={video_info.width}\nimHeight={video_info.height}\nimExt=.jpg\n",
        encoding="utf-8",
    )
    record = {
        "kind": CONVERSION_KIND,
        "labels_status": LABELS_EXTERNAL,
        "note": note or "Third-party human labels, converted; not our own corrected labels.",
        "created_utc": _utc_now(),
        "sequence": sequence,
        "source": source,
        "input": _rel(input_path, REPO_DIR),
        "input_sha256": sha256_file(input_path),
        "video": _rel(video, REPO_DIR),
        "video_sha256": sha256_file(video),
        "video_width": video_info.width,
        "video_height": video_info.height,
        "video_fps": video_info.fps,
        "video_frames": video_info.frames,
        "rows": count,
        "ids": len({int(row[1]) for row in rows}),
        "gt_frame_range": [min(frames), max(frames)] if frames else None,
        **info,
        "gt_sha256": sha256_file(gt_path),
    }
    _write_json(out_dir / "conversion.json", record)
    return record


def transcode_video(
    source: Path, target: Path, height: int = 1080, crf: int = 18, preset: str = "veryfast"
) -> dict:
    """Downscale to ``height`` (even width, same aspect) with libx264, keeping every frame.

    Frame count and order are preserved and the source presentation timestamps are copied,
    so decoded frame index i of the copy is frame i of the source. Pixels go through BGR as
    tracking/decode.py does (10-bit HDR sources are converted without tone mapping, which is
    also what the pipeline would see from the original file).
    """
    import av

    source, target = Path(source), Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial.mp4")
    started = time.time()
    with av.open(str(source)) as reader:
        stream = reader.streams.video[0]
        stream.thread_type = "AUTO"
        width = round(stream.width * height / stream.height / 2) * 2
        rate = stream.average_rate or stream.guessed_rate
        with av.open(str(partial), "w") as writer:
            out = writer.add_stream("libx264", rate=rate)
            out.width, out.height, out.pix_fmt = width, height, "yuv420p"
            out.time_base = stream.time_base
            out.codec_context.time_base = stream.time_base
            out.options = {"crf": str(crf), "preset": preset}
            frames = 0
            for frame in reader.decode(stream):
                image = frame.to_ndarray(format="bgr24", width=width, height=height,
                                         interpolation="AREA")
                new = av.VideoFrame.from_ndarray(image, format="bgr24")
                new.pts, new.time_base = frame.pts, frame.time_base
                for packet in out.encode(new):
                    writer.mux(packet)
                frames += 1
            for packet in out.encode():
                writer.mux(packet)
    partial.replace(target)
    decoded = probe_video(target, count_frames=True)
    if decoded.frames != frames:
        raise ValueError(f"{target}: wrote {frames} frames but decodes {decoded.frames}")
    return {
        "source": _rel(source, REPO_DIR),
        "source_sha256": sha256_file(source),
        "target": _rel(target, REPO_DIR),
        "target_sha256": sha256_file(target),
        "frames": frames,
        "width": width,
        "height": height,
        "scale": height / probe_video(source).height,
        "codec": f"libx264 crf {crf} preset {preset}, yuv420p, source pts copied",
        "seconds": round(time.time() - started, 1),
    }


# --------------------------------------------------------------------------- manifests


@dataclass(frozen=True)
class TrackingSequence:
    name: str
    group: str
    video: Path
    gt: Path
    video_sha256: str | None = None
    gt_sha256: str | None = None


@dataclass(frozen=True)
class TrackingEvalSet:
    name: str
    manifest: Path
    manifest_sha256: str
    labels_status: str
    labels_source: str
    source: str
    groups: tuple[str, ...]
    sequences: tuple[TrackingSequence, ...]
    description: str = ""
    domain: str = ""
    extra: dict = field(default_factory=dict)


def load_tracking_evalset(
    name: str, evalsets_dir: Path = EVALSETS_DIR, base_dir: Path = BACKEND_DIR
) -> TrackingEvalSet:
    if not NAME_RE.fullmatch(name or "") or not name.startswith(EXT_PREFIX):
        raise ValueError(f"External eval set names match ext-[a-z0-9-]+, got {name!r}")
    manifest = Path(evalsets_dir) / f"{name}.yaml"
    if not manifest.is_file():
        raise FileNotFoundError(f"No eval set manifest {manifest}")
    data = yaml.safe_load(manifest.read_text(encoding="utf-8")) or {}
    if data.get("name") != name:
        raise ValueError(f"{manifest}: 'name' must be {name!r}")
    if data.get("kind") != "tracking":
        raise ValueError(f"{manifest}: kind must be 'tracking'")
    if data.get("labels_status") != LABELS_EXTERNAL:
        raise ValueError(f"{manifest}: labels_status must be {LABELS_EXTERNAL!r}")
    groups = tuple(data.get("groups") or ())
    if not groups or not all(GROUP_ID_RE.fullmatch(g) for g in groups):
        raise ValueError(f"{manifest}: 'groups' must be a non-empty list of [a-z0-9-]+ ids")

    def resolve(text):
        path = Path(text)
        return path if path.is_absolute() else (Path(base_dir) / path).resolve()

    sequences, names = [], set()
    for item in data.get("sequences") or []:
        seq_name, group = item.get("name"), item.get("group")
        if not NAME_RE.fullmatch(seq_name or "") or seq_name in names:
            raise ValueError(f"{manifest}: sequence names must be unique [a-z0-9-]+")
        if group not in groups:
            raise ValueError(f"{manifest}: sequence {seq_name} group {group!r} not in groups")
        names.add(seq_name)
        sequences.append(TrackingSequence(
            seq_name, group, resolve(item["video"]), resolve(item["gt"]),
            item.get("video_sha256"), item.get("gt_sha256"),
        ))
    if not sequences:
        raise ValueError(f"{manifest}: no sequences")
    known = {"name", "kind", "labels_status", "labels_source", "source", "groups",
             "sequences", "description", "domain"}
    return TrackingEvalSet(
        name=name,
        manifest=manifest.resolve(),
        manifest_sha256=sha256_file(manifest),
        labels_status=data["labels_status"],
        labels_source=str(data.get("labels_source", "")).strip(),
        source=str(data.get("source", "")),
        groups=groups,
        sequences=tuple(sequences),
        description=str(data.get("description", "")).strip(),
        domain=str(data.get("domain", "")).strip(),
        extra={k: v for k, v in data.items() if k not in known},
    )


def verify_evalset(evalset: TrackingEvalSet, hashes: bool = True) -> list[str]:
    """Problems with the files a manifest points at (missing, or hash mismatch)."""
    problems = []
    for seq in evalset.sequences:
        for kind, path, expected in (("video", seq.video, seq.video_sha256),
                                     ("gt", seq.gt, seq.gt_sha256)):
            if not path.is_file():
                problems.append(f"{seq.name}: {kind} missing ({path})")
            elif hashes and expected and sha256_file(path) != expected:
                problems.append(f"{seq.name}: {kind} sha256 differs from the manifest")
    return problems


def policy_reasons(evalset: TrackingEvalSet, quarantine: frozenset[str]) -> list[str]:
    reasons = [
        (
            "labels_status is 'external': third-party human labels from another camera domain "
            f"({evalset.domain or 'see manifest'}); scores rank trackers but do not measure "
            "accuracy on our footage"
        )
    ]
    outside = sorted(set(evalset.groups) - quarantine)
    if outside:
        reasons.append(f"groups not in quarantine.yaml yet: {outside}")
    return reasons


# --------------------------------------------------------------------------- scoring


def _trackeval_raw(data: dict, iou_threshold: float) -> dict:
    from trackeval.metrics import CLEAR, HOTA, Identity

    config = {"THRESHOLD": iou_threshold, "PRINT_CONFIG": False}
    with contextlib.redirect_stdout(io.StringIO()):
        return {
            "HOTA": HOTA().eval_sequence(data),
            "CLEAR": CLEAR(dict(config)).eval_sequence(data),
            "Identity": Identity(dict(config)).eval_sequence(data),
        }


def _combine_raw(raws: Sequence[dict], iou_threshold: float) -> dict:
    from trackeval.metrics import CLEAR, HOTA, Identity

    config = {"THRESHOLD": iou_threshold, "PRINT_CONFIG": False}
    with contextlib.redirect_stdout(io.StringIO()):
        classes = {"HOTA": HOTA(), "CLEAR": CLEAR(dict(config)),
                   "Identity": Identity(dict(config))}
        return {
            key: metric.combine_sequences({str(i): raw[key] for i, raw in enumerate(raws)})
            for key, metric in classes.items()
        }


def flatten_metrics(raw: dict) -> dict:
    """Same keys and definitions as ``evaluate.tracking_metrics``."""
    hota, clear, identity = raw["HOTA"], raw["CLEAR"], raw["Identity"]
    metrics = {key: float(np.mean(hota[key])) for key in
               ("HOTA", "DetA", "AssA", "LocA", "DetRe", "DetPr", "AssRe", "AssPr")}
    metrics["HOTA(0)"] = float(np.asarray(hota["HOTA(0)"]).reshape(-1)[0])
    metrics.update({key: float(identity[key]) for key in ("IDF1", "IDP", "IDR")})
    metrics.update({key: int(identity[key]) for key in ("IDTP", "IDFN", "IDFP")})
    metrics.update({key: float(clear[key]) for key in ("MOTA", "MOTP")})
    metrics.update({key: int(clear[key]) for key in
                    ("IDSW", "Frag", "MT", "PT", "ML", "CLR_TP", "CLR_FN", "CLR_FP")})
    return metrics


def _match(gt_boxes: np.ndarray, tr_boxes: np.ndarray, threshold: float):
    """One-to-one GT -> tracker matches with IoU >= threshold, maximizing total IoU."""
    if len(gt_boxes) == 0 or len(tr_boxes) == 0:
        return []
    from scipy.optimize import linear_sum_assignment

    iou = box_iou(gt_boxes, tr_boxes)
    score = np.where(iou >= threshold - 1e-10, iou, 0.0)
    rows, cols = linear_sum_assignment(-score)
    return [(int(r), int(c)) for r, c in zip(rows, cols) if score[r, c] > 0]


def _coverage(gt_frames: dict, tracker_frames: dict, frames: Sequence[int], threshold: float):
    empty = (np.empty(0, dtype=np.int64), np.empty((0, 4)))
    under = under2 = with_gt = 0
    covering = defaultdict(set)
    matched_tracker_ids = set()
    for frame in frames:
        gt_ids, gt_boxes = gt_frames.get(frame, empty)
        tr_ids, tr_boxes = tracker_frames.get(frame, empty)
        matches = _match(gt_boxes, tr_boxes, threshold)
        for g, t in matches:
            covering[int(gt_ids[g])].add(int(tr_ids[t]))
            matched_tracker_ids.add(int(tr_ids[t]))
        if len(gt_ids):
            with_gt += 1
            missing = len(gt_ids) - len(matches)
            under += missing >= 1
            under2 += missing >= 2
    per_gt = [len(ids) for ids in covering.values()]
    return {
        "frames_with_gt": with_gt,
        "under_tracked_frames": under,
        "under_tracked_frames_2plus": under2,
        "under_tracked_share": under / with_gt if with_gt else None,
        "gt_players_covered": len(covering),
        "tracker_ids_covering_gt": int(sum(per_gt)),
        "tracker_ids_per_gt_player": float(np.mean(per_gt)) if per_gt else None,
    }, matched_tracker_ids


def score_sequence(
    gt: Path,
    tracks: Path,
    *,
    iou_threshold: float = 0.5,
    include_all_roles: bool = False,
    observed_only: bool = False,
    drop_unlabeled_tracks: bool = False,
) -> dict:
    """One sequence, scored as ``evaluate.run_tracking_eval`` does, plus coverage."""
    gt, tracks = Path(gt).resolve(), Path(tracks).resolve()
    gt_frames, gt_info = load_gt_frames(gt)
    artifact = load_tracks(tracks)
    tracker_frames, timestamps, excluded = load_tracker_frames(
        artifact, include_all_roles, observed_only
    )
    first, last = gt_info["range"]
    frames = [f for f in sorted(tracker_frames) if first <= f <= last]
    if not frames:
        raise ValueError(f"{tracks} and {gt} share no frames")
    coverage, matched = _coverage(gt_frames, tracker_frames, frames, iou_threshold)
    dropped_ids = 0
    if drop_unlabeled_tracks:
        all_ids = {int(i) for ids, _ in tracker_frames.values() for i in ids}
        dropped_ids = len(all_ids - matched)
        tracker_frames = {
            f: (ids[np.isin(ids, list(matched))], boxes[np.isin(ids, list(matched))])
            for f, (ids, boxes) in tracker_frames.items()
        }
        coverage, _ = _coverage(gt_frames, tracker_frames, frames, iou_threshold)
    data = build_trackeval_data(gt_frames, tracker_frames, frames)
    raw = _trackeval_raw(data, iou_threshold)
    metrics = flatten_metrics(raw)
    steps = np.diff([timestamps[f] for f in frames if timestamps[f] is not None])
    fps = (artifact.get("video") or {}).get("fps")
    frame_duration = float(np.median(steps)) if len(steps) else (1 / fps if fps else None)
    player_minutes = data["num_gt_dets"] * frame_duration / 60 if frame_duration else None
    metrics["idsw_per_player_minute"] = (
        metrics["IDSW"] / player_minutes if player_minutes else None
    )
    return {
        "inputs": {
            "gt": str(gt), "gt_sha256": sha256_file(gt),
            "tracks": str(tracks), "tracks_sha256": sha256_file(tracks),
            "tracks_schema_version": artifact.get("schema_version"),
            "role_filter": "all" if include_all_roles else "player-or-unset",
            "observed_only": observed_only, "iou_threshold": iou_threshold,
            "drop_unlabeled_tracks": drop_unlabeled_tracks,
        },
        "frames": {
            "evaluated": len(frames), "first": frames[0], "last": frames[-1],
            "gt_range": [first, last], "frame_duration_s": frame_duration,
        },
        "counts": {
            "gt_ids": data["num_gt_ids"], "tracker_ids": data["num_tracker_ids"],
            "gt_boxes": data["num_gt_dets"], "tracker_boxes": data["num_tracker_dets"],
            "tracker_boxes_excluded_by_role": excluded,
            "tracker_ids_dropped_unlabeled": dropped_ids,
            "player_minutes": player_minutes,
        },
        "metrics": metrics,
        "coverage": coverage,
        "_raw": raw,
    }


def combine_scores(scores: Sequence[dict], iou_threshold: float = 0.5) -> dict:
    """Benchmark-level metrics over sequences (TrackEval combine_sequences)."""
    raw = _combine_raw([score["_raw"] for score in scores], iou_threshold)
    metrics = flatten_metrics(raw)
    minutes = [score["counts"]["player_minutes"] for score in scores]
    total_minutes = sum(m for m in minutes if m) if all(minutes) else None
    metrics["idsw_per_player_minute"] = (
        metrics["IDSW"] / total_minutes if total_minutes else None
    )
    coverage = {key: sum(score["coverage"][key] for score in scores) for key in (
        "frames_with_gt", "under_tracked_frames", "under_tracked_frames_2plus",
        "gt_players_covered", "tracker_ids_covering_gt")}
    coverage["under_tracked_share"] = (
        coverage["under_tracked_frames"] / coverage["frames_with_gt"]
        if coverage["frames_with_gt"] else None
    )
    coverage["tracker_ids_per_gt_player"] = (
        coverage["tracker_ids_covering_gt"] / coverage["gt_players_covered"]
        if coverage["gt_players_covered"] else None
    )
    counts = {key: sum(score["counts"][key] or 0 for score in scores) for key in (
        "gt_ids", "tracker_ids", "gt_boxes", "tracker_boxes",
        "tracker_boxes_excluded_by_role", "tracker_ids_dropped_unlabeled")}
    counts["player_minutes"] = total_minutes
    counts["sequences"] = len(scores)
    counts["frames_evaluated"] = sum(score["frames"]["evaluated"] for score in scores)
    return {"metrics": metrics, "coverage": coverage, "counts": counts}


def score_evalset(
    evalset: TrackingEvalSet,
    tracks_for: Callable[[TrackingSequence], Path] | Mapping[str, Path],
    *,
    quarantine: frozenset[str] | None = None,
    iou_threshold: float = 0.5,
    drop_unlabeled_tracks: bool = False,
    include_all_roles: bool = False,
) -> dict:
    """Score one tracks.json per sequence and combine; always a diagnostic report."""
    if quarantine is None:
        quarantine = load_quarantine(QUARANTINE_FILE)
    lookup = tracks_for if callable(tracks_for) else (lambda seq: tracks_for[seq.name])
    sequences = {}
    scores = []
    for seq in evalset.sequences:
        score = score_sequence(seq.gt, lookup(seq), iou_threshold=iou_threshold,
                               drop_unlabeled_tracks=drop_unlabeled_tracks,
                               include_all_roles=include_all_roles)
        scores.append(score)
        sequences[seq.name] = {k: v for k, v in score.items() if k != "_raw"}
    reasons = policy_reasons(evalset, quarantine)
    report = {
        "report_version": REPORT_VERSION,
        "kind": REPORT_KIND,
        "created_utc": _utc_now(),
        "diagnostic": True,
        "diagnostic_reasons": reasons,
        "warning": OTHER_DOMAIN_WARNING,
        "evalset": {
            "name": evalset.name, "manifest": str(evalset.manifest),
            "manifest_sha256": evalset.manifest_sha256, "groups": list(evalset.groups),
            "labels_status": evalset.labels_status, "labels_source": evalset.labels_source,
            "source": evalset.source, "domain": evalset.domain,
            "quarantined": sorted(set(evalset.groups) & quarantine),
        },
        "combined": combine_scores(scores, iou_threshold),
        "sequences": sequences,
    }
    report["summary"] = dict(report["combined"]["metrics"]) | {
        f"coverage.{k}": v for k, v in report["combined"]["coverage"].items()}
    return _clean(report)


# --------------------------------------------------------------------------- code state


def _git(repo: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True,
                                timeout=60, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def source_hash(package: Path = TRACKING_DIR) -> dict:
    """sha256 over the tracking package's .py files (tests excluded) as imported now."""
    digest = hashlib.sha256()
    files = sorted(p for p in Path(package).rglob("*.py")
                   if "tests" not in p.relative_to(package).parts)
    for path in files:
        digest.update(path.relative_to(package).as_posix().encode())
        digest.update(sha256_file(path).encode())
    return {"package": str(Path(package).resolve()), "files": len(files),
            "sha256": digest.hexdigest()}


def code_state(repo: Path = REPO_DIR) -> dict:
    """Stage versions, imported source hash, git HEAD and ``git diff --stat`` of tracking."""
    from importlib.metadata import PackageNotFoundError, version

    from tracking import config

    versions = {name: getattr(config, name) for name in dir(config)
                if name.endswith("_VERSION") and isinstance(getattr(config, name), str)}
    packages = {}
    for name in ("boxmot", "ultralytics", "torch", "trackeval", "av", "numpy"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {
        "recorded_utc": _utc_now(),
        "stage_versions": versions,
        "source": source_hash(),
        "git_head": _git(repo, "rev-parse", "HEAD"),
        "git_diff_stat_backend_tracking": _git(repo, "diff", "--stat", "--", "backend/tracking"),
        "git_status_backend_tracking": _git(repo, "status", "--short", "--", "backend/tracking"),
        "packages": packages,
        "python": sys.version.split()[0],
    }


# --------------------------------------------------------------------------- compare


@dataclass(frozen=True)
class Variant:
    name: str
    tracker: dict  # TrackerConfig overrides; {} = the pipeline default
    note: str = ""


VARIANTS = (
    Variant("ocsort", {}, "pipeline default (TrackerConfig())"),
    Variant("botsort-reid", {"kind": "botsort", "appearance": True}),
    Variant("botsort-noreid", {"kind": "botsort", "appearance": False}),
    Variant("deepocsort-reid", {"kind": "deepocsort", "appearance": True}),
)
STITCH_GAPS = (0.0, 1.0)
DETECTION_FILES = ("detections.jsonl", "video.json")


def detections_dir_for(root: Path, evalset: str, sequence: str) -> Path:
    return Path(root) / evalset / sequence


def _check_cached_detections(directory: Path) -> dict:
    """Return the Modal run's provenance; refuse detector settings unlike our defaults."""
    from tracking.config import DetectorConfig

    for name in DETECTION_FILES:
        if not (directory / name).is_file():
            raise FileNotFoundError(f"{directory / name} missing; run detect-modal first")
    run = json.loads((directory / "run.json").read_text("utf-8")) if (
        directory / "run.json").is_file() else {}
    provenance = run.get("provenance") or {}
    detector = provenance.get("detector") or {}
    local = DetectorConfig().model_dump()
    differs = sorted(k for k in local if k != "device" and k in detector
                     and detector[k] != local[k])
    if differs:
        raise ValueError(f"{directory}: cached detections used non-default detector "
                         f"settings {differs}; rerun detect-modal")
    return {
        "directory": str(directory),
        "detections_sha256": sha256_file(directory / "detections.jsonl"),
        "detect_version": provenance.get("detect_version"),
        "detector": detector,
        "detector_runtime": provenance.get("detector_runtime"),
        "video_sha256": provenance.get("video_sha256"),
        "weights_sha256": provenance.get("weights_sha256"),
    }


def _run_variant(job: dict) -> dict:
    """Worker: track one sequence with one tracker, stitching off and on, on CPU.

    Detection is replaced by a copy of the cached Modal detections; the pipeline's own
    frame-count and timestamp checks then confirm they belong to this video.
    """
    from unittest import mock

    from tracking import pipeline
    from tracking.config import DetectorConfig, PostprocessConfig, ShotConfig, TrackerConfig
    from tracking.track import uses_reid

    work = Path(job["work"])
    work.mkdir(parents=True, exist_ok=True)
    cached = Path(job["detections"])

    def copy_detections(video, weights, output, detector_config, decode_config):
        for name in DETECTION_FILES:
            shutil.copyfile(cached / name, Path(output) / name)

    tracker = TrackerConfig(**job["tracker"])
    outputs = {}
    with mock.patch.object(pipeline, "_detect", copy_detections):
        for gap in job["stitch_gaps"]:
            started = time.time()
            result = pipeline.run_pipeline(
                Path(job["video"]), Path(job["weights"]), work,
                DetectorConfig(device="cpu"), tracker, None, None,
                shot_config=ShotConfig(),
                postprocess_config=PostprocessConfig(stitch_max_gap_s=gap),
                reid_weights=Path(job["reid"]) if uses_reid(tracker) else None,
                preview=False,
            )
            target = work / f"tracks-stitch{gap:g}.json"
            shutil.copyfile(work / "tracks.json", target)
            outputs[f"{gap:g}"] = {
                "tracks": str(target),
                "tracking_seconds": round(result["tracking_seconds"], 2),
                "wall_seconds": round(time.time() - started, 2),
                "reused_tracking": result["reused_tracking"],
            }
    return {"job": job["id"], "tracker": tracker.model_dump(), "outputs": outputs}


def compare(
    evalset_names: Sequence[str],
    detections_root: Path,
    work_root: Path,
    out_dir: Path,
    *,
    weights: Path,
    reid_weights: Path,
    variants: Sequence[Variant] = VARIANTS,
    stitch_gaps: Sequence[float] = STITCH_GAPS,
    jobs: int = 2,
    evalsets_dir: Path = EVALSETS_DIR,
    base_dir: Path = BACKEND_DIR,
    repo: Path = REPO_DIR,
    sequences_limit: int | None = None,
) -> dict:
    """Every variant x stitching on every sequence, from cached detections, on CPU."""
    from tracking.config import TrackerConfig

    if TrackerConfig().kind != "ocsort" or variants[0].tracker:
        print("NOTE: the first variant is labelled the default; check TrackerConfig()")
    state_before = code_state(repo)
    evalsets = [load_tracking_evalset(n, evalsets_dir, base_dir) for n in evalset_names]
    work_list, provenance = [], {}
    for evalset in evalsets:
        problems = verify_evalset(evalset)
        if problems:
            raise ValueError(f"{evalset.name}: " + "; ".join(problems))
        for seq in evalset.sequences[:sequences_limit]:
            cached = detections_dir_for(detections_root, evalset.name, seq.name)
            provenance[f"{evalset.name}/{seq.name}"] = _check_cached_detections(cached)
            for variant in variants:
                work_list.append({
                    "id": f"{evalset.name}/{seq.name}/{variant.name}",
                    "video": str(seq.video), "detections": str(cached),
                    "work": str(Path(work_root) / evalset.name / seq.name / variant.name),
                    "weights": str(weights), "reid": str(reid_weights),
                    "tracker": variant.tracker, "stitch_gaps": list(stitch_gaps),
                })
    started = time.time()
    results = {}
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as pool:
        futures = {pool.submit(_run_variant, job): job["id"] for job in work_list}
        for done, future in enumerate(as_completed(futures), 1):
            result = future.result()
            results[result["job"]] = result
            print(f"[{done}/{len(futures)}] {result['job']} "
                  f"{time.time() - started:.0f}s", flush=True)
    state_after = code_state(repo)
    table = {}
    for evalset in evalsets:
        seqs = evalset.sequences[:sequences_limit]
        subset = TrackingEvalSet(**{**evalset.__dict__, "sequences": tuple(seqs)})
        table[evalset.name] = {}
        for variant in variants:
            for gap in stitch_gaps:
                key = f"{variant.name}/stitch{gap:g}"

                def tracks_for(seq, variant=variant, gap=gap, name=evalset.name):
                    entry = results[f"{name}/{seq.name}/{variant.name}"]
                    return Path(entry["outputs"][f"{gap:g}"]["tracks"])

                entry = {}
                for view, drop in (("standard", False), ("labeled_only", True)):
                    report = score_evalset(subset, tracks_for, drop_unlabeled_tracks=drop)
                    _write_json(Path(out_dir) / "reports" / evalset.name / view /
                                f"{variant.name}-stitch{gap:g}.json", report)
                    entry[view] = report["combined"]
                entry["tracking_seconds"] = sum(
                    results[f"{evalset.name}/{s.name}/{variant.name}"]["outputs"][f"{gap:g}"][
                        "tracking_seconds"] for s in seqs)
                table[evalset.name][key] = entry
        # Cross-check: the OC-SORT tracks Modal wrote during detection, scored as-is.
        modal_tracks = {s.name: detections_dir_for(detections_root, evalset.name, s.name)
                        / "tracks.json" for s in seqs}
        if all(path.is_file() for path in modal_tracks.values()):
            report = score_evalset(subset, modal_tracks)
            table[evalset.name]["modal-ocsort/stitch0"] = {"standard": report["combined"]}
    summary = {
        "kind": "external_tracker_comparison",
        "created_utc": _utc_now(),
        "warning": OTHER_DOMAIN_WARNING,
        "command": " ".join(sys.argv),
        "code_state_before": state_before,
        "code_state_after": state_after,
        "code_changed_during_run": (state_before["source"]["sha256"]
                                    != state_after["source"]["sha256"]),
        "variants": [v.__dict__ for v in variants],
        "stitch_gaps_s": list(stitch_gaps),
        "detections": provenance,
        "wall_seconds": round(time.time() - started, 1),
        "results": table,
    }
    _write_json(Path(out_dir) / "compare.json", summary)
    (Path(out_dir) / "compare.md").write_text(format_table(summary), encoding="utf-8")
    return summary


def format_table(summary: dict) -> str:
    """Markdown tables of the headline metrics, one per eval set and view."""
    keys = (("HOTA", "metrics", "{:.3f}"), ("IDF1", "metrics", "{:.3f}"),
            ("MOTA", "metrics", "{:.3f}"), ("AssA", "metrics", "{:.3f}"),
            ("DetA", "metrics", "{:.3f}"), ("IDSW", "metrics", "{}"),
            ("idsw_per_player_minute", "metrics", "{:.2f}"),
            ("under_tracked_share", "coverage", "{:.3f}"),
            ("tracker_ids_per_gt_player", "coverage", "{:.2f}"))
    lines = [f"> {summary['warning']}", ""]
    for name, rows in summary["results"].items():
        for view in ("standard", "labeled_only"):
            header = ["variant", *(k for k, _, _ in keys), "track s"]
            lines += [f"### {name} ({view})", "",
                      "| " + " | ".join(header) + " |",
                      "|" + "---|" * len(header)]
            for variant, entry in rows.items():
                if view not in entry:
                    continue
                block = entry[view]
                cells = []
                for key, section, fmt in keys:
                    value = block[section].get(key)
                    cells.append("n/a" if value is None else fmt.format(value))
                seconds = entry.get("tracking_seconds")
                lines.append(f"| {variant} | " + " | ".join(cells)
                             + f" | {'' if seconds is None else f'{seconds:.0f}'} |")
            lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- Modal detection


def detect_on_modal(
    evalset_names: Sequence[str],
    out_root: Path,
    *,
    weights: Path,
    environment: str = "main",
    max_containers: int = 4,
    evalsets_dir: Path = EVALSETS_DIR,
    base_dir: Path = BACKEND_DIR,
    sequences_limit: int | None = None,
) -> dict:
    """Run the existing ``remote.infer`` function once per sequence (defaults, no preview).

    Uses paid L4 time. Each sequence gets its own run directory on the nextup-inference
    volume (``ext-<set>-<sequence>``); outputs are downloaded to ``out_root/<set>/<seq>``.
    Only the concurrency of this invocation is limited; the function's defaults are not
    changed.
    """
    # Volumes resolve their environment when first used; pin it before importing them.
    os.environ["MODAL_ENVIRONMENT"] = environment
    import modal

    from tracking.config import (
        DecodeConfig,
        DetectorConfig,
        PostprocessConfig,
        ShotConfig,
        TrackerConfig,
    )
    from tracking.remote.app import outputs_volume, videos_volume, weights_volume
    from tracking.remote.infer import app, infer, validate_run_name

    jobs = []
    for name in evalset_names:
        evalset = load_tracking_evalset(name, evalsets_dir, base_dir)
        problems = verify_evalset(evalset)
        if problems:
            raise ValueError(f"{name}: " + "; ".join(problems))
        for seq in evalset.sequences[:sequences_limit]:
            jobs.append((name, seq, validate_run_name(f"{name}-{seq.name}"[:80])))
    weights = Path(weights).resolve()
    weights_name = sha256_file(weights) + ".pt"
    videos = {}
    for _, seq, _ in jobs:
        videos.setdefault(seq.video, sha256_file(seq.video) + seq.video.suffix.lower())
    print(f"Uploading {len(videos)} videos and the weights...", flush=True)
    with videos_volume.batch_upload(force=True) as upload:
        for path, remote in videos.items():
            upload.put_file(path, "/" + remote)
    with weights_volume.batch_upload(force=True) as upload:
        upload.put_file(weights, "/" + weights_name)
    detector = DetectorConfig(device="0").model_dump()
    args = [
        (videos[seq.video], weights_name, run, detector, TrackerConfig().model_dump(),
         DecodeConfig().model_dump(), None, ShotConfig().model_dump(),
         PostprocessConfig().model_dump(), None, False)
        for _, seq, run in jobs
    ]
    started = time.time()
    results = []
    with modal.enable_output(), app.run(environment_name=environment):
        limited = infer.with_options(max_containers=max_containers, scaledown_window=30)
        for result in limited.starmap(args, order_outputs=True, return_exceptions=True):
            results.append(result)
            print(f"[{len(results)}/{len(args)}] {time.time() - started:.0f}s", flush=True)
    wall = time.time() - started
    summary = {"wall_seconds": round(wall, 1), "max_containers": max_containers,
               "gpu_seconds_upper_bound": round(wall * max_containers, 1), "runs": {}}
    outputs_volume.reload()
    for (name, seq, run), result in zip(jobs, results):
        target = detections_dir_for(out_root, name, seq.name)
        if isinstance(result, Exception):
            summary["runs"][run] = {"error": repr(result)}
            continue
        target.mkdir(parents=True, exist_ok=True)
        for entry in outputs_volume.listdir(f"/{run}"):
            file_name = Path(entry.path).name
            if not file_name or entry.type.name.lower() not in ("file", "unspecified"):
                continue
            with (target / file_name).open("wb") as handle:
                for chunk in outputs_volume.read_file(f"/{run}/{file_name}"):
                    handle.write(chunk)
        summary["runs"][run] = {
            "local": str(target),
            "seconds": {k: round(result[k], 2) for k in
                        ("detection_seconds", "tracking_seconds",
                         "postprocess_and_preview_seconds")},
            "frames": result["frames"],
        }
    busy = sum(sum(r["seconds"].values()) for r in summary["runs"].values() if "seconds" in r)
    summary["pipeline_seconds_total"] = round(busy, 1)
    _write_json(Path(out_root) / f"modal-detect-{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json",
                {**summary, "code_state": code_state()})
    return summary


# --------------------------------------------------------------------------- prepare


TEAMTRACK_ROOT = EXTERNAL_DIR / "teamtrack" / "data"
TRACKID_ROOT = EXTERNAL_DIR / "trackid3x3"


def _manifest_text(header: str, payload: dict) -> str:
    body = yaml.safe_dump(payload, sort_keys=False, width=100, allow_unicode=False)
    return "".join(f"# {line}\n" if line else "#\n" for line in header.splitlines()) + body


def prepare_teamtrack(
    root: Path = TEAMTRACK_ROOT, out: Path = EXTERNAL_DIR / "teamtrack" / "mot",
    evalsets_dir: Path = EVALSETS_DIR, subset: str = "basketball_side_2",
) -> Path:
    """SportsLabKit CSVs -> MOT gt for the MOT-format videos; writes the eval-set manifest."""
    sequences = []
    for csv_path in sorted((root / "teamtrack" / subset).glob("*/annotations/*.csv")):
        split, stem = csv_path.parts[-3], csv_path.stem
        video = root / "teamtrack-mot" / subset / split / stem / "img1.mp4"
        info_video = probe_video(video, count_frames=True)
        rows, info = parse_teamtrack_csv(csv_path.read_text("utf-8"), str(csv_path))
        if info["frame_range"] and info["frame_range"][1] > info_video.frames:
            raise ValueError(f"{csv_path}: labels past the video's {info_video.frames} frames")
        name = _slug(stem)
        record = write_external_gt(
            rows, out / subset / stem, sequence=name, source="teamtrack",
            input_path=csv_path, info={**info, "teamtrack_split": split}, video=video,
            video_info=info_video,
        )
        sequences.append({
            "name": name, "group": "ext-teamtrack-fisheye", "teamtrack_split": split,
            "video": _rel(video), "video_sha256": record["video_sha256"],
            "gt": _rel(out / subset / stem / "gt" / "gt.txt"), "gt_sha256": record["gt_sha256"],
        })
    if not sequences:
        raise FileNotFoundError(f"No TeamTrack CSVs under {root / 'teamtrack' / subset}")
    payload = {
        "name": "ext-teamtrack-fisheye",
        "kind": "tracking",
        "labels_status": LABELS_EXTERNAL,
        "labels_source": "TeamTrack basketball_side_2 SportsLabKit CSV (human annotation, "
                         "interpolated between keyframes); converted by tracking.external_gt",
        "source": "teamtrack",
        "description": "TeamTrack basketball fisheye side view: one university game, period "
                       "P3, ten consecutive 30 s clips (all of TeamTrack's train/val/test "
                       "splits), 10 players labeled, no referees.",
        "domain": "fixed fisheye panorama (6242x1080 MOT copy, 30 fps), indoor university "
                  "gym, adult players; referees, bench and spectators visible but unlabeled",
        "groups": ["ext-teamtrack-fisheye"],
        "sequences": sequences,
    }
    header = (
        "EXTERNAL tracking eval set (kind: tracking), read by tracking/external_gt.py.\n"
        "Third-party human labels (labels_status: external), NOT our own corrected labels.\n"
        "Scores are other-domain diagnostics; regenerate with\n"
        "  python -m tracking.external_gt prepare-teamtrack\n"
        "The group must be listed in quarantine.yaml (pending; see TRACKER_EVAL.md)."
    )
    target = Path(evalsets_dir) / "ext-teamtrack-fisheye.yaml"
    target.write_text(_manifest_text(header, payload), encoding="utf-8")
    return target


def prepare_trackid3x3(
    subset: str,
    root: Path = TRACKID_ROOT,
    evalsets_dir: Path = EVALSETS_DIR,
    transcode_height: int | None = None,
) -> Path:
    """TrackID3x3 Indoor or Outdoor MOT -> our MOT conventions; writes the manifest."""
    gt_dir = root / "repo" / "ground_truth" / subset.capitalize() / "MOT"
    out = root / "mot" / subset
    sequences = []
    if subset == "indoor":
        videos = sorted((root / "data" / "videos" / "Indoor" / "raw").glob("*.mp4"))
    elif subset == "outdoor":
        videos = sorted((root / "data" / "videos" / "Outdoor" / "top").glob("*.MOV"))
    else:
        raise ValueError("subset must be indoor or outdoor")
    transcodes = {}
    for source_video in videos:
        stem = source_video.stem
        gt_path = gt_dir / f"{stem}.txt"
        if not gt_path.is_file():
            raise FileNotFoundError(gt_path)
        video, scale = source_video, 1.0
        if transcode_height:
            video = root / "data" / f"videos-{transcode_height}p" / subset / f"{stem}.mp4"
            if not video.is_file():
                transcodes[stem] = transcode_video(source_video, video, transcode_height)
            scale = transcode_height / probe_video(source_video).height
        info_video = probe_video(video, count_frames=True)
        rows, info = parse_trackid3x3_mot(gt_path.read_text("utf-8"), str(gt_path), scale)
        if info["frame_range"] and info["frame_range"][1] > info_video.frames:
            raise ValueError(f"{gt_path}: labels past the video's {info_video.frames} frames")
        name = _slug(stem)
        if transcode_height:
            info["source_video"] = _rel(source_video, REPO_DIR)
            info["source_video_sha256"] = sha256_file(source_video)
        record = write_external_gt(rows, out / stem, sequence=name, source="trackid3x3",
                                   input_path=gt_path, info=info, video=video,
                                   video_info=info_video)
        group = ("ext-trackid3x3-indoor" if subset == "indoor"
                 else f"ext-trackid3x3-outdoor-{name.replace('img-', '')}")
        sequences.append({
            "name": name, "group": group, "video": _rel(video),
            "video_sha256": record["video_sha256"], "gt": _rel(out / stem / "gt" / "gt.txt"),
            "gt_sha256": record["gt_sha256"],
        })
    if transcodes:
        _write_json(root / "data" / f"videos-{transcode_height}p" / subset /
                    f"transcode-{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json", transcodes)
    if subset == "indoor":
        meta = {
            "description": "TrackID3x3 Indoor: 42 short clips (1.7-10 s) of 3x3 half-court "
                           "play by six female university players, one gym.",
            "domain": "fixed consumer camcorder, 1280x720 at 19.98 fps, indoor gym, 3x3 "
                      "half court; 6 players labeled; referees not labeled",
        }
    else:
        meta = {
            "description": "TrackID3x3 Outdoor: long fixed-camera 3x3 games (about 6-7 min "
                           "each) by male university players; the downloaded subset only.",
            "domain": "fixed iPhone 13 on a tripod, outdoor court, 4K HLG HDR transcoded to "
                      f"{transcode_height or 2160}p H.264; 6 players labeled; no referees",
        }
    name = f"ext-trackid3x3-{subset}"
    payload = {
        "name": name,
        "kind": "tracking",
        "labels_status": LABELS_EXTERNAL,
        "labels_source": "TrackID3x3 ground_truth/*/MOT (human annotation; repo commit "
                         "pinned in sources.yaml); converted by tracking.external_gt",
        "source": "trackid3x3",
        **meta,
        "groups": sorted({s["group"] for s in sequences}),
        "sequences": sequences,
    }
    header = (
        "EXTERNAL tracking eval set (kind: tracking), read by tracking/external_gt.py.\n"
        "Third-party human labels (labels_status: external), NOT our own corrected labels.\n"
        "Scores are other-domain diagnostics; regenerate with\n"
        f"  python -m tracking.external_gt prepare-trackid3x3 --subset {subset}"
        + (f" --transcode-height {transcode_height}" if transcode_height else "") + "\n"
        "The groups must be listed in quarantine.yaml (pending; see TRACKER_EVAL.md)."
    )
    target = Path(evalsets_dir) / f"{name}.yaml"
    target.write_text(_manifest_text(header, payload), encoding="utf-8")
    return target


# --------------------------------------------------------------------------- CLI


def _print(value):
    print(json.dumps(_clean(value), indent=2))


def main(argv: Sequence[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    teamtrack = commands.add_parser("prepare-teamtrack", help="TeamTrack CSV -> MOT + manifest")
    teamtrack.add_argument("--root", type=Path, default=TEAMTRACK_ROOT)
    teamtrack.add_argument("--evalsets-dir", type=Path, default=EVALSETS_DIR)

    trackid = commands.add_parser("prepare-trackid3x3", help="TrackID3x3 MOT -> MOT + manifest")
    trackid.add_argument("--subset", choices=("indoor", "outdoor"), required=True)
    trackid.add_argument("--root", type=Path, default=TRACKID_ROOT)
    trackid.add_argument("--transcode-height", type=int)
    trackid.add_argument("--evalsets-dir", type=Path, default=EVALSETS_DIR)

    check = commands.add_parser("check", help="Verify a manifest's files and hashes")
    check.add_argument("--evalset", required=True, action="append")
    check.add_argument("--evalsets-dir", type=Path, default=EVALSETS_DIR)
    check.add_argument("--base-dir", type=Path, default=BACKEND_DIR)

    score = commands.add_parser("score", help="Score RUNS/<sequence>/tracks.json on a set")
    score.add_argument("--evalset", required=True)
    score.add_argument("--runs", type=Path, required=True)
    score.add_argument("--tracks-name", default="tracks.json")
    score.add_argument("--out", type=Path, required=True)
    score.add_argument("--drop-unlabeled-tracks", action="store_true")
    score.add_argument("--all-roles", action="store_true")
    score.add_argument("--evalsets-dir", type=Path, default=EVALSETS_DIR)
    score.add_argument("--base-dir", type=Path, default=BACKEND_DIR)

    modal_cmd = commands.add_parser("detect-modal", help="Detection once per sequence (L4)")
    modal_cmd.add_argument("--evalset", required=True, action="append")
    modal_cmd.add_argument("--out", type=Path, required=True)
    modal_cmd.add_argument("--weights", type=Path, default=TRACKING_DIR / "weights" /
                           "players-v1.pt")
    modal_cmd.add_argument("--env", default="main")
    modal_cmd.add_argument("--max-containers", type=int, default=4)
    modal_cmd.add_argument("--limit", type=int, help="First N sequences per set (smoke test)")
    modal_cmd.add_argument("--evalsets-dir", type=Path, default=EVALSETS_DIR)
    modal_cmd.add_argument("--base-dir", type=Path, default=BACKEND_DIR)

    cmp_cmd = commands.add_parser("compare", help="All tracker variants from cached detections")
    cmp_cmd.add_argument("--evalset", required=True, action="append")
    cmp_cmd.add_argument("--detections", type=Path, required=True)
    cmp_cmd.add_argument("--work", type=Path, required=True)
    cmp_cmd.add_argument("--out", type=Path, required=True)
    cmp_cmd.add_argument("--weights", type=Path, default=TRACKING_DIR / "weights" /
                         "players-v1.pt")
    cmp_cmd.add_argument("--reid-weights", type=Path, default=TRACKING_DIR / "weights" /
                         "reid" / "osnet_x0_25_msmt17.pt")
    cmp_cmd.add_argument("--variant", action="append", choices=[v.name for v in VARIANTS])
    cmp_cmd.add_argument("--jobs", type=int, default=2)
    cmp_cmd.add_argument("--limit", type=int, help="First N sequences per set (smoke test)")
    cmp_cmd.add_argument("--repo", type=Path, default=REPO_DIR, help="git repo for code state")
    cmp_cmd.add_argument("--evalsets-dir", type=Path, default=EVALSETS_DIR)
    cmp_cmd.add_argument("--base-dir", type=Path, default=BACKEND_DIR)

    args = parser.parse_args(argv)
    if args.command == "prepare-teamtrack":
        _print({"manifest": prepare_teamtrack(args.root, evalsets_dir=args.evalsets_dir)})
    elif args.command == "prepare-trackid3x3":
        _print({"manifest": prepare_trackid3x3(args.subset, args.root, args.evalsets_dir,
                                               args.transcode_height)})
    elif args.command == "check":
        problems = {}
        for name in args.evalset:
            evalset = load_tracking_evalset(name, args.evalsets_dir, args.base_dir)
            problems[name] = verify_evalset(evalset)
        _print(problems)
        if any(problems.values()):
            raise SystemExit(1)
    elif args.command == "score":
        evalset = load_tracking_evalset(args.evalset, args.evalsets_dir, args.base_dir)
        report = score_evalset(
            evalset, lambda seq: args.runs / seq.name / args.tracks_name,
            drop_unlabeled_tracks=args.drop_unlabeled_tracks,
            include_all_roles=args.all_roles,
        )
        report["code_state"] = code_state()
        _write_json(args.out, report)
        print(report["warning"])
        _print({k: report["summary"].get(k) for k in ("HOTA", "IDF1", "MOTA", "IDSW",
                                                       "idsw_per_player_minute")})
    elif args.command == "detect-modal":
        _print(detect_on_modal(args.evalset, args.out, weights=args.weights,
                               environment=args.env, max_containers=args.max_containers,
                               evalsets_dir=args.evalsets_dir, base_dir=args.base_dir,
                               sequences_limit=args.limit))
    else:
        variants = [v for v in VARIANTS if not args.variant or v.name in args.variant]
        summary = compare(args.evalset, args.detections, args.work, args.out,
                          weights=args.weights, reid_weights=args.reid_weights,
                          variants=variants, jobs=args.jobs, evalsets_dir=args.evalsets_dir,
                          base_dir=args.base_dir, repo=args.repo, sequences_limit=args.limit)
        print(format_table(summary))


if __name__ == "__main__":
    main()
