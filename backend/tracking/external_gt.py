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
    python -m tracking.external_gt excerpts --evalset ext-trackid3x3-outdoor --out DIR
    python -m tracking.external_gt window --evalset ext-teamtrack-fisheye --pan normal --out DIR
    python -m tracking.external_gt detect-local --evalset ext-teamtrack-fisheye --out DIR
    python -m tracking.external_gt detect-modal --evalset ext-teamtrack-fisheye ...  # paid GPU
    python -m tracking.external_gt compare --evalset ext-teamtrack-fisheye ...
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
and population). ``evaluate.py``'s own commands are unchanged; this module reuses its
TrackEval glue.

Derived sets (``excerpts``, ``window``)
---------------------------------------
Both write new clips with their labels and a manifest ``OUT/evalsets/<name>.yaml``, to be used
with ``--evalsets-dir OUT/evalsets``. OUT must be outside the repo: the clips are large.

- ``excerpts`` cuts short clips, spread over each long film.
- ``window`` moves a 1920x1080 window over a wider picture as somebody following the play
  would, so a fixed panorama becomes a panning camera with exact labels and a known pan. Boxes
  are cut to the window; people with less than ``MIN_INSIDE`` of their box inside are left out.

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

``compare`` tracks every sequence from cached detections (``detect-local`` or
``detect-modal``), for each tracker variant x stitching on/off, with the pipeline's defaults
otherwise, and records the code state (stage versions, source hash, ``git diff --stat``) with
the results. For each number it gives a 95% interval over the sequences, and the same for the
difference to the first variant: a difference that the sequences don't agree on is no reason to
change the default.

Long commands can be run in short steps: with ``--max-minutes M``, ``detect-local`` and
``compare`` start nothing new after M minutes and exit with code 75 if work is left. The same
command goes on from there.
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
import unittest.mock
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass, field, replace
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
# Exit code of a command that stopped because its time was up and has work left.
MORE_TO_DO = 75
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
    # Neither dataset labels referees, so the file names the one class it holds.
    (out_dir / "gt" / "labels.txt").write_text("player\n", "utf-8")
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


def _encode(
    source: Path,
    target: Path,
    size: tuple[int, int],
    picture: Callable[[int, object], np.ndarray],
    *,
    first: int = 0,
    count: int | None = None,
    crf: int = 18,
    preset: str = "veryfast",
) -> int:
    """Write ``count`` frames from index ``first`` on as H.264; returns how many.

    ``picture(n, frame)`` gives the BGR image of the n-th written frame. Presentation times are
    the source's, counted from the first written frame if that isn't the film's first.
    """
    import av

    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial.mp4")
    with av.open(str(source)) as reader:
        stream = reader.streams.video[0]
        stream.thread_type = "AUTO"
        start = None
        if first:
            # The labels count decoded frames, which come out in the order of these times.
            times = sorted(p.pts for p in reader.demux(stream) if p.pts is not None)
            start = times[first]
            reader.seek(start, stream=stream)
        with av.open(str(partial), "w") as writer:
            out = writer.add_stream("libx264", rate=stream.average_rate or stream.guessed_rate)
            out.width, out.height = size
            out.pix_fmt = "yuv420p"
            out.time_base = stream.time_base
            out.codec_context.time_base = stream.time_base
            out.options = {"crf": str(crf), "preset": preset}
            written = 0
            for frame in reader.decode(stream):
                if start is not None and frame.pts < start:
                    continue
                if written == count:
                    break
                image = np.ascontiguousarray(picture(written, frame))
                new = av.VideoFrame.from_ndarray(image, format="bgr24")
                new.pts, new.time_base = frame.pts - (start or 0), frame.time_base
                for packet in out.encode(new):
                    writer.mux(packet)
                written += 1
            for packet in out.encode():
                writer.mux(packet)
    partial.replace(target)
    decoded = probe_video(target, count_frames=True).frames
    if decoded != written:
        raise ValueError(f"{target}: wrote {written} frames but decodes {decoded}")
    return written


def transcode_video(
    source: Path, target: Path, height: int = 1080, crf: int = 18, preset: str = "veryfast"
) -> dict:
    """Downscale to ``height`` (even width, same aspect) with libx264, keeping every frame.

    Frame count and order are preserved and the source presentation timestamps are copied,
    so decoded frame index i of the copy is frame i of the source. Pixels go through BGR as
    tracking/decode.py does (10-bit HDR sources are converted without tone mapping, which is
    also what the pipeline would see from the original file).
    """
    source, target = Path(source), Path(target)
    started = time.time()
    original = probe_video(source)
    width = round(original.width * height / original.height / 2) * 2
    frames = _encode(
        source, target, (width, height),
        lambda n, frame: frame.to_ndarray(format="bgr24", width=width, height=height,
                                          interpolation="AREA"),
        crf=crf, preset=preset,
    )
    return {
        "source": _rel(source, REPO_DIR),
        "source_sha256": sha256_file(source),
        "target": _rel(target, REPO_DIR),
        "target_sha256": sha256_file(target),
        "frames": frames,
        "width": width,
        "height": height,
        "scale": height / original.height,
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
    # compare reads its scores back from JSON, where arrays are lists.
    raws = [{name: {k: np.asarray(v) if isinstance(v, list) else v for k, v in part.items()}
             for name, part in raw.items()} for raw in raws]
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
    lookup = tracks_for if callable(tracks_for) else (lambda seq: tracks_for[seq.name])
    scores = [
        score_sequence(seq.gt, lookup(seq), iou_threshold=iou_threshold,
                       drop_unlabeled_tracks=drop_unlabeled_tracks,
                       include_all_roles=include_all_roles)
        for seq in evalset.sequences
    ]
    return evalset_report(evalset, scores, quarantine=quarantine, iou_threshold=iou_threshold)


def evalset_report(
    evalset: TrackingEvalSet,
    scores: Sequence[dict],
    *,
    quarantine: frozenset[str] | None = None,
    iou_threshold: float = 0.5,
) -> dict:
    """The report over one score per sequence, in the manifest's order."""
    if quarantine is None:
        quarantine = load_quarantine(QUARANTINE_FILE)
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
        "sequences": {seq.name: {k: v for k, v in score.items() if k != "_raw"}
                      for seq, score in zip(evalset.sequences, scores, strict=True)},
    }
    report["summary"] = dict(report["combined"]["metrics"]) | {
        f"coverage.{k}": v for k, v in report["combined"]["coverage"].items()}
    return _clean(report)


# Smaller is better for these.
SPREAD_COUNTS = ("idsw_per_player_minute", "tracker_ids_per_gt_player")
SPREAD_KEYS = ("HOTA", "AssA", "IDF1", *SPREAD_COUNTS)


def _resampled(scores: Sequence[dict], weights: np.ndarray) -> dict[str, np.ndarray]:
    """SPREAD_KEYS combined over the sequences, once per row of ``weights`` (how often each
    sequence counts). A row of ones gives exactly ``combine_scores``."""

    def total(values):
        return weights @ np.asarray(list(values), float)

    hota = [score["_raw"]["HOTA"] for score in scores]
    identity = [score["_raw"]["Identity"] for score in scores]
    tp = total(h["HOTA_TP"] for h in hota)
    detections = tp + total(h["HOTA_FN"] for h in hota) + total(h["HOTA_FP"] for h in hota)
    association = total(np.multiply(h["AssA"], h["HOTA_TP"]) for h in hota) / np.maximum(1, tp)
    idtp = total(i["IDTP"] for i in identity)
    errors = total(i["IDFP"] + i["IDFN"] for i in identity)
    minutes = total(score["counts"]["player_minutes"] for score in scores)
    covered = total(score["coverage"]["gt_players_covered"] for score in scores)
    return {
        "HOTA": np.sqrt(tp / np.maximum(1, detections) * association).mean(axis=1),
        "AssA": association.mean(axis=1),
        "IDF1": idtp / np.maximum(1, idtp + errors / 2),
        "idsw_per_player_minute": total(s["_raw"]["CLEAR"]["IDSW"] for s in scores) / minutes,
        "tracker_ids_per_gt_player": total(
            s["coverage"]["tracker_ids_covering_gt"] for s in scores) / np.maximum(1, covered),
    }


def spread(scores: Sequence[dict], default: Sequence[dict], resamples: int = 2000) -> dict:
    """How much the sequences agree: 95% intervals from resampling whole sequences, for each
    value and for its difference to ``default`` on the same sequences."""
    count = len(scores)
    draws = np.random.default_rng(0).multinomial(count, np.full(count, 1 / count), resamples)
    weights = np.vstack([np.ones(count), draws])
    values, others = _resampled(scores, weights), _resampled(default, weights)
    alone, alone_default = (_resampled(x, np.eye(count)) for x in (scores, default))
    result = {}
    for key in SPREAD_KEYS:
        difference = values[key] - others[key]
        better = alone[key] < alone_default[key] if key in SPREAD_COUNTS else (
            alone[key] > alone_default[key])
        result[key] = {
            "value": values[key][0],
            "interval": np.percentile(values[key][1:], [2.5, 97.5]),
            "difference": difference[0],
            "difference_interval": np.percentile(difference[1:], [2.5, 97.5]),
            "better_in_sequences": int(better.sum()),
            "sequences": count,
        }
    return _clean(result)


# --------------------------------------------------------------------------- code state


def _git(repo: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(["git", "--no-optional-locks", *args], cwd=repo,
                                capture_output=True, text=True, timeout=60, check=False)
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
    known_pan: bool = False  # the window's own pan in place of the measured one


VARIANTS = (
    Variant("ocsort", {}, "pipeline default (TrackerConfig())"),
    Variant("ocsort-pan", {"pan_correction": True}),
    Variant("ocsort-knownpan", {"pan_correction": True}, "only for sets made by `window`: what "
            "a perfect measurement of the pan would give", known_pan=True),
    Variant("botsort-reid", {"kind": "botsort"}),
    Variant("botsort-noreid", {"kind": "botsort", "appearance": False}),
    Variant("deepocsort-reid", {"kind": "deepocsort"}),
    Variant("strongsort-reid", {"kind": "strongsort"}),
    Variant("hybridsort-reid", {"kind": "hybridsort"}),
    Variant("hybridsort-noreid", {"kind": "hybridsort", "appearance": False}),
    Variant("boosttrack-reid", {"kind": "boosttrack"}),
    Variant("boosttrack-noreid", {"kind": "boosttrack", "appearance": False}),
)
STITCH_GAPS = (0.0, 1.0)
VIEWS = (("standard", False), ("labeled_only", True))
DETECTION_FILES = ("detections.jsonl", "video.json")


def detections_dir_for(root: Path, evalset: str, sequence: str) -> Path:
    return Path(root) / evalset / sequence


def _check_cached_detections(directory: Path) -> dict:
    """Return the detection run's provenance; refuse detector settings unlike our defaults."""
    from tracking.config import DetectorConfig

    for name in (*DETECTION_FILES, "run.json"):
        if not (directory / name).is_file():
            raise FileNotFoundError(f"{directory / name} missing; run detect-local first")
    provenance = json.loads((directory / "run.json").read_text("utf-8"))["provenance"]
    detector = provenance["detector"]
    local = DetectorConfig().model_dump()
    differs = sorted(k for k in local if k != "device" and detector.get(k) != local[k])
    if differs:
        raise ValueError(f"{directory}: cached detections used non-default detector "
                         f"settings {differs}; detect again")
    return {
        "directory": str(directory),
        "detections_sha256": sha256_file(directory / "detections.jsonl"),
        "detect_version": provenance.get("detect_version"),
        "detector": detector,
        "detector_runtime": provenance.get("detector_runtime"),
        "video_sha256": provenance.get("video_sha256"),
        "weights_sha256": provenance.get("weights_sha256"),
    }


def _finished(job: dict) -> dict | None:
    """What an earlier run of exactly this job saved."""
    path = Path(job["work"]) / "scores.json"
    if not path.is_file():
        return None
    record = json.loads(path.read_text("utf-8"))
    return record if record["job"] == job else None


def _write_known_pan(video, detections, output, header, *configs) -> dict:
    """Replaces the pipeline's measurement of the camera by what ``make_windows`` did."""
    record = json.loads((Path(video).parent / "conversion.json").read_text("utf-8"))
    left, frames = record["window_left"], []
    for line in Path(detections).read_text("utf-8").splitlines():
        n = json.loads(line)["frame_index"]
        shift = float(left[max(n - 1, 0)] - left[n])
        frames.append({
            "frame_index": n, "timestamp_s": n / record["video_fps"], "inliers": 0,
            "H": [[1, 0, shift], [0, 1, 0], [0, 0, 1]], "ok": n > 0, "reset": n == 0,
        })
    _write_json(output, {"motion_version": "known", "video": header["video"],
                         "provenance": header["provenance"], "frames": frames})
    return {}


def _run_variant(job: dict) -> None:
    """Worker: track one sequence with one tracker, stitching off and on, and score it.

    Detection is replaced by a copy of the cached detections; the pipeline's own frame-count
    and timestamp checks then confirm they belong to this video.
    """
    from tracking import pipeline
    from tracking.config import DetectorConfig, PostprocessConfig, TrackerConfig

    work = Path(job["work"])
    work.mkdir(parents=True, exist_ok=True)
    cached = Path(job["detections"])

    def copy_detections(video, weights, output, detector_config, decode_config):
        for name in DETECTION_FILES:
            shutil.copyfile(cached / name, Path(output) / name)

    replaced = {"_detect": copy_detections}
    if job["known_pan"]:
        replaced["compute_camera_motion"] = _write_known_pan
    outputs = {}
    with unittest.mock.patch.multiple(pipeline, **replaced):
        for gap in job["stitch_gaps"]:
            pipeline.run_pipeline(
                Path(job["video"]), Path(job["weights"]), work,
                DetectorConfig(device=job["device"]), TrackerConfig(**job["tracker"]),
                postprocess_config=PostprocessConfig(stitch_max_gap_s=gap),
                reid_weights=Path(job["reid"]), preview=False,
            )
            tracks = work / f"tracks-stitch{gap:g}.json"
            shutil.copyfile(work / "tracks.json", tracks)
            stats = json.loads((work / "track_stats.json").read_text("utf-8"))
            seconds = stats["tracking_seconds"]
            if job["tracker"].get("pan_correction"):
                motion = json.loads((work / "motion_stats.json").read_text("utf-8"))
                seconds += motion["motion_seconds"]
            outputs[f"{gap:g}"] = {
                "frames": stats["frames"],
                "tracking_seconds": seconds,
                "scores": {view: score_sequence(job["gt"], tracks, drop_unlabeled_tracks=drop)
                           for view, drop in VIEWS},
            }
    _write_json(work / "scores.json", {"job": job, "outputs": outputs})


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
    device: str = "cpu",
    jobs: int = 1,
    max_minutes: float | None = None,
    evalsets_dir: Path = EVALSETS_DIR,
    base_dir: Path = BACKEND_DIR,
    repo: Path = REPO_DIR,
    sequences_limit: int | None = None,
) -> dict | None:
    """Every variant x stitching on every sequence, from cached detections.

    ``device`` is where the appearance model runs. Finished jobs are kept in ``work_root``, and
    done again only if the code, the detections, the labels or the settings changed. Returns
    None if ``max_minutes`` were up before all were done.
    """
    state = code_state(repo)
    evalsets = []
    for name in evalset_names:
        evalset = load_tracking_evalset(name, evalsets_dir, base_dir)
        evalset = replace(evalset, sequences=evalset.sequences[:sequences_limit])
        problems = verify_evalset(evalset)
        if problems:
            raise ValueError(f"{name}: " + "; ".join(problems))
        evalsets.append(evalset)
    provenance, todo = {}, {}
    for evalset in evalsets:
        for seq in evalset.sequences:
            cached = detections_dir_for(detections_root, evalset.name, seq.name)
            found = _check_cached_detections(cached)
            provenance[f"{evalset.name}/{seq.name}"] = found
            for variant in variants:
                todo[evalset.name, seq.name, variant.name] = {
                    "video": str(seq.video), "gt": str(seq.gt), "detections": str(cached),
                    "work": str(Path(work_root) / evalset.name / seq.name / variant.name),
                    "weights": str(weights), "reid": str(reid_weights), "device": device,
                    "tracker": variant.tracker, "known_pan": variant.known_pan,
                    "stitch_gaps": list(stitch_gaps),
                    "detections_sha256": found["detections_sha256"],
                    "gt_sha256": sha256_file(seq.gt), "source": state["source"]["sha256"],
                }
    started = time.time()
    left = [job for job in todo.values() if _finished(job) is None]
    done = len(todo) - len(left)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        running = set()
        while running or left:
            if left and max_minutes and time.time() - started > 60 * max_minutes:
                left = []
            while left and len(running) < jobs:
                running.add(pool.submit(_run_variant, left.pop(0)))
            finished, running = wait(running, return_when=FIRST_COMPLETED)
            for future in finished:
                future.result()
                done += 1
                print(f"[{done}/{len(todo)}] {time.time() - started:.0f}s", flush=True)
    if done < len(todo):
        return None
    table = {}
    for evalset in evalsets:
        table[evalset.name] = {}
        default = {}
        for variant in variants:
            records = [_finished(todo[evalset.name, seq.name, variant.name])
                       for seq in evalset.sequences]
            for gap in stitch_gaps:
                outputs = [record["outputs"][f"{gap:g}"] for record in records]
                entry = {"frames": sum(o["frames"] for o in outputs),
                         "tracking_seconds": sum(o["tracking_seconds"] for o in outputs)}
                for view, _ in VIEWS:
                    scores = [output["scores"][view] for output in outputs]
                    report = evalset_report(evalset, scores)
                    _write_json(Path(out_dir) / "reports" / evalset.name / view /
                                f"{variant.name}-stitch{gap:g}.json", report)
                    default.setdefault(view, scores)
                    entry[view] = report["combined"] | {
                        "spread": spread(scores, default[view])}
                table[evalset.name][f"{variant.name}/stitch{gap:g}"] = entry
        # Cross-check: the OC-SORT tracks Modal wrote during detection, scored as-is.
        modal_tracks = {s.name: detections_dir_for(detections_root, evalset.name, s.name)
                        / "tracks.json" for s in evalset.sequences}
        if all(path.is_file() for path in modal_tracks.values()):
            report = score_evalset(evalset, modal_tracks)
            table[evalset.name]["modal-ocsort/stitch0"] = {"standard": report["combined"]}
    summary = {
        "kind": "external_tracker_comparison",
        "created_utc": _utc_now(),
        "warning": OTHER_DOMAIN_WARNING,
        "command": " ".join(sys.argv),
        "code_state": state,
        "code_changed_during_run": source_hash()["sha256"] != state["source"]["sha256"],
        "variants": [v.__dict__ for v in variants],
        "stitch_gaps_s": list(stitch_gaps),
        "reid_device": device,
        "detections": provenance,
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


# --------------------------------------------------------------------------- local detection


class _Detected(Exception):
    """Carries the provenance out of the pipeline once its detection stage is done."""


def detect_on_laptop(
    evalset_names: Sequence[str],
    out_root: Path,
    *,
    weights: Path,
    device: str = "0",
    max_minutes: float | None = None,
    evalsets_dir: Path = EVALSETS_DIR,
    base_dir: Path = BACKEND_DIR,
    sequences_limit: int | None = None,
) -> dict:
    """The pipeline's detection stage on this machine, one sequence after the other.

    Writes ``detections.jsonl``, ``video.json`` and ``run.json`` to ``out_root/<set>/<seq>``,
    which is what ``compare`` reads. Sequences that are already there are skipped. It stops
    before tracking, so the graphics card is held no longer than needed.
    """
    from tracking import pipeline
    from tracking.config import DetectorConfig

    def stop(video, output, tracker, shots, decode, detector, header, *args, **kwargs):
        raise _Detected(header["provenance"])

    started = time.time()
    summary = {"done": {}, "left": []}
    for name in evalset_names:
        evalset = load_tracking_evalset(name, evalsets_dir, base_dir)
        problems = verify_evalset(evalset)
        if problems:
            raise ValueError(f"{name}: " + "; ".join(problems))
        for seq in evalset.sequences[:sequences_limit]:
            if max_minutes and time.time() - started > 60 * max_minutes:
                summary["left"].append(f"{name}/{seq.name}")
                continue
            target = detections_dir_for(out_root, name, seq.name)
            try:
                with unittest.mock.patch.object(pipeline, "_track", stop):
                    pipeline.run_pipeline(seq.video, weights, target,
                                          DetectorConfig(device=device), preview=False)
            except _Detected as detected:
                info = json.loads((target / "video.json").read_text("utf-8"))
                _write_json(target / "run.json", {
                    "frames": info["frame_count"], "detections": info["detection_count"],
                    "detection_seconds": info["detection_seconds"],
                    "provenance": detected.args[0],
                })
                summary["done"][f"{name}/{seq.name}"] = info["detection_seconds"]
    return summary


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
        "The group is held out in quarantine.yaml: never train on it."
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
        "The groups are held out in quarantine.yaml: never train on them."
    )
    target = Path(evalsets_dir) / f"{name}.yaml"
    target.write_text(_manifest_text(header, payload), encoding="utf-8")
    return target


# --------------------------------------------------------------------------- derived sets

WINDOW = (1920, 1080)
# A person counts as visible with at least this share of the box inside the window. A detector
# finds a half-hidden person at the edge of the picture; less than that is a matter of luck.
MIN_INSIDE = 0.5


@dataclass(frozen=True)
class Operator:
    """Somebody who turns the camera after the play. Pixels of the panorama and seconds."""

    delay: float  # until they react
    dead_zone: float  # the play may be this far from the middle before they start to turn
    max_speed: float
    max_accel: float


# "normal" is close to the auto-tracking camera that filmed our own game g001 (measured with
# tracking/motion.py: still half of the time, 310 px/s at the 95th percentile, 530 at most).
# "fast" waits longer and then hurries: about twice as quick. "still" never turns: the control.
PANS = {
    "still": None,
    "normal": Operator(delay=0.3, dead_zone=250, max_speed=500, max_accel=600),
    "fast": Operator(delay=0.5, dead_zone=400, max_speed=1500, max_accel=3000),
}


def follow_play(centres: np.ndarray, fps: float, width: int, operator: Operator | None):
    """Left edge of the window in every frame, in whole pixels.

    ``centres`` is the middle of the play, the mean x of the labeled players, per frame.
    """
    half = WINDOW[0] / 2
    size = round(fps / 2) | 1
    smooth = np.convolve(np.pad(centres, size // 2, mode="edge"), np.ones(size) / size, "valid")
    smooth = np.clip(smooth, half, width - half)
    if operator is None:
        return np.full(len(smooth), round(np.median(smooth) - half))
    late = round(operator.delay * fps)
    seen = np.concatenate([np.full(late, smooth[0]), smooth])[:len(smooth)]
    position, speed, turning = seen[0], 0.0, False
    path = []
    for target in seen:
        error = target - position
        # Once turning, they go on until the play is back in the middle.
        turning = abs(error) > (operator.dead_zone / 10 if turning else operator.dead_zone)
        # Slow enough to stop in time.
        wanted = min(operator.max_speed, math.sqrt(operator.max_accel * abs(error)))
        wanted = math.copysign(wanted, error) if turning else 0.0
        step = operator.max_accel / fps
        speed += min(max(wanted - speed, -step), step)
        position = min(max(position + speed / fps, half), width - half)
        path.append(round(position - half))
    return np.array(path)


def window_labels(rows: np.ndarray, left: np.ndarray) -> tuple[list[tuple], int]:
    """MOT rows seen through the window, cut to it, and how many boxes were left out."""
    x1 = rows[:, 2] - left[rows[:, 0].astype(int) - 1]
    visible = np.clip(x1 + rows[:, 4], 0, WINDOW[0]) - np.clip(x1, 0, WINDOW[0])
    keep = visible >= MIN_INSIDE * rows[:, 4]
    result = [
        (int(row[0]), int(row[1]), max(x, 0.0), row[3], w, row[5], 1, MOT_PLAYER_CLASS, 1)
        for row, x, w in zip(rows[keep], x1[keep], visible[keep])
    ]
    return result, int((~keep).sum())


def _write_derived(evalset: TrackingEvalSet, name: str, out: Path, sequences, description) -> Path:
    manifest = Path(out) / "evalsets" / f"{name}.yaml"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(_manifest_text(
        f"Derived from {evalset.name} by tracking/external_gt.py. Scratch: don't commit.",
        {"name": name, "kind": "tracking", "labels_status": LABELS_EXTERNAL,
         "labels_source": evalset.labels_source, "source": evalset.source,
         "description": description, "domain": evalset.domain,
         "groups": list(evalset.groups), "sequences": sequences},
    ), encoding="utf-8")
    return manifest


def _derived_sequence(seq: TrackingSequence, name: str, folder: Path, rows, info: dict) -> dict:
    video = folder / "video.mp4"
    record = write_external_gt(
        rows, folder, sequence=name, source=seq.name, input_path=seq.gt, info=info, video=video,
        video_info=probe_video(video, count_frames=True),
    )
    return {"name": name, "group": seq.group, "video": str(video.resolve()),
            "video_sha256": record["video_sha256"], "gt": str((folder / "gt/gt.txt").resolve()),
            "gt_sha256": record["gt_sha256"]}


def make_windows(
    evalset_name: str, out: Path, pan: str, evalsets_dir: Path = EVALSETS_DIR,
    base_dir: Path = BACKEND_DIR, sequences_limit: int | None = None,
) -> Path:
    """The set filmed through a window that follows the play; returns the new manifest."""
    evalset = load_tracking_evalset(evalset_name, evalsets_dir, base_dir)
    name, sequences = f"{evalset.name}-{pan}", []
    for seq in evalset.sequences[:sequences_limit]:
        folder = Path(out) / name / seq.name
        rows = np.loadtxt(seq.gt, delimiter=",", ndmin=2)
        info = probe_video(seq.video, count_frames=True)
        middle = rows[:, 2] + rows[:, 4] / 2
        frames = np.arange(1, info.frames + 1)
        labeled = np.unique(rows[:, 0])
        centres = np.interp(frames, labeled, [middle[rows[:, 0] == f].mean() for f in labeled])
        left = follow_play(centres, info.fps, info.width, PANS[pan])
        _encode(seq.video, folder / "video.mp4", WINDOW, lambda n, frame, left=left:
                frame.to_ndarray(format="bgr24")[:, left[n]:left[n] + WINDOW[0]])
        kept, dropped = window_labels(rows, left)
        speed = np.abs(np.diff(left[::round(info.fps / 5)])) * 5
        sequences.append(_derived_sequence(seq, seq.name, folder, kept, {
            "window_left": left, "boxes_outside": dropped,
            "speed_px_per_s": {str(q): float(np.percentile(speed, q)) for q in (50, 90, 95, 100)},
        }))
    return _write_derived(evalset, name, out, sequences,
                          f"A {WINDOW[0]}x{WINDOW[1]} window over {evalset.name}, pan: {pan}.")


def make_excerpts(
    evalset_name: str, out: Path, clips: int = 5, seconds: float = 30,
    evalsets_dir: Path = EVALSETS_DIR, base_dir: Path = BACKEND_DIR,
    sequences_limit: int | None = None,
) -> Path:
    """``clips`` short clips spread evenly over each film; returns the new manifest."""
    evalset = load_tracking_evalset(evalset_name, evalsets_dir, base_dir)
    name, sequences = f"{evalset.name}-excerpts", []
    for seq in evalset.sequences[:sequences_limit]:
        rows = np.loadtxt(seq.gt, delimiter=",", ndmin=2)
        info = probe_video(seq.video)
        count, last = round(seconds * info.fps), int(rows[:, 0].max())
        for number in range(clips):
            first = round((last - count) * (number + 0.5) / clips)
            folder = Path(out) / name / f"{seq.name}-{number}"
            _encode(seq.video, folder / "video.mp4", (info.width, info.height),
                    lambda n, frame: frame.to_ndarray(format="bgr24"), first=first, count=count)
            inside = rows[(rows[:, 0] > first) & (rows[:, 0] <= first + count)]
            sequences.append(_derived_sequence(
                seq, f"{seq.name}-{number}", folder,
                [(int(r[0]) - first, int(r[1]), *r[2:6], 1, MOT_PLAYER_CLASS, 1) for r in inside],
                {"first_frame": first},
            ))
    return _write_derived(evalset, name, out, sequences,
                          f"{clips} clips of {seconds:g} s from each film of {evalset.name}.")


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

    for name, text in (("excerpts", "Short clips spread over each film of a set"),
                       ("window", "A moving 1920x1080 window over a wider set")):
        derived = commands.add_parser(name, help=text)
        derived.add_argument("--evalset", required=True)
        derived.add_argument("--out", type=Path, required=True, help="Outside the repo")
        derived.add_argument("--limit", type=int, help="First N sequences (smoke test)")
        derived.add_argument("--evalsets-dir", type=Path, default=EVALSETS_DIR)
        derived.add_argument("--base-dir", type=Path, default=BACKEND_DIR)
        if name == "window":
            derived.add_argument("--pan", choices=PANS, required=True)
        else:
            derived.add_argument("--clips", type=int, default=5, help="Per film")
            derived.add_argument("--seconds", type=float, default=30)

    local = commands.add_parser("detect-local", help="Detection once per sequence, on this GPU")
    local.add_argument("--evalset", required=True, action="append")
    local.add_argument("--out", type=Path, required=True)
    local.add_argument("--weights", type=Path, default=TRACKING_DIR / "weights" /
                       "players-v1.pt")
    local.add_argument("--device", default="0")
    local.add_argument("--max-minutes", type=float, help=f"Exit code {MORE_TO_DO} if work is left")
    local.add_argument("--limit", type=int, help="First N sequences per set (smoke test)")
    local.add_argument("--evalsets-dir", type=Path, default=EVALSETS_DIR)
    local.add_argument("--base-dir", type=Path, default=BACKEND_DIR)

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

    cmp_cmd = commands.add_parser("compare", help="Rank trackers from cached detections")
    cmp_cmd.add_argument("--evalset", required=True, action="append")
    cmp_cmd.add_argument("--detections", type=Path, required=True)
    cmp_cmd.add_argument("--work", type=Path, required=True)
    cmp_cmd.add_argument("--out", type=Path, required=True)
    cmp_cmd.add_argument("--weights", type=Path, default=TRACKING_DIR / "weights" /
                         "players-v1.pt")
    cmp_cmd.add_argument("--reid-weights", type=Path, default=TRACKING_DIR / "weights" /
                         "reid" / "osnet_x0_25_msmt17.pt")
    cmp_cmd.add_argument("--variant", action="append", required=True,
                         choices=[v.name for v in VARIANTS],
                         help="Repeat for more; differences are to the first in the list")
    cmp_cmd.add_argument("--device", default="cpu", help="For the appearance model")
    cmp_cmd.add_argument("--jobs", type=int, default=1, help="1 to 3 GB of memory each")
    cmp_cmd.add_argument("--max-minutes", type=float,
                         help=f"Exit code {MORE_TO_DO} if work is left")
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
    elif args.command == "window":
        _print({"manifest": make_windows(args.evalset, args.out, args.pan, args.evalsets_dir,
                                         args.base_dir, args.limit)})
    elif args.command == "excerpts":
        _print({"manifest": make_excerpts(args.evalset, args.out, args.clips, args.seconds,
                                          args.evalsets_dir, args.base_dir, args.limit)})
    elif args.command == "detect-local":
        summary = detect_on_laptop(args.evalset, args.out, weights=args.weights,
                                   device=args.device, max_minutes=args.max_minutes,
                                   evalsets_dir=args.evalsets_dir, base_dir=args.base_dir,
                                   sequences_limit=args.limit)
        _print(summary)
        if summary["left"]:
            raise SystemExit(MORE_TO_DO)
    elif args.command == "detect-modal":
        _print(detect_on_modal(args.evalset, args.out, weights=args.weights,
                               environment=args.env, max_containers=args.max_containers,
                               evalsets_dir=args.evalsets_dir, base_dir=args.base_dir,
                               sequences_limit=args.limit))
    else:
        variants = [v for v in VARIANTS if v.name in args.variant]
        summary = compare(args.evalset, args.detections, args.work, args.out,
                          weights=args.weights, reid_weights=args.reid_weights,
                          variants=variants, device=args.device, jobs=args.jobs,
                          max_minutes=args.max_minutes, evalsets_dir=args.evalsets_dir,
                          base_dir=args.base_dir, repo=args.repo, sequences_limit=args.limit)
        if summary is None:
            raise SystemExit(MORE_TO_DO)
        print(format_table(summary))


if __name__ == "__main__":
    main()
