"""Evaluation harness: detector and tracker accuracy on our own, quarantined footage.

The eval set is **our own footage**, never a public dataset's val split. Public sets are
broadcast-angle; scoring against them measures how well we do on someone else's camera. A
model can gain 6 points of mAP on a Roboflow val split and lose accuracy on real uploads, and
only this file would catch it. Public or uncorrected sets run only with ``--diagnostic``, and
the report then says so in ``diagnostic`` / ``diagnostic_reasons`` / ``warning``.
``tracking/gates.py`` turns the reports into the eight accuracy gates.

Commands (run from ``backend/``)::

    python -m tracking.evaluate detect --evalset NAME --weights PATH --out FILE \\
        [--threshold product | --threshold-from FILE] [--baseline FILE]
    python -m tracking.evaluate pick-threshold --dataset DIR --weights PATH --out FILE
    python -m tracking.evaluate track --gt gt.txt --tracks tracks.json --out FILE [--baseline FILE]

evalsets/ (README)
==================
``tracking/evalsets/`` holds small, durable text files. Images and labels live elsewhere.

- ``quarantine.yaml``: groups that must never enter any training set. A group is added
  **before** it is labeled. The dataset builder refuses these groups, and this module only
  scores non-diagnostic reports on them.
- ``<name>.yaml``: one manifest per detection eval set. ``detect --evalset <name>`` takes
  the name, not a path, so a public val split cannot be passed by accident.

  =================  =============================================================
  ``name``           must equal the file stem
  ``groups``         group ids the set covers; every image stem must belong to one
  ``images``         directory of ``{group_id}_{frame_index:07d}.jpg`` images
  ``labels``         directory of YOLO txt labels with the same stems (one per image)
  ``labels_status``  ``prelabel`` (uncorrected model output) or ``corrected``
  ``classes``        canonical class names to score (default ``[player, referee]``)
  ``frame_names``    ``strict`` (default, 7-digit frame index) or ``loose`` (public data)
  =================  =============================================================

  Relative paths resolve against ``backend/``, and ``~`` is the user's home folder. The labels
  may hold classes that the set doesn't score, for example the ball. A report is non-diagnostic
  only when every group is quarantined, ``labels_status`` is ``corrected``, the ``import.json``
  beside the labels still fits them (``labeling.corrected_import``), and the batch's
  ``batch.json`` shows that the pictures come from the group's own part of the film.

Labeling workflow, step by step
-------------------------------
Conventions (group ids, file names, class ids, MOT columns) are in ``tracking/labeling.py``.

0. **Choose groups.** A group is a game, or a game segment while there is only one game. Add
   every eval group to ``quarantine.yaml`` first.
1. **Sample.** Choose frames >= 4 s apart, pre-label them with the current weights, and
   package them for annotation::

       python -m tracking.labeling sample --video FILM --group g005 --start-s 4676 --out BATCH

   This writes ``images/``, ``labels/`` (pre-labels), ``data.yaml``, ``batch.json``,
   ``cvat_images.zip``, ``cvat_yolo11_annotations.zip`` and ``yolo_dataset.zip``.
2. **Open the batch** on the local page. Nothing leaves the computer: the film shows minors. ::

       python -m tracking.review.frames --batch BATCH

3. **Correct.** Box everyone who plays or referees this game, and nobody else:

   - ``player``: in uniform, with a foot inside the lines. Also just outside them when taking
     part: throwing the ball in, running or falling out of play.
   - ``referee``: striped shirt, working this game. Anywhere in the picture, also outside the
     lines.
   - No box: coaches, even when they stand on the court; the bench, waiting substitutes,
     spectators, photographers, the scorer's table, everyone on another court.
   - A box covers everything you see of the body: hair to soles, arms and legs. Not the ball, a
     shadow or a reflection. Of a partly hidden person, box only the part you see. If you see
     neither head nor torso: no box.
   - ``basketball``: only in g001 and g005. A tight box around every ball on this court, if about
     half of it or more can be seen.
   - Still unsure after zooming in once: no box.
4. **Confirm** every frame, also those without a mistake. Once all are, the page writes
   ``BATCH/corrected/`` with the labels and ``import.json``.
5. **Or use CVAT** on your own computer instead of steps 2 to 4. Create a task with the labels
   ``player`` and ``referee`` (exact names), upload ``cvat_images.zip``, then Actions -> Upload
   annotations -> "YOLO 1.1" with ``cvat_yolo11_annotations.zip``. Correct, choose Actions ->
   Export task dataset -> "YOLO 1.1", and convert the export::

       python -m tracking.labeling import-cvat --format yolo --zip export.zip --group g005 \\
           --batch BATCH --out BATCH/corrected

   Class ids are remapped by name. An unknown label name is an error, and so is an export in
   which nothing was corrected.
6. **Activate.** In ``evalsets/<name>.yaml``, point ``labels:`` at ``.../corrected/labels``
   and set ``labels_status: corrected``.
7. **Evaluate**::

       python -m tracking.evaluate detect --evalset g001-b --threshold product \\
           --weights tracking/weights/players-v1.pt --out tracking/runs/eval-g001-b/v1.json

   For a candidate, add ``--baseline`` with the incumbent's report. ``baseline.deltas``
   gives per-metric changes, e.g. ``player.op.recall.small``.

Tracking ground truth uses the same loop on a short clip:

a. Seed from tracker output::

       python -m tracking.labeling export-tracks --group g005 --tracks RUN/tracks.json \\
           --video CLIP --out SEED

b. Open it on the local page::

       python -m tracking.review.tracks --video CLIP --seed SEED

c. Correct the seed:

   - Fix boxes and fill gaps.
   - In the clip a box covers the whole player, also the part somebody hides. Mark a player "not
     visible" only while neither head nor torso can be seen.
   - **Split** a track where its identity jumps to another player.
   - **Merge** tracks that are the same player.
   - Keep referees, with the label ``referee``. Delete everyone else.

   One GT id per person for the whole clip.
d. Confirm every stretch. The page then writes ``SEED/corrected/gt.txt`` and ``import.json``.
   In CVAT instead: a task from **the same video file** with the labels ``player`` and
   ``referee``, frame step 1 and start frame 0; upload ``cvat_mot11.zip`` as "MOT 1.1", correct,
   export as "MOT 1.1", then::

       python -m tracking.labeling import-cvat --format mot --zip export.zip --group g005 \\
           --seed SEED --out SEED/corrected/gt.txt

e. Evaluate any run of the same clip::

       python -m tracking.evaluate track --gt SEED/corrected/gt.txt --tracks RUN/tracks.json \\
           --out tracking/runs/eval-track/RUN.json

   Evaluating against an uncorrected seed is flagged diagnostic automatically: ``seed.json``
   sits next to it with the same hash.

Metric definitions
------------------
**Detection.**

- The model runs at ``--min-conf`` 0.001 with at most 100 detections per image and class.
  YOLO26's NMS-free head is used, as in ``detect.py``; ``--nms`` selects the other head.
- ``ap50`` and ``ap50_95`` are per-class COCO AP (101-point interpolation) from
  ``pycocotools.COCOeval``, over all box sizes.
- The threshold sweep and size buckets use COCO's matching at IoU 0.5: predictions in
  descending confidence each take the highest-IoU unmatched GT box with IoU >= 0.5. Because
  a match depends only on higher-confidence predictions, P/R/F1 at any threshold are exact.
- **Chosen threshold** (``chosen``, what gates 1 to 3 read): the one the product would run with.
  It never comes from the set it is scored on. ``--threshold product`` takes
  ``TrackerConfig().track_threshold`` and refuses any image size but the product's,
  ``DetectorConfig().imgsz``; ``--threshold-from`` takes the report of
  ``pick-threshold``, which applies the operating-point rule below to the ``val/`` part of one of
  our own training sets, for the same weights and image size.
- **Far side** (``recall_far``): recall on the smallest third of the set's own player boxes.
  Heights are scaled to a 1080-px-tall frame, and the cut is the height of the ceil(n/3)-th
  smallest box. Every box as tall as the cut belongs to it, so with ties it is more than a third,
  and with one to three boxes at least one. Matching runs over all players first.
- The sweep and its operating point below are for information: they are tuned on the scored set.
- **Operating point:** maximize F1 over the swept thresholds subject to recall >= the
  class's floor (player 0.90, matching the Phase 0.2 "~90% of players found" bar; referee
  has no floor). Ties go to the higher threshold. If no threshold reaches the floor, the
  point maximizes F1 unconstrained and reports ``recall_floor_met: false``.
- **Size buckets** use GT box height normalized to a 1080-px-tall frame (``h * 1080 / H``).
  Defaults: small < 100, medium 100-150, large >= 150 (``--size-edges``). On the g001
  camera, tracked players are about 80-210 px tall. Far-baseline players are 80-100 px,
  and near-side players reach 160-210 px.
  - At imgsz 1280 a 100 px player is 67 model pixels; at imgsz 640 it is 33. "small" is
    therefore where a lower imgsz fails first.
  - A matched prediction counts in its GT's bucket; an unmatched one counts in the bucket of
    its own height.

**Tracking.**

- HOTA (+ DetA/AssA/LocA, averaged over alpha 0.05..0.95), CLEAR (MOTA, MOTP, IDSW, Frag,
  MT/PT/ML) and Identity (IDF1/IDP/IDR) come from TrackEval's own metric classes, at IoU
  similarity with threshold 0.5. These are the standard definitions.
- Scored frames are the frames tracks.json processed that fall inside the GT range
  (``--gt-step`` for sparse GT). GT is assumed dense over its range: a missing frame means
  no players. With tracker stride 2, only the processed frames are scored. The product knows
  strides 1 and 2, so a run that skips two labeled frames in a row is diagnostic.
- ``Frag`` follows TrackEval's CLEAR definition: each time a GT id becomes matched again after
  a timestep in which it was not matched, where "not matched" includes the GT id being absent.
  Gaps inside a GT trajectory therefore count. Corrected GT should keep one continuous id per
  visible player. A seed exported from tracker output inherits the tracker's own gaps, so the
  plumbing self-check shows Frag > 0 even at HOTA = 1.
- GT rows with conf 0 are ignored, and only MOT class 1 (player) is scored.
- Tracks that carry a ``role`` count only when ``role == "player"``, unless ``--all-roles``.
- ``idsw_per_player_minute = IDSW / (GT boxes * frame duration / 60)``. The frame duration
  is the median timestamp step of the scored frames, so it accounts for stride.
- The labeled range is the ``frame_range`` in ``import.json`` if a person corrected the ground
  truth, so frames in which they saw nobody count too. Otherwise it is the first to the last row.
- **Referees shown as players** (``referees``): in every scored frame, all labeled people are
  matched one-to-one with all tracker boxes of any role (IoU >= 0.5, best total IoU). The rate is
  the share of labeled referee boxes matched to a box that is shown as a player: role ``player``,
  or no role (older files). Boxes the tracker filled in itself (``observed: false``) count,
  because the website draws them. A referee nobody tracked counts in the total only.
- **Screens** (``screens``): see ``find_screens`` and ``score_screens``. Every track counts,
  whatever its role: a lost role is not a lost identity.

Spread in the clip (``interval``)
---------------------------------
``interval`` shows how unevenly a number is spread over this film. It is too narrow as a margin
of error. It holds the middle 95% of 2,000 resamples with a fixed seed: whole pictures for
detection, 5 s blocks for tracking (from the first scored frame; the rest at the end is a block of
its own). A resample adds up the counts of the units it drew. For IDF1 the matching of
identities, and for HOTA the matching and every true positive's association score, stay as they
are in the whole clip. So all units taken once give exactly the reported number.

How often it holds the true value was simulated, not measured on film, with 200 generated clips
for each kind of game. A 95% margin of error would hold it in 95% of them. This held it in:

- HOTA 14 to 31%, IDF1 52 to 79%, referees shown as players 15 to 56%, screens 75 to 92%,
  ID switches 73 to 88%
- detection 91 to 96% on unrelated pictures, 39 to 91% on neighboring ones that look alike

It also knows nothing of another game, gym, camera or team, or of mistakes in the labels.
Resamples without anything to divide by are left out, and it is null if fewer than two units hold
anything to count. At a rate of exactly 0 or 1 it has no width: nothing went the other way in this
sample, which doesn't mean that nothing can.

Report schema (JSON, ``report_version`` "1")
--------------------------------------------
Common keys:

- ``report_version``, ``kind`` (``detection`` | ``tracking``), ``created_utc``. Tracking reports
  have version "2": in "1", only tracks shown as players counted for the screens.
- ``diagnostic`` (bool), ``diagnostic_reasons`` (list[str]), ``warning`` (str | null).
- ``summary``: flat ``{metric_key: number | null}``, the keys baselines are compared on.
- ``baseline`` (when ``--baseline``):
  ``{path, weights_sha256, comparable, reasons, deltas: {key: {baseline, current, delta}}}``.
  ``weights_sha256`` is the model behind the baseline report.
  ``comparable`` is false when the eval data or the diagnostic status differ.
- ``product_differences`` (list[str]): settings that differ from the product's defaults. A
  candidate may differ on purpose, so this is a note and no reason to refuse.

Detection keys:

- ``evalset``: ``name, manifest, manifest_sha256, groups, labels_status, images, labels,
  images_sha256, labels_sha256``.
- ``model``: ``weights, weights_sha256, names, imgsz, device, nms, min_conf, max_det,
  class_map, gt_class_merge``.
- ``config``: ``iou_threshold, thresholds, report_thresholds, size_buckets, recall_floors,
  operating_point_rule``.
- ``counts``: ``images, gt_boxes{cls}, predictions{cls}``.
- ``labels_import``: the ``import.json`` of the labels, or null.
- ``chosen``: null without a chosen threshold, else ``threshold, origin`` (``product`` |
  ``pick-threshold``, then with ``report, report_sha256``), ``far_cut_px``, ``recall``,
  ``recall_far``, ``precision`` (each ``{value, interval, count, of}``) and ``images``: per
  picture ``gt, shown, tp, far_gt, far_tp`` and the shown player ``boxes``
  ``[x1, y1, x2, y2, confidence]``, from which gates.py counts again.
- ``classes.<cls>``:
  - ``gt_boxes, predictions, ap50, ap50_95``.
  - ``sweep``: ``[{threshold, tp, fp, fn, precision, recall, f1}]``.
  - ``operating_point``: a sweep row + ``recall_floor, recall_floor_met, by_size``.
  - ``at_thresholds{"0.25": row + by_size}``.
  - ``by_size{small|medium|large: {range_px, gt, tp, fp, precision, recall}}``.
- Summary keys: ``<cls>.ap50``, ``<cls>.ap50_95``,
  ``<cls>.op.{threshold,precision,recall,f1}``, ``<cls>.op.{recall,precision}.<bucket>``,
  ``<cls>.at0.25.{precision,recall,f1}``, ``<cls>.at0.25.recall.<bucket>``,
  ``player.chosen.{threshold,recall,recall_far,precision}``.

Tracking keys:

- ``inputs``: ``gt, gt_sha256, tracks, tracks_sha256, tracks_schema_version, role_filter,
  observed_only, mot_class, gt_step, iou_threshold, video_sha256, weights_sha256``.
- ``labels_import``: the ``import.json`` of the ground truth, or null.
- ``frames``: ``evaluated, first, last, tracker_stride, gt_range,
  gt_frames_without_tracker_output, gt_boxes_not_evaluated, frame_duration_s, labeled_s``.
  ``labeled_s`` is the time from the first scored frame to the end of the last one.
- ``counts``: ``gt_ids, tracker_ids, gt_boxes, tracker_boxes,
  tracker_boxes_excluded_by_role, player_minutes``.
- ``metrics``: ``HOTA, DetA, AssA, LocA, DetRe, DetPr, AssRe, AssPr, HOTA(0), IDF1, IDP, IDR,
  IDTP, IDFN, IDFP, MOTA, MOTP, IDSW, Frag, MT, PT, ML, CLR_TP, CLR_FN, CLR_FP,
  idsw_per_player_minute``. ``summary`` repeats them, with ``referees_shown_as_players`` and
  ``screens_survived``.
- ``referees``: ``value, boxes, shown_as_player, shown_as_referee, shown_as_unknown, not_tracked``.
- ``screens``: ``value, scored, survived, not_tracked_before, list``.
- ``blocks``: per 5 s, the sums behind every number above. ``intervals``: per summary key.

Threshold report (``kind`` ``threshold``): ``threshold, recall_floor, recall_floor_met, rule,
sweep, model, dataset{path, dataset_sha256, kind, groups, label_quality, images}``.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment

from tracking.config import DetectorConfig, PostprocessConfig, ShotConfig, TrackerConfig
from tracking.datasets.common import (
    UNKNOWN_GROUPS,
    checkpoint_groups,
    dataset_names,
    iter_dataset_images,
    label_quality,
    load_data_yaml,
    verify_dataset,
)
from tracking.footage import GROUPS_FILE, FootageError, check_frames, load_footage
from tracking.labeling import (
    BACKEND_DIR,
    CLASS_NAMES,
    GROUP_ID_RE,
    IMAGE_SUFFIXES,
    LABEL_CLASSES,
    MOT_PLAYER_CLASS,
    MOT_REFEREE_CLASS,
    QUARANTINE_FILE,
    Detector,
    check_group_id,
    corrected_import,
    keep_track,
    load_quarantine,
    load_tracks,
    parse_frame_stem,
    read_mot,
    read_yolo_labels,
    sha256_file,
)

EVALSETS_DIR = Path(__file__).resolve().parent / "evalsets"
REPORT_VERSION = "1"
TRACKING_REPORT_VERSION = "2"
LABEL_STATUSES = ("prelabel", "corrected")
BUCKET_NAMES = ("small", "medium", "large")
OPERATING_POINT_RULE = (
    "maximize F1 over swept thresholds subject to recall >= recall_floor (if the class has "
    "one); ties -> higher threshold; if no threshold meets the floor, maximize F1 "
    "unconstrained and set recall_floor_met=false"
)
OWN_DATASET_KINDS = ("own-games", "own-footage")
SHOWN_AS = {f"shown_as_{role}": role for role in ("player", "referee", "unknown")}
RESAMPLES = 2000
SEED = 0
BLOCK_S = 5.0

# What counts as a screen, written down before any result was seen. In the tracking clip a box
# covers the whole player, also the part somebody hides, so the overlap is that of two whole
# bodies. A player has no box only while neither head nor torso can be seen.
SCREEN_MIN_OVERLAP = 0.5  # of the smaller box
SCREEN_MIN_S, SCREEN_MAX_S = 0.2, 3.0
SCREEN_JOIN_S = 0.5  # a shorter break, or a shorter time without a box, doesn't end the overlap
SCREEN_CONTEXT_S = 1.0  # how far before and after it both players must be labeled
# The product looks at every frame, or at every second one of fast film (DecodeConfig.stride).
MAX_STRIDE = 2
# What a run's settings are compared with. The device and the batch size only say where and in
# which portions the model runs: the boxes stay the same to about 1e-4 px.
PRODUCT_SETTINGS = {"detector": DetectorConfig(), "tracker": TrackerConfig(),
                    "shots": ShotConfig(), "postprocess": PostprocessConfig()}
NO_REAL_DIFFERENCE = ("device", "batch_size")
# More than the rounding of times in a film file (1 ms in webm), far less than a frame lasts.
TIME_EPS = 0.002


@dataclass(frozen=True)
class DetectionEvalConfig:
    iou_threshold: float = 0.5
    thresholds: tuple[float, ...] = tuple(round(0.05 * i, 2) for i in range(1, 20))
    # 0.10 = pipeline detector floor, 0.25 = pre-label threshold, 0.50 = track threshold.
    report_thresholds: tuple[float, ...] = (0.10, 0.25, 0.50)
    # GT height edges in 1080p-equivalent pixels; see "Size buckets" in the module docstring.
    size_edges_px: tuple[float, float] = (100.0, 150.0)
    reference_height_px: int = 1080
    recall_floors: tuple[tuple[str, float], ...] = (("player", 0.90),)
    min_conf: float = 0.001
    max_det: int = 100

    def __post_init__(self):
        low, high = self.size_edges_px
        if not 0 < low < high:
            raise ValueError("size_edges_px must be two increasing positive numbers")
        if min((*self.thresholds, *self.report_thresholds)) < self.min_conf:
            raise ValueError("Thresholds below min_conf cannot be evaluated")


class EvalPolicyError(RuntimeError):
    """The requested evaluation would not measure held-out accuracy."""


def product_differences(used: dict[str, dict]) -> list[str]:
    """Which of these settings, ``{part: {key: value}}``, aren't the product's defaults."""
    # A key that an older run doesn't have is one that nobody could change then.
    return [f"{part}.{key} is {used[part][key]}, in the product {default}"
            for part, defaults in PRODUCT_SETTINGS.items() if part in used
            for key, default in defaults.model_dump().items()
            if key not in NO_REAL_DIFFERENCE and used[part].get(key, default) != default]


def _run_differences(provenance: dict) -> list[str]:
    """The same for the run behind a tracks.json."""
    used = {part: provenance[part] for part in PRODUCT_SETTINGS if part in provenance}
    differences = [f"tracks.json doesn't say with which {part} settings it was made"
                   for part in PRODUCT_SETTINGS if part not in used]
    if provenance.get("court"):
        differences.append("people outside a court outline were left out, in the product nobody")
    return differences + product_differences(used)


def _utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _clean(value):
    """JSON-safe copy: numpy scalars to Python, NaN/inf to None."""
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
    return value


def write_report(path: Path, report: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(report), indent=2, allow_nan=False) + "\n", "utf-8")


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _prf(tp: int, fp: int, fn: int) -> dict:
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
    }


# --------------------------------------------------------------------------- eval sets


@dataclass(frozen=True)
class EvalSet:
    name: str
    manifest: Path
    manifest_sha256: str
    images: Path
    labels: Path
    groups: tuple[str, ...]
    labels_status: str
    classes: tuple[str, ...]
    strict_names: bool = True
    description: str = ""


def load_evalset(
    name: str, evalsets_dir: Path = EVALSETS_DIR, base_dir: Path = BACKEND_DIR
) -> EvalSet:
    if not GROUP_ID_RE.fullmatch(name or ""):
        raise ValueError(f"Eval set name {name!r} must match [a-z0-9-]+")
    manifest = Path(evalsets_dir) / f"{name}.yaml"
    if not manifest.is_file():
        raise FileNotFoundError(f"No eval set manifest {manifest}")
    data = yaml.safe_load(manifest.read_text(encoding="utf-8")) or {}
    if data.get("name") != name:
        raise ValueError(f"{manifest}: 'name' must be {name!r}")
    groups = data.get("groups")
    if not isinstance(groups, list) or not groups:
        raise ValueError(f"{manifest}: 'groups' must be a non-empty list")
    status = data.get("labels_status")
    if status not in LABEL_STATUSES:
        raise ValueError(f"{manifest}: labels_status must be one of {LABEL_STATUSES}")
    classes = tuple(data.get("classes") or LABEL_CLASSES)
    unknown = [c for c in classes if c not in CLASS_NAMES]
    if unknown:
        raise ValueError(f"{manifest}: unknown classes {unknown}")
    frame_names = data.get("frame_names", "strict")
    if frame_names not in ("strict", "loose"):
        raise ValueError(f"{manifest}: frame_names must be strict or loose")

    def resolve(key):
        if not data.get(key):
            raise ValueError(f"{manifest}: '{key}' is required")
        path = Path(data[key]).expanduser()
        return path if path.is_absolute() else (Path(base_dir) / path).resolve()

    return EvalSet(
        name=name,
        manifest=manifest.resolve(),
        manifest_sha256=sha256_file(manifest),
        images=resolve("images"),
        labels=resolve("labels"),
        groups=tuple(check_group_id(g) for g in groups),
        labels_status=status,
        classes=classes,
        strict_names=frame_names == "strict",
        description=str(data.get("description", "")).strip(),
    )


def _as_written(evalset: EvalSet, key: str) -> str:
    """A path as the manifest has it: a full one would put the user's name into a public file."""
    return yaml.safe_load(evalset.manifest.read_text(encoding="utf-8"))[key]


def evalset_policy_reasons(evalset: EvalSet, quarantine: frozenset[str]) -> list[str]:
    reasons = []
    outside = sorted(set(evalset.groups) - quarantine)
    if outside:
        reasons.append(
            f"groups not in quarantine.yaml: {outside} (they may be in a training set, or "
            "this is a public dataset: it does not measure held-out accuracy on our footage)"
        )
    if evalset.labels_status != "corrected":
        batch = Path(_as_written(evalset, "images")).parent.as_posix()
        reasons.append(
            f"labels_status is {evalset.labels_status!r}: the labels are uncorrected model "
            "pre-labels, so scores measure agreement with a model, not accuracy. First confirm "
            f"every frame on the review page (python -m tracking.review.frames --batch {batch}), "
            f"then change two lines in {evalset.manifest}: 'labels: {batch}/corrected/labels' and "
            "'labels_status: corrected'"
        )
        return reasons
    record = corrected_import(evalset.labels)
    finished = evalset.labels.parent / "corrected" / "labels"
    if record is None and finished.is_dir():
        labels = Path(_as_written(evalset, "labels")).parent.as_posix()
        reasons.append(
            f"labels: in {evalset.manifest} still points to the model's suggestions. Change it to "
            f"'labels: {labels}/corrected/labels'"
        )
    elif record is None:
        reasons.append(
            f"no valid import.json beside {evalset.labels}: nothing shows that a person "
            "corrected these labels, or they changed since"
        )
    elif record.get("format") != "yolo" or list(evalset.groups) != [record.get("group_id")]:
        reasons.append(
            f"the labels were imported for group {record.get('group_id')}, the set is "
            f"{list(evalset.groups)}"
        )
    elif unlabeled := sorted(set(evalset.classes) - set(record.get("export_names", ()))):
        reasons.append(f"nobody labeled {unlabeled} in these pictures, so the set can't score them")
    return reasons


def _footage_reasons(
    video_sha256: str, group: str, frames, groups_file: Path, quarantine_file: Path
) -> list[str]:
    """Why these ``(frame_index, timestamp_s)`` of a film aren't known to show the group."""
    try:
        check_frames(video_sha256, group, frames, load_footage(groups_file, quarantine_file))
    except FootageError as error:
        return [f"footage: {error}"]
    return []


def evalset_footage_reasons(
    evalset: EvalSet, groups_file: Path = GROUPS_FILE, quarantine_file: Path = QUARANTINE_FILE
) -> list[str]:
    """Whether the pictures come from the part of the film that the group holds out."""
    batch_file = evalset.images.parent / "batch.json"
    if not batch_file.is_file():
        return [f"no {batch_file}: nothing shows which film the pictures come from"]
    batch = json.loads(batch_file.read_text(encoding="utf-8"))
    times = {Path(f["image"]).stem: float(f["timestamp_s"]) for f in batch["frames"]}
    frames: dict[str, list] = {}
    seen = set()
    for path in evalset.images.iterdir():
        if path.suffix.lower() in IMAGE_SUFFIXES:
            if path.stem not in times:
                return [f"{path.name} is not in {batch_file}"]
            seen.add(path.stem)
            group, index = parse_frame_stem(path.stem, strict=evalset.strict_names)
            frames.setdefault(group, []).append((index, times[path.stem]))
    if len(seen) != len(batch["frames"]):
        return [f"pictures listed in {batch_file} are missing or repeated"]
    return [reason for group, items in sorted(frames.items()) for reason in _footage_reasons(
        batch["video"]["sha256"], group, items, groups_file, quarantine_file)]


@dataclass(frozen=True)
class ImageRecord:
    path: Path
    group: str
    width: int
    height: int
    gt: np.ndarray  # (N, 5) [class_id, x1, y1, x2, y2] pixels


def _digest(items: Sequence[tuple[str, Path]]) -> str:
    digest = hashlib.sha256()
    for name, path in items:
        digest.update(name.encode())
        digest.update(sha256_file(path).encode())
    return digest.hexdigest()


def load_evalset_images(evalset: EvalSet) -> tuple[list[ImageRecord], dict]:
    from PIL import Image

    images = sorted(p for p in evalset.images.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise ValueError(f"No images in {evalset.images}")
    label_files = {p.stem: p for p in evalset.labels.glob("*.txt")}
    missing = [p.name for p in images if p.stem not in label_files]
    orphans = sorted(set(label_files) - {p.stem for p in images})
    if missing or orphans:
        raise ValueError(
            f"Every image needs exactly one label file (empty = no objects). Missing: "
            f"{missing[:5]} ({len(missing)}); labels without images: {orphans[:5]}"
        )
    records = []
    for path in images:
        group, _ = parse_frame_stem(path.stem, strict=evalset.strict_names)
        if group not in evalset.groups:
            raise ValueError(f"{path.name} belongs to group {group!r}, not in the manifest")
        with Image.open(path) as image:
            width, height = image.size
        gt = read_yolo_labels(label_files[path.stem], width, height)
        if len(gt) and gt[:, 0].max() >= len(CLASS_NAMES):
            raise ValueError(f"{label_files[path.stem]}: class id outside CLASS_NAMES")
        records.append(ImageRecord(path, group, width, height, gt))
    hashes = {
        "images_sha256": _digest([(p.name, p) for p in images]),
        "labels_sha256": _digest([(p.stem, label_files[p.stem]) for p in images]),
    }
    return records, hashes


# --------------------------------------------------------------------------- detection metrics


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix between (N, 4) and (M, 4) xyxy boxes."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    width = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) -
                    np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    height = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) -
                     np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = width * height
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def match_detections(
    gt_boxes: np.ndarray, pred_boxes: np.ndarray, pred_conf: np.ndarray, iou_threshold: float
) -> np.ndarray:
    """COCO matching: returns the matched GT index per prediction, -1 for false positives."""
    matches = np.full(len(pred_boxes), -1, dtype=np.int64)
    if len(gt_boxes) == 0 or len(pred_boxes) == 0:
        return matches
    ious = box_iou(pred_boxes, gt_boxes)
    taken = np.zeros(len(gt_boxes), dtype=bool)
    threshold = min(iou_threshold, 1 - 1e-10)
    for p in np.argsort(-np.asarray(pred_conf), kind="stable"):
        candidates = np.where(taken, -1.0, ious[p])
        best = int(np.argmax(candidates))
        if candidates[best] >= threshold:
            matches[p] = best
            taken[best] = True
    return matches


def size_bucket(heights_1080: np.ndarray, edges: tuple[float, float]) -> np.ndarray:
    return np.searchsorted(np.asarray(edges, dtype=float), heights_1080, side="right")


def coco_average_precision(
    records: Sequence[ImageRecord],
    predictions: Sequence[np.ndarray],
    class_ids: Sequence[int],
    max_det: int,
) -> dict[int, dict]:
    """Per-class AP50 and AP50-95 from pycocotools.COCOeval (101-point interpolation)."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    images, annotations, detections = [], [], []
    for image_id, (record, preds) in enumerate(zip(records, predictions), 1):
        images.append({"id": image_id, "width": record.width, "height": record.height})
        for cls, x1, y1, x2, y2 in record.gt:
            if int(cls) in class_ids:
                annotations.append({
                    "id": len(annotations) + 1, "image_id": image_id,
                    "category_id": int(cls) + 1, "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "area": (x2 - x1) * (y2 - y1), "iscrowd": 0,
                })
        for x1, y1, x2, y2, conf, cls in preds:
            if int(cls) in class_ids:
                detections.append({
                    "image_id": image_id, "category_id": int(cls) + 1,
                    "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    "score": float(conf),
                })
    gt_counts = {c: sum(a["category_id"] == c + 1 for a in annotations) for c in class_ids}
    empty = {c: {"ap50": 0.0 if gt_counts[c] else None,
                 "ap50_95": 0.0 if gt_counts[c] else None} for c in class_ids}
    if not detections or not annotations:
        return empty
    with contextlib.redirect_stdout(io.StringIO()):
        ground_truth = COCO()
        ground_truth.dataset = {
            "images": images,
            "annotations": annotations,
            "categories": [{"id": c + 1, "name": CLASS_NAMES[c]} for c in class_ids],
        }
        ground_truth.createIndex()
        evaluator = COCOeval(ground_truth, ground_truth.loadRes(detections), "bbox")
        evaluator.params.catIds = [c + 1 for c in class_ids]
        evaluator.params.maxDets = [max_det]
        evaluator.params.areaRng = [[0.0, 1e10]]
        evaluator.params.areaRngLbl = ["all"]
        evaluator.evaluate()
        evaluator.accumulate()
    precision = evaluator.eval["precision"]  # [IoU, recall, class, area, maxDets]
    result = {}
    for k, class_id in enumerate(class_ids):
        p = precision[:, :, k, 0, -1]
        p50 = p[0]
        result[class_id] = {
            "ap50": float(p50[p50 > -1].mean()) if (p50 > -1).any() else None,
            "ap50_95": float(p[p > -1].mean()) if (p > -1).any() else None,
        }
    return result


def choose_operating_point(rows: Sequence[dict], recall_floor: float | None) -> dict:
    def key(row):
        return (row["f1"] or 0.0, row["threshold"])

    eligible = [r for r in rows if recall_floor is None or (r["recall"] or 0.0) >= recall_floor]
    best = max(eligible or rows, key=key)
    return {
        **best,
        "recall_floor": recall_floor,
        "recall_floor_met": None if recall_floor is None else bool(eligible),
    }


def _trim(predictions: Sequence[np.ndarray], class_ids: Sequence[int],
          config: DetectionEvalConfig) -> list[np.ndarray]:
    """What gets scored: per picture and class the ``max_det`` surest boxes from ``min_conf`` on."""
    trimmed = []
    for preds in predictions:
        preds = np.asarray(preds, dtype=float).reshape(-1, 6)
        preds = preds[preds[:, 4] >= config.min_conf]
        kept = [preds[preds[:, 5] == c] for c in class_ids]
        kept = [p[np.argsort(-p[:, 4], kind="stable")][: config.max_det] for p in kept]
        trimmed.append(np.concatenate(kept) if kept else np.empty((0, 6)))
    return trimmed


def compute_detection_metrics(
    records: Sequence[ImageRecord],
    predictions: Sequence[np.ndarray],
    classes: Sequence[str],
    config: DetectionEvalConfig | None = None,
) -> dict:
    """Per-class AP, threshold sweep, operating point and size buckets (no model needed)."""
    config = config or DetectionEvalConfig()
    if len(records) != len(predictions):
        raise ValueError("One prediction array per image is required")
    class_ids = [CLASS_NAMES.index(c) for c in classes]
    trimmed = _trim(predictions, class_ids, config)
    ap = coco_average_precision(records, trimmed, class_ids, config.max_det)
    edges = config.size_edges_px
    bucket_ranges = {
        "small": [0.0, edges[0]], "medium": [edges[0], edges[1]], "large": [edges[1], None],
    }
    floors = dict(config.recall_floors)
    results = {}
    for name, class_id in zip(classes, class_ids):
        conf, is_tp, pred_bucket, gt_bucket, gt_conf = [], [], [], [], []
        for record, preds in zip(records, trimmed):
            gt = record.gt[record.gt[:, 0] == class_id, 1:]
            preds = preds[preds[:, 5] == class_id]
            scale = config.reference_height_px / record.height
            matches = match_detections(gt, preds[:, :4], preds[:, 4], config.iou_threshold)
            g_bucket = size_bucket((gt[:, 3] - gt[:, 1]) * scale, edges)
            p_bucket = size_bucket((preds[:, 3] - preds[:, 1]) * scale, edges)
            tp = matches >= 0
            p_bucket[tp] = g_bucket[matches[tp]]
            g_conf = np.full(len(gt), -np.inf)
            g_conf[matches[tp]] = preds[tp, 4]
            conf.append(preds[:, 4])
            is_tp.append(tp)
            pred_bucket.append(p_bucket)
            gt_bucket.append(g_bucket)
            gt_conf.append(g_conf)
        conf, is_tp = np.concatenate(conf), np.concatenate(is_tp)
        pred_bucket, gt_bucket = np.concatenate(pred_bucket), np.concatenate(gt_bucket)
        gt_conf = np.concatenate(gt_conf)
        n_gt = len(gt_conf)

        def row(threshold, conf=conf, is_tp=is_tp, n_gt=n_gt):
            above = conf >= threshold - 1e-12
            tp = int((is_tp & above).sum())
            return {"threshold": float(threshold), **_prf(tp, int((~is_tp & above).sum()),
                                                          n_gt - tp)}

        def by_size(threshold, conf=conf, is_tp=is_tp, pred_bucket=pred_bucket,
                    gt_bucket=gt_bucket, gt_conf=gt_conf):
            above = conf >= threshold - 1e-12
            out = {}
            for index, bucket in enumerate(BUCKET_NAMES):
                gt_count = int((gt_bucket == index).sum())
                tp = int(((gt_conf >= threshold - 1e-12) & (gt_bucket == index)).sum())
                fp = int((~is_tp & above & (pred_bucket == index)).sum())
                out[bucket] = {
                    "range_px": bucket_ranges[bucket], "gt": gt_count, "tp": tp, "fp": fp,
                    "precision": _ratio(tp, tp + fp), "recall": _ratio(tp, gt_count),
                }
            return out

        sweep = [row(t) for t in config.thresholds]
        operating = choose_operating_point(sweep, floors.get(name))
        operating["by_size"] = by_size(operating["threshold"])
        results[name] = {
            "gt_boxes": n_gt,
            "predictions": len(conf),
            **ap[class_id],
            "sweep": sweep,
            "operating_point": operating,
            "at_thresholds": {
                f"{t:.2f}": {**row(t), "by_size": by_size(t)} for t in config.report_thresholds
            },
        }
    return results


def detection_summary(classes: dict) -> dict:
    summary = {}
    for name, result in classes.items():
        summary[f"{name}.ap50"] = result["ap50"]
        summary[f"{name}.ap50_95"] = result["ap50_95"]
        op = result["operating_point"]
        for key in ("threshold", "precision", "recall", "f1"):
            summary[f"{name}.op.{key}"] = op[key]
        for bucket, values in op["by_size"].items():
            summary[f"{name}.op.recall.{bucket}"] = values["recall"]
            summary[f"{name}.op.precision.{bucket}"] = values["precision"]
        for threshold, values in result["at_thresholds"].items():
            for key in ("precision", "recall", "f1"):
                summary[f"{name}.at{threshold}.{key}"] = values[key]
            for bucket, bucket_values in values["by_size"].items():
                summary[f"{name}.at{threshold}.recall.{bucket}"] = bucket_values["recall"]
    return summary


# --------------------------------------------------------------------------- intervals


def resample_interval(units: np.ndarray, statistic: Callable) -> list[float] | None:
    """The middle 95% of ``statistic`` over resamples of ``units``. No margin of error.

    ``units`` is (n, k): what each picture or time block adds to k sums. ``statistic`` maps sums
    (..., k) to a value, NaN where there is nothing to divide by. See "Spread in the clip" above.
    """
    if np.count_nonzero(~np.isnan(statistic(units))) < 2:
        return None
    n = len(units)
    picks = np.random.default_rng(SEED).integers(0, n, size=(RESAMPLES, n))
    values = statistic(units[picks].sum(axis=1))
    return np.percentile(values[~np.isnan(values)], [2.5, 97.5]).tolist()


def _share(sums: np.ndarray) -> np.ndarray:
    """Sums (..., [count, of]) -> count / of."""
    count, of = sums[..., 0], sums[..., 1]
    return np.divide(count, of, out=np.full(of.shape, np.nan), where=of > 0)


# --------------------------------------------------------------------------- chosen threshold


def far_side(heights: np.ndarray) -> tuple[np.ndarray, float | None]:
    """Mask of the smallest third of these heights, and its cut. See "Far side" above."""
    if not len(heights):
        return np.zeros(0, dtype=bool), None
    cut = float(np.sort(heights)[math.ceil(len(heights) / 3) - 1])
    # Equal labels differ in the last bits once they are turned into pixels.
    return heights <= cut + 1e-6, cut


def score_chosen(
    records: Sequence[ImageRecord],
    boxes: Sequence[np.ndarray],
    threshold: float,
    config: DetectionEvalConfig | None = None,
) -> dict:
    """What gates 1 to 3 read. ``boxes`` are per picture the model's (N, 5) players
    ``[x1, y1, x2, y2, confidence]``; those below the threshold are left out."""
    config = config or DetectionEvalConfig()
    player = CLASS_NAMES.index("player")
    gt = [r.gt[r.gt[:, 0] == player, 1:] for r in records]
    heights = [(g[:, 3] - g[:, 1]) * config.reference_height_px / r.height
               for g, r in zip(gt, records)]
    far, cut = far_side(np.concatenate(heights))
    far = np.split(far, np.cumsum([len(g) for g in gt])[:-1])
    images = {}
    for record, gt_boxes, is_far, shown in zip(records, gt, far, boxes):
        shown = np.asarray(shown, dtype=float).reshape(-1, 5)
        shown = shown[shown[:, 4] >= threshold - 1e-12]
        matches = match_detections(gt_boxes, shown[:, :4], shown[:, 4], config.iou_threshold)
        found = matches[matches >= 0]
        images[record.path.stem] = {
            "gt": len(gt_boxes), "shown": len(shown), "tp": len(found),
            "far_gt": int(is_far.sum()), "far_tp": int(is_far[found].sum()),
            "boxes": shown.tolist(),
        }

    def rate(count, of):
        units = np.array([[row[count], row[of]] for row in images.values()], dtype=float)
        total = units.sum(axis=0)
        return {"value": float(_share(total)), "interval": resample_interval(units, _share),
                "count": int(total[0]), "of": int(total[1])}

    return {
        "threshold": threshold,
        "far_cut_px": cut,
        "recall": rate("tp", "gt"),
        "recall_far": rate("far_tp", "far_gt"),
        "precision": rate("tp", "shown"),
        "images": images,
    }


def load_threshold_set(
    dataset: Path, quarantine: frozenset[str]
) -> tuple[list[ImageRecord], dict, list[str]]:
    """The ``val/`` part of one of our own training sets, to pick a threshold on.

    Returns its pictures, what the report says about it, and why it is only good for a
    diagnosis. A set with a held-out group in it is always refused.
    """
    dataset = Path(dataset).resolve()
    manifest = verify_dataset(dataset)
    if manifest.get("kind") not in OWN_DATASET_KINDS:
        raise EvalPolicyError(
            f"{dataset} is a {manifest.get('kind')} dataset. Pick the threshold on one of our own "
            f"training sets {OWN_DATASET_KINDS}: other films need other thresholds"
        )
    groups = {parse_frame_stem(stem)[0] for stem, _, _ in iter_dataset_images(dataset)}
    groups |= {group for split in manifest["groups"].values() for group in split}
    if groups & quarantine:
        raise EvalPolicyError(
            f"{dataset} holds held-out groups {sorted(groups & quarantine)}: a threshold picked "
            "there would be tuned on what it is scored on"
        )
    quality = label_quality(manifest)
    reasons = [] if quality == "corrected" else [
        f"the labels of {dataset.name} are {quality}: nobody corrected them"]
    val = EvalSet(
        name=dataset.name, manifest=dataset, manifest_sha256="", images=dataset / "val" / "images",
        labels=dataset / "val" / "labels", groups=tuple(sorted(groups)), labels_status=quality,
        classes=("player",),
    )
    records, _ = load_evalset_images(val)
    names = dataset_names(load_data_yaml(dataset))
    ids = np.array([CLASS_NAMES.index(name) for name in names])
    for record in records:  # a dataset numbers its classes itself
        record.gt[:, 0] = ids[record.gt[:, 0].astype(int)]
    info = {
        "path": str(dataset), "dataset_sha256": manifest["dataset_sha256"],
        "kind": manifest["kind"], "groups": sorted(groups), "label_quality": quality,
        "images": len(records),
    }
    return records, info, reasons


def pick_threshold(
    dataset: Path,
    weights: Path,
    out: Path | None = None,
    diagnostic: bool = False,
    imgsz: int = 1280,
    device: str = "cpu",
    predictor: Callable[[list[Path]], list[np.ndarray]] | None = None,
    quarantine_file: Path = QUARANTINE_FILE,
) -> dict:
    """Choose the player threshold on training footage, for ``detect --threshold-from``."""
    config = DetectionEvalConfig()
    records, info, reasons = load_threshold_set(dataset, load_quarantine(quarantine_file))
    if reasons and not diagnostic:
        raise EvalPolicyError("Refusing to pick a threshold: " + "; ".join(reasons)
                              + ". Pass --diagnostic to try it anyway; no gate accepts it.")
    weights = Path(weights).resolve()
    if predictor is None:
        predictor = Detector(weights, imgsz, config.min_conf, device, config.max_det)
    predictions = predictor([record.path for record in records])
    player = compute_detection_metrics(records, predictions, ["player"], config)["player"]
    if not player["gt_boxes"]:
        raise ValueError(f"No labeled players in {info['path']}/val")
    point = player["operating_point"]
    report = _clean({
        "report_version": REPORT_VERSION,
        "kind": "threshold",
        "created_utc": _utc_now(),
        "diagnostic": bool(reasons),
        "diagnostic_reasons": reasons,
        "threshold": point["threshold"],
        "recall_floor": point["recall_floor"],
        "recall_floor_met": point["recall_floor_met"],
        "rule": OPERATING_POINT_RULE,
        "sweep": player["sweep"],
        "model": {"weights": str(weights), "weights_sha256": sha256_file(weights),
                  "imgsz": imgsz, "device": device},
        "dataset": info,
    })
    if out is not None:
        write_report(out, report)
    return report


def read_threshold_report(
    path: Path, weights_sha256: str | None, imgsz: int, quarantine: frozenset[str]
) -> tuple[dict, list[str]]:
    """The chosen threshold from a ``pick-threshold`` report, and why it is only diagnostic.

    Refuses a report about other weights or another image size: scores mean something else there.
    """
    path = Path(path).resolve()
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("kind") != "threshold":
        raise EvalPolicyError(f"{path} is not a report of evaluate pick-threshold")
    if weights_sha256 is None or report["model"]["weights_sha256"] != weights_sha256:
        raise EvalPolicyError(f"The threshold in {path} was picked for other weights "
                              f"({report['model']['weights_sha256'][:12]}). Run pick-threshold "
                              "again")
    if report["model"]["imgsz"] != imgsz:
        raise EvalPolicyError(f"The threshold in {path} was picked at image size "
                              f"{report['model']['imgsz']}, not {imgsz}")
    if choose_operating_point(report["sweep"], report["recall_floor"])["threshold"] != (
        report["threshold"]
    ):
        raise EvalPolicyError(f"The threshold in {path} doesn't follow from its own sweep")
    reasons = [f"threshold: {reason}" for reason in report["diagnostic_reasons"]]
    if report["diagnostic"] and not reasons:
        reasons.append("threshold: its report is diagnostic")
    leaked = sorted(set(report["dataset"]["groups"]) & quarantine)
    if leaked:
        reasons.append(f"threshold: picked on groups that are held out now: {leaked}")
    return {"threshold": report["threshold"], "origin": "pick-threshold", "report": str(path),
            "report_sha256": sha256_file(path)}, reasons


def run_detection_eval(
    evalset_name: str,
    weights: Path,
    out: Path | None = None,
    diagnostic: bool = False,
    baseline: Path | None = None,
    config: DetectionEvalConfig | None = None,
    imgsz: int = 1280,
    device: str = "cpu",
    nms: bool = False,
    person_as_player: bool = False,
    predictor: Callable[[list[Path]], list[np.ndarray]] | None = None,
    evalsets_dir: Path = EVALSETS_DIR,
    base_dir: Path = BACKEND_DIR,
    quarantine_file: Path = QUARANTINE_FILE,
    groups_file: Path = GROUPS_FILE,
    threshold: str | Path | None = None,
) -> dict:
    """Score weights on a named eval set. Refuses diagnostic-only sets unless ``diagnostic``.

    ``threshold`` is the chosen one: "product", or the path of a ``pick-threshold`` report.
    """
    config = config or DetectionEvalConfig()
    evalset = load_evalset(evalset_name, evalsets_dir, base_dir)
    quarantine = load_quarantine(quarantine_file)
    reasons = evalset_policy_reasons(evalset, quarantine)
    reasons += evalset_footage_reasons(evalset, groups_file, quarantine_file)
    weights = Path(weights).resolve()
    weights_sha256 = sha256_file(weights) if weights.is_file() else None
    trained_on = checkpoint_groups(weights)
    if weights_sha256 and UNKNOWN_GROUPS in trained_on:
        reasons.append(
            "nobody recorded which groups these weights were trained on. Register the run that "
            "made them (python -m tracking.registry add-local-run --run-dir DIR --name NAME, or "
            "add-candidate for a run on Modal). Without such a run only --diagnostic is left"
        )
    if seen := sorted(trained_on & set(evalset.groups)):
        reasons.append(f"these weights were trained on {seen}")
    chosen = None
    if threshold == "product":
        if imgsz != DetectorConfig().imgsz:
            raise EvalPolicyError(
                f"The product runs the model at image size {DetectorConfig().imgsz}, not {imgsz}, "
                "so its threshold says nothing here. For a candidate with another image size, use "
                "pick-threshold and --threshold-from.")
        chosen = {"threshold": TrackerConfig().track_threshold, "origin": "product"}
    elif threshold is not None:
        if nms or person_as_player:
            raise EvalPolicyError("pick-threshold scores the model as the product runs it, so its "
                                  "threshold doesn't fit --nms or --person-as-player")
        chosen, threshold_reasons = read_threshold_report(
            threshold, weights_sha256, imgsz, quarantine)
        reasons += threshold_reasons
    if chosen and chosen["threshold"] < config.min_conf:
        raise ValueError(f"--min-conf hides boxes above the threshold {chosen['threshold']}")
    if reasons and not diagnostic:
        raise EvalPolicyError(
            "Refusing a non-diagnostic evaluation: " + "; ".join(reasons)
            + ". Pass --diagnostic to run anyway; the report will be marked diagnostic."
        )
    records, hashes = load_evalset_images(evalset)
    classes = list(evalset.classes)
    class_map, gt_merge = {}, {}
    if person_as_player:
        # Stock COCO weights: 'person' covers players and officials alike.
        class_map, gt_merge = {"person": "player"}, {"referee": "player"}
        classes = ["player"]
        records = [
            ImageRecord(r.path, r.group, r.width, r.height, _merge_classes(r.gt, gt_merge))
            for r in records
        ]
    model_names = None
    if predictor is None:
        detector = Detector(weights, imgsz, config.min_conf, device, config.max_det, class_map,
                            nms)
        model_names, predictor = detector.names, detector
    predictions = predictor([record.path for record in records])
    class_results = compute_detection_metrics(records, predictions, classes, config)
    if chosen:
        players = _trim(predictions, [CLASS_NAMES.index("player")], config)
        chosen |= score_chosen(records, [p[:, :5] for p in players], chosen["threshold"], config)
    report = {
        "report_version": REPORT_VERSION,
        "kind": "detection",
        "created_utc": _utc_now(),
        "diagnostic": bool(reasons),
        "diagnostic_reasons": reasons,
        "warning": ("DIAGNOSTIC ONLY - not a valid held-out accuracy measurement: "
                    + "; ".join(reasons)) if reasons else None,
        "evalset": {
            "name": evalset.name,
            "description": evalset.description,
            "manifest": str(evalset.manifest),
            "manifest_sha256": evalset.manifest_sha256,
            "groups": list(evalset.groups),
            "labels_status": evalset.labels_status,
            "images": str(evalset.images),
            "labels": str(evalset.labels),
            **hashes,
        },
        "model": {
            "weights": str(weights),
            "weights_sha256": weights_sha256,
            "names": model_names,
            "imgsz": imgsz,
            "device": device,
            "nms": nms,
            "min_conf": config.min_conf,
            "max_det": config.max_det,
            "class_map": class_map,
            "gt_class_merge": gt_merge,
        },
        "config": {
            "iou_threshold": config.iou_threshold,
            "thresholds": list(config.thresholds),
            "report_thresholds": list(config.report_thresholds),
            "size_buckets": {
                "basis": f"GT box height scaled to a {config.reference_height_px}-px-tall frame",
                "edges_px": list(config.size_edges_px),
                "names": list(BUCKET_NAMES),
            },
            "recall_floors": dict(config.recall_floors),
            "operating_point_rule": OPERATING_POINT_RULE,
            "ap_implementation": "pycocotools.COCOeval (101-point), all sizes",
        },
        "counts": {
            "images": len(records),
            "gt_boxes": {name: r["gt_boxes"] for name, r in class_results.items()},
            "predictions": {name: r["predictions"] for name, r in class_results.items()},
        },
        "labels_import": corrected_import(evalset.labels),
        "chosen": chosen,
        "product_differences": product_differences({
            "detector": {"imgsz": imgsz, "max_detections": config.max_det},
            "tracker": {"track_threshold": chosen["threshold"]} if chosen else {},
        }),
        "classes": class_results,
        "summary": detection_summary(class_results) | ({
            "player.chosen.threshold": chosen["threshold"],
            **{f"player.chosen.{key}": chosen[key]["value"]
               for key in ("recall", "recall_far", "precision")},
        } if chosen else {}),
    }
    return _finish(report, out, baseline)


def _merge_classes(gt: np.ndarray, merge: dict[str, str]) -> np.ndarray:
    gt = gt.copy()
    for source, target in merge.items():
        gt[gt[:, 0] == CLASS_NAMES.index(source), 0] = CLASS_NAMES.index(target)
    return gt


# --------------------------------------------------------------------------- tracking metrics


def load_gt_frames(gt: Path, mot_class: int = MOT_PLAYER_CLASS) -> tuple[dict, dict]:
    rows = read_mot(gt)
    if not len(rows):
        raise ValueError(f"{gt} has no rows")
    keep = (rows[:, 6] != 0) & (rows[:, 7] == mot_class)
    frames: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for frame in np.unique(rows[keep, 0]).astype(int):
        selected = rows[keep & (rows[:, 0] == frame)]
        boxes = np.column_stack((selected[:, 2], selected[:, 3], selected[:, 2] + selected[:, 4],
                                 selected[:, 3] + selected[:, 5]))
        frames[int(frame) - 1] = (selected[:, 1].astype(np.int64), boxes)
    info = {
        "rows": len(rows),
        "ignored_conf0": int((rows[:, 6] == 0).sum()),
        "other_classes": int(((rows[:, 6] != 0) & (rows[:, 7] != mot_class)).sum()),
        "range": [int(rows[:, 0].min()) - 1, int(rows[:, 0].max()) - 1],
    }
    return frames, info


def load_tracker_frames(
    artifact: dict, include_all_roles: bool = False, observed_only: bool = False
) -> tuple[dict, dict, int]:
    frames, timestamps, excluded = {}, {}, 0
    for frame in artifact["frames"]:
        kept = [t for t in frame.get("tracks", [])
                if keep_track(t, include_all_roles, observed_only)]
        excluded += len(frame.get("tracks", [])) - len(kept)
        ids = np.array([t["track_id"] for t in kept], dtype=np.int64)
        boxes = np.array([t["bbox_xyxy"] for t in kept], dtype=float).reshape(-1, 4)
        frames[frame["frame_index"]] = (ids, boxes)
        timestamps[frame["frame_index"]] = frame.get("timestamp_s")
    return frames, timestamps, excluded


def build_trackeval_data(gt_frames: dict, tracker_frames: dict, frames: Sequence[int]) -> dict:
    """Assemble TrackEval's per-sequence ``data`` dict (ids relabeled 0..n-1)."""
    empty = (np.empty(0, dtype=np.int64), np.empty((0, 4)))
    gt_seq = [gt_frames.get(f, empty) for f in frames]
    tr_seq = [tracker_frames.get(f, empty) for f in frames]
    gt_map = {i: k for k, i in enumerate(sorted({int(i) for ids, _ in gt_seq for i in ids}))}
    tr_map = {i: k for k, i in enumerate(sorted({int(i) for ids, _ in tr_seq for i in ids}))}
    for ids, _ in (*gt_seq, *tr_seq):
        if len(ids) != len(set(ids.tolist())):
            raise ValueError("Duplicate id within one frame")
    return {
        "num_timesteps": len(frames),
        "num_gt_ids": len(gt_map),
        "num_tracker_ids": len(tr_map),
        "num_gt_dets": int(sum(len(ids) for ids, _ in gt_seq)),
        "num_tracker_dets": int(sum(len(ids) for ids, _ in tr_seq)),
        "gt_ids": [np.array([gt_map[int(i)] for i in ids], dtype=np.int64) for ids, _ in gt_seq],
        "tracker_ids": [np.array([tr_map[int(i)] for i in ids], dtype=np.int64)
                        for ids, _ in tr_seq],
        "similarity_scores": [box_iou(g, t) for (_, g), (_, t) in zip(gt_seq, tr_seq)],
    }


def tracking_metrics(data: dict, iou_threshold: float = 0.5) -> dict:
    """HOTA / CLEAR / Identity via TrackEval's reference metric classes."""
    from trackeval.metrics import CLEAR, HOTA, Identity

    config = {"THRESHOLD": iou_threshold, "PRINT_CONFIG": False}
    with contextlib.redirect_stdout(io.StringIO()):
        hota = HOTA().eval_sequence(data)
        clear = CLEAR(dict(config)).eval_sequence(data)
        identity = Identity(dict(config)).eval_sequence(data)
    metrics = {key: float(np.mean(hota[key])) for key in
               ("HOTA", "DetA", "AssA", "LocA", "DetRe", "DetPr", "AssRe", "AssPr")}
    metrics["HOTA(0)"] = float(hota["HOTA(0)"])
    metrics.update({key: float(identity[key]) for key in ("IDF1", "IDP", "IDR")})
    metrics.update({key: int(identity[key]) for key in ("IDTP", "IDFN", "IDFP")})
    metrics.update({key: float(clear[key]) for key in ("MOTA", "MOTP")})
    metrics.update({key: int(clear[key]) for key in
                    ("IDSW", "Frag", "MT", "PT", "ML", "CLR_TP", "CLR_FN", "CLR_FP")})
    return metrics


def _frame_times(timestamps: dict, frames: Sequence[int], fps: float | None) -> np.ndarray:
    """The time of each frame, also of those the tracker skipped."""
    known = sorted(timestamps)
    times = [timestamps[f] if timestamps[f] is not None else f / fps for f in known]
    step = (times[-1] - times[0]) / (known[-1] - known[0]) if len(known) > 1 else 1 / fps
    frames = np.asarray(frames, dtype=float)
    return (np.interp(frames, known, times) + np.minimum(frames - known[0], 0) * step
            + np.maximum(frames - known[-1], 0) * step)


def _seed_reason(gt: Path) -> str | None:
    digest = sha256_file(gt)
    for directory in (gt.parent, gt.parent.parent):
        seed = directory / "seed.json"
        try:
            if json.loads(seed.read_text(encoding="utf-8")).get("gt_sha256") == digest:
                return f"ground truth is an uncorrected tracker seed ({seed})"
        except (OSError, ValueError):
            continue
    return None


def _hota_parts(data: dict) -> tuple[np.ndarray, np.ndarray]:
    """TrackEval's HOTA per timestep and alpha: true positives, and the sum of their association
    scores. A score belongs to a pair of identities and comes from the whole clip."""
    from trackeval.metrics import HOTA

    alphas = HOTA().array_labels
    eps = np.finfo("float").eps
    pairs = (data["num_gt_ids"], data["num_tracker_ids"])
    potential, gt_count, tr_count = np.zeros(pairs), np.zeros((pairs[0], 1)), np.zeros(pairs[1])
    steps = list(zip(data["gt_ids"], data["tracker_ids"], data["similarity_scores"]))
    for gt_ids, tr_ids, similarity in steps:
        union = similarity.sum(0)[None, :] + similarity.sum(1)[:, None] - similarity
        potential[np.ix_(gt_ids, tr_ids)] += np.divide(
            similarity, union, out=np.zeros_like(similarity), where=union > eps)
        gt_count[gt_ids] += 1
        tr_count[tr_ids] += 1
    alignment = potential / (gt_count + tr_count - potential)
    matched, together = [], np.zeros((len(alphas), *pairs))
    for gt_ids, tr_ids, similarity in steps:
        rows, cols = linear_sum_assignment(-alignment[np.ix_(gt_ids, tr_ids)] * similarity)
        hits = similarity[rows, cols] >= alphas[:, None] - eps
        matched.append((gt_ids[rows], tr_ids[cols], hits))
        together[:, gt_ids[rows], tr_ids[cols]] += hits
    score = together / np.maximum(1, gt_count + tr_count - together)
    return (np.array([hits.sum(axis=1) for _, _, hits in matched], dtype=float),
            np.array([(hits * score[:, g, t]).sum(axis=1) for g, t, hits in matched]))


def _identity_parts(data: dict, iou_threshold: float) -> np.ndarray:
    """TrackEval's IDTP per timestep, with the whole clip's matching of identities."""
    overlap = np.zeros((data["num_gt_ids"], data["num_tracker_ids"]))
    steps = list(zip(data["gt_ids"], data["tracker_ids"], data["similarity_scores"]))
    for gt_ids, tr_ids, similarity in steps:
        overlap[np.ix_(gt_ids, tr_ids)] += similarity >= iou_threshold
    same = np.zeros_like(overlap, dtype=bool)
    same[linear_sum_assignment(overlap, maximize=True)] = True
    return np.array([(same[np.ix_(gt_ids, tr_ids)] & (similarity >= iou_threshold)).sum()
                     for gt_ids, tr_ids, similarity in steps], dtype=float)


def _switches(data: dict, iou_threshold: float) -> np.ndarray:
    """TrackEval's IDSW per timestep (metrics/clear.py)."""
    eps = np.finfo("float").eps
    switches = np.zeros(data["num_timesteps"])
    last = np.full(data["num_gt_ids"], -1)  # the track that covered each player last
    previous = last.copy()  # the same, only if that was in the timestep before
    for t, (gt_ids, tr_ids, similarity) in enumerate(
        zip(data["gt_ids"], data["tracker_ids"], data["similarity_scores"])
    ):
        if not len(gt_ids) or not len(tr_ids):
            continue
        score = 1000 * (tr_ids[None, :] == previous[gt_ids][:, None]) + similarity
        score[similarity < iou_threshold - eps] = 0
        rows, cols = linear_sum_assignment(-score)
        keep = score[rows, cols] > eps
        players, tracks = gt_ids[rows[keep]], tr_ids[cols[keep]]
        switches[t] = ((last[players] >= 0) & (last[players] != tracks)).sum()
        last[players] = tracks
        previous[:] = -1
        previous[players] = tracks
    return switches


def match_best_total(
    gt_boxes: np.ndarray, boxes: np.ndarray, iou_threshold: float, prefer: np.ndarray | None = None
) -> list[tuple[int, int]]:
    """One-to-one pairs with IoU >= threshold and the best total IoU. ``prefer`` marks the pairs
    that win if two totals are equal."""
    iou = box_iou(gt_boxes, boxes)
    score = iou if prefer is None else iou + 1e-9 * prefer
    score = np.where(iou >= iou_threshold - 1e-10, score, 0.0)
    rows, cols = linear_sum_assignment(score, maximize=True)
    return [(int(r), int(c)) for r, c in zip(rows, cols) if score[r, c] > 0]


def score_referees(
    players: dict, referees: dict, artifact: dict, frames: Sequence[int], iou_threshold: float = 0.5
) -> list[dict]:
    """Per scored frame: the labeled referees, and how the tracker shows them."""
    empty = (np.empty(0, dtype=np.int64), np.empty((0, 4)))
    tracks = {frame["frame_index"]: frame.get("tracks", []) for frame in artifact["frames"]}
    rows = []
    for frame in frames:
        player_boxes, referee_boxes = (found.get(frame, empty)[1] for found in (players, referees))
        row = dict.fromkeys(("boxes", *SHOWN_AS, "not_tracked"), 0)
        row["boxes"] = len(referee_boxes)
        if len(referee_boxes):
            people = np.concatenate((player_boxes, referee_boxes))
            is_referee = np.arange(len(people)) >= len(player_boxes)
            # A track without a role comes from an older file, where every track was a player.
            roles = np.array([track.get("role") or "player" for track in tracks[frame]], dtype=str)
            boxes = np.array([t["bbox_xyxy"] for t in tracks[frame]], dtype=float).reshape(-1, 4)
            prefer = np.where(is_referee, "referee", "player")[:, None] == roles[None, :]
            shown = [roles[t] for p, t in match_best_total(people, boxes, iou_threshold, prefer)
                     if is_referee[p]]
            for key, role in SHOWN_AS.items():
                row[key] = shown.count(role)
            row["not_tracked"] = len(referee_boxes) - len(shown)
        rows.append(row)
    return rows


def find_screens(players: dict, labeled: Sequence[int], times: np.ndarray) -> list[dict]:
    """The screens in the labels, whatever the tracker did.

    Two labeled players whose boxes overlap by at least half of the smaller box, for 0.2 to 3 s,
    who both have a box within the second before and within the second after. ``labeled`` are all
    frames of the labeled range, with or without boxes, and ``times`` their times.

    - A state lasts until the next labeled frame: 6 frames at 30 fps are 0.2 s.
    - Breaks under 0.5 s are joined and belong to the duration. It makes no difference whether
      the players move apart for a moment or one of them has no box (neither head nor torso can
      be seen): a player who disappears briefly behind another is still in the same screen.
    - Three players in a heap are up to three screens, one for each pair.
    """
    until = np.append(times[1:], 2 * times[-1] - times[-2] if len(times) > 1 else times[-1])
    present: dict[int, list[int]] = {}  # player -> positions in `labeled`
    overlaps: dict[tuple[int, int], list[list[int]]] = {}  # pair -> [first, last] positions
    for k, frame in enumerate(labeled):
        if frame not in players:
            continue
        ids, boxes = players[frame]
        for player in ids:
            present.setdefault(int(player), []).append(k)
        low = np.maximum(boxes[:, None, :2], boxes[None, :, :2])
        high = np.minimum(boxes[:, None, 2:], boxes[None, :, 2:])
        inside = np.clip(high - low, 0, None).prod(axis=2)
        area = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
        close = inside >= SCREEN_MIN_OVERLAP * np.minimum(area[:, None], area[None, :]) - 1e-6
        for a, b in np.argwhere(np.triu(close, 1)):
            spans = overlaps.setdefault(tuple(sorted((int(ids[a]), int(ids[b])))), [])
            if spans and times[k] - until[spans[-1][1]] < SCREEN_JOIN_S - TIME_EPS:
                spans[-1][1] = k
            else:
                spans.append([k, k])
    screens = []
    for pair, spans in overlaps.items():
        for first, last in spans:
            start, end = times[first], until[last]
            if not SCREEN_MIN_S - TIME_EPS <= end - start <= SCREEN_MAX_S + TIME_EPS:
                continue
            before = [k for k in range(first) if start - times[k] <= SCREEN_CONTEXT_S + TIME_EPS]
            after = [k for k in range(last + 1, len(times))
                     if times[k] - end <= SCREEN_CONTEXT_S + TIME_EPS]
            if all(set(present[p]) & set(side) for p in pair for side in (before, after)):
                screens.append({
                    "players": list(pair), "start_s": float(start), "end_s": float(end),
                    "frames": [labeled[first], labeled[last]],
                    "before": [labeled[k] for k in before], "after": [labeled[k] for k in after],
                })
    return sorted(screens, key=lambda screen: (screen["start_s"], screen["players"]))


def score_screens(
    screens: Sequence[dict], players: dict, referees: dict, tracks: dict,
    iou_threshold: float = 0.5,
) -> list[dict]:
    """Whether both players of each screen keep their track.

    ``survived``: for both, the track that covered them last in the second before is the one that
    covers them first in the second after. ``lost``: another track, or none. If either wasn't
    tracked before, there was nothing to keep: ``not tracked before``, and it isn't scored.

    ``tracks`` are all tracks, whatever their role. One covers a player if they match one-to-one
    with IoU >= 0.5, among all labeled people, so that a referee's track stays with the referee.
    Gates 5 and 7 match only labeled players and the tracks shown as players.
    """
    nobody = (np.empty(0, dtype=np.int64), np.empty((0, 4)))
    covering: dict[int, dict[int, int]] = {}

    def cover(frame):
        if frame not in covering:
            covering[frame] = {}
            if frame in players and frame in tracks:
                (ids, boxes), (track_ids, track_boxes) = players[frame], tracks[frame]
                people = np.concatenate((boxes, referees.get(frame, nobody)[1]))
                covering[frame] = {int(ids[p]): int(track_ids[t]) for p, t in
                                   match_best_total(people, track_boxes, iou_threshold)
                                   if p < len(ids)}
        return covering[frame]

    def nearest(player, frames):
        return next((cover(f)[player] for f in frames if player in cover(f)), None)

    results = []
    for screen in screens:
        before = [nearest(player, reversed(screen["before"])) for player in screen["players"]]
        after = [nearest(player, screen["after"]) for player in screen["players"]]
        result = ("not tracked before" if None in before
                  else "survived" if before == after else "lost")
        results.append({key: screen[key] for key in ("players", "start_s", "end_s", "frames")}
                       | {"tracks_before": before, "tracks_after": after, "result": result})
    return results


def _idf1(sums: np.ndarray) -> np.ndarray:
    """Sums (..., [IDTP, labeled boxes, tracker boxes]) -> IDF1, as TrackEval writes it."""
    idtp, gt, tracker = sums[..., 0], sums[..., 1], sums[..., 2]
    value = idtp / np.maximum(1.0, idtp + 0.5 * (tracker - idtp) + 0.5 * (gt - idtp))
    return np.where(gt + tracker > 0, value, np.nan)


def _hota(sums: np.ndarray) -> np.ndarray:
    """Sums (..., [labeled boxes, tracker boxes, 19 x TP, 19 x association]) -> HOTA."""
    gt, tracker, parts = sums[..., 0], sums[..., 1], sums[..., 2:]
    tp, association = np.split(parts, 2, axis=-1)
    detection = tp / np.maximum(1, gt[..., None] + tracker[..., None] - tp)
    value = np.sqrt(detection * association / np.maximum(1, tp)).mean(axis=-1)
    return np.where(gt + tracker > 0, value, np.nan)


def tracking_blocks(
    data: dict, times: np.ndarray, referees: Sequence[dict], screens: Sequence[dict],
    iou_threshold: float,
) -> list[dict]:
    """What each 5 s of the clip adds to every number, so that the blocks can be resampled."""
    index = ((times - times[0] + TIME_EPS) // BLOCK_S).astype(int)
    count = int(index[-1]) + 1
    tp, association = _hota_parts(data)

    def total(per_frame):
        per_frame = np.asarray(per_frame, dtype=float)
        sums = np.zeros((count, *per_frame.shape[1:]))
        np.add.at(sums, index, per_frame)
        return sums.tolist()

    columns = {
        "frames": total(np.ones(len(times))),
        "gt_boxes": total([len(ids) for ids in data["gt_ids"]]),
        "tracker_boxes": total([len(ids) for ids in data["tracker_ids"]]),
        "idtp": total(_identity_parts(data, iou_threshold)),
        "idsw": total(_switches(data, iou_threshold)),
        "hota_tp": total(tp),
        "hota_association": total(association),
        "referee_boxes": total([row["boxes"] for row in referees]),
        "referees_shown_as_players": total([row["shown_as_player"] for row in referees]),
    }
    blocks = [{"start_s": float(times[0] + k * BLOCK_S),
               **{key: values[k] for key, values in columns.items()},
               "screens_scored": 0, "screens_survived": 0} for k in range(count)]
    for screen in screens:
        k = int((screen["start_s"] - times[0] + TIME_EPS) // BLOCK_S)
        block = blocks[min(max(k, 0), count - 1)]
        block["screens_scored"] += screen["result"] != "not tracked before"
        block["screens_survived"] += screen["result"] == "survived"
    return blocks


def block_statistics(blocks: Sequence[dict], frame_duration: float) -> dict[str, dict]:
    """``{summary key: {value, interval}}`` from the blocks alone."""
    def columns(*keys):
        return np.array([np.hstack([block[key] for key in keys]) for block in blocks], dtype=float)

    def per_minute(sums):
        switches, gt = sums[..., 0], sums[..., 1]
        return np.divide(switches, gt * frame_duration / 60, out=np.full(gt.shape, np.nan),
                         where=gt > 0)

    parts = {
        "IDF1": (columns("idtp", "gt_boxes", "tracker_boxes"), _idf1),
        "HOTA": (columns("gt_boxes", "tracker_boxes", "hota_tp", "hota_association"), _hota),
        "idsw_per_player_minute": (columns("idsw", "gt_boxes"), per_minute),
        "referees_shown_as_players": (
            columns("referees_shown_as_players", "referee_boxes"), _share),
        "screens_survived": (columns("screens_survived", "screens_scored"), _share),
    }
    return {key: {"value": float(statistic(units.sum(axis=0))),
                  "interval": resample_interval(units, statistic)}
            for key, (units, statistic) in parts.items()}


def tracking_policy_reasons(
    gt: Path, record: dict | None, video_sha256: str | None, labeled: Sequence[int],
    times: np.ndarray, processed: set[int], quarantine: frozenset[str], groups_file: Path,
    quarantine_file: Path,
) -> list[str]:
    """Why these scores don't measure held-out tracking accuracy; empty if they do."""
    reasons = [reason for reason in (_seed_reason(gt),) if reason]
    if record is None or record.get("format") != "mot":
        reasons.append(f"no valid import.json beside {gt}: nothing shows that a person corrected "
                       "this ground truth, or it changed since")
    else:
        group = record["group_id"]
        if group not in quarantine:
            reasons.append(f"group {group} is not in quarantine.yaml, so it may be in a training "
                           "set")
        if video_sha256 != record["video_sha256"]:
            reasons.append("tracks.json comes from another video than the ground truth "
                           f"({str(video_sha256)[:12]} instead of {record['video_sha256'][:12]})")
        reasons += _footage_reasons(
            record["video_sha256"], group,
            [(labeled[0], float(times[0])), (labeled[-1], float(times[-1]))],
            groups_file, quarantine_file)
    # Labeled frames that lie in a gap of MAX_STRIDE or more: no stride of the product leaves one.
    gaps = [set(range(f, f + MAX_STRIDE)) for f in range(labeled[0], labeled[-1] + 2 - MAX_STRIDE)]
    skipped = set().union(*(gap for gap in gaps if not gap & processed)) & set(labeled)
    if skipped:
        reasons.append(f"the tracker didn't process {len(skipped)} of the {len(labeled)} labeled "
                       f"frames, the first is {min(skipped)}: the run was cut short, or skips more "
                       "frames than the product does")
    return reasons


def run_tracking_eval(
    gt: Path,
    tracks: Path,
    out: Path | None = None,
    baseline: Path | None = None,
    include_all_roles: bool = False,
    observed_only: bool = False,
    gt_step: int = 1,
    frame_range: tuple[int, int] | None = None,
    iou_threshold: float = 0.5,
    quarantine_file: Path = QUARANTINE_FILE,
    groups_file: Path = GROUPS_FILE,
) -> dict:
    gt, tracks = Path(gt).resolve(), Path(tracks).resolve()
    record = corrected_import(gt)
    gt_frames, gt_info = load_gt_frames(gt)
    artifact = load_tracks(tracks)
    tracker_frames, timestamps, excluded = load_tracker_frames(
        artifact, include_all_roles, observed_only
    )
    first, last = frame_range or (record or {}).get("frame_range") or gt_info["range"]
    processed = sorted(tracker_frames)
    labeled = list(range(first, last + 1, gt_step))
    annotated = set(labeled)
    frames = [f for f in processed if f in annotated]
    if not frames:
        raise ValueError("tracks.json and the ground truth share no frames")
    frame_set = set(frames)
    data = build_trackeval_data(gt_frames, tracker_frames, frames)
    metrics = tracking_metrics(data, iou_threshold)
    steps = np.diff([timestamps[f] for f in frames if timestamps[f] is not None])
    fps = (artifact.get("video") or {}).get("fps")
    frame_duration = float(np.median(steps)) if len(steps) else (1 / fps if fps else None)
    player_minutes = data["num_gt_dets"] * frame_duration / 60 if frame_duration else None
    metrics["idsw_per_player_minute"] = _ratio(metrics["IDSW"], player_minutes)
    strides = np.diff(processed)
    labeled_times = _frame_times(timestamps, labeled, fps)
    times = labeled_times[np.isin(labeled, frames)]
    referee_frames, _ = load_gt_frames(gt, MOT_REFEREE_CLASS)
    referees = score_referees(gt_frames, referee_frames, artifact, frames)
    all_tracks, _, _ = load_tracker_frames(artifact, include_all_roles=True)
    screens = score_screens(find_screens(gt_frames, labeled, labeled_times), gt_frames,
                            referee_frames, all_tracks)
    blocks = tracking_blocks(data, times, referees, screens, iou_threshold)
    statistics = block_statistics(blocks, frame_duration)
    for key in ("IDF1", "HOTA", "idsw_per_player_minute"):
        if metrics[key] is not None and abs(statistics[key]["value"] - metrics[key]) > 1e-9:
            raise RuntimeError(f"The blocks add up to {key} {statistics[key]['value']}, TrackEval "
                               f"says {metrics[key]}: its definition changed")
    results = [screen["result"] for screen in screens]
    provenance = artifact.get("provenance") or {}
    reasons = tracking_policy_reasons(
        gt, record, provenance.get("video_sha256"), labeled, labeled_times, set(processed),
        load_quarantine(quarantine_file), groups_file, quarantine_file)
    report = {
        "report_version": TRACKING_REPORT_VERSION,
        "kind": "tracking",
        "created_utc": _utc_now(),
        "diagnostic": bool(reasons),
        "diagnostic_reasons": reasons,
        "warning": ("DIAGNOSTIC ONLY - not a valid tracking accuracy measurement: "
                    + "; ".join(reasons)) if reasons else None,
        "inputs": {
            "gt": str(gt),
            "gt_sha256": sha256_file(gt),
            "gt_rows": gt_info,
            "tracks": str(tracks),
            "tracks_sha256": sha256_file(tracks),
            "tracks_schema_version": artifact.get("schema_version"),
            "role_filter": "all" if include_all_roles else "player-or-unset",
            "observed_only": observed_only,
            "mot_class": MOT_PLAYER_CLASS,
            "gt_step": gt_step,
            "iou_threshold": iou_threshold,
            "video_sha256": provenance.get("video_sha256"),
            "weights_sha256": provenance.get("weights_sha256"),
        },
        "labels_import": record,
        "product_differences": _run_differences(provenance),
        "frames": {
            "evaluated": len(frames),
            "first": frames[0],
            "last": frames[-1],
            "tracker_stride": int(np.bincount(strides).argmax()) if len(strides) else None,
            "gt_range": [first, last],
            "gt_frames_without_tracker_output": len(annotated - set(processed)),
            "gt_boxes_not_evaluated": int(sum(len(ids) for f, (ids, _) in gt_frames.items()
                                              if f not in frame_set)),
            "frame_duration_s": frame_duration,
            "labeled_s": float(times[-1] - times[0]) + frame_duration,
        },
        "counts": {
            "gt_ids": data["num_gt_ids"],
            "tracker_ids": data["num_tracker_ids"],
            "gt_boxes": data["num_gt_dets"],
            "tracker_boxes": data["num_tracker_dets"],
            "tracker_boxes_excluded_by_role": excluded,
            "player_minutes": player_minutes,
        },
        "metrics": metrics,
        "referees": {
            "value": statistics["referees_shown_as_players"]["value"],
            **{key: sum(row[key] for row in referees) for key in referees[0]},
        },
        "screens": {
            "value": statistics["screens_survived"]["value"],
            "scored": len(results) - results.count("not tracked before"),
            "survived": results.count("survived"),
            "not_tracked_before": results.count("not tracked before"),
            "list": screens,
        },
        "blocks": blocks,
        "intervals": {key: value["interval"] for key, value in statistics.items()},
        "summary": metrics | {key: statistics[key]["value"] for key in
                              ("referees_shown_as_players", "screens_survived")},
    }
    return _finish(report, out, baseline)


# --------------------------------------------------------------------------- baselines


def compare_reports(current: dict, baseline: dict, baseline_path: str | None = None) -> dict:
    reasons = []
    if current.get("kind") != baseline.get("kind"):
        reasons.append(f"report kinds differ: {baseline.get('kind')} vs {current.get('kind')}")
    if bool(current.get("diagnostic")) != bool(baseline.get("diagnostic")):
        reasons.append("one report is diagnostic and the other is not")
    if current.get("kind") == "detection":
        for key in ("name", "images_sha256", "labels_sha256"):
            if (current.get("evalset") or {}).get(key) != (baseline.get("evalset") or {}).get(key):
                reasons.append(f"eval set {key} differs")
    elif current.get("kind") == "tracking":
        if current.get("report_version") != baseline.get("report_version"):
            reasons.append("report versions differ, so the screens were counted differently")
        if (current.get("inputs") or {}).get("gt_sha256") != (
            baseline.get("inputs") or {}
        ).get("gt_sha256"):
            reasons.append("ground truth differs")
        if (current.get("frames") or {}).get("evaluated") != (
            baseline.get("frames") or {}
        ).get("evaluated"):
            reasons.append("number of evaluated frames differs (stride or range)")
    deltas = {}
    base_summary, summary = baseline.get("summary") or {}, current.get("summary") or {}
    for key, value in summary.items():
        old = base_summary.get(key)
        if isinstance(value, bool) or isinstance(old, bool):
            continue
        if isinstance(value, (int, float)) and isinstance(old, (int, float)):
            deltas[key] = {"baseline": old, "current": value, "delta": value - old}
        elif key in base_summary:
            deltas[key] = {"baseline": old, "current": value, "delta": None}
    model = baseline.get("model") or baseline.get("inputs") or {}
    return {"path": baseline_path, "weights_sha256": model.get("weights_sha256"),
            "comparable": not reasons, "reasons": reasons, "deltas": deltas}


def _finish(report: dict, out: Path | None, baseline: Path | None) -> dict:
    if baseline is not None:
        baseline = Path(baseline)
        previous = json.loads(baseline.read_text(encoding="utf-8"))
        report["baseline"] = compare_reports(report, previous, str(baseline.resolve()))
    report = _clean(report)
    if out is not None:
        write_report(out, report)
    return report


# --------------------------------------------------------------------------- CLI


def _format_headline(report: dict) -> str:
    lines = []
    if report.get("warning"):
        lines.append(report["warning"])
    summary = report["summary"]
    if report["kind"] == "detection":
        for name, result in report["classes"].items():
            op = result["operating_point"]
            sizes = ", ".join(
                f"{b} {v['recall']:.3f}" if v["recall"] is not None else f"{b} n/a"
                for b, v in op["by_size"].items()
            )
            lines.append(
                f"{name}: AP50 {_fmt(result['ap50'])} AP50-95 {_fmt(result['ap50_95'])} | "
                f"op@{op['threshold']:.2f} P {_fmt(op['precision'])} R {_fmt(op['recall'])} "
                f"F1 {_fmt(op['f1'])} (floor met: {op['recall_floor_met']}) | recall {sizes}"
            )
        chosen = report["chosen"]
        lines.append(
            f"chosen threshold {chosen['threshold']:g} ({chosen['origin']}): recall "
            f"{_fmt(chosen['recall']['value'])}, far side {_fmt(chosen['recall_far']['value'])}, "
            f"precision {_fmt(chosen['precision']['value'])}" if chosen else
            "No chosen threshold (--threshold product or --threshold-from): gates 1 to 3 can't "
            "read this report"
        )
    else:
        keys = ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "Frag",
                "idsw_per_player_minute")
        lines.append(" ".join(f"{key} {_fmt(summary.get(key))}" for key in keys))
        screens, referees = report["screens"], report["referees"]
        lines.append(f"screens survived {screens['survived']} of {screens['scored']} | referee "
                     f"boxes shown as players {referees['shown_as_player']} of {referees['boxes']}")
    if report["product_differences"]:
        lines.append("NOTE: not the product's settings: "
                     + "; ".join(report["product_differences"]))
    if report.get("baseline"):
        comparable = report["baseline"]["comparable"]
        lines.append(f"baseline comparable: {comparable} {report['baseline']['reasons'] or ''}")
    return "\n".join(lines)


def _fmt(value) -> str:
    if value is None:
        return "n/a"
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def _parse_pair(text: str) -> tuple[str, float]:
    name, _, value = text.partition("=")
    if name not in CLASS_NAMES or not value:
        raise argparse.ArgumentTypeError("expected CLASS=VALUE, e.g. player=0.9")
    return name, float(value)


def user_path(text: str) -> Path:
    """A path argument; PowerShell passes ``~`` on as it is."""
    return Path(text).expanduser()


def main(argv: Sequence[str] | None = None):
    parser = argparse.ArgumentParser(description="Detection and tracking evaluation")
    commands = parser.add_subparsers(dest="command", required=True)

    detect = commands.add_parser("detect", help="Detector eval on a named eval set")
    detect.add_argument("--evalset", required=True, help="Manifest name in tracking/evalsets/")
    detect.add_argument("--weights", type=user_path, required=True)
    detect.add_argument("--out", type=user_path, required=True)
    detect.add_argument("--baseline", type=user_path)
    threshold = detect.add_mutually_exclusive_group()
    threshold.add_argument("--threshold", choices=["product"],
                           help="Gates 1 to 3 at the product's own threshold")
    threshold.add_argument("--threshold-from", type=user_path, metavar="REPORT",
                           help="Gates 1 to 3 at the threshold of a pick-threshold report")
    detect.add_argument("--diagnostic", action="store_true",
                        help="Allow non-quarantined or uncorrected sets; marks the report")
    detect.add_argument("--imgsz", type=int, default=1280)
    detect.add_argument("--device", default="cpu")
    detect.add_argument("--nms", action="store_true", help="Use the one-to-many head + NMS")
    detect.add_argument("--person-as-player", action="store_true",
                        help="Stock COCO weights: model 'person' -> player; GT referee -> player")
    detect.add_argument("--size-edges", default="100,150", help="1080p-equivalent px edges")
    detect.add_argument("--min-conf", type=float, default=0.001)
    detect.add_argument("--max-det", type=int, default=100)
    detect.add_argument("--recall-floor", type=_parse_pair, action="append",
                        help="CLASS=VALUE (default player=0.9)")

    pick = commands.add_parser(
        "pick-threshold", help="Choose the threshold on the val/ part of our own training set")
    pick.add_argument("--dataset", type=user_path, required=True,
                      help="Folder written by tracking.datasets.own_games")
    pick.add_argument("--weights", type=user_path, required=True)
    pick.add_argument("--out", type=user_path, required=True)
    pick.add_argument("--imgsz", type=int, default=1280)
    pick.add_argument("--device", default="cpu")
    pick.add_argument("--diagnostic", action="store_true",
                      help="Allow uncorrected labels; no gate accepts the result")

    track = commands.add_parser("track", help="Tracker eval against MOT gt.txt")
    track.add_argument("--gt", type=user_path, required=True)
    track.add_argument("--tracks", type=user_path, required=True)
    track.add_argument("--out", type=user_path, required=True)
    track.add_argument("--baseline", type=user_path)
    track.add_argument("--all-roles", action="store_true", help="Score non-player roles too")
    track.add_argument("--observed-only", action="store_true")
    track.add_argument("--gt-step", type=int, default=1, help="GT annotated every N frames")
    track.add_argument("--frames", help="FIRST:LAST 0-based frame indices (default: GT range)")
    track.add_argument("--iou", type=float, default=0.5)

    args = parser.parse_args(argv)
    if args.command == "detect":
        low, high = (float(value) for value in args.size_edges.split(","))
        config = DetectionEvalConfig(
            size_edges_px=(low, high),
            min_conf=args.min_conf,
            max_det=args.max_det,
            recall_floors=tuple(args.recall_floor) if args.recall_floor
            else DetectionEvalConfig().recall_floors,
        )
        report = run_detection_eval(
            args.evalset, args.weights, args.out, args.diagnostic, args.baseline, config,
            args.imgsz, args.device, args.nms, args.person_as_player,
            threshold=args.threshold or args.threshold_from,
        )
    elif args.command == "pick-threshold":
        report = pick_threshold(args.dataset, args.weights, args.out, args.diagnostic, args.imgsz,
                                args.device)
        print(f"Threshold {report['threshold']:g} on {report['dataset']['images']} pictures"
              + ("" if report["recall_floor_met"] else
                 f". No threshold finds {report['recall_floor']:.0%} of the players there")
              + (f". DIAGNOSTIC ONLY: {'; '.join(reasons)}"
                 if (reasons := report["diagnostic_reasons"]) else ""))
        print(f"Report written to {args.out}")
        return
    else:
        frame_range = None
        if args.frames:
            first, last = (int(value) for value in args.frames.split(":"))
            frame_range = (first, last)
        report = run_tracking_eval(
            args.gt, args.tracks, args.out, args.baseline, args.all_roles, args.observed_only,
            args.gt_step, frame_range, args.iou,
        )
    print(_format_headline(report))
    print(f"Report written to {args.out}")


if __name__ == "__main__":
    main()
