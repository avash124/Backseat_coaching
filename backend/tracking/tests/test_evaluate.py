import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from tracking.config import DetectorConfig, TrackerConfig
from tracking.datasets import own_games
from tracking.datasets.common import dataset_sha256
from tracking.evaluate import (
    BLOCK_S,
    PRODUCT_SETTINGS,
    DetectionEvalConfig,
    EvalPolicyError,
    ImageRecord,
    _format_headline,
    block_statistics,
    choose_operating_point,
    coco_average_precision,
    compute_detection_metrics,
    far_side,
    find_screens,
    match_detections,
    pick_threshold,
    resample_interval,
    run_detection_eval,
    run_tracking_eval,
    score_chosen,
    score_referees,
    score_screens,
)
from tracking.labeling import (
    export_tracks,
    parse_yolo_text,
    read_mot,
    write_corrected_labels,
    write_corrected_tracks,
)


def record(gt, width=100, height=100):
    return ImageRecord(Path("x.jpg"), "t001-b", width, height,
                       np.asarray(gt, float).reshape(-1, 5))


def preds(*rows):
    return np.asarray(rows, float).reshape(-1, 6)


# --------------------------------------------------------------------------- AP


def test_ap_perfect_prediction():
    ap = coco_average_precision([record([[0, 10, 10, 30, 50]])],
                                [preds([10, 10, 30, 50, 0.9, 0])], [0], 100)
    assert ap[0] == {"ap50": pytest.approx(1.0), "ap50_95": pytest.approx(1.0)}


def test_ap_false_positive_ranked_above_true_positive():
    # Precision is 0.5 when recall reaches 1, and the envelope is 0.5 everywhere.
    ap = coco_average_precision(
        [record([[0, 10, 10, 30, 50]])],
        [preds([60, 60, 80, 90, 0.9, 0], [10, 10, 30, 50, 0.8, 0])],
        [0],
        100,
    )
    assert ap[0]["ap50"] == pytest.approx(0.5)


def test_ap_half_recall_uses_101_point_interpolation():
    ap = coco_average_precision(
        [record([[0, 10, 10, 30, 50], [0, 60, 10, 80, 50]])],
        [preds([10, 10, 30, 50, 0.9, 0])],
        [0],
        100,
    )
    assert ap[0]["ap50"] == pytest.approx(51 / 101)


def test_ap50_95_counts_iou_thresholds_met():
    # IoU 0.62 passes the 0.50, 0.55 and 0.60 thresholds: 3 of 10.
    ap = coco_average_precision([record([[0, 0, 0, 10, 10]])],
                                [preds([0, 0, 10, 6.2, 0.9, 0])], [0], 100)
    assert ap[0]["ap50"] == pytest.approx(1.0)
    assert ap[0]["ap50_95"] == pytest.approx(0.3)


def test_ap_is_none_without_ground_truth_and_zero_without_predictions():
    ap = coco_average_precision([record([[0, 10, 10, 30, 50]])],
                                [preds([10, 10, 30, 50, 0.9, 0])], [0, 1], 100)
    assert ap[1] == {"ap50": None, "ap50_95": None}
    ap = coco_average_precision([record([[0, 10, 10, 30, 50]])], [preds()], [0], 100)
    assert ap[0] == {"ap50": 0.0, "ap50_95": 0.0}


def _ap101(conf, is_tp, n_gt):
    order = np.argsort(-conf, kind="mergesort")
    tp = is_tp[order].astype(float)
    cum_tp, cum_fp = np.cumsum(tp), np.cumsum(1 - tp)
    recall, precision = cum_tp / n_gt, cum_tp / (cum_tp + cum_fp)
    for i in range(len(precision) - 1, 0, -1):
        precision[i - 1] = max(precision[i - 1], precision[i])
    picks = np.searchsorted(recall, np.linspace(0, 1, 101), side="left")
    return np.mean([precision[i] if i < len(precision) else 0.0 for i in picks])


def test_sweep_matching_agrees_with_cocoeval_on_random_data():
    rng = np.random.default_rng(7)
    records, predictions, confs, hits, n_gt = [], [], [], [], 0
    for _ in range(25):
        xy = rng.uniform(0, 400, (6, 2))
        gt = np.column_stack((np.zeros(6), xy, xy + rng.uniform(20, 80, (6, 2))))
        noisy = gt[:, 1:] + rng.normal(0, 6, (6, 4))
        false = np.column_stack((rng.uniform(0, 400, (3, 2)),) * 2) + [0, 0, 30, 60]
        boxes = np.vstack((noisy, false))
        conf = rng.uniform(0.01, 1, len(boxes))
        records.append(record(gt, 500, 500))
        predictions.append(np.column_stack((boxes, conf, np.zeros(len(boxes)))))
        matches = match_detections(gt[:, 1:], boxes, conf, 0.5)
        confs.append(conf)
        hits.append(matches >= 0)
        n_gt += len(gt)
    coco = coco_average_precision(records, predictions, [0], 100)[0]["ap50"]
    assert coco == pytest.approx(_ap101(np.concatenate(confs), np.concatenate(hits), n_gt))


def test_matching_is_confidence_greedy_one_to_one():
    gt = np.array([[0, 0, 10, 10], [5, 0, 15, 10]], float)
    boxes = np.array([[4, 0, 14, 10], [0, 0, 10, 10], [0, 0, 10, 10]], float)
    matches = match_detections(gt, boxes, np.array([0.9, 0.8, 0.7]), 0.5)
    # The top prediction takes its best-IoU GT (index 1); duplicates become false positives.
    assert matches.tolist() == [1, 0, -1]


# --------------------------------------------------------------------------- sweep / sizes


SWEEP_CONFIG = DetectionEvalConfig(thresholds=(0.25, 0.5, 0.75, 0.85),
                                   report_thresholds=(0.5,), recall_floors=())


def _sweep_case():
    gt = [[0, 0, 0, 10, 20], [0, 20, 0, 30, 20], [0, 40, 0, 50, 20], [0, 60, 0, 70, 20]]
    prediction = preds(
        [0, 0, 10, 20, 0.9, 0], [20, 0, 30, 20, 0.8, 0], [80, 50, 90, 70, 0.7, 0],
        [40, 0, 50, 20, 0.4, 0], [80, 80, 90, 99, 0.3, 0],
    )
    return [record(gt)], [prediction]


def test_threshold_sweep_counts():
    records, predictions = _sweep_case()
    result = compute_detection_metrics(records, predictions, ["player"], SWEEP_CONFIG)["player"]
    rows = {row["threshold"]: row for row in result["sweep"]}
    assert (rows[0.25]["tp"], rows[0.25]["fp"], rows[0.25]["fn"]) == (3, 2, 1)
    assert rows[0.25]["precision"] == pytest.approx(0.6)
    assert rows[0.25]["recall"] == pytest.approx(0.75)
    assert rows[0.5]["f1"] == pytest.approx(4 / 7)
    assert (rows[0.75]["tp"], rows[0.75]["fp"]) == (2, 0)
    assert rows[0.85]["recall"] == pytest.approx(0.25)
    assert result["at_thresholds"]["0.50"]["tp"] == 2


def test_operating_point_rule():
    records, predictions = _sweep_case()
    sweep = compute_detection_metrics(records, predictions, ["player"],
                                      SWEEP_CONFIG)["player"]["sweep"]
    met = choose_operating_point(sweep, 0.7)
    assert met["threshold"] == 0.25 and met["recall_floor_met"] is True
    # Unreachable floor: unconstrained max F1; 0.25 and 0.75 tie at 2/3 -> higher threshold.
    missed = choose_operating_point(sweep, 0.9)
    assert missed["threshold"] == 0.75 and missed["recall_floor_met"] is False
    assert choose_operating_point(sweep, None)["recall_floor_met"] is None


def test_size_buckets_use_1080p_equivalent_heights():
    # 540-px-tall frame: heights 40/60/90 px are 80/120/180 at 1080p -> small/medium/large.
    gt = [[0, 0, 0, 20, 40], [0, 100, 0, 120, 60], [0, 200, 0, 240, 90]]
    prediction = preds([0, 0, 20, 40, 0.9, 0], [200, 0, 240, 90, 0.9, 0],
                       [400, 0, 420, 55, 0.9, 0])
    config = DetectionEvalConfig(thresholds=(0.5,), report_thresholds=(0.5,))
    result = compute_detection_metrics([record(gt, 960, 540)], [prediction], ["player"], config)
    sizes = result["player"]["operating_point"]["by_size"]
    assert {k: (v["gt"], v["tp"], v["fp"]) for k, v in sizes.items()} == {
        "small": (1, 1, 0), "medium": (1, 0, 1), "large": (1, 1, 0),
    }
    assert sizes["medium"]["recall"] == 0.0 and sizes["medium"]["precision"] == 0.0
    edges = DetectionEvalConfig(size_edges_px=(70.0, 150.0), thresholds=(0.5,),
                                report_thresholds=(0.5,))
    resized = compute_detection_metrics([record(gt, 960, 540)], [prediction], ["player"], edges)
    assert resized["player"]["operating_point"]["by_size"]["small"]["gt"] == 0


# --------------------------------------------------------------------------- eval sets


FILM, OTHER_FILM = "a" * 64, "b" * 64
START_S = {"t001-a": 0, "t001-b": 100, "t002-b": 200}
# A player (10, 10, 40, 90) and a referee (60, 20, 90, 95) in a picture of 120 x 100.
LABELS = "0 0.208333 0.500000 0.250000 0.800000\n1 0.625000 0.575000 0.250000 0.750000\n"


def _registry(tmp_path, quarantined):
    """Three groups of one film, 100 s each."""
    evalsets = tmp_path / "evalsets"
    evalsets.mkdir(exist_ok=True)
    (evalsets / "quarantine.yaml").write_text(f"groups: [{', '.join(quarantined)}]\n")
    (evalsets / "groups.yaml").write_text("groups:\n" + "".join(
        f"  {group}: {{video: film.mp4, video_sha256: {FILM}, start_s: {start}, "
        f"end_s: {start + 100}, use: {'evaluation' if group in quarantined else 'training'}}}\n"
        for group, start in START_S.items()))
    return evalsets


def _evalset(tmp_path, name="t001-b", groups=("t001-b",), status="corrected",
             quarantined=("t001-b",), image_groups=None):
    evalsets = _registry(tmp_path, quarantined)
    images, corrected = tmp_path / name / "images", tmp_path / name / "corrected"
    images.mkdir(parents=True, exist_ok=True)
    stems = [f"{group}_{index:07d}" for index, group in
             enumerate(image_groups or [groups[0]] * 2)]
    for stem in stems:
        cv2.imwrite(str(images / f"{stem}.jpg"), np.zeros((100, 120, 3), np.uint8))
    (tmp_path / name / "batch.json").write_text(json.dumps({
        "video": {"sha256": FILM},
        "frames": [{"image": f"{stem}.jpg", "frame_index": k,
                    "timestamp_s": START_S[stem.split("_")[0]] + 5.0 * k}
                   for k, stem in enumerate(stems)],
    }))
    write_corrected_labels(
        corrected, {s: parse_yolo_text(LABELS) for s in stems if s.startswith(groups[0])},
        kind="review", names=["player", "referee"], group_id=groups[0], source={})
    for stem in stems:
        (corrected / "labels" / f"{stem}.txt").write_text(LABELS)
    (evalsets / f"{name}.yaml").write_text(
        f"name: {name}\ngroups: [{', '.join(groups)}]\nimages: {name}/images\n"
        f"labels: {name}/corrected/labels\nlabels_status: {status}\n"
    )
    return evalsets


def perfect_predictor(paths):
    return [preds([10, 10, 40, 90, 0.9, 0], [60, 20, 90, 95, 0.8, 1]) for _ in paths]


def _run(tmp_path, evalsets, name="t001-b", **kwargs):
    return run_detection_eval(
        name, tmp_path / "missing.pt", predictor=kwargs.pop("predictor", perfect_predictor),
        evalsets_dir=evalsets, base_dir=tmp_path,
        quarantine_file=evalsets / "quarantine.yaml", groups_file=evalsets / "groups.yaml",
        **kwargs,
    )


def test_quarantined_corrected_set_gives_a_valid_report(tmp_path):
    evalsets = _evalset(tmp_path)
    report = _run(tmp_path, evalsets, out=tmp_path / "report.json")
    assert report["diagnostic"] is False and report["warning"] is None
    assert report["summary"]["player.ap50"] == pytest.approx(1.0)
    assert report["summary"]["referee.op.recall"] == pytest.approx(1.0)
    assert json.loads((tmp_path / "report.json").read_text())["kind"] == "detection"


def test_evaluation_checks_groups_inherited_from_an_earlier_run(tmp_path):
    evalsets = _evalset(tmp_path)
    (tmp_path / "best.pt").write_bytes(b"weights")
    (tmp_path / "resolved_config.json").write_text(json.dumps({
        "dataset": {"training_groups": ["t001-b"]}}))
    with pytest.raises(EvalPolicyError, match="trained on"):
        run_detection_eval("t001-b", tmp_path / "best.pt", predictor=perfect_predictor,
                           evalsets_dir=evalsets, base_dir=tmp_path,
                           quarantine_file=evalsets / "quarantine.yaml",
                           groups_file=evalsets / "groups.yaml")


def test_weights_of_unknown_origin_are_not_scored_as_held_out(tmp_path):
    evalsets = _evalset(tmp_path)
    (tmp_path / "found-somewhere.pt").write_bytes(b"weights")

    def run(**kwargs):
        return run_detection_eval(
            "t001-b", tmp_path / "found-somewhere.pt", predictor=perfect_predictor,
            evalsets_dir=evalsets, base_dir=tmp_path,
            quarantine_file=evalsets / "quarantine.yaml", groups_file=evalsets / "groups.yaml",
            **kwargs)

    with pytest.raises(EvalPolicyError, match="nobody recorded") as error:
        run()
    assert "tracking.registry add-local-run" in str(error.value)
    assert "--diagnostic" in str(error.value)
    assert run(diagnostic=True)["diagnostic"]


def test_held_out_batch_must_include_every_sampled_picture(tmp_path):
    evalsets = _evalset(tmp_path)
    batch = tmp_path / "t001-b" / "batch.json"
    info = json.loads(batch.read_text())
    info["frames"].append({"image": "t001-b_0000002.jpg", "frame_index": 2,
                           "timestamp_s": START_S["t001-b"] + 10})
    batch.write_text(json.dumps(info))
    with pytest.raises(EvalPolicyError, match="missing"):
        _run(tmp_path, evalsets)


def test_non_quarantined_set_requires_diagnostic(tmp_path):
    evalsets = _evalset(tmp_path, quarantined=())
    with pytest.raises(EvalPolicyError, match="quarantine"):
        _run(tmp_path, evalsets)
    report = _run(tmp_path, evalsets, diagnostic=True)
    assert report["diagnostic"] is True
    assert "quarantine" in report["diagnostic_reasons"][0]
    assert report["warning"].startswith("DIAGNOSTIC ONLY")


def test_prelabels_require_diagnostic(tmp_path):
    evalsets = _evalset(tmp_path, status="prelabel")
    with pytest.raises(EvalPolicyError, match="pre-labels") as error:
        _run(tmp_path, evalsets)
    # What to do, in this order: the review page, then two lines in the manifest. The folder is
    # written as in the manifest: a full path would put the user's name into a public file.
    steps = ["python -m tracking.review.frames --batch t001-b)", str(evalsets / "t001-b.yaml"),
             "labels: t001-b/corrected/labels", "labels_status: corrected"]
    places = [str(error.value).find(step) for step in steps]
    assert -1 not in places and places == sorted(places)


def test_a_corrected_set_must_point_to_the_corrected_labels(tmp_path):
    evalsets = _evalset(tmp_path)
    manifest = evalsets / "t001-b.yaml"
    manifest.write_text(manifest.read_text().replace("t001-b/corrected/labels", "t001-b/labels"))
    shutil.copytree(tmp_path / "t001-b/corrected/labels", tmp_path / "t001-b/labels")
    with pytest.raises(EvalPolicyError) as error:
        _run(tmp_path, evalsets)
    assert "'labels: t001-b/corrected/labels'" in str(error.value)
    assert str(manifest) in str(error.value)
    shutil.rmtree(tmp_path / "t001-b" / "corrected")  # nothing to point to
    with pytest.raises(EvalPolicyError, match="no valid import.json"):
        _run(tmp_path, evalsets)


def test_eval_set_contents_are_checked(tmp_path):
    evalsets = _evalset(tmp_path, image_groups=["t001-b", "t001-a"])
    with pytest.raises(ValueError, match="not in the manifest"):
        _run(tmp_path, evalsets, diagnostic=True)
    with pytest.raises(ValueError, match="must match"):
        _run(tmp_path, evalsets, name="../t001-b")
    evalsets = _evalset(tmp_path, name="t002-b", groups=("t002-b",), quarantined=("t002-b",))
    next((tmp_path / "t002-b" / "corrected" / "labels").glob("*.txt")).unlink()
    with pytest.raises(ValueError, match="label file"):
        _run(tmp_path, evalsets, name="t002-b", diagnostic=True)


def test_person_as_player_merges_referees_for_stock_weights(tmp_path):
    evalsets = _evalset(tmp_path)

    def stock_predictor(paths):  # a COCO model only knows 'person' (mapped to player)
        return [preds([10, 10, 40, 90, 0.9, 0], [60, 20, 90, 95, 0.8, 0]) for _ in paths]

    report = _run(tmp_path, evalsets, predictor=stock_predictor, person_as_player=True)
    assert list(report["classes"]) == ["player"]
    assert report["classes"]["player"]["gt_boxes"] == 4  # 2 players + 2 merged referees
    assert report["summary"]["player.op.recall"] == pytest.approx(1.0)


def test_baseline_deltas(tmp_path):
    evalsets = _evalset(tmp_path)
    _run(tmp_path, evalsets, out=tmp_path / "base.json")

    def miss_referee(paths):
        return [preds([10, 10, 40, 90, 0.9, 0]) for _ in paths]

    report = _run(tmp_path, evalsets, predictor=miss_referee, baseline=tmp_path / "base.json")
    baseline = report["baseline"]
    assert baseline["comparable"] is True
    assert baseline["deltas"]["player.ap50"]["delta"] == pytest.approx(0.0)
    assert baseline["deltas"]["referee.ap50"]["delta"] == pytest.approx(-1.0)


# --------------------------------------------------------------------------- tracking


FPS = 10


def _write_tracks(path, assign, frames=range(20), extra=None):
    """assign(frame, player) -> tracker id for GT player 0 (top) and 1 (bottom)."""
    payload = []
    for f in frames:
        tracks = [
            {"track_id": assign(f, p), "bbox_xyxy": [10.0 + 5 * f, 10.0 + 190 * p,
                                                      40.0 + 5 * f, 90.0 + 190 * p],
             "confidence": 0.9, "class_id": 0, "observed": True, "role": "player"}
            for p in (0, 1)
        ]
        tracks += extra(f) if extra else []
        payload.append({"frame_index": f, "timestamp_s": f / FPS, "tracks": tracks})
    path.write_text(json.dumps({"schema_version": "1.1",
                                "video": {"width": 640, "height": 360, "fps": FPS},
                                "frames": payload}))
    return path


def _write_gt(path, frames=range(20)):
    lines = [
        f"{f + 1},{p + 1},{10 + 5 * f},{10 + 190 * p},30,80,1,1,1"
        for f in frames for p in (0, 1)
    ]
    path.write_text("\n".join(lines) + "\n")
    return path


def _clip(tmp_path, group="t001-b", frame_range=(0, 19), start_s=100.0):
    """Ground truth on frames 0 to 19 that a person corrected, and a perfect run on it."""
    evalsets = _registry(tmp_path, ("t001-b",))
    gt = tmp_path / "corrected" / "gt.txt"
    write_corrected_tracks(gt, read_mot(_write_gt(tmp_path / "raw.txt")).tolist(), kind="review",
                           group_id=group, video_sha256=FILM, frame_range=frame_range, source={})
    tracks = _write_tracks(tmp_path / "tracks.json", lambda f, p: 7 + 2 * p,
                           range(frame_range[0], frame_range[1] + 1))
    artifact = json.loads(tracks.read_text())
    artifact["provenance"] = {"video_sha256": FILM, "weights_sha256": "c" * 64}
    for frame in artifact["frames"]:
        frame["timestamp_s"] += start_s
    tracks.write_text(json.dumps(artifact))
    return gt, tracks, {"quarantine_file": evalsets / "quarantine.yaml",
                        "groups_file": evalsets / "groups.yaml"}


def test_perfect_tracks_score_one(tmp_path):
    gt, tracks, files = _clip(tmp_path)
    report = run_tracking_eval(gt, tracks, tmp_path / "report.json", **files)
    metrics = report["metrics"]
    for key in ("HOTA", "DetA", "AssA", "IDF1", "MOTA"):
        assert metrics[key] == pytest.approx(1.0), key
    assert metrics["IDSW"] == 0 and metrics["Frag"] == 0
    assert report["diagnostic"] is False
    assert report["frames"]["evaluated"] == 20


def test_id_swap_is_counted(tmp_path):
    gt = _write_gt(tmp_path / "gt.txt")
    tracks = _write_tracks(tmp_path / "tracks.json",
                           lambda f, p: 7 + 2 * (p if f < 10 else 1 - p))
    metrics = run_tracking_eval(gt, tracks)["metrics"]
    assert metrics["IDSW"] == 2  # both GT players change tracker id once
    assert metrics["IDF1"] == pytest.approx(0.5)
    assert metrics["DetA"] == pytest.approx(1.0)
    assert metrics["AssA"] < 1.0 and metrics["HOTA"] < 1.0
    # 40 GT boxes x 0.1 s = 4 player-seconds = 1/15 player-minute.
    assert metrics["idsw_per_player_minute"] == pytest.approx(2 / (4 / 60))


def test_stride_scores_only_processed_frames(tmp_path):
    gt = _write_gt(tmp_path / "gt.txt")
    tracks = _write_tracks(tmp_path / "tracks.json", lambda f, p: p, frames=range(0, 20, 2))
    report = run_tracking_eval(gt, tracks)
    assert report["frames"]["evaluated"] == 10
    assert report["frames"]["tracker_stride"] == 2
    assert report["frames"]["gt_frames_without_tracker_output"] == 10
    assert report["frames"]["frame_duration_s"] == pytest.approx(0.2)
    assert report["frames"]["labeled_s"] == pytest.approx(2.0)  # 0.0 to 1.8, and 0.2 for the last
    assert report["metrics"]["HOTA"] == pytest.approx(1.0)


def test_non_player_roles_are_excluded_by_default(tmp_path):
    gt = _write_gt(tmp_path / "gt.txt")

    def referee(f):
        return [{"track_id": 50, "bbox_xyxy": [500.0, 100.0, 530.0, 180.0], "confidence": 0.9,
                 "class_id": 1, "observed": True, "role": "referee"}]

    tracks = _write_tracks(tmp_path / "tracks.json", lambda f, p: p, extra=referee)
    default = run_tracking_eval(gt, tracks)
    assert default["metrics"]["MOTA"] == pytest.approx(1.0)
    assert default["counts"]["tracker_boxes_excluded_by_role"] == 20
    everyone = run_tracking_eval(gt, tracks, include_all_roles=True)
    assert everyone["metrics"]["CLR_FP"] == 20


def test_self_export_round_trip_is_perfect_and_flagged_as_seed(tmp_path):
    tracks = _write_tracks(tmp_path / "tracks.json",
                           lambda f, p: 7 + 2 * (p if f < 10 else 1 - p))
    export_tracks(tracks, tmp_path / "seed", "t001-a")
    report = run_tracking_eval(tmp_path / "seed" / "gt" / "gt.txt", tracks)
    assert report["metrics"]["HOTA"] == pytest.approx(1.0)
    assert report["metrics"]["IDSW"] == 0
    assert report["diagnostic"] is True and "seed" in report["diagnostic_reasons"][0]


def test_tracking_baseline_comparison(tmp_path):
    gt = _write_gt(tmp_path / "gt.txt")
    good = _write_tracks(tmp_path / "good.json", lambda f, p: p)
    run_tracking_eval(gt, good, tmp_path / "base.json")
    swapped = _write_tracks(tmp_path / "swap.json", lambda f, p: p if f < 10 else 1 - p)
    report = run_tracking_eval(gt, swapped, baseline=tmp_path / "base.json")
    assert report["baseline"]["comparable"] is True
    assert report["baseline"]["deltas"]["IDSW"]["delta"] == 2
    assert report["baseline"]["deltas"]["IDF1"]["delta"] == pytest.approx(-0.5)


# --------------------------------------------------------------------------- corrected labels only


def test_labels_changed_after_the_import_are_refused(tmp_path):
    evalsets = _evalset(tmp_path)
    assert _run(tmp_path, evalsets)["labels_import"]["kind"] == "review"
    label = next((tmp_path / "t001-b" / "corrected" / "labels").glob("*.txt"))
    label.write_text(LABELS + "0 0.5 0.5 0.1 0.1\n")
    with pytest.raises(EvalPolicyError, match="changed since"):
        _run(tmp_path, evalsets)
    label.write_text(LABELS)
    # "corrected" in the manifest alone isn't enough either.
    (tmp_path / "t001-b" / "corrected" / "import.json").unlink()
    with pytest.raises(EvalPolicyError, match="nothing shows that a person"):
        _run(tmp_path, evalsets)


def test_a_class_nobody_labeled_is_not_scored_as_held_out(tmp_path):
    evalsets = _evalset(tmp_path)
    record_file = tmp_path / "t001-b" / "corrected" / "import.json"
    record = json.loads(record_file.read_text())
    record_file.write_text(json.dumps(record | {"export_names": ["player"]}))
    with pytest.raises(EvalPolicyError, match="nobody labeled .*referee"):
        _run(tmp_path, evalsets)
    assert _run(tmp_path, evalsets, diagnostic=True)["diagnostic"]


def test_labels_of_another_group_or_pictures_of_other_film_are_refused(tmp_path):
    evalsets = _evalset(tmp_path)
    batch = tmp_path / "t001-b" / "batch.json"
    data = json.loads(batch.read_text())
    data["frames"][1]["timestamp_s"] = 50.0  # that second belongs to the training group t001-a
    batch.write_text(json.dumps(data))
    with pytest.raises(EvalPolicyError, match="footage: .*t001-a"):
        _run(tmp_path, evalsets)
    batch.unlink()
    with pytest.raises(EvalPolicyError, match="which film"):
        _run(tmp_path, evalsets)
    evalsets = _evalset(tmp_path)
    record_file = tmp_path / "t001-b" / "corrected" / "import.json"
    record_file.write_text(record_file.read_text().replace("t001-b", "t002-b"))
    with pytest.raises(EvalPolicyError, match="imported for group t002-b"):
        _run(tmp_path, evalsets)


def test_manifest_paths_expand_the_home_folder(tmp_path, monkeypatch):
    evalsets = _evalset(tmp_path)
    manifest = evalsets / "t001-b.yaml"
    manifest.write_text(manifest.read_text().replace(": t001-b/", ": ~/t001-b/"))
    for variable in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(variable, str(tmp_path))
    report = run_detection_eval(
        "t001-b", tmp_path / "missing.pt", predictor=perfect_predictor, evalsets_dir=evalsets,
        base_dir=tmp_path / "elsewhere", quarantine_file=evalsets / "quarantine.yaml",
        groups_file=evalsets / "groups.yaml")
    assert report["diagnostic"] is False


def test_labeled_balls_do_not_disturb_player_scores(tmp_path):
    evalsets = _evalset(tmp_path)
    plain = _run(tmp_path, evalsets, threshold="product")
    corrected = tmp_path / "t001-b" / "corrected"
    rows = {p.stem: parse_yolo_text(LABELS + "2 0.5 0.1 0.05 0.05\n")
            for p in (corrected / "labels").glob("*.txt")}
    write_corrected_labels(corrected, rows, kind="review", group_id="t001-b", source={},
                           names=["player", "referee", "basketball"])
    with_ball = _run(tmp_path, evalsets, threshold="product")
    assert with_ball["diagnostic"] is False
    assert with_ball["summary"] == plain["summary"]
    assert with_ball["chosen"] == plain["chosen"]


# --------------------------------------------------------------------------- chosen threshold


def test_far_side_is_the_smallest_third_with_its_ties():
    # 7 boxes: the cut is the ceil(7 / 3) = 3rd smallest, 50; the fourth is as tall.
    mask, cut = far_side(np.array([80.0, 50, 40, 50, 90, 50 + 1e-9, 70]))
    assert cut == 50 and mask.tolist() == [False, True, True, True, False, True, False]
    # 1, 2 and 3 boxes: ceil(n / 3) = 1, the smallest.
    assert far_side(np.array([70.0]))[0].tolist() == [True]
    assert far_side(np.array([70.0, 60]))[0].tolist() == [False, True]
    assert far_side(np.array([70.0, 60, 65]))[0].tolist() == [False, True, False]
    assert far_side(np.array([70.0, 70]))[0].tolist() == [True, True]
    mask, cut = far_side(np.array([]))
    assert len(mask) == 0 and cut is None


def test_chosen_rates_by_hand():
    # Picture 1, 100 px high: players 20, 40 and 60 px tall, scaled by 1080 / 100 = 10.8 to 216,
    # 432 and 648. Picture 2, 200 px high: 40, 90 and 100 px tall, scaled by 5.4 to 216, 486 and
    # 540. Six boxes, so the cut is the 2nd smallest, 216: both boxes of 216 belong to it.
    first = record([[0, 0, 0, 10, 20], [0, 20, 0, 30, 40], [0, 40, 0, 50, 60], [1, 60, 0, 70, 20]])
    second = ImageRecord(Path("y.jpg"), "t001-b", 200, 200, np.array(
        [[0, 0, 0, 20, 40], [0, 40, 0, 60, 90], [0, 80, 0, 100, 100]], float))
    boxes = [
        np.array([[0, 0, 10, 20, 0.9], [20, 0, 30, 40, 0.5], [40, 0, 50, 60, 0.49]]),
        np.array([[40, 0, 60, 90, 0.8], [80, 0, 100, 100, 0.7], [150, 150, 170, 199, 0.6]]),
    ]
    chosen = score_chosen([first, second], boxes, 0.5)
    # Picture 1 finds 2 of 3 (0.49 is below, 0.5 counts), picture 2 finds 2 of 3 and draws one
    # box on nobody. Far side: found in picture 1, missed in picture 2.
    assert chosen["far_cut_px"] == pytest.approx(216)
    assert (chosen["recall"]["count"], chosen["recall"]["of"]) == (4, 6)
    assert (chosen["recall_far"]["count"], chosen["recall_far"]["of"]) == (1, 2)
    assert (chosen["precision"]["count"], chosen["precision"]["of"]) == (4, 5)
    assert chosen["recall_far"]["value"] == 0.5 and chosen["precision"]["value"] == 0.8
    # Two pictures: a resample holds the first twice, the second twice, or both.
    assert chosen["recall_far"]["interval"] == [0.0, 1.0]
    assert chosen["precision"]["interval"] == pytest.approx([2 / 3, 1.0])


def test_chosen_rates_equal_the_sweep_at_that_threshold(tmp_path):
    rng = np.random.default_rng(3)

    def noisy(paths):
        return [np.column_stack((rng.normal([10, 10, 40, 90], 6, (5, 4)),
                                 rng.uniform(0.3, 0.7, 5), np.zeros(5))) for _ in paths]

    evalsets = _evalset(tmp_path)
    report = _run(tmp_path, evalsets, predictor=noisy, threshold="product")
    at = report["classes"]["player"]["at_thresholds"]["0.50"]
    assert report["chosen"]["threshold"] == TrackerConfig().track_threshold == 0.5
    assert report["chosen"]["origin"] == "product"
    assert at["tp"] > 0 and at["fp"] > 0
    assert (at["recall"], at["precision"]) == (
        report["chosen"]["recall"]["value"], report["chosen"]["precision"]["value"])
    assert report["summary"]["player.chosen.recall"] == at["recall"]
    assert _run(tmp_path, evalsets)["chosen"] is None


def test_the_products_threshold_needs_the_products_image_size(tmp_path):
    evalsets = _evalset(tmp_path)
    report = _run(tmp_path, evalsets, threshold="product", imgsz=DetectorConfig().imgsz)
    assert report["product_differences"] == []
    for size in (640, 1920):
        with pytest.raises(EvalPolicyError, match=f"1280, not {size}"):
            _run(tmp_path, evalsets, threshold="product", imgsz=size, diagnostic=True)
    # Without the product's threshold it is a candidate, and the report says so.
    report = _run(tmp_path, evalsets, imgsz=640)
    assert report["product_differences"] == ["detector.imgsz is 640, in the product 1280"]
    assert "NOTE: not the product's settings: detector.imgsz is 640" in _format_headline(report)


def _training_set(tmp_path, corrected=True):
    """Built by the real builder from a batch of ten frames: the last two become val."""
    evalsets = _registry(tmp_path, ("t001-b",))
    batch = tmp_path / "batch"
    (batch / "images").mkdir(parents=True)
    frames = []
    for k in range(10):
        stem = f"t001-a_{k:07d}"
        cv2.imwrite(str(batch / "images" / f"{stem}.jpg"), np.full((100, 120, 3), k, np.uint8))
        frames.append({"image": f"{stem}.jpg", "frame_index": k, "timestamp_s": 9.0 * k})
    (batch / "batch.json").write_text(json.dumps({
        "kind": "labeling_batch", "group_id": "t001-a", "prelabel": {"status": "prelabel"},
        "video": {"sha256": FILM, "fps": 30.0}, "frames": frames}))
    (batch / "data.yaml").write_text("names: [player, referee]\n")
    rows = {Path(frame["image"]).stem: parse_yolo_text(LABELS) for frame in frames}
    (batch / "labels").mkdir()
    for stem in rows:
        (batch / "labels" / f"{stem}.txt").write_text(LABELS)
    if corrected:
        write_corrected_labels(batch / "corrected", rows, kind="review", group_id="t001-a",
                               names=["player", "referee"], source={})
    spec = own_games.BuildSpec(license="own", inputs=[{
        "group": "t001-a", "images": batch / "images",
        "labels": [batch / "corrected" if corrected else batch]}])
    dataset = tmp_path / "dataset"
    own_games.build(spec, dataset, allow_pseudo_labels=not corrected,
                    quarantine_path=evalsets / "quarantine.yaml",
                    groups_path=evalsets / "groups.yaml")
    return dataset, evalsets


def _weights(tmp_path):
    """Weights whose run says that they learned from the training group."""
    path = tmp_path / "run" / "best.pt"
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(b"model")
    (path.parent / "resolved_config.json").write_text(json.dumps({
        "dataset": {"training_groups": ["t001-a"]}}))
    return path


def sure_at_062(paths):
    """Finds the player with confidence 0.62 and draws a wrong box with 0.42."""
    return [preds([10, 10, 40, 90, 0.62, 0], [90, 0, 110, 60, 0.42, 0]) for _ in paths]


def test_threshold_comes_from_the_training_set(tmp_path):
    dataset, evalsets = _training_set(tmp_path)
    weights, chosen = _weights(tmp_path), tmp_path / "threshold.json"
    quarantine = evalsets / "quarantine.yaml"
    picked = pick_threshold(dataset, weights, chosen, predictor=sure_at_062,
                            quarantine_file=quarantine)
    # Up to 0.40 the wrong box is drawn too: F1 = 2 / 3. From 0.45 to 0.60 F1 is 1, and ties go to
    # the higher threshold. From 0.65 on nobody is found.
    assert picked["threshold"] == 0.6 and picked["recall_floor_met"] is True
    assert picked["dataset"]["images"] == 2 and picked["diagnostic"] is False

    _evalset(tmp_path)

    def run(**kwargs):
        return run_detection_eval(
            "t001-b", weights, predictor=sure_at_062, evalsets_dir=evalsets, base_dir=tmp_path,
            quarantine_file=quarantine, groups_file=evalsets / "groups.yaml", threshold=chosen,
            **kwargs)

    report = run()
    assert (report["chosen"]["threshold"], report["chosen"]["origin"]) == (0.6, "pick-threshold")
    assert report["chosen"]["recall"]["value"] == report["chosen"]["precision"]["value"] == 1.0
    with pytest.raises(EvalPolicyError, match="image size"):
        run(imgsz=960)
    with pytest.raises(EvalPolicyError, match="--nms"):
        run(nms=True)
    # The threshold's own group is held out later.
    _registry(tmp_path, ("t001-a", "t001-b"))
    with pytest.raises(EvalPolicyError, match="held out now"):
        run()
    weights.write_bytes(b"another model")
    with pytest.raises(EvalPolicyError, match="other weights"):
        run(diagnostic=True)


def test_pick_threshold_refuses_what_it_must(tmp_path):
    weights = _weights(tmp_path)
    dataset, evalsets = _training_set(tmp_path, corrected=False)
    quarantine = evalsets / "quarantine.yaml"

    def pick(**kwargs):
        return pick_threshold(dataset, weights, tmp_path / "threshold.json",
                              predictor=sure_at_062, quarantine_file=quarantine, **kwargs)

    with pytest.raises(EvalPolicyError, match="nobody corrected"):
        pick()
    assert pick(diagnostic=True)["diagnostic"] is True
    with pytest.raises(EvalPolicyError, match="threshold: .*nobody corrected"):
        run_detection_eval(
            "t001-b", weights, predictor=sure_at_062, evalsets_dir=_evalset(tmp_path),
            base_dir=tmp_path, quarantine_file=quarantine,
            groups_file=evalsets / "groups.yaml", threshold=tmp_path / "threshold.json")
    # A held-out group is refused even for a diagnosis.
    _registry(tmp_path, ("t001-a",))
    with pytest.raises(EvalPolicyError, match="held-out groups"):
        pick(diagnostic=True)
    _registry(tmp_path, ())
    manifest = dataset / "dataset_manifest.json"
    manifest.write_text(manifest.read_text().replace('"own-games"', '"merged"'))
    with pytest.raises(EvalPolicyError, match="our own"):
        pick(diagnostic=True)


def test_a_dataset_numbers_its_classes_itself(tmp_path):
    # Here class 1 is the player, and the model finds only the box of class 0, a referee.
    dataset, evalsets = _training_set(tmp_path)
    config = dataset / "data.yaml"
    config.write_text(config.read_text().replace("- player\n- referee", "- referee\n- player"))
    manifest = dataset / "dataset_manifest.json"
    data = json.loads(manifest.read_text()) | {"dataset_sha256": dataset_sha256(dataset)}
    manifest.write_text(json.dumps(data))
    picked = pick_threshold(dataset, _weights(tmp_path), predictor=sure_at_062,
                            quarantine_file=evalsets / "quarantine.yaml")
    assert picked["recall_floor_met"] is False
    assert {row["tp"] for row in picked["sweep"]} == {0}


# --------------------------------------------------------------------------- referees


def _boxes(*rows):
    """(id, x1, y1, x2, y2) rows -> (ids, boxes), as load_gt_frames gives them."""
    rows = np.array(rows, float).reshape(-1, 5)
    return rows[:, 0].astype(int), rows[:, 1:]


def test_referees_shown_as_players_by_hand():
    a, b, far = (0, 0, 10, 20), (4, 0, 14, 20), (100, 0, 110, 20)

    def shown(players, referees, *tracks):
        artifact = {"frames": [{"frame_index": 0, "tracks": [
            {"track_id": k, "bbox_xyxy": list(box), "role": role, "observed": observed}
            for k, (role, box, observed) in enumerate(tracks)]}]}
        row, = score_referees({0: _boxes(*players)}, {0: _boxes(*referees)}, artifact, [0])
        return row["boxes"], row["shown_as_player"], row["shown_as_unknown"], row["not_tracked"]

    # Followed, but as a player; also if the tracker filled the box in itself.
    assert shown([], [(9, *a)], ("player", a, True)) == (1, 1, 0, 0)
    assert shown([], [(9, *a)], ("player", a, False)) == (1, 1, 0, 0)
    assert shown([], [(9, *a)], ("referee", a, True)) == (1, 0, 0, 0)
    assert shown([], [(9, *a)], ("unknown", a, True)) == (1, 0, 1, 0)
    # Older files have no roles: every track was a player.
    assert shown([], [(9, *a)], (None, a, True)) == (1, 1, 0, 0)
    # Nobody tracked the second referee: in the total, not as shown. The same with no track at all.
    assert shown([], [(8, *a), (9, *far)], ("player", a, True)) == (2, 1, 0, 1)
    assert shown([], [(9, *a)]) == (1, 0, 0, 1)
    # A referee stands 4 px beside a player, IoU 6 / 14 = 0.43, and only the player is tracked. The
    # track 1 px off the player overlaps the referee by 7 / 13 = 0.54, but the player takes it.
    assert shown([(1, *a)], [(9, *b)], ("player", (1, 0, 11, 20), True)) == (1, 0, 0, 1)
    # Both tracked: the pairs with the best total IoU.
    assert shown([(1, *a)], [(9, *b)], ("referee", b, True), ("player", a, True)) == (1, 0, 0, 0)
    # Two tracks on the same spot: a tie goes to the equal role.
    assert shown([], [(9, *a)], ("player", a, True), ("referee", a, True)) == (1, 0, 0, 0)


# --------------------------------------------------------------------------- screens


def _players(overlap, count, hidden_1=(), hidden_2=()):
    """Player 1 stands still, player 2 covers half of them in the frames of ``overlap``."""
    return {f: _boxes(*([] if f in hidden_1 else [(1, 0, 0, 20, 40)]),
                      *([] if f in hidden_2 else
                        [(2, 10, 0, 30, 40) if f in overlap else (2, 100, 0, 120, 40)]))
            for f in range(count)}


def _screens(players, count, fps=30):
    found = find_screens(players, list(range(count)), np.arange(count) / fps)
    return [tuple(screen["frames"]) for screen in found]


def test_screen_lasts_between_a_fifth_of_a_second_and_three():
    # A frame lasts until the next: at 30 fps, 6 frames are 0.2 s and 90 frames 3 s.
    for length, expected in ((5, []), (6, [(40, 45)]), (90, [(40, 129)]), (91, [])):
        assert _screens(_players(range(40, 40 + length), 200), 200) == expected, length
    # In seconds, not frames: at 60 fps it takes 12.
    assert _screens(_players(range(80, 91), 200), 200, fps=60) == []
    assert _screens(_players(range(80, 92), 200), 200, fps=60) == [(80, 91)]


def test_screen_needs_half_of_the_smaller_box():
    # Boxes are 20 px wide. Shifted by 10 px, exactly half is covered; by 11 px, less.
    players = _players(range(40, 60), 100)
    for shift, expected in ((10, [(40, 59)]), (11, [])):
        for f in range(40, 60):
            players[f] = _boxes((1, 0, 0, 20, 40), (2, shift, 0, shift + 20, 40))
        assert _screens(players, 100) == expected
    # Half of the smaller box, whatever the size of the other.
    for f in range(40, 60):
        players[f] = _boxes((1, 0, 0, 200, 400), (2, 190, 0, 210, 40))
    assert _screens(players, 100) == [(40, 59)]


def test_short_breaks_are_joined():
    # 14 frames apart are 0.47 s: one screen. 15 frames are 0.5 s: two.
    assert _screens(_players([*range(40, 50), *range(64, 74)], 120), 120) == [(40, 73)]
    assert _screens(_players([*range(40, 50), *range(65, 75)], 120), 120) == [(40, 49), (65, 74)]
    # The breaks count: 2 x 40 frames and 14 between them are 94 frames, more than 3 s.
    assert _screens(_players([*range(40, 80), *range(94, 134)], 200), 200) == []


def test_player_without_a_box_in_the_middle_of_a_screen():
    # Neither head nor torso can be seen for 8 frames, so there is no box: still one screen.
    players = _players(range(40, 60), 120, hidden_2=range(46, 54))
    found = find_screens(players, list(range(120)), np.arange(120) / 30)
    assert [screen["frames"] for screen in found] == [[40, 59]]
    shown = {f: (ids + 6, boxes) for f, (ids, boxes) in players.items()}
    assert [s["result"] for s in score_screens(found, players, {}, shown)] == ["survived"]
    # Hidden for 15 frames, half a second: two screens.
    players = _players(range(40, 75), 120, hidden_2=range(50, 65))
    assert _screens(players, 120) == [(40, 49), (65, 74)]


def test_both_players_need_a_box_in_the_second_before_and_after():
    # The overlap is frames 40 to 49, so it lasts until frame 50 begins. Within a second before:
    # frames 10 to 39. Within a second after: frames 50 to 80.
    for seen, expected in ((10, [(40, 49)]), (9, [])):
        hidden = [f for f in range(40) if f != seen]
        assert _screens(_players(range(40, 50), 120, hidden_2=hidden), 120) == expected
    for seen, expected in ((80, [(40, 49)]), (81, [])):
        hidden = [f for f in range(50, 120) if f != seen]
        assert _screens(_players(range(40, 50), 120, hidden_1=hidden), 120) == expected


def test_screen_results_by_hand():
    players = _players(range(40, 50), 100)
    found = find_screens(players, list(range(100)), np.arange(100) / 30)

    def result(track_1, track_2, stride=1):
        shown = {}
        for f in range(0, 100, stride):
            tracks = np.array([-1 if t is None else t for t in (track_1(f), track_2(f))])
            shown[f] = tracks[tracks >= 0], players[f][1][tracks >= 0]
        screen, = score_screens(found, players, {}, shown)
        return screen["result"]

    assert result(lambda f: 7, lambda f: 8) == "survived"
    assert result(lambda f: 7, lambda f: 8, stride=2) == "survived"
    # The numbers change hands, or only one of them is new.
    assert result(lambda f: 7 if f < 45 else 8, lambda f: 8 if f < 45 else 7) == "lost"
    assert result(lambda f: 7, lambda f: 8 if f < 45 else 9) == "lost"
    # Lost for good, or found again within a second (by frame 50 + 30), or later.
    assert result(lambda f: 7, lambda f: 8 if f < 45 else None) == "lost"
    assert result(lambda f: 7, lambda f: 8 if f < 45 or f >= 80 else None) == "survived"
    assert result(lambda f: 7, lambda f: 8 if f < 45 or f > 80 else None) == "lost"
    # Only the last track before and the first one after count.
    assert result(lambda f: 99 if 40 <= f < 50 else 7, lambda f: 8) == "survived"
    assert result(lambda f: 6 if f < 30 else 7, lambda f: 8 if f < 60 else 9) == "survived"
    # Nobody followed player 2 before the screen: there was nothing to keep.
    assert result(lambda f: 7, lambda f: None if f < 45 else 8) == "not tracked before"


def test_the_track_of_a_referee_does_not_cover_a_player():
    # Player 2 has no track of their own. A referee stands close by (IoU 0.6) and has track 9.
    players = _players(range(40, 50), 100)
    referees = {f: _boxes((5, 105, 0, 125, 40)) for f in range(100)}
    tracks = {f: _boxes((7, 0, 0, 20, 40), (9, 105, 0, 125, 40)) for f in range(100)}
    found = find_screens(players, list(range(100)), np.arange(100) / 30)
    assert [s["result"] for s in score_screens(found, players, referees, tracks)] == [
        "not tracked before"]
    # Without that referee it is a track on player 2, only not a good one.
    assert [s["result"] for s in score_screens(found, players, {}, tracks)] == ["survived"]


# --------------------------------------------------------------------------- blocks and intervals


def _random_clip(tmp_path, seed):
    """23 s of a messy run: noise, misses, numbers that change; 4 players and a referee."""
    rng = np.random.default_rng(seed)
    rows, payload = [], []
    number = {p: p for p in range(5)}
    for f in range(23 * FPS):
        tracks = []
        for p in range(5):
            x, y = 60 * p + 20 * np.sin(f / 9 + p), 40 + 10 * p
            if rng.random() < 0.95:
                rows.append((f + 1, p + 1, x, y, 40, 80, 1, 2 if p == 4 else 1, 1))
            if rng.random() < 0.03:
                number[p] = max(number.values()) + 1
            if rng.random() < 0.85:
                dx, dy = rng.normal(0, 6, 2)
                tracks.append({
                    "track_id": number[p], "role": "referee" if p == 4 and f % 3 else "player",
                    "bbox_xyxy": [x + dx, y + dy, x + dx + 40, y + dy + 80]})
        payload.append({"frame_index": f, "timestamp_s": f / FPS, "tracks": tracks})
    gt, tracks = tmp_path / "gt.txt", tmp_path / "tracks.json"
    gt.write_text("\n".join(",".join(str(v) for v in row) for row in rows))
    tracks.write_text(json.dumps({"video": {"width": 640, "height": 360, "fps": FPS},
                                  "frames": payload}))
    return gt, tracks


@pytest.mark.parametrize("seed", [5, 6, 7])
def test_all_blocks_together_give_the_reported_numbers(tmp_path, seed):
    report = run_tracking_eval(*_random_clip(tmp_path, seed))
    metrics, blocks = report["metrics"], report["blocks"]
    assert metrics["IDSW"] > 3 and 0.2 < metrics["HOTA"] < 0.9  # a clip that tests something
    assert [block["start_s"] for block in blocks] == [0, 5, 10, 15, 20]
    assert [block["frames"] for block in blocks] == [50, 50, 50, 50, 30]
    for key, name in (("idtp", "IDTP"), ("idsw", "IDSW")):
        assert sum(block[key] for block in blocks) == metrics[name]
    together = block_statistics(blocks, report["frames"]["frame_duration_s"])
    # Counts come out to the last bit; HOTA adds up fractions in another order than TrackEval.
    assert together["IDF1"]["value"] == metrics["IDF1"]
    assert together["idsw_per_player_minute"]["value"] == metrics["idsw_per_player_minute"]
    assert together["HOTA"]["value"] == pytest.approx(metrics["HOTA"], abs=1e-12)
    assert together["referees_shown_as_players"]["value"] == report["referees"]["value"]
    assert report["referees"]["boxes"] == sum(block["referee_boxes"] for block in blocks) > 0
    for key in ("IDF1", "HOTA", "idsw_per_player_minute", "referees_shown_as_players"):
        low, high = report["intervals"][key]
        assert low < together[key]["value"] < high, key


def test_a_switch_belongs_to_the_block_of_its_frame(tmp_path):
    # 12 s at 10 fps. The numbers change hands at frame 70 (7.0 s), in the second block of 5 s.
    frames = range(120)
    gt = _write_gt(tmp_path / "gt.txt", frames)
    tracks = _write_tracks(tmp_path / "tracks.json", lambda f, p: p if f < 70 else 1 - p, frames)
    blocks = run_tracking_eval(gt, tracks)["blocks"]
    assert BLOCK_S == 5.0 and [block["idsw"] for block in blocks] == [0, 2, 0]
    assert [block["gt_boxes"] for block in blocks] == [100, 100, 40]
    # Whole clip: each player belongs to the number of its first 70 of 120 frames.
    assert [block["idtp"] for block in blocks] == [100, 40, 0]


def test_a_track_is_only_preferred_right_after_it_covered_the_player(tmp_path):
    # Frame 0: track 1. In frame 2 track 1 is 4 px off the player and track 2 exactly on them. If
    # track 1 also covered them in frame 1 it keeps them; if it was elsewhere, track 2 gets them.
    gt, tracks = tmp_path / "gt.txt", tmp_path / "tracks.json"
    gt.write_text("".join(f"{f},1,0,0,20,40,1,1,1\n" for f in (1, 2, 3)))
    on, near, far = [0, 0, 20, 40], [4, 0, 24, 40], [200, 0, 220, 40]
    for middle, switches in ((on, 0), (far, 1)):
        frames = [[(1, on)], [(1, middle)], [(1, near), (2, on)]]
        tracks.write_text(json.dumps({"video": {"fps": FPS}, "frames": [
            {"frame_index": f, "timestamp_s": f / FPS,
             "tracks": [{"track_id": i, "bbox_xyxy": box} for i, box in found]}
            for f, found in enumerate(frames)]}))
        report = run_tracking_eval(gt, tracks)
        assert report["metrics"]["IDSW"] == report["blocks"][0]["idsw"] == switches


def test_a_screen_is_counted_in_a_whole_report(tmp_path):
    # 10 fps. Player 2 steps in front of player 1 in frames 60 to 69 (6.0 to 7.0 s, second block).
    # The tracker swaps their numbers there.
    players = _players(range(60, 70), 120)
    gt, tracks = tmp_path / "gt.txt", tmp_path / "tracks.json"
    gt.write_text("\n".join(
        f"{f + 1},{i},{x1},{y1},{x2 - x1},{y2 - y1},1,1,1" for f, (ids, boxes) in players.items()
        for i, (x1, y1, x2, y2) in zip(ids, boxes)))

    def score(swap, role="player"):
        frames = [{"frame_index": f, "timestamp_s": f / FPS, "tracks": [
            {"track_id": int(3 - i if swap and f >= 65 else i), "bbox_xyxy": box.tolist(),
             "role": "player" if i == 1 else role}
            for i, box in zip(ids, boxes)]} for f, (ids, boxes) in players.items()]
        tracks.write_text(json.dumps({"video": {"fps": FPS}, "frames": frames}))
        report = run_tracking_eval(gt, tracks)
        blocks = report["blocks"]
        assert [block["screens_scored"] for block in blocks] == [0, 1, 0]
        assert report["intervals"]["screens_survived"] is None  # one block alone
        # Player 2 is lost to gates 5 and 7 without the role, but not to the screens.
        assert report["metrics"]["CLR_FN"] == (0 if role == "player" else 120)
        return report["screens"]["value"], [block["screens_survived"] for block in blocks]

    assert score(swap=False) == (1.0, [0, 1, 0])
    assert score(swap=True) == (0.0, [0, 0, 0])
    # A lost role is not a lost identity, and it doesn't hide a lost one either.
    for role in ("unknown", "referee"):
        assert score(swap=False, role=role) == (1.0, [0, 1, 0])
        assert score(swap=True, role=role) == (0.0, [0, 0, 0])


def test_interval_by_hand():
    def share(sums):
        return np.divide(sums[..., 0], sums[..., 1], out=np.full(sums.shape[:-1], np.nan),
                         where=sums[..., 1] > 0)

    # Two units, 1 of 1 and 0 of 1. A quarter of all resamples is 0, half 0.5, a quarter 1.
    assert resample_interval(np.array([[1.0, 1], [0, 1]]), share) == [0.0, 1.0]
    # Always the same share: no width.
    assert resample_interval(np.array([[1.0, 2], [2, 4], [3, 6]]), share) == [0.5, 0.5]
    # A fixed seed: the same twice.
    units = np.random.default_rng(0).integers(1, 9, (30, 2)).astype(float)
    assert resample_interval(units, share) == resample_interval(units, share)
    # One unit alone holds something to count: no interval, whatever its value.
    assert resample_interval(np.array([[1.0, 2], [0, 0], [0, 0]]), share) is None


# --------------------------------------------------------------------------- tracking policy


def _reasons(gt, tracks, files):
    report = run_tracking_eval(gt, tracks, **files)
    assert report["diagnostic"] is bool(report["diagnostic_reasons"])
    return " | ".join(report["diagnostic_reasons"])


def test_tracking_report_needs_corrected_held_out_labels_of_this_video(tmp_path):
    gt, tracks, files = _clip(tmp_path)
    assert _reasons(gt, tracks, files) == ""
    original = tracks.read_text()
    tracks.write_text(original.replace(FILM, OTHER_FILM))
    assert "another video" in _reasons(gt, tracks, files)
    # Cut short: the run ends at frame 9 of 0 to 19.
    artifact = json.loads(original)
    artifact["frames"] = artifact["frames"][:10]
    tracks.write_text(json.dumps(artifact))
    assert "didn't process 10 of the 20 labeled frames" in _reasons(gt, tracks, files)
    # Every second frame is what the product does with fast film, whichever comes first. Every
    # third is not: it leaves out 12 frames in pairs (and one alone at an end, which may happen).
    for start, stride, reason in ((0, 2, ""), (1, 2, ""), (0, 3, "didn't process 12 of the 20"),
                                  (1, 3, "didn't process 12 of the 20")):
        artifact["frames"] = json.loads(original)["frames"][start::stride]
        tracks.write_text(json.dumps(artifact))
        reasons = _reasons(gt, tracks, files)
        assert reason in reasons if reason else reasons == "", (start, stride)
    gt.write_text(gt.read_text() + "1,9,1,1,5,5,1,1,1\n")
    assert "changed since" in _reasons(gt, tracks, files)


def test_training_footage_is_no_held_out_clip(tmp_path):
    gt, tracks, files = _clip(tmp_path, group="t001-a", start_s=0.0)
    assert "t001-a is not in quarantine" in _reasons(gt, tracks, files)
    # The same seconds of film, called held out: the registry knows better.
    gt, tracks, files = _clip(tmp_path, group="t001-b", start_s=0.0)
    assert "footage:" in _reasons(gt, tracks, files)


def test_frames_checked_as_empty_belong_to_the_clip(tmp_path):
    # Somebody checked frames 0 to 29, and nobody is in the last ten. The tracker draws two boxes
    # in each: 40 right boxes, 20 wrong ones. IDF1 = 40 / (40 + 20 / 2) = 0.8.
    gt, tracks, files = _clip(tmp_path, frame_range=(0, 29))
    report = run_tracking_eval(gt, tracks, **files)
    assert report["frames"]["evaluated"] == 30 and report["diagnostic"] is False
    assert report["metrics"]["IDF1"] == pytest.approx(0.8)


def test_a_run_with_other_settings_than_the_product_says_so(tmp_path):
    gt, tracks, files = _clip(tmp_path)
    artifact = json.loads(tracks.read_text())

    def differences(court=None, **changes):
        settings = {part: config.model_dump() | changes.get(part, {})
                    for part, config in PRODUCT_SETTINGS.items()}
        artifact["provenance"] |= settings | {"court": court}
        tracks.write_text(json.dumps(artifact))
        report = run_tracking_eval(gt, tracks, **files)
        assert report["diagnostic"] is False  # a candidate may differ on purpose
        return report["product_differences"]

    assert differences() == []
    assert differences(detector={"device": "0", "batch_size": 1}) == []  # the same boxes
    assert differences(detector={"imgsz": 640}, tracker={"pan_correction": True},
                       postprocess={"stitch_max_gap_s": 1.0}) == [
        "detector.imgsz is 640, in the product 1280",
        "tracker.pan_correction is True, in the product False",
        "postprocess.stitch_max_gap_s is 1.0, in the product 0.0"]
    assert "court outline" in differences(court={"points": []})[0]
    del artifact["provenance"]["tracker"]
    tracks.write_text(json.dumps(artifact))
    report = run_tracking_eval(gt, tracks, **files)
    assert "doesn't say with which tracker settings" in report["product_differences"][0]


def test_older_tracking_reports_counted_screens_differently(tmp_path):
    gt, tracks, files = _clip(tmp_path)
    base = tmp_path / "base.json"
    report = run_tracking_eval(gt, tracks, base, **files)
    assert report["report_version"] == "2"
    assert run_tracking_eval(gt, tracks, baseline=base, **files)["baseline"]["comparable"]
    base.write_text(json.dumps(json.loads(base.read_text()) | {"report_version": "1"}))
    baseline = run_tracking_eval(gt, tracks, baseline=base, **files)["baseline"]
    assert not baseline["comparable"] and "report versions differ" in baseline["reasons"][0]


def test_baseline_names_its_model(tmp_path):
    gt, tracks, files = _clip(tmp_path)
    run_tracking_eval(gt, tracks, tmp_path / "base.json", **files)
    report = run_tracking_eval(gt, tracks, baseline=tmp_path / "base.json", **files)
    assert report["baseline"]["weights_sha256"] == "c" * 64
    evalsets = _evalset(tmp_path)
    kwargs = {"weights": _weights(tmp_path), "predictor": perfect_predictor, "base_dir": tmp_path,
              "evalsets_dir": evalsets, "quarantine_file": evalsets / "quarantine.yaml",
              "groups_file": evalsets / "groups.yaml"}
    first = run_detection_eval("t001-b", out=tmp_path / "d.json", **kwargs)
    second = run_detection_eval("t001-b", baseline=tmp_path / "d.json", **kwargs)
    assert first["model"]["weights_sha256"] is not None
    assert second["baseline"]["weights_sha256"] == first["model"]["weights_sha256"]
