"""The eight accuracy gates: one command prints them and saves them as JSON.

    python -m tracking.gates --out FILE [--detection REPORT] [--tracking REPORT] [--cost REPORT]

``--detection`` is a report of ``tracking.evaluate detect``, ``--tracking`` one of
``tracking.evaluate track``. How every number is defined stands in evaluate.py. Each gate is
``pass``, ``fail`` or ``not measured``, with its number, spread in the clip, target and reason. The
spread shows how unevenly the number is spread over this film. It is no margin of error: it is too
narrow for that.

A number that rests on too little film neither passes nor fails. The limits stand below as
constants, each with its reason, and were fixed before any result was seen.

A missing or diagnostic report is never a pass, and a report isn't taken at its word:

- Gates 1 to 3 are counted again from the labels on disk and the boxes in the report. The set must
  still be held out and corrected, and its labels and pictures the ones that were scored. The
  threshold must still be the product's, at the product's image size, or follow from a
  ``pick-threshold`` report whose training set is still there, unchanged and free of held-out
  groups.
- Gates 4 to 7 are scored again from the ground truth and tracks.json.

If anything differs, or can't be checked, the gate is not measured and says why. Settings that
aren't the product's defaults are only pointed out: a candidate may differ on purpose.

What can't be noticed: boxes in a report that no model produced. Only running the model again would
show that.

The cost report (gate 8)
------------------------
What the GPU job returned for one full game on the live site (see remote/job.py), plus the length
of the film. Modal keeps the job's answer for a while under the id in ``jobs.modal_call_id``::

    python -c "import json, modal; print(json.dumps(modal.FunctionCall.from_id('ID').get()))"

Save that as a file and add ``"film_s"``, the length of the uploaded film in seconds as any video
player shows it. Read are only::

    {"status": "succeeded", "gpu_seconds": 900.0, "usd_per_gpu_hour": 1.0581,
     "est_cost_usd": 0.2645, "video": {"duration_s": 3600.0}, "film_s": 3601.0}

``video.duration_s`` is how much film the job analyzed. The job doesn't say whether it was told to
stop early, which is why ``film_s`` is needed: a run that covers less than 99% of the film was cut
off, and a film under 40 minutes isn't a full game.
"""

from __future__ import annotations

import argparse
import json
import textwrap
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from tracking.config import DetectorConfig, TrackerConfig
from tracking.evaluate import (
    EVALSETS_DIR,
    REPORT_VERSION,
    TIME_EPS,
    DetectionEvalConfig,
    _clean,
    _utc_now,
    evalset_footage_reasons,
    evalset_policy_reasons,
    load_evalset,
    load_evalset_images,
    load_threshold_set,
    product_differences,
    read_threshold_report,
    run_tracking_eval,
    score_chosen,
    user_path,
    write_report,
)
from tracking.footage import GROUPS_FILE
from tracking.labeling import (
    BACKEND_DIR,
    QUARANTINE_FILE,
    corrected_import,
    load_quarantine,
    sha256_file,
)

PASS, FAIL, NOT_MEASURED = "pass", "fail", "not measured"
MIN_GAME_S = 40 * 60  # the playing time alone is 32 minutes in high school, 40 in college
MIN_COVERED = 0.99  # of the film; its sound can be a little longer than its picture

# The least evidence a number needs to pass or fail. Fixed before any result was seen.
# Gates 1 to 3. Neighboring pictures look alike, so a few good moments could carry a set with fewer.
# The smallest held-out set, g001-b, has 26 and must be able to count.
MIN_PICTURES = 20
# Then one player moves the recall by at most a point, and the far third still has 34.
MIN_PLAYER_BOXES = 100
# Gates 4 to 7. The clip to label is 60 s long; this leaves room for a cut at its ends and is still
# ten blocks of 5 s. In a few seconds hardly any track has a chance to break.
MIN_CLIP_S = 50.0
# Gate 4, added up over the referees. Its target of 5% is then half a second or more.
MIN_REFEREE_S = 10.0
# Gate 4. A referee whom no track covers counts as not shown as a player. That may be a box just off
# the mark, which the website does draw, so with too many of them a low rate says little.
MAX_REFEREE_UNTRACKED = 1 / 3
# Gate 6. Then one screen moves the share by at most ten points.
MIN_SCREENS = 10
# Gate 6. Screens can't be scored where a player had no track before, and those are the hard ones:
# if most are missing, the rest is a favorable choice.
MIN_SCREENS_SCORED = 0.5
# Gate 7. The number on a player can only change while a track covers the player: a tracker that
# finds hardly anybody has few switches for that reason alone.
MAX_PLAYER_UNTRACKED = 0.5


@dataclass(frozen=True)
class Gate:
    number: int
    name: str
    target: str
    meaning: str


GATES = (
    Gate(1, "Players found", ">= 0.90",
         "Of all labeled players, the share that the model finds."),
    Gate(2, "Far-side players", ">= 0.85",
         "The same for the smallest third of the players in the pictures, who are furthest from "
         "the camera."),
    Gate(3, "Clean detections", ">= 0.90",
         "Of all boxes drawn as a player, the share that really is a player on this court."),
    Gate(4, "Referees shown as players", "< 0.05",
         "Of the time a referee is in the picture, the share in which the website draws them as a "
         "player."),
    Gate(5, "Identity kept", "IDF1 >= 0.75, HOTA >= 0.60",
         "Whether each player keeps one track number through the whole clip. IDF1 is the share of "
         "boxes with the right identity; HOTA also counts how well players are found and boxed."),
    Gate(6, "Tracks that survive a screen", "> 0.50",
         "Of the moments in which two players overlap for 0.2 to 3 s, the share after which both "
         "still have the track number they had before, whatever role the tracker gave them."),
    Gate(7, "ID switches", "<= 1 per player-minute",
         "How often the track number on a player changes, for each minute that one player is in "
         "the picture."),
    Gate(8, "Cost per game-hour", "measured",
         "What the graphics card costs on Modal for one hour of film, in US dollars."),
)


class NotMeasured(Exception):
    """Why a report can't decide its gates."""


def _result(number: int, status: str, reason: str, value=None, interval=None) -> dict:
    gate = GATES[number - 1]
    return {"gate": number, "name": gate.name, "status": status, "value": value,
            "interval": interval, "target": gate.target, "reason": reason,
            "meaning": gate.meaning}


def _decide(number: int, good: bool, reason: str, value, interval, lacking: list[str]) -> dict:
    """Pass or fail, or neither if evidence is ``lacking``. The number is shown either way."""
    if lacking:
        return _result(number, NOT_MEASURED, f"{reason} Not enough to decide: "
                       + "; ".join(lacking) + ".", value, interval)
    return _result(number, PASS if good else FAIL, reason, value, interval)


def _interval_note(interval: Sequence[float] | None, meets: Callable[[float], bool],
                   name: str = "") -> str:
    prefix = f"{name}: " if name else ""
    if interval is None:
        return f" {prefix}Too little data to show a spread."
    if meets(interval[0]) != meets(interval[1]):
        return (f" {prefix}The spread reaches across the target, so this much film can't tell for "
                "sure.")
    return ""


def _read(path: Path, kind: str, command: str) -> dict:
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(report, dict) or report.get("kind") != kind:
        raise NotMeasured(f"{path} is not a report of {command}.")
    if report["diagnostic"] or report["diagnostic_reasons"]:
        raise NotMeasured("The report is diagnostic: " + "; ".join(report["diagnostic_reasons"])
                          + ".")
    return report


def _difference(claimed, actual, where: str = "") -> str | None:
    """The first place where a report disagrees with what its files give now."""
    if isinstance(actual, dict) and isinstance(claimed, dict):
        parts = [(claimed.get(key), value, f"{where}.{key}".lstrip("."))
                 for key, value in actual.items()]
    elif isinstance(actual, list) and isinstance(claimed, list) and len(actual) == len(claimed):
        parts = [(a, b, f"{where}[{k}]") for k, (a, b) in enumerate(zip(claimed, actual))]
    elif claimed is None and isinstance(actual, (dict, list)):
        return f"{where} is missing in the report"
    else:
        numbers = all(type(v) in (int, float) for v in (claimed, actual))
        same = abs(claimed - actual) <= 1e-9 if numbers else claimed == actual
        return None if same else f"{where} is {claimed} in the report and {actual} from the files"
    return next((found for part in parts if (found := _difference(*part))), None)


def _check_same(claimed: dict, actual: dict):
    difference = _difference(claimed, _clean(actual))
    if difference:
        raise NotMeasured(f"The report doesn't match its files: {difference}. Make it again.")


# --------------------------------------------------------------------------- gates 1 to 3


def check_detection(
    path: Path, evalsets_dir: Path, base_dir: Path, quarantine_file: Path, groups_file: Path
) -> dict:
    """The recounted ``chosen`` part of a detection report. Raises if it can't decide a gate."""
    report = _read(path, "detection", "evaluate detect")
    quarantine = load_quarantine(quarantine_file)
    evalset = load_evalset(report["evalset"]["name"], evalsets_dir, base_dir)
    reasons = evalset_policy_reasons(evalset, quarantine)
    reasons += evalset_footage_reasons(evalset, groups_file, quarantine_file)
    if reasons:
        raise NotMeasured("The set can't be trusted now: " + "; ".join(reasons) + ".")
    records, hashes = load_evalset_images(evalset)
    if any(report["evalset"][key] != value for key, value in hashes.items()):
        raise NotMeasured("The labels or pictures changed since this report. Score the model "
                          "again.")

    model, config = report["model"], DetectionEvalConfig()
    if model["weights_sha256"] is None:
        raise NotMeasured("The report doesn't say which weights it is about.")
    if model["nms"] or model["class_map"] or model["gt_class_merge"]:
        raise NotMeasured("The model was scored with --nms or --person-as-player, which isn't how "
                          "the product runs it.")
    if (report["config"]["iou_threshold"], model["max_det"]) != (
        config.iou_threshold, config.max_det
    ):
        raise NotMeasured("The report was made with other settings than the gates use.")
    chosen = report["chosen"]
    if chosen is None:
        raise NotMeasured("The report has no chosen threshold. Score the model again with "
                          "--threshold product, or --threshold-from a pick-threshold report.")
    if chosen["origin"] == "product":
        if model["imgsz"] != DetectorConfig().imgsz:
            raise NotMeasured(f"The report uses the product's threshold at image size "
                              f"{model['imgsz']}; the product runs at {DetectorConfig().imgsz}.")
        expected = {"threshold": TrackerConfig().track_threshold}
    else:
        expected, reasons = read_threshold_report(
            chosen["report"], model["weights_sha256"], model["imgsz"], quarantine)
        source = json.loads(Path(chosen["report"]).read_text(encoding="utf-8"))["dataset"]
        _, dataset, dataset_reasons = load_threshold_set(source["path"], quarantine)
        if reasons + dataset_reasons:
            raise NotMeasured("The threshold can't be trusted: "
                              + "; ".join(reasons + dataset_reasons) + ".")
        _check_same(source, dataset)
    _check_same(chosen, expected)
    boxes = [chosen["images"][record.path.stem]["boxes"] for record in records]
    fresh = score_chosen(records, boxes, expected["threshold"], config)
    _check_same(chosen, fresh)
    differences = product_differences({"detector": {"imgsz": model["imgsz"]},
                                       "tracker": {"track_threshold": expected["threshold"]}})
    return fresh | {"weights_sha256": model["weights_sha256"], "evalset": evalset.name,
                    "product_differences": differences,
                    "labels_import": corrected_import(evalset.labels)}


def _checked_note(record: dict | None) -> str:
    """How carefully a person checked the labels. For information: it decides nothing."""
    review = (record or {}).get("review")
    total = sum(record["boxes"].values()) if review else 0
    if not total:  # only the review page keeps track of it
        return " It is unknown how carefully the labels were checked."
    blind, shown = (review["blind_comparison"][key] for key in ("blind", "with_suggestions"))
    had = [part["labels_the_model_had"] for part in (blind, shown)]
    return (f" Of the {total} labeled boxes of all classes, "
            f"{review['boxes']['unchanged'] / total:.1%} are a model's suggestion, left as it was, "
            f"and the median time per frame was {review['seconds']['median_per_frame']:.1f} s."
            + (" No frame drawn without suggestions can be compared with the others."
               if None in had else
               f" On the {blind['frames']} frames drawn without suggestions the model had "
               f"{had[0]:.1%} of the boxes, on the others {had[1]:.1%}."))


def detection_gates(chosen: dict) -> list[dict]:
    results = []
    pictures, players = len(chosen["images"]), chosen["recall"]["of"]
    lacking = []
    if pictures < MIN_PICTURES:
        lacking.append(f"the set has {pictures} pictures, it takes {MIN_PICTURES}")
    if players < MIN_PLAYER_BOXES:
        lacking.append(f"the set has {players} labeled player boxes, it takes {MIN_PLAYER_BOXES}")
    for number, key, target, what in (
        (1, "recall", 0.90, "labeled players found"),
        (2, "recall_far", 0.85, "far-side players found"),
        (3, "precision", 0.90, "drawn boxes are players"),
    ):
        rate = chosen[key]
        if not rate["of"]:
            missing = ("The model found nobody at this threshold." if key == "precision" else
                       "The set has no labeled players.")
            results.append(_result(number, NOT_MEASURED, missing))
            continue

        def meets(value, target=target):
            return value >= target

        reason = (f"{rate['count']} of {rate['of']} {what}, at threshold "
                  f"{chosen['threshold']:g}.")
        if number == 2:
            reason += (f" Far side: up to {chosen['far_cut_px']:.0f} px tall in a 1080-px "
                       "picture.")
        reason += _interval_note(rate["interval"], meets) + _checked_note(chosen["labels_import"])
        result = _decide(number, meets(rate["value"]), reason, rate["value"], rate["interval"],
                         lacking)
        if number == 3 and not meets(rate["value"]):
            result["status"] = NOT_MEASURED
            result["reason"] += (" Needs court mapping (M4): this also counts people off the "
                                 "court, whom a court filter would remove.")
        results.append(result)
    return results


# --------------------------------------------------------------------------- gates 4 to 7


def check_tracking(path: Path, quarantine_file: Path, groups_file: Path) -> dict:
    """The tracking report, scored again from its files. Raises if it can't decide a gate."""
    report = _read(path, "tracking", "evaluate track")
    fresh = run_tracking_eval(Path(report["inputs"]["gt"]), Path(report["inputs"]["tracks"]),
                              quarantine_file=quarantine_file, groups_file=groups_file)
    if fresh["diagnostic"]:
        raise NotMeasured("The clip can't be trusted now: "
                          + "; ".join(fresh["diagnostic_reasons"]) + ".")
    for key in ("role_filter", "observed_only", "gt_step", "iou_threshold"):
        if report["inputs"][key] != fresh["inputs"][key]:
            raise NotMeasured(f"The report was made with {key} {report['inputs'][key]}; the gates "
                              f"need the default, {fresh['inputs'][key]}.")
    if report["frames"]["gt_range"] != fresh["frames"]["gt_range"]:
        raise NotMeasured(f"The report covers frames {report['frames']['gt_range']}, not all "
                          f"labeled ones, {fresh['frames']['gt_range']}.")
    _check_same(report, {key: value for key, value in fresh.items() if key != "created_utc"})
    return fresh


def _touched_notes(record: dict | None) -> tuple[str, str]:
    """How much of the ground truth is still the tracker's own output: for gate 5, and in a few
    words for the others."""
    boxes = ((record or {}).get("review") or {}).get("boxes")
    if not boxes:  # only the review page counts them
        return (" It is unknown how many labeled boxes are the tracker's own, unchanged.",
                " It is unknown how many of the labeled boxes are the tracker's own (see gate 5).")
    total = sum(boxes.values())
    own = f"{boxes['tracker'] / total:.1%}"
    note = (f" Of the {total} labeled boxes, referees included, {own} are the tracker's own, "
            f"unchanged, which flatters both numbers; {boxes['filled_in'] / total:.1%} are filled "
            "in between two others.")
    return note, f" {own} of the labeled boxes are the tracker's own (see gate 5)."


def tracking_gates(report: dict) -> list[dict]:
    metrics, intervals = report["metrics"], report["intervals"]
    results = []
    touched, touched_short = _touched_notes(report["labels_import"])
    frames = report["frames"]
    seconds = frames["labeled_s"]
    # Times in a film file are rounded, so a clip of exactly the least length must not fall short.
    short_clip = ([f"{seconds:.1f} s of film are labeled, it takes {MIN_CLIP_S:g}"]
                  if seconds < MIN_CLIP_S - TIME_EPS else [])

    referees = report["referees"]
    if not referees["boxes"]:
        results.append(_result(4, NOT_MEASURED, "No referee is labeled in the clip."))
    else:
        interval = intervals["referees_shown_as_players"]
        untracked = referees["not_tracked"] / referees["boxes"]
        referee_s = referees["boxes"] * seconds / frames["evaluated"]
        reason = (f"{referees['shown_as_player']} of {referees['boxes']} labeled referee boxes are "
                  f"shown as a player. {referees['shown_as_unknown']} "
                  f"({referees['shown_as_unknown'] / referees['boxes']:.1%}) have the role "
                  f"\"unknown\": the tracker didn't recognize a referee. No track covered "
                  f"{referees['not_tracked']} of them ({untracked:.1%})."
                  + _interval_note(interval, lambda v: v < 0.05) + touched_short)
        lacking = list(short_clip)
        if referee_s < MIN_REFEREE_S - TIME_EPS:
            lacking.append(f"referees are labeled for {referee_s:.1f} s, it takes "
                           f"{MIN_REFEREE_S:g}")
        if untracked > MAX_REFEREE_UNTRACKED:
            lacking.append("more than a third of the referee boxes have no track, and how the "
                           "website shows those people is unknown")
        results.append(_decide(4, referees["value"] < 0.05, reason, referees["value"], interval,
                               lacking))

    if not report["counts"]["gt_boxes"]:
        nobody = "No player is labeled in the clip."
        return results + [_result(number, NOT_MEASURED, nobody) for number in (5, 6, 7)]

    targets = {"IDF1": 0.75, "HOTA": 0.60}
    short = [key for key, target in targets.items() if metrics[key] < target]
    reason = (f"{' and '.join(short)} below the target." if short else "Both reach the target.")
    for key, target in targets.items():
        reason += _interval_note(intervals[key], lambda v, target=target: v >= target, key)
    reason += touched
    results.append(_decide(5, not short, reason, {key: metrics[key] for key in targets},
                           {key: intervals[key] for key in targets}, short_clip))

    screens = report["screens"]
    untracked = (f" {screens['not_tracked_before']} more can't be scored: a player had no track "
                 "before." if screens["not_tracked_before"] else "")
    if not screens["scored"]:
        results.append(_result(6, NOT_MEASURED, "The clip has no screen to score." + untracked))
    else:
        interval = intervals["screens_survived"]
        reason = (f"{screens['survived']} of {screens['scored']} screens survived." + untracked
                  + _interval_note(interval, lambda v: v > 0.5) + touched_short)
        lacking, found = list(short_clip), screens["scored"] + screens["not_tracked_before"]
        if screens["scored"] < MIN_SCREENS:
            lacking.append(f"{screens['scored']} screens could be scored, it takes {MIN_SCREENS}")
        if screens["scored"] < MIN_SCREENS_SCORED * found:
            lacking.append(f"only {screens['scored']} of the {found} screens could be scored, it "
                           "takes half")
        results.append(_decide(6, screens["value"] > 0.5, reason, screens["value"], interval,
                               lacking))

    value, interval = metrics["idsw_per_player_minute"], intervals["idsw_per_player_minute"]
    untracked = metrics["CLR_FN"] / report["counts"]["gt_boxes"]  # matched as for the switches
    reason = (f"{metrics['IDSW']} switches in {report['counts']['player_minutes']:.1f} "
              f"player-minutes. No track covered {metrics['CLR_FN']} of the "
              f"{report['counts']['gt_boxes']} labeled player boxes ({untracked:.1%})."
              + _interval_note(interval, lambda v: v <= 1) + touched_short)
    lacking = list(short_clip)
    if untracked > MAX_PLAYER_UNTRACKED:
        lacking.append("more than half of the player boxes have no track, so there was little to "
                       "switch")
    results.append(_decide(7, value <= 1, reason, value, interval, lacking))
    return results


# --------------------------------------------------------------------------- gate 8


def cost_gate(path: Path) -> dict:
    run = json.loads(Path(path).read_text(encoding="utf-8"))
    if run["status"] != "succeeded":
        raise NotMeasured(f"The run didn't succeed: {run.get('error')}.")
    if "film_s" not in run:
        raise NotMeasured('Add "film_s", the length of the uploaded film in seconds: without it a '
                          "cut-off run looks like a full game.")
    seconds, film = float(run["video"]["duration_s"]), float(run["film_s"])
    if film < MIN_GAME_S:
        raise NotMeasured(f"The film is {film / 60:.0f} minutes long. That is a clip; a full game "
                          f"has at least {MIN_GAME_S // 60}.")
    if not MIN_COVERED * film <= seconds <= film / MIN_COVERED:
        raise NotMeasured(f"The run covers {seconds / 60:.0f} of the film's {film / 60:.0f} "
                          "minutes, so it isn't the whole game.")
    hours, cost = float(run["gpu_seconds"]) / 3600, float(run["est_cost_usd"])
    # Both prices are rounded to 4 digits.
    if not (cost > 0 and abs(hours * run["usd_per_gpu_hour"] - cost) <= 1e-4 * (1 + hours)):
        raise NotMeasured("est_cost_usd isn't gpu_seconds at usd_per_gpu_hour: take the job's "
                          "answer as it is.")
    return _result(8, PASS, f"${cost:.2f} for {seconds / 60:.0f} minutes of film, by Modal's list "
                   "prices. The invoice adds loading and idle time. One run, so no spread.",
                   cost / (seconds / 3600))


# --------------------------------------------------------------------------- all of them


NO_DETECTION = (
    "No detection report (--detection). Correct the labels of a held-out set, then run "
    "`python -m tracking.evaluate detect --evalset NAME --threshold product --weights FILE --out "
    "FILE`."
)
NO_TRACKING = (
    "No tracking report (--tracking). Correct the tracks of the held-out clip{}, then run "
    "`python -m tracking.evaluate track --gt FILE --tracks FILE --out FILE`."
)
MISSING = {
    1: NO_DETECTION, 2: NO_DETECTION, 3: NO_DETECTION,
    4: NO_TRACKING.format(", referees included"), 5: NO_TRACKING.format(""),
    6: NO_TRACKING.format(", in which players screen each other"), 7: NO_TRACKING.format(""),
    8: "No cost report (--cost). It takes one full game analyzed on the live site; `python -m "
       "tracking.gates --help` shows the file.",
}


def run_gates(
    detection: Path | None = None,
    tracking: Path | None = None,
    cost: Path | None = None,
    out: Path | None = None,
    *,
    evalsets_dir: Path = EVALSETS_DIR,
    base_dir: Path = BACKEND_DIR,
    quarantine_file: Path = QUARANTINE_FILE,
    groups_file: Path = GROUPS_FILE,
) -> dict:
    models, differences = {}, {}

    def from_detection(path):
        chosen = check_detection(path, evalsets_dir, base_dir, quarantine_file, groups_file)
        models["detection"] = chosen["weights_sha256"]
        differences["detection"] = chosen["product_differences"]
        return detection_gates(chosen)

    def from_tracking(path):
        report = check_tracking(path, quarantine_file, groups_file)
        models["tracking"] = report["inputs"]["weights_sha256"]
        differences["tracking"] = report["product_differences"]
        return tracking_gates(report)

    results, inputs = [], {}
    for name, path, numbers, score in (
        ("detection", detection, (1, 2, 3), from_detection),
        ("tracking", tracking, (4, 5, 6, 7), from_tracking),
        ("cost", cost, (8,), lambda path: [cost_gate(path)]),
    ):
        inputs[name] = None
        if path is None:
            results += [_result(number, NOT_MEASURED, MISSING[number]) for number in numbers]
            continue
        path = Path(path).resolve()
        try:
            inputs[name] = {"path": str(path), "sha256": sha256_file(path)}
            results += score(path)
        except NotMeasured as why:
            results += [_result(number, NOT_MEASURED, str(why)) for number in numbers]
        # Whatever is wrong with a report or its files, it is a reason and never a pass.
        except Exception as error:  # noqa: BLE001
            reason = f"{path} can't be checked: {type(error).__name__}: {error}"
            results += [_result(number, NOT_MEASURED, reason) for number in numbers]
    notes = []
    if len(set(models.values())) > 1:
        notes.append("The two reports are about different models: gates 1 to 3 and gates 4 to 7 "
                     "don't describe the same product.")
    notes += [f"The {name} report isn't about the product's settings: {'; '.join(found)}."
              for name, found in differences.items() if found]
    report = {"report_version": REPORT_VERSION, "kind": "gates", "created_utc": _utc_now(),
              "inputs": inputs, "weights_sha256": models, "notes": notes, "gates": results}
    if out is not None:
        write_report(out, report)
    return report


def _number(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, dict):
        return " / ".join(_number(v) for v in value.values())
    if isinstance(value, list):
        return f"{value[0]:.3f} to {value[1]:.3f}"
    return f"{value:.3f}"


def format_table(report: dict) -> str:
    row = "{:<2} {:<29} {:<13} {:<14} {:<33} {}"
    lines = [row.format("#", "Gate", "Result", "Number", "Spread in clip", "Target").rstrip()]
    lines.append("-" * 120)
    for gate in report["gates"]:
        lines.append(row.format(gate["gate"], gate["name"], gate["status"].upper(),
                                _number(gate["value"]), _number(gate["interval"]),
                                gate["target"]))
        for text in (gate["meaning"], f"Why: {gate['reason']}"):
            lines += textwrap.wrap(text, 115, initial_indent="   ", subsequent_indent="   ",
                                   break_long_words=False, break_on_hyphens=False)
        lines.append("")
    lines += [f"NOTE: {note}" for note in report["notes"]]
    statuses = [gate["status"] for gate in report["gates"]]
    lines.append(", ".join(f"{statuses.count(s)} {s}" for s in (PASS, FAIL, NOT_MEASURED))
                 + ".")
    lines.append("Spread in clip shows how unevenly the number is spread over this film; it is too "
                 "narrow as a margin of error.")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--detection", type=user_path, help="Report of evaluate detect")
    parser.add_argument("--tracking", type=user_path, help="Report of evaluate track")
    parser.add_argument("--cost", type=user_path, help="The job's answer for one full game")
    parser.add_argument("--out", type=user_path, required=True)
    args = parser.parse_args(argv)
    print(format_table(run_gates(args.detection, args.tracking, args.cost, args.out)))
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
