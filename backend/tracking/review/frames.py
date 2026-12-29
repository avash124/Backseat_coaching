"""Review page for labeling batches: a person corrects the model's boxes, frame by frame.

  python -m tracking.review.frames --batch DIR [--vision | --auto DRAFT] [--blind N] [--port P]

With --auto the original batch supplies pictures only. Suggestions and all new
review work live under the separate draft produced by tracking.autolabel.

With --vision a new training review starts from a completed local vision draft. Both
models' guesses are still suggestions. The choice is fixed for the life of the review.

``DIR`` is a batch from ``tracking.labeling`` (sample, teacher or select). Nothing in it is
changed. The page adds two folders:

- ``DIR/review/``: the work itself. ``review.json`` has the order of the frames and the blind
  ones, chosen at the first start. ``frames/<stem>.json`` has one frame as the person left it
  and is saved at every change. ``summary.json`` sums up the confirmed frames.
- ``DIR/corrected/``: the labels, written by ``labeling.write_corrected_labels``. It exists
  only while every frame is confirmed. Its record has the summary as ``review``, so that the
  accuracy gates can say how carefully the labels were checked.

The most doubtful frames come first: by ``review.csv`` if the batch has one, otherwise by
unsure boxes and by how far the number of people is from the batch's usual number.

Blind frames are shown without the model's boxes, and the page isn't told what the model
found. If people follow suggestions too readily, the model agrees with the labels more often
on the other frames than on the blind ones. ``summary.json`` has both numbers.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import yaml

from tracking.labeling import (
    IMAGE_SUFFIXES,
    _same_boxes,
    box_iou,
    corrected_import,
    load_quarantine,
    parse_yolo_text,
    write_corrected_labels,
)
from tracking.review.serve import App, BadRequest, lock_folder, retry, save_json, serve

DEFAULT_PORT = 8210
HELD_OUT_BLIND_FRAMES = 5
LOW_SCORE = 0.5
USUAL_COUNT_SPREAD = 2  # people more or fewer than usual before the page mentions it
ESTIMATE_AFTER, PACE_FRAMES = 20, 50  # confirmed frames before an estimate, and behind its pace
BOX_TOLERANCE = 2e-6  # labels have six decimals
MATCH_IOU = 0.5
IMAGE_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}
# Review flags of labeling.teacher_frame that make a box doubtful, in the page's words.
DOUBTS = {
    "role_ambiguous": "player or referee?",
    "uniform_change": "check role against the shirt",
    "teacher_only": "seen by one model only",
    "v1_only": "seen by one model only",
    "low_score": "low score",
    "boundary": "at the edge of the court",
    "ball_low": "low score",
    "baseline_official": "possible baseline official",
    "no_temporal_match": "no match in nearby frames",
    "new_person": "found by the general detector only",
    "scene_doubt": "scene and detector disagree",
    "recovered": "additional person supported by nearby frames",
}


class ReviewError(ValueError):
    """The batch can't be reviewed as it is. The message says why."""


def to_xyxy(rows: np.ndarray) -> np.ndarray:
    """``[class, cx, cy, w, h]`` rows as normalized ``[x1, y1, x2, y2]``."""
    centre, half = rows[:, 1:3], rows[:, 3:5] / 2
    return np.hstack((centre - half, centre + half))


def match(suggested: np.ndarray, labels: np.ndarray) -> list[float]:
    """IoUs of the one-to-one pairs of the same class with IoU >= 0.5, best pairs first."""
    overlap = box_iou(to_xyxy(suggested), to_xyxy(labels))
    overlap[suggested[:, None, 0] != labels[None, :, 0]] = 0
    pairs = []
    while overlap.size and overlap.max() >= MATCH_IOU:
        i, j = np.unravel_index(overlap.argmax(), overlap.shape)
        pairs.append(float(overlap[i, j]))
        overlap[i], overlap[:, j] = 0, 0
    return pairs


def read_doubts(path: Path, width: int, height: int) -> dict[str, list[tuple]]:
    """prelabels.jsonl as ``{stem: [(class, normalized xyxy, score, [reasons])]}``."""
    size = np.array([width, height, width, height], dtype=float)
    doubts = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if "boxes" in record:  # labeling.teacher
            boxes = [(b["cls"], b["xyxy"], b["score"], b["flags"]) for b in record["boxes"]]
        else:  # labeling.sample
            boxes = [(row[5], row[:4], row[4], ["low_score"] if row[4] < LOW_SCORE else [])
                     for row in record["boxes_xyxy_conf_cls"]]
        doubts[Path(record["image"]).stem] = [
            (int(cls), np.clip(np.asarray(xyxy) / size, 0, 1), round(float(score), 3),
             list(dict.fromkeys(DOUBTS[flag] for flag in flags if flag in DOUBTS)))
            for cls, xyxy, score, flags in boxes
        ]
    return doubts


class FramesApp(App):
    page = "frames.html"

    def __init__(self, batch: Path, blind: int | None = None, *, vision: bool = False,
                 auto: Path | None = None):
        original = Path(batch).expanduser().resolve()
        self.batch = original
        self.auto_id = None
        if auto is not None:
            if vision:
                raise ReviewError("Choose one draft for this review")
            from tracking.autolabel.batch import validate_draft

            self.batch = Path(auto).expanduser().resolve()
            self.auto_id = validate_draft(original, self.batch)
        self.corrected = self.batch / "corrected"
        self.review = self.batch / "review"
        if not (self.batch / "batch.json").is_file():
            raise ReviewError(f"{self.batch} is not a labeling batch: it has no batch.json")
        if not (self.batch / "data.yaml").is_file():
            raise ReviewError(
                f"{self.batch} has no suggestions yet: run 'python -m tracking.labeling teacher'"
                " on it, then review the batch that it writes"
            )
        self.info = json.loads((self.batch / "batch.json").read_text(encoding="utf-8"))
        self.group = self.info["group_id"]
        self.classes = list(
            yaml.safe_load((self.batch / "data.yaml").read_text(encoding="utf-8"))["names"]
        )
        self.images = {
            path.stem: path
            for path in sorted((original / "images").iterdir())
            if path.suffix in IMAGE_SUFFIXES
        }
        if not self.images:
            raise ReviewError(f"{self.batch / 'images'} has no pictures")
        if "frames" in self.info:
            expected = sorted(Path(f["image"]).stem for f in self.info["frames"])
            if expected != sorted(self.images):
                raise ReviewError("The pictures are not the ones listed in batch.json")
        self._check_corrected_is_ours()
        self.suggested = {stem: self._read_labels(stem) for stem in self.images}
        self.doubts = self._match_doubts()
        self.broadcast = None
        self.windows = {}
        if self.auto_id:
            from tracking.autolabel.broadcast import PROFILES, Broadcast

            if self.group in PROFILES:
                self.broadcast = Broadcast(self.info)
                self.indices = {
                    Path(f["image"]).stem: f["frame_index"] for f in self.info["frames"]
                }
        self.filtered = self._filtered_boxes() if self.auto_id else {}
        self.vision_id = None
        self.vision_flags = {}
        if vision:
            self._apply_vision_draft()
        people = [self._people(stem) for stem in self.images]
        self.usual_people = round(statistics.median(people))
        self.lock = lock_folder(self.review)
        try:
            self.order, self.blind = self._plan(blind)
            self.frames = {stem: self._load_frame(stem) for stem in self.order}
            self.stats = {s: self._stats(s) for s in self.order if self.frames[s]["confirmed"]}
            self._check_corrected_is_this_work()
            self._write_results()
        except BaseException:
            self.lock.close()
            raise

    # ----------------------------------------------------------------- the batch

    def _filtered_boxes(self) -> dict[str, list]:
        width, height = self.info["video"]["width"], self.info["video"]["height"]
        results = {}
        for line in (self.batch / "prelabels.jsonl").read_text("utf-8").splitlines():
            record = json.loads(line)
            boxes = []
            for entry in record["excluded"]:
                if "xyxy" in entry:
                    x, y, right, bottom = entry["xyxy"]
                    boxes.append([(x + right) / (2 * width), (y + bottom) / (2 * height),
                                  (right - x) / width, (bottom - y) / height])
            stem = Path(record["image"]).stem
            results[stem] = boxes
            if self.broadcast:
                self.windows[stem] = {k: record[k] for k in ("ball_hint", "offsets")}
        return results

    def _apply_vision_draft(self):
        from tracking.review.vision import review_draft

        self.vision_id, draft = review_draft(self.batch)
        for stem, (classes, notes) in draft.items():
            self.vision_flags[stem] = len(notes)
            for i, note in notes.items():
                doubt = self.doubts[stem][i]
                original = int(self.suggested[stem][i, 0])
                if classes[i] != original:
                    self.suggested[stem][i, 0] = classes[i]
                    # A detector score for the old class says nothing about the new one.
                    doubt["score"] = None
                    note += f" (detector said {self.classes[original]})"
                doubt["doubts"].insert(0, note)

    def _read_labels(self, stem: str) -> np.ndarray:
        path = self.batch / "labels" / f"{stem}.txt"
        rows = parse_yolo_text(path.read_text(encoding="utf-8"), str(path))
        if len(rows) and rows[:, 0].max() >= len(self.classes):
            raise ReviewError(f"{path} has a class that is not in data.yaml")
        return rows

    def _people(self, stem: str) -> int:
        classes = self.suggested[stem][:, 0]
        return sum(self.classes[int(c)] in ("player", "referee") for c in classes)

    def _match_doubts(self) -> dict[str, list[dict]]:
        """Score and reasons per suggested box. The label files hold neither, so by position."""
        path = self.batch / "prelabels.jsonl"
        width, height = self.info["video"]["width"], self.info["video"]["height"]
        known = read_doubts(path, width, height) if path.is_file() else {}
        found = {}
        for stem, rows in self.suggested.items():
            found[stem] = [
                next(
                    ({"score": score, "doubts": reasons}
                     for cls, box, score, reasons in known.get(stem, [])
                     if cls == row[0] and np.abs(box - xyxy).max() < 1e-5),
                    {"score": None, "doubts": []},
                )
                for row, xyxy in zip(rows, to_xyxy(rows))
            ]
        return found

    def _plan(self, blind: int | None) -> tuple[list[str], set[str]]:
        """Order and blind frames, chosen once: later starts must not reshuffle the work."""
        path = self.review / "review.json"
        if path.is_file():
            plan = json.loads(path.read_text(encoding="utf-8"))
            if plan.get("auto_id") != self.auto_id:
                raise ReviewError("This review belongs to another automatic draft")
            if plan.get("vision_id") != self.vision_id:
                raise ReviewError(
                    "This review was started with different suggestions. "
                    + ("Use --vision with the original draft." if plan.get("vision_id")
                       else "Leave out --vision to continue.")
                )
            if plan["group_id"] != self.group or plan["classes"] != self.classes:
                raise ReviewError("The saved review belongs to another group or class list")
            if set(plan["order"]) != set(self.images):
                raise ReviewError(
                    f"The pictures of {self.batch} are not the ones this review was started with"
                )
            if blind is not None and blind != len(plan["blind"]):
                raise ReviewError(
                    f"This review was started with {len(plan['blind'])} blind frames, and that "
                    "can't change. Leave out --blind"
                )
            return plan["order"], set(plan["blind"])
        if blind is None:
            held_out = self.group in load_quarantine()
            blind = min(HELD_OUT_BLIND_FRAMES, len(self.images)) if held_out else 0
        if not 0 <= blind <= len(self.images):
            raise ReviewError(f"--blind must be between 0 and {len(self.images)}")
        order = self._doubtful_first()
        if self.vision_id:
            order.sort(key=lambda stem: -self.vision_flags[stem])
        # Even steps through that order: blind frames are as hard as the rest, on average.
        chosen = [order[int((i + 0.5) * len(order) / blind)] for i in range(blind)]
        plan = {"group_id": self.group, "classes": self.classes, "blind": chosen, "order": order}
        if self.vision_id:
            plan["vision_id"] = self.vision_id
        if self.auto_id:
            plan["auto_id"] = self.auto_id
        save_json(path, plan)
        return order, set(chosen)

    def _doubtful_first(self) -> list[str]:
        ranking = self.batch / "review.csv"
        if ranking.is_file():
            with ranking.open(encoding="utf-8", newline="") as handle:
                order = [Path(row["image"]).stem for row in csv.DictReader(handle)]
            if sorted(order) != sorted(self.images):
                raise ReviewError(f"{ranking} doesn't list the batch's pictures")
            return order

        def doubt(stem: str) -> int:
            unsure = sum(bool(box["doubts"]) for box in self.doubts[stem])
            return unsure + abs(self._people(stem) - self.usual_people)

        return sorted(self.images, key=lambda stem: -doubt(stem))

    # ----------------------------------------------------------------- frames

    def _load_frame(self, stem: str) -> dict:
        path = self.review / "frames" / f"{stem}.json"
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
        rows = [] if stem in self.blind else self.suggested[stem].tolist()
        return {
            "rev": 0, "tab": None, "confirmed": False, "confirmed_utc": None, "seconds": 0.0,
            "boxes": [{"cls": int(cls), "box": box, "from": i}
                      for i, (cls, *box) in enumerate(rows)],
        }

    def _for_page(self, stem: str) -> dict:
        frame = self.frames[stem]
        blind = stem in self.blind
        hints = []
        if not blind:
            uniforms = self.info.get("prelabel", {}).get("visual_policy")
            if self.auto_id:
                if uniforms:
                    hints.append("Check for striped referees and players in team jerseys on court.")
                elif not self.broadcast:
                    hints.append("Automatic draft · Check the sidelines and missing people.")
                if self.filtered.get(stem):
                    hints.append("V shows filtered boxes. Click a dashed box to add a player, then R for referee.")
            if self.vision_id:
                hints.append(f"Qwen draft · {self.vision_flags[stem]} flagged. Check all boxes.")
            people = self._people(stem)
            if abs(people - self.usual_people) > USUAL_COUNT_SPREAD:
                hints.append(f"{people} people suggested, usually {self.usual_people}")
            ball = "basketball" in self.classes and self.classes.index("basketball")
            if ball and ball not in self.suggested[stem][:, 0]:
                if self.windows.get(stem, {}).get("ball_hint"):
                    hints.append("Dashed ring shows an estimate. Only draw a ball if you see it.")
                elif uniforms:
                    hints.append("Leave the ball unboxed if it isn't visible.")
                else:
                    hints.append("No ball suggested")
        return {
            "stem": stem, "blind": blind, "hints": hints,
            **({"filtered": self.filtered[stem]} if self.auto_id and not blind else {}),
            **({} if blind else self.windows.get(stem, {})),
            "suggestions": [] if blind else [
                {"cls": int(cls), "box": box, **doubt}
                for (cls, *box), doubt in zip(self.suggested[stem].tolist(), self.doubts[stem])
            ],
            **{key: frame[key] for key in ("rev", "confirmed", "seconds", "boxes")},
        }

    def get(self, path: str, query: dict[str, str]) -> tuple[bytes, str] | dict:
        if path == "batch":
            return {
                "name": self.group + " · Automatic draft" if self.auto_id else self.batch.name,
                "classes": self.classes,
                "frames": [self._for_page(stem) for stem in self.order], **self._progress(),
            }
        if path == "image" or (path == "replay" and self.broadcast):
            stem = query.get("stem")
            image = self.images.get(stem)
            if image is None:
                raise BadRequest("This batch has no such frame")
            if self.broadcast:
                if path == "replay" and stem in self.blind:
                    raise BadRequest("No replay during blind review")
                offsets = [0] if path == "image" else self.windows[stem]["offsets"]
                try:
                    return self.broadcast.preview(self.indices[stem], image, offsets)
                except (OSError, ValueError) as error:
                    raise BadRequest("Cannot verify this frame in the original video") from error
            return image.read_bytes(), IMAGE_TYPES[image.suffix]
        return super().get(path, query)

    def post(self, path: str, body: dict) -> dict:
        if path != "save":
            return super().post(path, body)
        stem = body.get("stem")
        if not isinstance(stem, str) or stem not in self.frames:
            raise BadRequest("This batch has no such frame")
        old = self.frames[stem]
        # A tab's own changes come in order, so an old revision from the last writer only means
        # that it never got the answer to its last save.
        if body.get("rev") != old["rev"] and body.get("tab") != old["tab"]:
            raise BadRequest("This frame was changed in another tab. Reload the page to go on")
        seconds = body.get("seconds")
        if not isinstance(seconds, int | float) or not 0 <= seconds < math.inf:
            raise BadRequest("Bad time")
        boxes = self._check_boxes(stem, body.get("boxes"))
        confirmed = body.get("confirmed") is True
        notice = None
        if confirmed and len(self.stats) + int(not old["confirmed"]) == len(self.order):
            # Drawing the blind frames says nothing about review of the other suggestions.
            shown = self.images.keys() - self.blind
            if all(_same_boxes(self.suggested[s], self._rows(s, boxes if s == stem else None),
                               tolerance=1e-6) for s in shown or self.order):
                confirmed = False
                notice = ("The suggested boxes are all unchanged. Check the suggested frames "
                          "before finishing. Your work is saved and this frame is still open.")
        same = confirmed and old["confirmed"] and boxes == old["boxes"]
        frame = {
            "rev": old["rev"] + 1, "tab": body.get("tab"), "confirmed": confirmed,
            "confirmed_utc": old["confirmed_utc"] if same else (
                datetime.now(UTC).replace(microsecond=0).isoformat() if confirmed else None
            ),
            "seconds": round(seconds, 2), "boxes": boxes,
        }
        if not same:
            self._drop_corrected()
        save_json(self.review / "frames" / f"{stem}.json", frame)
        self.frames[stem] = frame
        if confirmed:
            self.stats[stem] = self._stats(stem)
        else:
            self.stats.pop(stem, None)
        if confirmed or old["confirmed"]:
            self._write_results()
        return {"rev": frame["rev"], "notice": notice, **self._progress()}

    def _check_boxes(self, stem: str, boxes) -> list[dict]:
        if not isinstance(boxes, list):
            raise BadRequest("Boxes must be a list")
        free = set() if stem in self.blind else set(range(len(self.suggested[stem])))
        checked = []
        for entry in boxes:
            try:
                cls, box, source = entry["cls"], entry["box"], entry["from"]
                cx, cy, w, h = box
                inside = all(isinstance(v, int | float) and math.isfinite(v) for v in box) and (
                    min(cx - w / 2, cy - h / 2) >= -BOX_TOLERANCE
                    and max(cx + w / 2, cy + h / 2) <= 1 + BOX_TOLERANCE
                )
            except (KeyError, TypeError, ValueError):
                raise BadRequest("Bad box") from None
            if type(cls) is not int or not 0 <= cls < len(self.classes):
                raise BadRequest("A box has a class that this batch doesn't have")
            if not inside:
                raise BadRequest("A box reaches outside the picture")
            if round(w, 6) <= 0 or round(h, 6) <= 0:
                raise BadRequest("A box has no size")
            if source is not None:
                if type(source) is not int or source not in free:
                    raise BadRequest("A box claims a suggestion that isn't there")
                free.remove(source)
            checked.append({"cls": cls, "box": [float(v) for v in box], "from": source})
        return checked

    # ----------------------------------------------------------------- results

    def _rows(self, stem: str, boxes: list[dict] | None = None) -> np.ndarray:
        if boxes is None:
            boxes = self.frames[stem]["boxes"]
        return np.array([[b["cls"], *b["box"]] for b in boxes], dtype=float).reshape(-1, 5)

    def _stats(self, stem: str) -> Counter:
        """What the person did to one frame, and how well the model agrees with the result."""
        suggested, labels = self.suggested[stem], self._rows(stem)
        pairs = match(suggested, labels)
        stats = Counter(suggested=len(suggested), labels=len(labels), matched=len(pairs),
                        iou=sum(pairs))
        if stem in self.blind:
            return stats
        kept = [(row, suggested[box["from"]])
                for row, box in zip(labels, self.frames[stem]["boxes"]) if box["from"] is not None]
        stats["unchanged"] = sum(np.abs(row - was).max() <= 1e-6 for row, was in kept)
        stats["deleted"] = len(suggested) - len(kept)
        stats["added"] = len(labels) - len(kept)
        stats["moved"] = sum(np.abs(row[1:] - was[1:]).max() > 1e-6 for row, was in kept)
        stats["reclassed"] = sum(row[0] != was[0] for row, was in kept)
        return stats

    def _agreement(self, stems: list[str]) -> dict:
        total = sum((self.stats[stem] for stem in stems), Counter())

        def share(part: str, whole: str) -> float | None:
            return round(total[part] / total[whole], 4) if total[whole] else None

        seconds = [self.frames[stem]["seconds"] for stem in stems]
        return {
            "frames": len(stems),
            "seconds_per_frame": round(statistics.mean(seconds), 1) if seconds else None,
            "boxes_per_frame": round(total["labels"] / len(stems), 2) if stems else None,
            "model_boxes_confirmed": share("matched", "suggested"),
            "labels_the_model_had": share("matched", "labels"),
            "mean_iou": share("iou", "matched"),
        }

    def _seconds_left(self) -> float | None:
        """Open frames at the pace of the last ones: the doubtful frames come first."""
        if len(self.stats) < ESTIMATE_AFTER:
            return None
        recent = sorted(self.stats, key=lambda stem: self.frames[stem]["confirmed_utc"])
        pace = statistics.mean(self.frames[stem]["seconds"] for stem in recent[-PACE_FRAMES:])
        return round(pace * (len(self.frames) - len(self.stats)))

    def _progress(self) -> dict:
        return {"seconds_left": self._seconds_left()}

    def summary(self) -> dict:
        done = [stem for stem in self.order if stem in self.stats]
        with_suggestions = [stem for stem in done if stem not in self.blind]
        blind = [stem for stem in done if stem in self.blind]
        edits = sum((self.stats[stem] for stem in with_suggestions), Counter())
        seconds = [self.frames[stem]["seconds"] for stem in done]
        return {
            "kind": "frame_review",
            **({"auto_id": self.auto_id} if self.auto_id else {}),
            **({"vision_id": self.vision_id} if self.vision_id else {}),
            "group_id": self.group,
            "frames": len(self.order),
            "confirmed": len(done),
            "seconds": {
                "total": round(sum(seconds), 1),
                "mean_per_frame": round(statistics.mean(seconds), 1) if done else None,
                "median_per_frame": round(statistics.median(seconds), 1) if done else None,
                "left": self._seconds_left(),
            },
            "boxes": {key: int(edits[key]) for key in
                      ("suggested", "unchanged", "added", "deleted", "moved", "reclassed")},
            "blind_comparison": {
                "with_suggestions": self._agreement(with_suggestions),
                "blind": self._agreement(blind),
            },
        }

    def _check_corrected_is_ours(self):
        record = self.corrected / "import.json"
        if not record.exists() and not any((self.corrected / "labels").glob("*.txt")):
            return
        if record.is_file():
            saved = json.loads(record.read_text(encoding="utf-8"))
            kind = saved.get("kind")
            if kind != "review":
                raise ReviewError(
                    f"{self.corrected} holds labels from another tool ({kind}). This page would "
                    "replace them: move that folder away first"
                )
            if (saved.get("group_id"), saved.get("video_sha256")) != (
                self.group, self.info["video"]["sha256"]
            ):
                raise ReviewError("The corrected labels belong to a different batch")
        if not (self.review / "review.json").is_file() or any(
            not (self.review / "frames" / f"{s}.json").is_file() for s in self.images
        ):
            raise ReviewError(self._mismatch())

    def _check_corrected_is_this_work(self):
        """Finished labels are only replaced by the work they came from, never by older work.

        A save takes corrected/ away before it changes the review, and the record in it is
        written last and removed first. So a crash leaves no record beside a finished review.
        Anything else was put there from outside, for example by OneDrive or from a backup.
        """
        labels = self.corrected / "labels"
        done = len(self.stats) == len(self.order)
        if (self.corrected / "import.json").is_file():
            names = {path.stem for path in labels.glob("*.txt")}
            fits = done and names == set(self.order) and all(
                _same_boxes(parse_yolo_text((labels / f"{s}.txt").read_text("utf-8")),
                            self._rows(s), tolerance=1e-6)
                for s in self.order
            )
        else:
            fits = done or not any(labels.glob("*.txt"))
        if not fits:
            raise ReviewError(self._mismatch())

    def _mismatch(self) -> str:
        return (
            f"{self.corrected} holds finished labels, but {self.review} is not the work they "
            f"were made from. Nothing was changed. Put the right {self.review.name} folder back. Or "
            f"move {self.corrected} somewhere else and start again: the page then shows only "
            f"what is in {self.review}, and from the beginning if that is empty"
        )

    def _drop_corrected(self):
        def drop():
            if not self.corrected.exists():
                return
            (self.corrected / "import.json").unlink(missing_ok=True)
            labels = self.corrected / "labels"
            if labels.exists():
                for path in labels.glob("*.txt"):
                    if path.stem in self.images:
                        path.unlink()
                if not any(labels.iterdir()):
                    labels.rmdir()
            if not any(self.corrected.iterdir()):
                self.corrected.rmdir()

        retry(drop)

    def _write_results(self):
        """summary.json, and corrected/ exactly while every frame is confirmed."""
        summary = self.summary()
        save_json(self.review / "summary.json", summary)
        if len(self.stats) < len(self.order):
            self._drop_corrected()
        elif corrected_import(self.corrected / "labels") is None:
            rows = {stem: self._rows(stem) for stem in sorted(self.order)}
            source = {
                "batch": self.batch.name,
                "video_sha256": self.info["video"]["sha256"],
                "blind_frames": sorted(self.blind),
                "review_seconds": summary["seconds"]["total"],
                "review": summary,
            }
            retry(lambda: write_corrected_labels(
                self.corrected, rows, kind="review", names=self.classes, group_id=self.group,
                source=source,
            ))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch", type=Path, required=True, help="a labeling batch")
    draft = parser.add_mutually_exclusive_group()
    draft.add_argument("--auto", type=Path, help="review a separate tracking.autolabel draft")
    draft.add_argument("--vision", action="store_true",
                        help="use the completed local vision draft for a training batch")
    parser.add_argument("--blind", type=int, metavar="N",
                        help=f"frames shown without suggestions (default {HELD_OUT_BLIND_FRAMES} "
                             "for a held-out group, else 0)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--no-browser", action="store_true", help="only print the address")
    args = parser.parse_args()
    try:
        app = FramesApp(args.batch, args.blind, vision=args.vision, auto=args.auto)
    except (OSError, ValueError) as error:
        raise SystemExit(f"error: {error}") from None
    serve(app, args.port, not args.no_browser)


if __name__ == "__main__":
    main()
