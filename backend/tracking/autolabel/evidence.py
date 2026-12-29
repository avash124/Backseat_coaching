"""Offline observations for training stills from a horizontally panning panorama.

Use the original camera frame to check the seek and to read the immediate neighbours.
The actual target is always the JPEG being annotated. Only numbers leave memory.
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from tracking.calibration import CalibrationFile, refine_camera, solve_calibration
from tracking.config import DEFAULT_WEIGHTS, WEIGHTS_DIR
from tracking.footage import check_frames, load_footage
from tracking.labeling import box_iou, role_evidence, sha256_file

STOCK = WEIGHTS_DIR / "stock" / "yolo26x.pt"
CALIBRATION = Path(__file__).resolve().parents[1] / "courts" / "g001.calibration.json"
MIN_ALIGNMENT = 0.5


def crop_shift(matches: np.ndarray) -> tuple[float, int]:
    """Find a well-supported horizontal translation, rejecting moving foreground."""
    matches = np.asarray(matches).reshape(-1, 4)
    delta = matches[:, 2:] - matches[:, :2]
    eligible = np.flatnonzero(np.abs(delta[:, 1]) <= 3)
    if len(eligible) < 15:
        raise ValueError("Insufficient stationary background to register the court")
    x = delta[eligible, 0]
    peaks, counts = np.unique(np.rint(x / 4), return_counts=True)
    best = 4 * peaks[counts.argmax()]
    cluster = eligible[np.abs(x - best) <= 4]
    if len(cluster) < max(15, len(eligible) * 0.45) or np.ptp(matches[cluster, 0]) < 200:
        raise ValueError("Ambiguous court registration")
    return float(np.median(delta[cluster, 0])), len(cluster)


class Film:
    def __init__(self, info):
        self.info = info
        self.video = info["video"]
        self.path = Path(self.video["path"])
        if sha256_file(self.path) != self.video["sha256"]:
            raise ValueError("Film checksum differs from the labelling batch")
        self.cal = CalibrationFile.load(CALIBRATION)
        self.spec = self.cal.spec()
        self.footage = load_footage()
        self.group = self.footage.groups[info["group_id"]]
        self.key = self.cal.keyframes[0]
        # The first 308 s of the long source and the g001 cut have identical frame numbers.
        reference = self.footage.groups["g001-a"]
        if (
            self.group.held_out
            or self.cal.video_sha256 != reference.video_sha256
            or not self.footage.same_numbers(self.video["sha256"], reference)
        ):
            raise ValueError("This calibration does not match the training source")
        check_frames(
            self.video["sha256"],
            reference.id,
            [(self.key.frame_index, self.key.timestamp_s)],
            self.footage,
        )

    def __enter__(self):
        self.cap = cv2.VideoCapture(str(self.path))
        try:
            if abs(self.cap.get(cv2.CAP_PROP_FPS) - 30) > 0.001:
                raise ValueError("This calibration expects the registered 30 fps panorama")
            gray = cv2.cvtColor(self._read(self.key.frame_index), cv2.COLOR_BGR2GRAY)
            self.sift = cv2.SIFT_create(nfeatures=2700)
            self.points, self.features = self._features(gray)
            solution = solve_calibration(self.cal, {self.key.frame_index: gray})[0]
            if solution.problems:
                raise ValueError(", ".join(solution.problems))
            self.camera = solution.camera
            return self
        except BaseException:
            self.cap.release()
            raise

    def __exit__(self, *args):
        self.cap.release()

    def _read(self, index):
        if round(self.cap.get(cv2.CAP_PROP_POS_FRAMES)) != index and not self.cap.set(
            cv2.CAP_PROP_POS_FRAMES, index
        ):
            raise ValueError("Could not seek in the source video")
        ok, image = self.cap.read()
        if not ok or image.shape[1::-1] != self.cal.image_size:
            raise ValueError(f"Cannot decode calibrated frame {index}")
        return image

    def _features(self, gray):
        keys, desc = self.sift.detectAndCompute(gray, None)
        if desc is None or len(keys) < 15:
            raise ValueError("No reliable image features for registration")
        return np.array([k.pt for k in keys]), desc

    def register(self, target):
        gray = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
        points, desc = self._features(gray)
        matches = cv2.BFMatcher().knnMatch(self.features, desc, k=2)
        dx, count = crop_shift(
            np.array(
                [
                    [*self.points[a.queryIdx], *points[a.trainIdx]]
                    for a, b in matches
                    if a.distance < 0.75 * b.distance
                ]
            )
        )
        initial = self.camera.with_vector(["u0"], [self.camera.u0 + dx])
        cam, stats = refine_camera(
            gray, initial, self.spec, self.cal.line_style, searches_px=(4.0,)
        )
        if not stats.alignment >= MIN_ALIGNMENT or abs(cam.u0 - initial.u0) > 5:
            raise ValueError("Projected lines do not fit the court")
        return cam, {
            "inliers": count,
            "shift_px": round(dx, 2),
            "alignment": round(stats.alignment, 3),
        }

    def neighbours(self, index, target):
        """Never look past the training boundaries, including at either end of the film."""
        first, last = self.group.frames
        indices = [i for i in (index - 5, index, index + 5) if first <= i <= last]
        check_frames(
            self.video["sha256"], self.group.id, [(i, i / 30) for i in indices], self.footage
        )
        result = []
        for i in range(indices[0], indices[-1] + 1):
            frame = self._read(i)
            if i == index:
                if frame.shape != target.shape or cv2.absdiff(frame, target).mean() > 5:
                    raise ValueError(f"Decoded frame {i} does not match the batch JPEG")
            elif i in indices:
                result.append(frame)
        return result


def tiles(image):
    """Enlarge the far side in overlapping windows. Keep a full pass for near players."""
    h, w = image.shape[:2]
    width = round(w * 0.46)
    for x in np.linspace(0, w - width, 3, dtype=int):
        yield x, image[: round(h * 0.53), x : x + width]


def merge_people(groups):
    """Combine views by best box. A detection may vote at most once in each view."""
    ranked = sorted(
        ((i, r) for i, rows in enumerate(groups) for r in rows), key=lambda item: -item[1][4]
    )
    if not ranked:
        return np.empty((0, 6))
    rows = np.asarray([r for _, r in ranked])
    overlap = box_iou(rows[:, :4], rows[:, :4])
    remaining = np.ones(len(rows), dtype=bool)
    out = []
    for i, (view, row) in enumerate(ranked):
        if not remaining[i]:
            continue
        hits = np.flatnonzero(remaining & (overlap[i] >= 0.55))
        remaining[hits] = False
        votes = len({ranked[j][0] for j in hits})
        out.append([*row[:5], votes])
    return np.asarray(out)


class Detectors:
    def __init__(self, device="0"):
        os.environ["YOLO_OFFLINE"] = "true"
        os.environ["YOLO_AUTOINSTALL"] = "false"
        if not STOCK.is_file() or not DEFAULT_WEIGHTS.is_file():
            raise FileNotFoundError("Missing local YOLO26x or players-v1 weights")
        from ultralytics import YOLO

        self.people, self.roles = YOLO(str(STOCK)), YOLO(str(DEFAULT_WEIGHTS))
        self.device = device

    def _predict(self, model, image, size, classes):
        result = model.predict(
            image,
            imgsz=size,
            conf=0.08,
            classes=classes,
            quantize=16 if self.device != "cpu" else None,
            device=self.device,
            max_det=300,
            verbose=False,
        )[0]
        return result.boxes.data.cpu().numpy().astype(float)

    def detect(self, image):
        groups = [self._predict(self.people, image, 1920, [0])]
        for x, tile in tiles(image):
            rows = self._predict(self.people, tile, 1536, [0])
            # Ignore bodies cut by an artificial tile boundary.
            valid = (
                (rows[:, 3] < tile.shape[0] - 3)
                & ((rows[:, 0] > 3) | (x == 0))
                & ((rows[:, 2] < tile.shape[1] - 3) | (x + tile.shape[1] == image.shape[1]))
            )
            rows[:, [0, 2]] += x
            groups.append(rows[valid])
        roles = self._predict(self.roles, image, 1536, [0, 1])
        # The specialised detector can find a person the general one missed.
        people = merge_people(groups)
        unmatched = np.ones(len(roles), bool)
        if len(people):
            unmatched = box_iou(roles[:, :4], people[:, :4]).max(1) < 0.35
        people = merge_people([*groups, roles[unmatched & (roles[:, 4] >= 0.4)]])
        return people, role_evidence(people[:, :4], roles, 0.38)[:, :2]

    def adjacent(self, frame):
        return self._predict(self.people, frame, 1536, [0])

    def role_pass(self, frame, boxes, flip=False):
        image = frame[:, ::-1].copy() if flip else frame
        roles = self._predict(self.roles, image, 1920, [0, 1])
        if flip:
            roles[:, [0, 2]] = frame.shape[1] - roles[:, [2, 0]]
        return role_evidence(boxes[:, :4], roles, 0.4)[:, :2]


def associate(target, rows, dx):
    """One-to-one assignment after compensating for the motion of the camera."""
    shifted = rows[:, :4].copy()
    shifted[:, [0, 2]] -= dx
    scores = box_iou(target[:, :4], shifted)
    scores[scores < 0.23] = 0
    i, j = linear_sum_assignment(-scores)
    valid = scores[i, j] > 0
    return i[valid], j[valid]


def shirt(image, box):
    """Torso colour and vertical contrast for the striped-shirt officials on this film."""
    left, top, right, bottom = box
    x1, x2 = np.rint([0.78 * left + 0.22 * right, 0.22 * left + 0.78 * right]).astype(int)
    y1, y2 = np.rint([0.8 * top + 0.2 * bottom, 0.52 * top + 0.48 * bottom]).astype(int)
    torso = image[y1:y2, x1:x2]
    if min(torso.shape[:2]) < 4:
        return [0, 0, 0, 0]
    hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(torso, cv2.COLOR_BGR2GRAY).astype(float)
    # Referee stripes vary more horizontally than vertically.
    contrast = np.abs(np.diff(gray, axis=1)).mean() - np.abs(np.diff(gray, axis=0)).mean()
    return [
        round(float(x), 2)
        for x in (np.median(hsv[:, :, 1]), np.median(gray), np.std(gray), contrast)
    ]


def observe(film, detector, target, index):
    cam, quality = film.register(target)
    people, roles = detector.detect(target)
    nearby = 0
    votes = [
        [r.tolist(), other.tolist()]
        for r, other in zip(roles, detector.role_pass(target, people, flip=True), strict=True)
    ]
    for frame in film.neighbours(index, target):
        try:
            other_cam, _ = film.register(frame)
        except ValueError:
            continue  # no temporal vote across cuts or unverified camera motion
        neighbours = detector.adjacent(frame)
        neighbour_roles = detector.role_pass(frame, neighbours)
        i, j = associate(people, neighbours, other_cam.u0 - cam.u0)
        for index_a, index_b in zip(i, j, strict=True):
            votes[index_a].append(neighbour_roles[index_b].tolist())
        nearby += 1
    feet = np.column_stack(((people[:, 0] + people[:, 2]) / 2, people[:, 3]))
    world = cam.image_to_court(feet)
    limits = np.array([film.spec.half_length, film.spec.half_width])
    observations = []
    for row, pos, role, evidence in zip(people, world, roles, votes, strict=True):
        if not np.isfinite(pos).all():
            continue
        distance = float((np.abs(pos) - limits).max())
        if distance > 12:
            continue
        observations.append(
            {
                "xyxy": row[:4].round(2).tolist(),
                "score": round(float(row[4]), 3),
                "views": int(row[5]),
                "nearby": len(evidence) - 2,
                "role_views": np.asarray(evidence).round(3).tolist(),
                "court_ft": pos.round(2).tolist(),
                "outside_ft": round(distance, 2),
                "role": role.round(3).tolist(),
                "shirt": shirt(target, row[:4]),
            }
        )
    return {"registration": quality, "neighbours": nearby, "people": observations}
