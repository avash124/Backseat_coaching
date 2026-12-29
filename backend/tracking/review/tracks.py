"""Turn the tracker's output for a short clip into the truth, on a local web page.

    python -m tracking.review.tracks --video CLIP --seed DIR

``DIR`` is what ``labeling export-tracks`` wrote. It is only read. The work is saved in
``DIR/review/`` after every change, and the finished tracks go to ``DIR/corrected/``.

A person has a box in every frame in which they are visible. Some of these are key boxes, from
the tracker or set by hand. The others are filled in on a straight line between the key boxes
around them. The state is always the seed with a list of changes applied to it, one after the
other. That list is what gets saved, and undo takes the last one off.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import threading
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np

from tracking.labeling import (
    MOT_LABELS,
    corrected_import,
    format_mot_rows,
    open_film,
    read_mot,
    sha256_file,
    write_corrected_tracks,
)
from tracking.review.serve import App, BadRequest, lock_folder, retry, save_json, serve

# What a frame holds for one person. The order is the priority when two people are joined.
NONE, FILLED, KEY, HAND = range(4)

# Saved work is a list of changes that is applied to the seed again at every start. RAISE THE
# VERSION when you change one of the values below, seed_state() or what a change does: otherwise
# the same list leads to other tracks. Saved work of another version isn't opened.
VERSION = 1
STRETCH_S = 5  # confirmed at once
FILL_S = 2.0  # a longer gap isn't filled by itself: a straight line would be a guess
SHORT_S = 0.5
START_FRAMES = 5  # the tracker shows a person only after it has seen them a few times
EDGE_SHARE = 0.01  # of the picture's width
MIN_BOX_PX = 4
APART_FRAMES = 5  # two people in different places for longer than this can't be the same one
OVERLAP_SHARE = 0.5  # of the smaller box, as in the screens that are scored

# Moments worth a look. These can change without a new version.
OVERLAP_S = 0.2
SAME_HEIGHT = 1.5  # nobody's box grows or shrinks more than this in the time of a short gap
JUMP_IOU, JUMP_HEIGHT = 0.4, 1.4
PLAYERS, COUNT_S = 10, 1.0

CACHE_BYTES = 400_000_000
BEST_QUALITY, WORST_QUALITY = 85, 30


@dataclass(frozen=True)
class Clip:
    first: int
    last: int
    fps: float
    width: int
    height: int

    @property
    def stretches(self) -> list[tuple[int, int]]:
        """First and last frame of each 5 s. A short rest belongs to the one before it."""
        length = round(STRETCH_S * self.fps)
        count = max(1, round((self.last - self.first + 1) / length))
        starts = [self.first + k * length for k in range(count)]
        return list(zip(starts, [s - 1 for s in starts[1:]] + [self.last], strict=True))

    def frames(self, seconds: float) -> int:
        return round(seconds * self.fps)

    def time(self, frame: int) -> str:
        minutes, seconds = divmod(frame / self.fps, 60)
        return f"{int(minutes)}:{math.floor(seconds * 10) / 10:04.1f}"

    def at_edge(self, box: np.ndarray) -> bool:
        x, y, w, h = box
        return min(x, y, self.width - x - w, self.height - y - h) <= EDGE_SHARE * self.width


@dataclass(frozen=True)
class Person:
    """``boxes`` (x, y, w, h) and ``kinds`` by frame number. Changes make new arrays."""

    boxes: np.ndarray
    kinds: np.ndarray
    role: str = "player"
    name: str = ""


@dataclass(frozen=True)
class State:
    people: dict[int, Person]
    next_id: int
    confirmed: frozenset[int] = frozenset()


def runs(mask: np.ndarray, join: int = 0) -> list[tuple[int, int]]:
    """First and last index of each run of True. Breaks of up to ``join`` don't end a run."""
    found = np.flatnonzero(mask)
    if not len(found):
        return []
    cuts = np.flatnonzero(np.diff(found) > join + 1)
    firsts, lasts = found[np.r_[0, cuts + 1]], found[np.r_[cuts, len(found) - 1]]
    return [(int(a), int(b)) for a, b in zip(firsts, lasts, strict=True)]


# --------------------------------------------------------------------------- changes


def _fill(boxes: np.ndarray, kinds: np.ndarray):
    """Recompute the filled boxes. Every visible run must start and end with a key box."""
    filled, keys = np.flatnonzero(kinds == FILLED), np.flatnonzero(kinds >= KEY)
    if len(filled):
        for side in range(4):
            boxes[filled, side] = np.interp(filled, keys, boxes[keys, side])
    boxes[kinds == NONE] = np.nan


def _bridge(clip: Clip, boxes: np.ndarray, kinds: np.ndarray, before: int, after: int):
    """Fill the gap between two visible frames, unless it is long or the person left the picture."""
    left = clip.at_edge(boxes[before]) or clip.at_edge(boxes[after])
    if after - before - 1 <= clip.frames(SHORT_S if left else FILL_S):
        kinds[before + 1 : after] = FILLED


def _cut(person: Person, *frames: int) -> tuple[np.ndarray, np.ndarray]:
    """Copies in which these frames are key boxes if they are visible, so a run can end there."""
    boxes, kinds = person.boxes.copy(), person.kinds.copy()
    for frame in frames:
        if 0 <= frame < len(kinds) and kinds[frame] == FILLED:
            kinds[frame] = KEY
    return boxes, kinds


def _moved(old: Person, boxes: np.ndarray) -> np.ndarray:
    """Frames in which the box isn't what it was."""
    return ~((old.boxes == boxes) | (np.isnan(old.boxes) & np.isnan(boxes))).all(axis=1)


def _checked_box(clip: Clip, box) -> np.ndarray:
    x, y, w, h = (float(value) for value in box)
    left, top = max(0.0, x), max(0.0, y)
    right, bottom = min(float(clip.width), x + w), min(float(clip.height), y + h)
    if not (right - left >= MIN_BOX_PX and bottom - top >= MIN_BOX_PX):
        raise BadRequest("The box is too small")
    return np.array([left, top, right - left, bottom - top])


# Each change returns the people that are different (None: gone), the frames in which a person
# has to look again, and what to tell them.
Change = tuple[dict[int, Person | None], np.ndarray, str]


def set_box(clip: Clip, state: State, id: int, frame: int, box, reach: int) -> Change:
    """A box by hand. The tracker's boxes up to ``reach`` frames away give way to a straight line,
    but not past another box set by hand, and not the first and last of a visible run."""
    old = state.people[id]
    boxes, kinds = old.boxes.copy(), old.kinds.copy()
    message = "Box set"
    if kinds[frame]:
        first, last = next(run for run in runs(kinds > NONE) if run[0] <= frame <= run[1])
        before = range(frame - 1, max(first, frame - reach - 1), -1)
        after = range(frame + 1, min(last, frame + reach + 1))
        for side in (before, after):
            for at in side:
                if kinds[at] == HAND:
                    break
                kinds[at] = FILLED
    else:
        visible = np.flatnonzero(kinds)
        near = int(visible[np.abs(visible - frame).argmin()])
        if abs(near - frame) <= clip.frames(FILL_S):
            kinds[min(near, frame) + 1 : max(near, frame)] = FILLED
            message = f"{id} is visible from {clip.time(near)} to {clip.time(frame)} now"
            if frame < near:
                message = f"{id} is visible from {clip.time(frame)} to {clip.time(near)} now"
        else:
            message = "Box set. The others are too far away to fill in the frames between"
    boxes[frame], kinds[frame] = _checked_box(clip, box), HAND
    _fill(boxes, kinds)
    touched = _moved(old, boxes)
    touched[frame] = True
    return {id: replace(old, boxes=boxes, kinds=kinds)}, touched, message


def add(clip: Clip, state: State, frame: int, box, role: str) -> Change:
    boxes, kinds = np.full((clip.last + 1, 4), np.nan), np.zeros(clip.last + 1, dtype=np.uint8)
    boxes[frame], kinds[frame] = _checked_box(clip, box), HAND
    return ({state.next_id: Person(boxes, kinds, role)}, kinds > NONE,
            f"New person {state.next_id}. Go on by up to a second and draw their box again")


def hide(clip: Clip, state: State, id: int, first: int, last: int) -> Change:
    old = state.people[id]
    boxes, kinds = _cut(old, first - 1, last + 1)
    if not kinds[first : last + 1].any():
        raise BadRequest(f"{id} isn't visible there anyway")
    kinds[first : last + 1] = NONE
    if not kinds.any():
        raise BadRequest(f"Then {id} would never be visible. Delete them instead")
    _fill(boxes, kinds)
    return ({id: replace(old, boxes=boxes, kinds=kinds)}, _moved(old, boxes),
            f"{id} is not visible from {clip.time(first)} to {clip.time(last)}")


def fill(clip: Clip, state: State, id: int, first: int, last: int) -> Change:
    """A straight line from the box in ``first`` to the box in ``last``, whatever was between."""
    old = state.people[id]
    if last - first < 2 or not (old.kinds[first] and old.kinds[last]):
        raise BadRequest(f"{id} needs a box in both frames, and frames between them")
    boxes, kinds = _cut(old, first, last)
    kinds[first + 1 : last] = FILLED
    _fill(boxes, kinds)
    touched = _moved(old, boxes)
    touched[first : last + 1] = True
    return ({id: replace(old, boxes=boxes, kinds=kinds)}, touched,
            f"{id} filled in from {clip.time(first)} to {clip.time(last)}")


def _around(kinds: np.ndarray, frame: int) -> list[int]:
    """The last visible frame before ``frame`` and the first one from it on, if there are any."""
    visible = np.flatnonzero(kinds)
    at = int(np.searchsorted(visible, frame))
    return [int(f) for f in visible[max(0, at - 1) : at + 1]]


def split(clip: Clip, state: State, id: int, frame: int) -> Change:
    old = state.people[id]
    boxes, kinds = _cut(old, frame - 1, frame)
    before, after = kinds.copy(), kinds.copy()
    before[frame:], after[:frame] = NONE, NONE
    if not before.any() or not after.any():
        raise BadRequest(f"{id} has boxes on one side of this frame only, nothing to split")
    touched = np.zeros(len(kinds), dtype=bool)
    touched[_around(kinds, frame)] = True
    parts = []
    for part in (before, after):
        own = boxes.copy()
        _fill(own, part)
        parts.append(replace(old, boxes=own, kinds=part))
    return ({id: parts[0], state.next_id: replace(parts[1], name="")}, touched,
            f"{id} ends here, {state.next_id} goes on")


def swap(clip: Clip, state: State, id: int, other: int, frame: int) -> Change:
    """From this frame on, each goes on with the other's boxes."""
    if id == other:
        raise BadRequest("Pick another person")
    halves = {who: _cut(state.people[who], frame - 1, frame) for who in (id, other)}
    if not any(kinds[frame:].any() for _, kinds in halves.values()):
        raise BadRequest(f"Neither {id} nor {other} is visible from here on")
    changes: dict[int, Person | None] = {}
    touched = np.zeros(clip.last + 1, dtype=bool)
    for who, whose in ((id, other), (other, id)):
        boxes = np.r_[halves[who][0][:frame], halves[whose][0][frame:]]
        kinds = np.r_[halves[who][1][:frame], halves[whose][1][frame:]]
        around = _around(kinds, frame)
        touched[around] = True
        if len(around) == 2:
            _bridge(clip, boxes, kinds, *around)
            touched[around[0] : around[1] + 1] |= kinds[around[0] : around[1] + 1] == FILLED
        _fill(boxes, kinds)
        old = state.people[who]
        changes[who] = replace(old, boxes=boxes, kinds=kinds) if kinds.any() else None
    if state.people[id].role != state.people[other].role:
        for _, kinds in halves.values():
            touched[frame:] |= kinds[frame:] > NONE
    return changes, touched, f"{id} and {other} change places from here on"


def _apart(a: Person, b: Person) -> np.ndarray:
    """Frames in which both have a box, in different places."""
    inter, smaller, _ = _overlap(a.boxes, b.boxes)
    return (a.kinds > NONE) & (b.kinds > NONE) & (inter < OVERLAP_SHARE * smaller)


def merge(clip: Clip, state: State, keep: int, gone: int) -> Change:
    """Make two people one. Where both have a box, one set by hand beats one from the tracker, and
    that beats a filled one. Between equals, the box of ``keep`` stays."""
    if keep == gone:
        raise BadRequest("Pick another person")
    a, b = state.people[keep], state.people[gone]
    apart = np.flatnonzero(_apart(a, b))
    if len(apart) > APART_FRAMES:
        raise BadRequest(
            f"{keep} and {gone} are in different places at {clip.time(int(apart[0]))}, so they "
            f"can't be one person. If they change places at some frame, do that there (C)"
        )
    from_b = b.kinds > a.kinds
    boxes = np.where(from_b[:, None], b.boxes, a.boxes)
    kinds = np.where(from_b, b.kinds, a.kinds)
    touched = (a.kinds > NONE) & (b.kinds > NONE)
    visible = np.flatnonzero(kinds)
    for at in np.flatnonzero(np.diff(from_b[visible])):
        before, after = int(visible[at]), int(visible[at + 1])
        touched[[before, after]] = True
        if after - before > 1:
            _bridge(clip, boxes, kinds, before, after)
            touched[before + 1 : after] = kinds[before + 1 : after] > NONE
    _fill(boxes, kinds)
    # Key boxes of one between those of the other bend the lines that were filled in there.
    for person in (a, b):
        touched |= _moved(person, boxes) & (person.kinds > NONE)
    if a.role != b.role:
        touched |= b.kinds > NONE
    merged = replace(a, boxes=boxes, kinds=kinds, name=a.name or b.name)
    return {keep: merged, gone: None}, touched, f"{gone} is now part of {keep}"


def delete(clip: Clip, state: State, id: int) -> Change:
    return {id: None}, state.people[id].kinds > NONE, f"{id} deleted"


def set_role(clip: Clip, state: State, id: int, role: str) -> Change:
    old = state.people[id]
    touched = (old.kinds > NONE) & (role != old.role)
    return {id: replace(old, role=role)}, touched, f"{id} is a {role}"


def set_name(clip: Clip, state: State, id: int, name: str) -> Change:
    old, name = state.people[id], name.strip()[:30]
    touched = np.zeros(clip.last + 1, dtype=bool)
    return {id: replace(old, name=name)}, touched, f"{id} is {name or 'without a name'}"


CHANGES: dict[str, Callable[..., Change]] = {
    "box": set_box, "add": add, "hide": hide, "fill": fill, "split": split, "swap": swap,
    "merge": merge, "delete": delete, "role": set_role, "name": set_name,
}


def apply(clip: Clip, state: State, op: dict) -> tuple[State, str]:
    """The state after one change, and a message. The old state stays as it is."""
    kind, args = op.get("op"), {key: value for key, value in op.items() if key != "op"}
    if kind in ("confirm", "reopen"):
        k = args.get("stretch")
        if not isinstance(k, int) or not 0 <= k < len(clip.stretches):
            raise BadRequest("No such stretch")
        first, last = (clip.time(frame) for frame in clip.stretches[k])
        if kind == "confirm":
            return replace(state, confirmed=state.confirmed | {k}), f"{first} to {last} confirmed"
        return replace(state, confirmed=state.confirmed - {k}), f"{first} to {last} is open again"
    if kind not in CHANGES:
        raise BadRequest(f"Unknown change {kind!r}")
    for key in {"id", "other", "keep", "gone"} & args.keys():
        if args[key] not in state.people:
            raise BadRequest(f"There is no person {args[key]} any more")
    for key in {"frame", "first", "last"} & args.keys():
        if not isinstance(args[key], int) or not clip.first <= args[key] <= clip.last:
            raise BadRequest("That frame isn't part of the clip")
    if "role" in args and args["role"] not in MOT_LABELS:
        raise BadRequest(f"The role must be one of {MOT_LABELS}")
    changes, touched, message = CHANGES[kind](clip, state, **args)
    people = {id: person for id, person in (state.people | changes).items() if person is not None}
    reopened = {k for k, (first, last) in enumerate(clip.stretches)
                if touched[first : last + 1].any()}
    next_id = max(state.next_id, max(changes) + 1)
    return State(people, next_id, state.confirmed - reopened), message


def seed_state(clip: Clip, rows: np.ndarray) -> State:
    """The tracker's people. Short gaps are filled in, as after joining two pieces."""
    people = {}
    for id in np.unique(rows[:, 1]).astype(int).tolist():
        own = rows[rows[:, 1] == id]
        frames = own[:, 0].astype(int) - 1
        boxes = np.full((clip.last + 1, 4), np.nan)
        kinds = np.zeros(clip.last + 1, dtype=np.uint8)
        boxes[frames], kinds[frames] = own[:, 2:6], KEY
        first = int(frames.min())
        if clip.first < first <= clip.first + START_FRAMES:
            boxes[clip.first], kinds[clip.first] = boxes[first], KEY
        visible = runs(kinds > NONE)
        for (_, before), (after, _) in pairwise(visible):
            _bridge(clip, boxes, kinds, before, after)
        _fill(boxes, kinds)
        people[id] = Person(boxes, kinds, MOT_LABELS[int(own[0, 7]) - 1])
    return State(people, max(people, default=0) + 1)


# --------------------------------------------------------------------------- moments to look at


def _overlap(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Intersection, smaller area and union of x, y, w, h boxes. A NaN box gives 0, NaN, NaN."""
    low = np.maximum(a[..., :2], b[..., :2])
    high = np.minimum(a[..., :2] + a[..., 2:], b[..., :2] + b[..., 2:])
    inter = np.nan_to_num(np.clip(high - low, 0, None).prod(axis=-1))
    area_a, area_b = a[..., 2:].prod(axis=-1), b[..., 2:].prod(axis=-1)
    return inter, np.minimum(area_a, area_b), area_a + area_b - inter


def _other_piece(clip: Clip, people: dict[int, Person], spans: dict[int, tuple[int, int]],
                 id: int, ends: bool) -> int | None:
    """Who may be the same person after ``id`` ends (or before ``id`` starts)."""
    at = spans[id][1 if ends else 0]
    box = people[id].boxes[at]
    best, best_distance = None, math.inf
    for other, person in people.items():
        there = spans[other][0 if ends else 1]
        wait = (there - at if ends else at - there) / clip.fps
        if other == id or not -SHORT_S <= wait <= FILL_S:
            continue
        step = person.boxes[there] - box
        low, height = sorted((box[3], person.boxes[there][3]))
        if height > SAME_HEIGHT * low:
            continue
        distance = math.hypot(step[0] + step[2] / 2, step[1] + step[3] / 2) / height
        # A runner covers about two of their own heights in a second.
        if distance < min(best_distance, 1 + 2 * max(0.0, wait)) and (
            _apart(people[id], person).sum() <= APART_FRAMES
        ):
            best, best_distance = other, distance
    return best


def find_moments(clip: Clip, people: dict[int, Person]) -> list[dict]:
    """What looks wrong, in the order of the clip."""
    moments = []

    def note(kind, ids, frame, first, last, text, join=None):
        moments.append({"kind": kind, "people": ids, "frame": int(frame), "first": int(first),
                        "last": int(last), "text": text, "join": join})

    ids = sorted(people)
    visible = {id: runs(people[id].kinds > NONE) for id in ids}
    spans = {id: (visible[id][0][0], visible[id][-1][1]) for id in ids}
    overlapping = {id: np.zeros(clip.last + 1, dtype=bool) for id in ids}
    for k, id in enumerate(ids):
        start, stop = spans[id]
        others = [other for other in ids[k + 1 :]
                  if spans[other][0] <= stop and spans[other][1] >= start]
        if not others:
            continue
        inter, smaller, _ = _overlap(
            people[id].boxes[start : stop + 1],
            np.stack([people[other].boxes[start : stop + 1] for other in others]),
        )
        close = inter >= OVERLAP_SHARE * smaller
        for row in np.flatnonzero(close.any(axis=1)):
            other = others[row]
            for first, last in runs(close[row], clip.frames(SHORT_S)):
                if last - first + 1 >= clip.frames(OVERLAP_S):
                    first, last = first + start, last + start
                    note("overlap", [id, other], first, first, last, f"{id} and {other} overlap")
                    for who in (id, other):
                        overlapping[who][max(0, first - 1) : last + 2] = True
    for id in ids:
        kinds, own = people[id].kinds, people[id].boxes
        for first, last in visible[id]:
            if first > clip.first and not clip.at_edge(own[first]):
                piece = (_other_piece(clip, people, spans, id, ends=False)
                         if first == spans[id][0] else None)
                note("start", [id], first, first, first, f"{id} appears", piece)
            if last < clip.last and not clip.at_edge(own[last]):
                piece = (_other_piece(clip, people, spans, id, ends=True)
                         if last == spans[id][1] else None)
                note("end", [id], last, last, last, f"{id} disappears", piece)
        inter, _, union = _overlap(own[:-1], own[1:])
        ratio = own[1:, 3] / own[:-1, 3]
        jump = (inter < JUMP_IOU * union) | (np.maximum(ratio, 1 / ratio) > JUMP_HEIGHT)
        jump &= (kinds[:-1] < HAND) | (kinds[1:] < HAND)
        jump &= ~overlapping[id][1:]  # an overlap gets looked at anyway
        for first, last in runs(jump, clip.frames(1)):
            note("jump", [id], first + 1, first, last + 1, f"The box of {id} jumps")
        for first, last in runs(kinds == FILLED):
            by_hand = kinds[first - 1] == HAND and kinds[last + 1] == HAND
            if last - first + 1 > clip.frames(SHORT_S) and not by_hand:
                note("filled", [id], (first + last) // 2, first, last, f"{id} is filled in here")
    players = np.zeros(clip.last + 1, dtype=int)
    for person in people.values():
        if person.role == "player":
            players += person.kinds > NONE
    in_clip = np.arange(clip.last + 1) >= clip.first
    for wrong in (in_clip & (players < PLAYERS), in_clip & (players > PLAYERS)):
        for first, last in runs(wrong, clip.frames(SHORT_S)):
            if last - first + 1 >= clip.frames(COUNT_S):
                usual = np.bincount(players[first : last + 1]).argmax()
                note("count", [], first, first, last, f"{usual} players, not {PLAYERS}")
    return sorted(moments, key=lambda m: (m["frame"], m["kind"], m["people"]))


# --------------------------------------------------------------------------- pictures


class Pictures:
    """Every frame of the clip as JPEG in memory, decoded once in the background."""

    def __init__(self, video: Path, clip: Clip):
        self.video, self.clip = video, clip
        self.jpegs: dict[int, bytes] = {}
        self.error = ""
        self.thread = threading.Thread(target=self._load, daemon=True)
        self.thread.start()

    def _load(self):
        try:
            left, quality = CACHE_BYTES, BEST_QUALITY
            with open_film(self.video) as reader:
                for frame in reader:
                    if frame.index > self.clip.last:
                        break
                    share = left / (self.clip.last + 1 - frame.index)
                    jpeg = cv2.imencode(
                        ".jpg", frame.image, [cv2.IMWRITE_JPEG_QUALITY, quality]
                    )[1].tobytes()
                    self.jpegs[frame.index] = jpeg
                    left -= len(jpeg)
                    # As good as the memory allows: what is left is shared out as we go.
                    if len(jpeg) > share:
                        quality = max(WORST_QUALITY, quality - 5)
                    elif len(jpeg) < 0.85 * share:
                        quality = min(BEST_QUALITY, quality + 5)
            missing = self.clip.last + 1 - self.clip.first - len(self.jpegs)
            if missing > 0:
                self.error = f"The clip ends {missing} frames before the seed does"
        except Exception as error:  # noqa: BLE001 - in a thread, only the page can show it.
            self.error = f"The clip can't be read: {error}"


# --------------------------------------------------------------------------- the page's server


class TracksApp(App):
    page = "tracks.html"

    def __init__(self, video: Path, seed_dir: Path):
        video, self.dir = Path(video).resolve(), Path(seed_dir).resolve()
        self.seed = json.loads((self.dir / "seed.json").read_text(encoding="utf-8"))
        seed_gt = self.dir / "gt" / "gt.txt"
        if self.seed["frame_stride"] != 1:
            raise ValueError("The seed skips frames. Track the clip with every frame")
        self.hashes = {"video_sha256": sha256_file(video), "seed_gt_sha256": sha256_file(seed_gt)}
        # Seeds written before M3 don't say which video they are from.
        if self.seed.get("video_sha256") not in (None, self.hashes["video_sha256"]):
            raise ValueError(f"{video.name} isn't the video that was tracked for {self.dir}")
        with open_film(video) as reader:
            size = (reader.metadata.width, reader.metadata.height)
        if size != (self.seed["width"], self.seed["height"]):
            raise ValueError(f"{video.name} has another picture size than the seed")
        first, last = self.seed["frame_range"]
        self.clip = Clip(first, last, float(self.seed["fps"]), *size)
        self.start = seed_state(self.clip, read_mot(seed_gt))
        self.path = self.dir / "review" / "tracks.json"
        self.corrected = self.dir / "corrected"
        # Before the lock, which makes the folder: a refused start leaves nothing behind.
        if not self.path.is_file() and any(self.corrected.glob("*")):
            raise ValueError(self._mismatch())
        self.lock = lock_folder(self.path.parent)
        self._open()
        self.pictures = Pictures(video, self.clip)

    def _open(self):
        self.saved = {"version": VERSION, **self.hashes, "revision": 0, "ops": [], "seen": [],
                      "seconds": {}}
        if self.path.exists():
            self.saved = json.loads(self.path.read_text(encoding="utf-8"))
            if self.saved["version"] != VERSION:
                raise ValueError(
                    f"{self.path} was made with version {self.saved['version']} of this page, "
                    f"this is version {VERSION}, which would turn the saved steps into other "
                    f"tracks. Nothing was changed. Finish the work with the code it was begun "
                    f"with, or move {self.path.parent} aside to start again"
                )
            if any(self.saved[key] != value for key, value in self.hashes.items()):
                raise ValueError(f"{self.path} belongs to another clip or another seed. "
                                 f"Move that folder away to start again")
        self.state = self._replay(self.saved["ops"])
        self.moments = find_moments(self.clip, self.state.people)
        self.undone: list[dict] = []
        if not self._corrected_is_this_work():
            raise ValueError(self._mismatch())
        self._sync_corrected()

    def _mismatch(self) -> str:
        review = self.path.parent
        return (f"{self.corrected} holds finished tracks, but {review} is not the work they were "
                f"made from. Nothing was changed. Put the right review folder back. Or move "
                f"{self.corrected} somewhere else and start again: the page then shows only what "
                f"is in {review}, and starts from the beginning if that is empty")

    def _corrected_is_this_work(self) -> bool:
        """Finished tracks are only replaced by the work they came from, never by older work.

        A change removes them before it is saved, and their record is written last and removed
        first. So a crash leaves no record, and only beside a finished review. Anything else was
        put there from outside, for example by OneDrive or from a backup.
        """
        gt = self.corrected / "gt.txt"
        finished = len(self.state.confirmed) == len(self.clip.stretches)
        if gt.with_name("import.json").exists():
            return (finished and corrected_import(gt) is not None
                    and gt.read_text(encoding="utf-8") == format_mot_rows(self._rows()))
        return finished or not gt.exists()

    def _replay(self, ops: list[dict]) -> State:
        state = self.start
        for op in ops:
            state, _ = apply(self.clip, state, op)
        return state

    # ----- requests

    def get(self, path: str, query: dict[str, str]) -> tuple[bytes, str] | dict:
        if path == "frame":
            jpeg = self.pictures.jpegs.get(int(query["i"]))
            if jpeg is None:
                raise BadRequest(self.pictures.error or "This frame isn't loaded yet")
            return jpeg, "image/jpeg"
        if path == "progress":
            return {"loaded": len(self.pictures.jpegs), "error": self.pictures.error}
        if path == "state":
            clip = self.clip
            return {
                "clip": {"first": clip.first, "last": clip.last, "fps": clip.fps,
                         "width": clip.width, "height": clip.height,
                         "stretches": clip.stretches, "group": self.seed["group_id"]},
                **self._view(self.state.people),
            }
        return super().get(path, query)

    def post(self, path: str, body: dict) -> dict:
        if path == "time":
            k, seconds = int(body["stretch"]), float(body["seconds"])
            if not 0 <= k < len(self.clip.stretches) or not 0 <= seconds <= 120:
                raise BadRequest("Not a time")
            times = self.saved["seconds"]
            self._save(seconds={**times, str(k): round(times.get(str(k), 0) + seconds, 1)})
            return {"estimate": self._estimate()}
        if body.get("revision") != self.saved["revision"]:
            raise BadRequest("Something changed in another tab, so this wasn't done. "
                             "This tab is up to date again, please repeat your last step")
        if path == "seen":
            mark = {key: body[key] for key in ("kind", "people", "frame")}
            others = [other for other in self.saved["seen"] if not self._same_moment(other, mark)]
            self._save(seen=[*others, mark] if body["seen"] else others)
            return self._view({})
        ops, before = self.saved["ops"], self.state.people
        if path == "change":
            op = body["op"]
            if op.get("op") == "confirm":
                self._check_seen(op["stretch"])
            state, message = apply(self.clip, self.state, op)
            self._commit([*ops, op], state)
            self.undone = []
        elif path == "undo":
            if not ops:
                raise BadRequest("Nothing to undo")
            self._commit(ops[:-1], self._replay(ops[:-1]))
            self.undone.append(ops[-1])
            message = f"Undone: {ops[-1]['op']}"
        elif path == "redo":
            if not self.undone:
                raise BadRequest("Nothing to redo")
            state, message = apply(self.clip, self.state, self.undone[-1])
            self._commit([*ops, self.undone[-1]], state)
            self.undone.pop()
        else:
            return super().post(path, body)
        after = self.state.people
        changed = {id: after.get(id) for id in before.keys() | after.keys()
                   if not _same(before.get(id), after.get(id))}
        return {**self._view(changed), "message": message}

    # ----- saving

    def _commit(self, ops: list[dict], state: State):
        """Nothing counts before it is on disk, so a failed save changes nothing."""
        finished = len(state.confirmed) == len(self.clip.stretches)
        if finished and self._unchanged(state):
            raise BadRequest("Nothing was corrected yet: these are all still the tracker's boxes")
        # Taken away first: finished tracks must never be older than the work.
        self._remove_corrected()
        self._save(ops=ops, revision=self.saved["revision"] + 1)
        self.state = state
        self.moments = find_moments(self.clip, state.people)
        self._sync_corrected()

    def _unchanged(self, state: State) -> bool:
        # Names, keyframe markers and edits that were reverted don't change the scored tracks.
        return state.people.keys() == self.start.people.keys() and all(
            person.role == self.start.people[id].role
            and np.array_equal(person.boxes, self.start.people[id].boxes, equal_nan=True)
            for id, person in state.people.items()
        )

    def _save(self, **changes):
        saved = {**self.saved, **changes}
        save_json(self.path, saved)
        self.saved = saved

    def _rows(self) -> list[tuple]:
        return [
            (frame + 1, id, *person.boxes[frame], 1, MOT_LABELS.index(person.role) + 1, 1)
            for id, person in self.state.people.items()
            for frame in np.flatnonzero(person.kinds)
        ]

    def _remove_corrected(self):
        # The record goes first: without it, the rest doesn't count as corrected.
        for name in ("import.json", "gt.txt", "labels.txt"):
            retry(lambda file=self.corrected / name: file.unlink(missing_ok=True))

    def _sync_corrected(self):
        """Write or remove corrected/. At the start too, after a crash while it was written."""
        if self.path.exists():
            # Only for information: written again at the next change, and no reason to call a
            # change unsaved.
            with contextlib.suppress(OSError):
                save_json(self.path.with_name("summary.json"), self._summary())
        if len(self.state.confirmed) < len(self.clip.stretches):
            self._remove_corrected()
        elif corrected_import(self.corrected / "gt.txt") is None:
            try:
                retry(lambda: write_corrected_tracks(
                    self.corrected / "gt.txt", self._rows(), kind="review",
                    group_id=self.seed["group_id"],
                    video_sha256=self.hashes["video_sha256"],
                    frame_range=(self.clip.first, self.clip.last),
                    source={"seed_gt_sha256": self.hashes["seed_gt_sha256"],
                            "review": self._summary()},
                ))
            except OSError as error:
                raise BadRequest(f"Your work is saved, but the finished tracks can't be written "
                                 f"to {self.corrected}. Stop the page and start it again, then "
                                 f"they are written ({error})") from None

    # ----- what the page shows

    def _same_moment(self, a: dict, b: dict) -> bool:
        return (a["kind"] == b["kind"] and a["people"] == b["people"]
                and abs(a["frame"] - b["frame"]) <= self.clip.frames(SHORT_S))

    def _moments(self) -> list[dict]:
        marks = defaultdict(list)
        for mark in self.saved["seen"]:
            marks[mark["kind"], *mark["people"]].append(mark)
        return [
            {**moment, "seen": any(self._same_moment(moment, mark)
                                   for mark in marks[moment["kind"], *moment["people"]])}
            for moment in self.moments
        ]

    def _check_seen(self, stretch: int):
        first, last = self.clip.stretches[stretch]
        left = sum(first <= m["frame"] <= last and not m["seen"] for m in self._moments())
        if left:
            raise BadRequest(f"{left} moment{'s' * (left > 1)} in this stretch still to look at")

    def _estimate(self) -> dict:
        times, done = self.saved["seconds"], self.state.confirmed
        left = None
        if len(done) >= 2:  # 10 s of the clip
            each = sum(times.get(str(k), 0) for k in done) / len(done)
            left = round(each * (len(self.clip.stretches) - len(done)))
        return {"spent_s": round(sum(times.values())), "left_s": left}

    def _summary(self) -> dict:
        people = self.state.people.values()
        kinds = np.concatenate([person.kinds for person in people] or [np.zeros(0, np.uint8)])
        return {
            "stretches": len(self.clip.stretches),
            "stretches_confirmed": len(self.state.confirmed),
            "active_seconds": self._estimate()["spent_s"],
            "people": dict(Counter(person.role for person in people)),
            "boxes": {"tracker": int((kinds == KEY).sum()), "by_hand": int((kinds == HAND).sum()),
                      "filled_in": int((kinds == FILLED).sum())},
            "changes": dict(Counter(op["op"] for op in self.saved["ops"])),
        }

    def _view(self, changed: dict[int, Person | None]) -> dict:
        return {
            "revision": self.saved["revision"],
            "people": {id: person and _as_json(person) for id, person in changed.items()},
            "confirmed": sorted(self.state.confirmed),
            "moments": self._moments(),
            "estimate": self._estimate(),
            "finished": len(self.state.confirmed) == len(self.clip.stretches),
        }


def _same(a: Person | None, b: Person | None) -> bool:
    """Undo builds everybody anew, but most are as before."""
    if a is None or b is None:
        return a is b
    return a is b or (a.role == b.role and a.name == b.name
                      and np.array_equal(a.kinds, b.kinds)
                      and np.array_equal(a.boxes, b.boxes, equal_nan=True))


def _as_json(person: Person) -> dict:
    """``kinds`` as a string of digits, ``boxes`` in a row for the visible frames."""
    return {"role": person.role, "name": person.name, "kinds": "".join(map(str, person.kinds)),
            "boxes": person.boxes[person.kinds > NONE].ravel().tolist()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--video", type=Path, required=True, help="the clip that was tracked")
    parser.add_argument("--seed", type=Path, required=True, help="folder from export-tracks")
    parser.add_argument("--port", type=int, default=8220)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)
    try:
        app = TracksApp(args.video, args.seed)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
    serve(app, args.port, not args.no_browser)


if __name__ == "__main__":
    main()
