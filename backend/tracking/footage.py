"""Which stretch of which film each group covers, and which files show the same footage.

Held-out film must never reach training. A group id alone can't ensure that: the same minute of a
game can sit in the whole film, in a cut of it and in a short clip, each with a file hash of its
own. So `evalsets/groups.yaml` ties every group to a stretch of one file, and its `same_footage`
list ties the files to each other. Everything that takes frames out of a film, or puts frames into
a dataset, asks here first.

This protects against mistakes: a wrong group id, a wrong file, another copy of the film, an old
batch. It can't notice a copy that nobody registered, nor files falsified on purpose.

Times are the file's own, in seconds, as `decode.VideoReader` gives them. `start_s` is inclusive,
`end_s` exclusive, and None means the end of the file.
"""

import math
import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path

from tracking.datasets.common import validate_group_id
from tracking.datasets.splits import QUARANTINE_PATH, load_quarantine, read_yaml

QUARANTINE_FILE = QUARANTINE_PATH
GROUPS_FILE = QUARANTINE_FILE.with_name("groups.yaml")
TOLERANCE_S = 1e-3  # for rounded times; far less than any frame lasts

Span = tuple[float, float | None]


class FootageError(ValueError):
    """The registry contradicts itself, or footage doesn't belong to the group it is used for."""


@dataclass(frozen=True)
class Group:
    id: str
    video_sha256: str
    start_s: float
    end_s: float | None
    frames: tuple[int, int] | None  # first and last, 0-based
    held_out: bool
    use: str


@dataclass(frozen=True)
class Copy:
    """start_s..end_s of one file show the same footage as `of` from at_s on."""

    video_sha256: str
    start_s: float
    end_s: float
    of: str
    at_s: float


@dataclass(frozen=True)
class Footage:
    groups: dict[str, Group]
    copies: dict[str, tuple[Copy, ...]]  # by the file that is the copy

    def _places(
        self, video: str, start: float, end: float, shift: float = 0.0
    ) -> Iterator[tuple[str, float, float, float]]:
        """The stretch itself, then where the films it was cut from show it.

        Each is (file, start, end, shift), with shift = its time there minus its time here.
        """
        yield video, start, end, shift
        for copy in self.copies.get(video, ()):
            low, high = max(start, copy.start_s), min(end, copy.end_s)
            if high - low > TOLERANCE_S:
                offset = copy.at_s - copy.start_s
                yield from self._places(copy.of, low + offset, high + offset, shift + offset)

    def _matches(self, video: str, group: Group) -> list[tuple[float, float, float]]:
        """(start, end, offset): where `video` shows `group`, and how much later its own file does.

        Two files show the same footage if both lead back to the same place in one film.
        """
        home = list(self._places(group.video_sha256, group.start_s, _end(group.end_s)))
        return sorted(
            (max(start, low) - shift, min(end, high) - shift, shift - home_shift)
            for file, start, end, shift in self._places(video, 0.0, math.inf)
            for home_file, low, high, home_shift in home
            if file == home_file and min(end, high) - max(start, low) > TOLERANCE_S
        )

    def stretches(self, video: str, group: Group) -> list[tuple[float, float]]:
        """Where `video` shows `group`, in the times of `video`."""
        merged: list[tuple[float, float]] = []
        for start, end, _ in self._matches(video, group):
            if merged and start <= merged[-1][1] + TOLERANCE_S:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        return merged

    def same_numbers(self, video: str, group: Group) -> bool:
        """Whether a frame has the same number in `video` as in the group's own file."""
        return all(abs(offset) <= TOLERANCE_S for *_, offset in self._matches(video, group))

    def shown(self, video: str, start: float, end: float) -> set[str]:
        return {
            group.id
            for group in self.groups.values()
            for low, high in self.stretches(video, group)
            if min(end, high) - max(start, low) > TOLERANCE_S
        }


def _end(end_s: float | None) -> float:
    return math.inf if end_s is None else float(end_s)


def _sha256(value, where: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise FootageError(f"{where}: {value!r} is not the sha256 of a file")
    return value


def _group(group_id: str, entry: dict, held_out: bool) -> Group:
    use = str(entry["use"])
    if not use.startswith("evaluation" if held_out else "training"):
        raise FootageError(
            f"{group_id}: groups.yaml says use: {use!r}, but the group is "
            f"{'' if held_out else 'not '}in quarantine.yaml. A held-out group needs a use that "
            f"starts with 'evaluation' and a line in quarantine.yaml; one for training needs "
            f"'training' and no such line."
        )
    frames = entry.get("frames")
    group = Group(
        id=validate_group_id(group_id),
        video_sha256=_sha256(entry["video_sha256"], group_id),
        start_s=float(entry["start_s"]),
        end_s=None if entry["end_s"] is None else float(entry["end_s"]),
        frames=None if frames is None else (int(frames[0]), int(frames[1])),
        held_out=held_out,
        use=use,
    )
    if not 0 <= group.start_s < _end(group.end_s):
        raise FootageError(f"{group_id}: impossible times {group.start_s} to {group.end_s} s")
    return group


def _copies(entries: Iterable[dict], group_videos: set[str]) -> dict[str, tuple[Copy, ...]]:
    copies: dict[str, tuple[Copy, ...]] = {}
    for entry in entries:
        copy = Copy(
            _sha256(entry["video_sha256"], "same_footage"),
            float(entry["start_s"]),
            float(entry["end_s"]),
            _sha256(entry["of"], "same_footage"),
            float(entry["at_s"]),
        )
        if not 0 <= copy.start_s < copy.end_s < math.inf or not 0 <= copy.at_s < math.inf:
            raise FootageError(f"same_footage: impossible times in {copy}")
        copies[copy.video_sha256] = (*copies.get(copy.video_sha256, ()), copy)

    for video, parts in copies.items():
        ordered = sorted(parts, key=lambda part: part.start_s)
        if any(a.end_s - b.start_s > TOLERANCE_S for a, b in pairwise(ordered)):
            raise FootageError(
                f"same_footage: two entries cover the same part of {video[:12]}. If all three "
                f"files show it, register one film as a copy of the other instead."
            )
        for part in parts:
            if part.of not in group_videos and part.of not in copies:
                raise FootageError(
                    f"same_footage: {part.of[:12]}, which {video[:12]} is a copy of, isn't the "
                    f"video of any group. Check the hash."
                )

    def follow(video: str, seen: tuple[str, ...]):
        if video in seen:
            raise FootageError(f"same_footage: {video[:12]} is a copy of itself")
        for part in copies.get(video, ()):
            follow(part.of, (*seen, video))

    for video in copies:
        follow(video, ())
    return copies


def load_footage(
    groups_file: Path = GROUPS_FILE, quarantine_file: Path = QUARANTINE_FILE
) -> Footage:
    data = read_yaml(groups_file)
    quarantine = load_quarantine(quarantine_file)
    groups = {
        group_id: _group(group_id, entry, group_id in quarantine)
        for group_id, entry in data["groups"].items()
    }
    videos = {group.video_sha256 for group in groups.values()}
    footage = Footage(groups, _copies(data.get("same_footage") or [], videos))
    for group in groups.values():
        others = footage.shown(group.video_sha256, group.start_s, _end(group.end_s)) - {group.id}
        if others:
            raise FootageError(
                f"{group.id} and {', '.join(sorted(others))} show the same footage. Every second "
                f"of film may belong to one group only; correct the times in {groups_file}."
            )
    return footage


def _seconds(stretches: Iterable[tuple[float, float]]) -> str:
    return " and ".join(
        f"from {start:g} s on" if end == math.inf else f"{start:g} to {end:g} s"
        for start, end in stretches
    )


def _find(
    footage: Footage, video: str, group_id: str
) -> tuple[Group, list[tuple[float, float]]]:
    """The group as this video shows it, and all stretches where it does."""
    group = footage.groups.get(group_id)
    if group is None:
        raise FootageError(
            f"Group {group_id!r} is not registered. Add it to evalsets/groups.yaml first, and to "
            f"evalsets/quarantine.yaml if it is held out. Registered: {sorted(footage.groups)}"
        )
    stretches = footage.stretches(video, group)
    if not stretches:
        shown = sorted(footage.shown(video, 0.0, math.inf))
        advice = (
            f"It shows {', '.join(shown)}." if shown else
            "If it is a copy or a cut of that film, add it to same_footage in "
            "evalsets/groups.yaml. If it is another film, it needs a group of its own."
        )
        raise FootageError(
            f"This video ({video[:12]}) doesn't show {group_id}, which is in "
            f"{group.video_sha256[:12]}. {advice}"
        )
    end = stretches[-1][1]
    return replace(
        group,
        video_sha256=video,
        start_s=stretches[0][0],
        end_s=None if end == math.inf else end,
        frames=group.frames if footage.same_numbers(video, group) else None,
    ), stretches


def _elsewhere(footage: Footage, video: str, start: float, end: float, group_id: str) -> str:
    others = sorted(footage.shown(video, start, end) - {group_id})
    names = [f"{g} (held out)" if footage.groups[g].held_out else g for g in others]
    return f" That part shows {', '.join(names)}." if names else ""


def check_sampling(
    video_sha256: str,
    group_id: str,
    spans: Sequence[Span],
    footage: Footage | None = None,
) -> Group:
    """Refuse to take frames for a group from another film, or from outside its times.

    `spans` are [(start_s, end_s)] in the times of this video; an end of None means the group's
    end. Returns the group **as this video shows it**: start_s, end_s and frames are those of the
    file given, which matters if that is a copy. An empty `spans` only looks the group up.
    """
    footage = footage or load_footage()
    group, stretches = _find(footage, video_sha256, group_id)
    for start, end in spans:
        stop = _end(group.end_s if end is None else end)
        if not start < stop:
            raise FootageError(
                f"The range {start:g} to {stop:g} s is empty. {group_id} is "
                f"{_seconds(stretches)} of this video."
            )
        if not any(low - TOLERANCE_S <= start and stop <= high + TOLERANCE_S
                   for low, high in stretches):
            raise FootageError(
                f"The range {_seconds([(start, stop)])} isn't all in {group_id}, which is "
                f"{_seconds(stretches)} of this video."
                f"{_elsewhere(footage, video_sha256, start, stop, group_id)} "
                f"Choose times inside the group."
            )
    return group


def check_frames(
    video_sha256: str,
    group_id: str,
    frames: Iterable[tuple[int, float]],
    footage: Footage | None = None,
) -> Group:
    """Refuse existing frames that aren't the group's, by time and by frame number.

    `frames` are [(frame_index, timestamp_s)] in this video. The name of a frame isn't trusted:
    held-out film doesn't become training film by being renamed. A cut that starts later than the
    film has frame numbers of its own; there the time decides alone. Returns what
    `check_sampling` returns.
    """
    footage = footage or load_footage()
    group, stretches = _find(footage, video_sha256, group_id)
    first, last = group.frames or (0, math.inf)
    wrong = [
        (index, time)
        for index, time in frames
        if not first <= index <= last
        or not any(low - TOLERANCE_S <= time < high for low, high in stretches)
    ]
    if wrong:
        index, time = wrong[0]
        numbers = f", frames {first} to {last}" if group.frames else ""
        raise FootageError(
            f"{len(wrong)} frames are not from {group_id} ({_seconds(stretches)} of this "
            f"video{numbers}). The first is frame {index} at {time:g} s."
            f"{_elsewhere(footage, video_sha256, time, time + 2 * TOLERANCE_S, group_id)} "
            f"Leave them out, or sample the batch again."
        )
    return group


def groups_shown(
    video_sha256: str, spans: Sequence[Span], footage: Footage | None = None
) -> set[str]:
    """The registered groups that these stretches of a file show; None = the end of the file.

    An empty set means that none is known: the file may still be a copy nobody registered.
    """
    footage = footage or load_footage()
    shown: set[str] = set()
    for start, end in spans:
        if not start < _end(end):
            raise FootageError(f"The range from {start:g} s to {_end(end):g} s is empty")
        shown |= footage.shown(video_sha256, start, _end(end))
    return shown
