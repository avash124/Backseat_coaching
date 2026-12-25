"""Compact per-frame boxes for the browser's canvas overlay (schema "overlay-1").

The browser loads this file whole and draws the boxes of the frame whose timestamp
is nearest ``video.currentTime``. tracks.json carries much more (scores, class IDs,
role votes, provenance); this keeps only what drawing needs:

    {"schema_version": "overlay-1",
     "video":  {"width": int, "height": int, "fps": float},
     "tracks": {"<track_id>": {"role": "player" | "referee" | "unknown"}},
     "t":      [timestamp_s per frame, ascending, rounded to ms],
     "boxes":  [per frame: [[track_id, x1, y1, x2, y2, observed (1|0)], ...]]}

Coordinates are integer source-video pixels, with the picture upright as the browser
shows it (see tracking/decode.py). Timestamps are tracks.json's ``timestamp_s``: the
film's own times, which ``video.currentTime`` counts too. The contract is fixed: the
frontend parses exactly this, so change it only together with lib/overlay.ts.

Upload the encoded bytes gzip-compressed with ``Content-Encoding: gzip`` and
``Content-Type: application/json``; the browser decompresses transparently.
"""

import gzip
import json
from collections.abc import Iterable, Iterator
from pathlib import Path

from tracking.schemas import FrameTracks, TrackInfo, TracksArtifact, VideoMetadata

OVERLAY_SCHEMA_VERSION = "overlay-1"
UNKNOWN_ROLE = "unknown"
_SEPARATORS = (",", ":")
# tracks.json written by tracking.artifacts.tracks_writer: the header object, then
# one frame object per line. Anything else is read whole and validated at once.
_FRAMES_MARKER = ', "frames": ['


def _round_time(timestamp_s: float) -> float:
    return round(timestamp_s, 3)


def frame_boxes(frame: FrameTracks, width: int, height: int) -> list[list[int]]:
    """One frame's boxes as [track_id, x1, y1, x2, y2, observed] integer rows."""
    rows = []
    for track in frame.tracks:
        x1, y1, x2, y2 = track.bbox_xyxy
        rows.append(
            [
                track.track_id,
                min(max(round(x1), 0), width),
                min(max(round(y1), 0), height),
                min(max(round(x2), 0), width),
                min(max(round(y2), 0), height),
                1 if track.observed else 0,
            ]
        )
    return rows


class _Collector:
    """Accumulates frames in order; shared by the in-memory and streaming builders."""

    def __init__(self, video: VideoMetadata, track_info: Iterable[TrackInfo]):
        self.video = video
        self.roles = {info.track_id: info.role for info in track_info}
        self.t: list[float] = []
        self.spans: dict[int, list[float]] = {}  # track_id -> times of its first and last box
        self.previous = -1.0

    def add(self, frame: FrameTracks) -> list[list[int]]:
        if frame.timestamp_s <= self.previous:
            raise ValueError("Frame timestamps must increase strictly")
        self.previous = frame.timestamp_s
        t = _round_time(frame.timestamp_s)
        self.t.append(t)
        for track in frame.tracks:
            # Schema 1.0 boxes have no role and no track_info: those tracks are unknown.
            self.roles.setdefault(track.track_id, track.role or UNKNOWN_ROLE)
            self.spans.setdefault(track.track_id, [t, t])[1] = t
        return frame_boxes(frame, self.video.width, self.video.height)

    def head(self) -> dict:
        return {
            "schema_version": OVERLAY_SCHEMA_VERSION,
            "video": {
                "width": self.video.width,
                "height": self.video.height,
                "fps": self.video.fps,
            },
            "tracks": {
                str(track_id): {"role": self.roles[track_id]} for track_id in sorted(self.roles)
            },
        }

    def track_spans(self) -> list[dict]:
        return [
            {"track_id": track_id, "role": self.roles[track_id], "start_s": start, "end_s": end}
            for track_id, (start, end) in sorted(self.spans.items())
        ]


def build_overlay(artifact: TracksArtifact) -> dict:
    """The overlay-1 document for a validated tracks artifact (pure; no IO)."""
    collector = _Collector(artifact.video, artifact.track_info)
    boxes = [collector.add(frame) for frame in artifact.frames]
    return {**collector.head(), "t": collector.t, "boxes": boxes}


def encode_overlay(overlay: dict) -> bytes:
    """Compact UTF-8 JSON, byte-identical to what write_overlay streams."""
    return json.dumps(overlay, separators=_SEPARATORS, allow_nan=False).encode()


def gzip_bytes(data: bytes) -> bytes:
    # mtime=0 keeps the output deterministic, so identical tracks give identical bytes.
    return gzip.compress(data, compresslevel=9, mtime=0)


def _iter_tracks_file(path: Path) -> tuple[VideoMetadata, list[TrackInfo], Iterator[FrameTracks]]:
    """Header and a lazy frame iterator; memory does not grow with video duration."""
    path = Path(path)
    with path.open(encoding="utf-8") as handle:
        first = handle.readline().rstrip("\n")
    if not first.endswith(_FRAMES_MARKER):
        artifact = TracksArtifact.model_validate_json(path.read_bytes())
        return artifact.video, artifact.track_info, iter(artifact.frames)
    header = json.loads(first[: -len(_FRAMES_MARKER)] + "}")
    video = VideoMetadata.model_validate(header["video"])
    track_info = [TrackInfo.model_validate(item) for item in header.get("track_info", [])]

    def frames() -> Iterator[FrameTracks]:
        with path.open(encoding="utf-8") as handle:
            handle.readline()  # the header
            for line in handle:
                line = line.strip().rstrip(",")
                if line in ("", "]}"):
                    continue
                yield FrameTracks.model_validate_json(line)

    return video, track_info, frames()


def write_overlay(tracks_path: Path, output_path: Path, *, compress: bool = True) -> dict:
    """Stream tracks.json into overlay.json (gzip when ``compress``).

    The result is byte-identical to ``encode_overlay(build_overlay(artifact))``, but
    only the compact per-frame rows are held in memory, not the whole artifact.
    Returns frame/box counts, the raw and written sizes in bytes, the seconds from the first
    frame to the last (``span_s``) and ``track_spans``: each track's role and the times of its
    first and last box. They are collected here because tracks.json is too big to read twice.
    """
    video, track_info, frames = _iter_tracks_file(tracks_path)
    collector = _Collector(video, track_info)
    encoded_frames: list[str] = []
    box_count = 0
    for frame in frames:
        rows = collector.add(frame)
        box_count += len(rows)
        encoded_frames.append(json.dumps(rows, separators=_SEPARATORS))
    head = json.dumps(collector.head(), separators=_SEPARATORS, allow_nan=False)
    times = json.dumps(collector.t, separators=_SEPARATORS, allow_nan=False)
    pieces = (head[:-1], ',"t":', times, ',"boxes":[', ",".join(encoded_frames), "]}")
    raw_bytes = 0
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    opener = (
        (lambda: gzip.GzipFile(output_path, "wb", compresslevel=9, mtime=0))
        if compress
        else (lambda: output_path.open("wb"))
    )
    with opener() as handle:
        for piece in pieces:
            data = piece.encode()
            raw_bytes += len(data)
            handle.write(data)
    return {
        "frames": len(collector.t),
        "boxes": box_count,
        "tracks": len(collector.roles),
        "track_spans": collector.track_spans(),
        "span_s": collector.t[-1] - collector.t[0] if collector.t else 0.0,
        "raw_bytes": raw_bytes,
        "written_bytes": output_path.stat().st_size,
        "gzip": compress,
    }
