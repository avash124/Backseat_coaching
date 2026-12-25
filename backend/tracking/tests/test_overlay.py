import gzip
import json

import pytest

from tracking.artifacts import tracks_writer
from tracking.overlay import (
    OVERLAY_SCHEMA_VERSION,
    build_overlay,
    encode_overlay,
    gzip_bytes,
    write_overlay,
)
from tracking.schemas import FrameTracks, PlayerTrack, TrackInfo, TracksArtifact, VideoMetadata

VIDEO = VideoMetadata(width=1920, height=1080, fps=29.97)
# When the tracks of artifact() have boxes. Track 3 misses a frame in between, and track 12,
# whose only box comes before track 3's in the last frame, still sorts after it.
SPANS = [
    {"track_id": 3, "role": "player", "start_s": 0.0, "end_s": 0.1},
    {"track_id": 7, "role": "referee", "start_s": 0.0, "end_s": 0.033},
    {"track_id": 12, "role": "unknown", "start_s": 0.1, "end_s": 0.1},
]


def box(track_id, bbox, role, observed=True):
    return PlayerTrack(
        track_id=track_id,
        bbox_xyxy=bbox,
        confidence=0.9 if observed else 0.0,
        class_id=0 if role != "referee" else 1,
        observed=observed,
        role=role,
    )


def info(track_id, role, first, last):
    return TrackInfo(
        track_id=track_id,
        role=role,
        role_votes={"player": 1.0, "referee": 0.0},
        first_frame_index=first,
        last_frame_index=last,
        observed_boxes=1,
        interpolated_boxes=0,
    )


def artifact() -> TracksArtifact:
    return TracksArtifact(
        video=VIDEO,
        provenance={"detect_version": "test"},
        class_names={0: "player", 1: "referee"},
        track_info=[info(3, "player", 0, 2), info(7, "referee", 0, 1), info(12, "unknown", 2, 2)],
        frames=[
            FrameTracks(
                frame_index=0,
                timestamp_s=0.0,
                tracks=[
                    box(3, (100.4, 200.6, 150.5, 330.49), "player"),
                    box(7, (1800.0, 900.0, 1919.9, 1080.0), "referee"),
                ],
            ),
            FrameTracks(
                frame_index=1,
                timestamp_s=1 / 29.97,
                tracks=[
                    box(3, (101.0, 201.0, 151.0, 331.0), "player", observed=False),
                    box(7, (1801.2, 901.0, 1919.7, 1079.6), "referee"),
                ],
            ),
            FrameTracks(frame_index=2, timestamp_s=2 / 29.97, tracks=[]),
            FrameTracks(
                frame_index=3,
                timestamp_s=3 / 29.97,
                tracks=[
                    box(12, (0.2, 0.3, 10.0, 20.0), "unknown"),
                    box(3, (102.0, 202.0, 152.0, 332.0), "player"),
                ],
            ),
        ],
    )


def test_build_overlay_matches_the_contract():
    overlay = build_overlay(artifact())

    assert list(overlay) == ["schema_version", "video", "tracks", "t", "boxes"]
    assert overlay["schema_version"] == OVERLAY_SCHEMA_VERSION == "overlay-1"
    assert overlay["video"] == {"width": 1920, "height": 1080, "fps": 29.97}
    assert overlay["tracks"] == {
        "3": {"role": "player"},
        "7": {"role": "referee"},
        "12": {"role": "unknown"},
    }
    assert overlay["t"] == [0.0, 0.033, 0.067, 0.1]
    assert overlay["boxes"] == [
        [[3, 100, 201, 150, 330, 1], [7, 1800, 900, 1920, 1080, 1]],
        [[3, 101, 201, 151, 331, 0], [7, 1801, 901, 1920, 1080, 1]],
        [],
        [[12, 0, 0, 10, 20, 1], [3, 102, 202, 152, 332, 1]],
    ]
    for frame in overlay["boxes"]:
        for row in frame:
            assert all(isinstance(value, int) for value in row)


def test_overlay_round_trips_every_box_to_the_nearest_pixel():
    source = artifact()
    overlay = json.loads(encode_overlay(build_overlay(source)))

    assert len(overlay["t"]) == len(overlay["boxes"]) == len(source.frames)
    for frame, t, rows in zip(source.frames, overlay["t"], overlay["boxes"], strict=True):
        assert t == pytest.approx(frame.timestamp_s, abs=5e-4)
        assert [row[0] for row in rows] == [track.track_id for track in frame.tracks]
        for track, row in zip(frame.tracks, rows, strict=True):
            assert row[1:5] == pytest.approx(list(track.bbox_xyxy), abs=0.5)
            assert row[5] == int(track.observed)
            assert overlay["tracks"][str(track.track_id)]["role"] == track.role


def test_schema_1_0_tracks_are_unknown():
    legacy = TracksArtifact(
        schema_version="1.0",
        video=VIDEO,
        provenance={},
        frames=[
            FrameTracks(
                frame_index=0,
                timestamp_s=0.5,
                tracks=[
                    PlayerTrack(track_id=1, bbox_xyxy=(1, 2, 3, 4), confidence=0.5, class_id=0)
                ],
            )
        ],
    )
    overlay = build_overlay(legacy)
    assert overlay["tracks"] == {"1": {"role": "unknown"}}
    assert overlay["t"] == [0.5]


def write_tracks(path, source: TracksArtifact):
    top_level = source.model_dump(mode="json", exclude={"frames"})
    with tracks_writer(path, top_level) as save_frame:
        for frame in source.frames:
            save_frame(frame)


@pytest.mark.parametrize("compress", [True, False])
def test_streaming_writer_is_byte_identical(tmp_path, compress):
    source = artifact()
    write_tracks(tmp_path / "tracks.json", source)
    expected = encode_overlay(build_overlay(source))

    stats = write_overlay(tmp_path / "tracks.json", tmp_path / "overlay.json", compress=compress)

    written = (tmp_path / "overlay.json").read_bytes()
    assert (gzip.decompress(written) if compress else written) == expected
    assert stats == {
        "frames": 4,
        "boxes": 6,
        "tracks": 3,
        "track_spans": SPANS,
        "span_s": 0.1,
        "raw_bytes": len(expected),
        "written_bytes": len(written),
        "gzip": compress,
    }


def test_streaming_writer_reads_a_whole_file_artifact(tmp_path):
    """A tracks.json not written by tracks_writer (e.g. pretty-printed) still works."""
    source = artifact()
    (tmp_path / "tracks.json").write_text(source.model_dump_json(indent=2), encoding="utf-8")

    stats = write_overlay(tmp_path / "tracks.json", tmp_path / "overlay.json", compress=False)

    assert (tmp_path / "overlay.json").read_bytes() == encode_overlay(build_overlay(source))
    assert stats["track_spans"] == SPANS


def test_empty_artifact(tmp_path):
    empty = TracksArtifact(video=VIDEO, provenance={}, frames=[])
    write_tracks(tmp_path / "tracks.json", empty)
    stats = write_overlay(tmp_path / "tracks.json", tmp_path / "overlay.json", compress=False)
    overlay = json.loads((tmp_path / "overlay.json").read_bytes())
    assert overlay == {**build_overlay(empty), "boxes": [], "t": [], "tracks": {}}
    assert stats["track_spans"] == [] and stats["span_s"] == 0


def test_gzip_is_deterministic():
    data = encode_overlay(build_overlay(artifact()))
    assert gzip_bytes(data) == gzip_bytes(data)
    assert gzip.decompress(gzip_bytes(data)) == data
