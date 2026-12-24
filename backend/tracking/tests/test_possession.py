import numpy as np
import pytest

from tracking.ball_track import People
from tracking.config import PossessionConfig
from tracking.possession import (
    PossessionFrame,
    decode,
    enforce_min_hold,
    possession_artifact,
    segments,
)
from tracking.schemas import PossessionArtifact

FPS = 30.0
A = [100, 400, 140, 500]  # track 3, player
B = [800, 400, 840, 500]  # track 8, player
REF = [450, 400, 490, 500]  # track 5, referee


def people(n, boxes=(A, B), ids=(3, 8), roles=("player", "player")):
    return [People(np.asarray(ids), np.asarray(boxes, float), tuple(roles)) for _ in range(n)]


def ball(k, xy, state="observed", method="detected"):
    return {"frame_index": k, "timestamp_s": k / FPS, "state": state,
            "xy": None if xy is None else list(xy), "method": None if xy is None else method}


def pass_scene():
    """A holds 1 s, ball flies 0.5 s across, B holds 1 s."""
    frames = []
    for k in range(75):
        if k < 30:
            xy = (125, 450)
        elif k < 45:
            u = (k - 30) / 15
            xy = (125 + u * 690, 450 - 200 * np.sin(np.pi * u))
        else:
            xy = (815, 450)
        frames.append(ball(k, xy))
    return frames


def states(result):
    return [(f.state, f.track_id) for f in result]


def test_hold_pass_hold_becomes_three_segments():
    result = decode(pass_scene(), people(75), set(), PossessionConfig())
    runs = segments(result)
    assert [(r["state"], r["track_id"]) for r in runs] == [
        ("player", 3), ("in_air", None), ("player", 8)]
    assert runs[0]["start_s"] == 0 and runs[-1]["end_s"] == pytest.approx(75 / FPS)
    assert all(0 <= f.confidence <= 1 for f in result)
    assert min(f.confidence for f in result[:25]) > 0.9


def test_referee_is_never_the_holder():
    frames = [ball(k, (470, 450)) for k in range(30)]  # ball in the referee's hands
    crowd = people(30, (A, REF), (3, 5), ("player", "referee"))
    result = decode(frames, crowd, set(), PossessionConfig())
    assert all(f.track_id != 5 for f in result)
    assert {f.state for f in result} <= {"in_air", "unknown"}


def test_short_occlusion_keeps_holder_and_long_one_fades_to_unknown():
    short = [ball(k, None if 10 <= k < 16 else (125, 450), "missing" if 10 <= k < 16
                  else "observed") for k in range(40)]
    result = decode(short, people(40), set(), PossessionConfig())
    assert all(s == ("player", 3) for s in states(result))
    long_gap = [ball(k, None if 10 <= k < 100 else (125, 450), "missing" if 10 <= k < 100
                     else "observed") for k in range(110)]
    result = decode(long_gap, people(110), set(), PossessionConfig())
    assert ("unknown", None) in states(result)[30:80]


def test_brief_touch_inside_a_flight_becomes_in_air():
    frames = [PossessionFrame(k, k / FPS, "in_air", None, 0.9) for k in range(10)]
    frames += [PossessionFrame(k, k / FPS, "player", 4, 0.6) for k in range(10, 13)]
    frames += [PossessionFrame(k, k / FPS, "in_air", None, 0.9) for k in range(13, 20)]
    relabeled = enforce_min_hold(frames, 0.2)
    assert {f.state for f in relabeled} == {"in_air"}
    kept = enforce_min_hold(frames, 0.05)
    assert kept[11].state == "player"


def test_a_cut_allows_an_immediate_holder_change():
    frames = [ball(k, (125, 450) if k < 10 else (815, 450)) for k in range(20)]
    with_cut = decode(frames, people(20), {10}, PossessionConfig())
    assert states(with_cut)[9] == ("player", 3) and states(with_cut)[10] == ("player", 8)


def test_artifact_validates_and_summarizes():
    frames = pass_scene()
    payload = possession_artifact(
        {"video": {"width": 1280, "height": 720, "fps": 30.0}, "frames": frames},
        people(75), set(), PossessionConfig(), {"tracks_sha256": "x"}, "1.0")
    artifact = PossessionArtifact.model_validate(payload)
    assert artifact.summary["holder_changes"] == 1
    assert artifact.summary["distinct_holders"] == 2
    assert artifact.summary["holder_flips"] == 0
    assert len(artifact.frames) == 75


def test_schema_rejects_a_holder_without_a_track():
    payload = {"schema_version": "1.0", "video": {"width": 10, "height": 10, "fps": 30},
               "provenance": {}, "config": {}, "summary": {}, "segments": [],
               "frames": [{"frame_index": 0, "timestamp_s": 0, "state": "player",
                           "track_id": None, "confidence": 0.5}]}
    with pytest.raises(ValueError, match="track_id"):
        PossessionArtifact.model_validate(payload)
