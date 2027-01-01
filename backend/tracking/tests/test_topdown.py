import gzip
import json

import pytest

from tracking.court_model import court_spec
from tracking.tests.test_trajectories import STILL, PanoramaRig, positions, simulate
from tracking.topdown import TOPDOWN_SCHEMA_VERSION, write_topdown

COURT = {**court_spec("hs", 85.75).to_dict(), "length_source": "measured"}


def write_trajectories(path, tracks, steps, gaps=()):
    """The layout of trajectories.py: the header, then one track per line."""
    header = {
        "schema_version": "trajectories-1",
        "video": {},
        "provenance": {},
        "court": COURT,
        "rate_hz": 10.0,
        "t": [k / 10 for k in range(steps)],
        "mapped": [not any(a <= k / 10 <= b for a, b, _ in gaps) for k in range(steps)],
        "gaps": [{"start_s": a, "end_s": b, "reason": reason} for a, b, reason in gaps],
    }
    lines = ",".join("\n" + json.dumps(track) for track in tracks)
    path.write_text(json.dumps(header)[:-1] + ', "tracks": [' + lines + "\n]}\n")


def track(track_id, role, start, xy, observed):
    x, y = ([point and point[axis] for point in xy] for axis in (0, 1))
    return {
        "track_id": track_id,
        "role": role,
        "start": start,
        "x_ft": x,
        "y_ft": y,
        "u": x,
        "v": y,
        "observed": observed,
    }


def test_writes_the_contract(tmp_path):
    tracks = [
        track(
            12,
            "referee",
            0,
            [(-42.87, 24.96), None, None, (0.04, -0.04)],
            [True, True, False, False],
        ),
        track(3, "player", 3, [(10.0, -3.25)], [True]),
    ]
    write_trajectories(tmp_path / "in.json", tracks, 5, [(0.1234, 0.2, "drifted")])
    stats = write_topdown(tmp_path / "in.json", tmp_path / "out" / "topdown.json")

    data = gzip.decompress((tmp_path / "out" / "topdown.json").read_bytes())
    document = json.loads(data)
    assert list(document) == ["schema_version", "court", "tracks", "t", "mapped", "gaps", "dots"]
    assert document == {
        "schema_version": "topdown-1",
        "court": COURT,
        "tracks": {"3": {"role": "player"}, "12": {"role": "referee"}},
        "t": [0.0, 0.1, 0.2, 0.3, 0.4],
        "mapped": [1, 1, 0, 1, 1],
        "gaps": [[0.123, 0.2, "drifted"]],
        "dots": [[[12, -429, 250, 1]], [], [], [[3, 100, -32, 1], [12, 0, 0, 0]], []],
    }
    assert TOPDOWN_SCHEMA_VERSION == document["schema_version"]
    assert b" " not in data and b"-0" not in data
    assert stats == {
        "steps": 5,
        "dots": 3,
        "tracks": 2,
        "raw_bytes": len(data),
        "written_bytes": (tmp_path / "out" / "topdown.json").stat().st_size,
        "mapped_fraction": 0.8,
        "gaps": [{"start_s": 0.1234, "end_s": 0.2, "reason": "drifted"}],
        "length_ft": 85.75,
    }


def test_same_trajectories_give_the_same_bytes(tmp_path):
    write_trajectories(tmp_path / "in.json", [track(1, "player", 0, [(1, 2)], [True])], 1)
    write_topdown(tmp_path / "in.json", tmp_path / "a.json")
    write_topdown(tmp_path / "in.json", tmp_path / "b.json")
    first = (tmp_path / "a.json").read_bytes()
    assert first == (tmp_path / "b.json").read_bytes()
    assert first[4:8] == bytes(4)  # no time of writing in the gzip header


def test_empty_film(tmp_path):
    write_trajectories(tmp_path / "in.json", [], 0)
    stats = write_topdown(tmp_path / "in.json", tmp_path / "out.json")
    document = json.loads(gzip.decompress((tmp_path / "out.json").read_bytes()))
    assert document["dots"] == document["t"] == [] and document["tracks"] == {}
    assert stats["mapped_fraction"] == 0


def test_reads_what_compute_trajectories_writes(tmp_path):
    video = simulate(tmp_path, PanoramaRig(), {5: STILL, 7: STILL}, 3, lost=[(1.0, 1.5)])
    artifact, _, found = positions(tmp_path, video)
    stats = write_topdown(tmp_path / "trajectories.json", tmp_path / "topdown.json")
    document = json.loads(gzip.decompress((tmp_path / "topdown.json").read_bytes()))

    assert document["t"] == artifact.t and document["mapped"] == [int(m) for m in artifact.mapped]
    assert document["court"] == artifact.court.model_dump(mode="json")
    assert stats["dots"] == sum(map(len, document["dots"])) > 40
    for step, rows in enumerate(document["dots"]):
        assert [row[0] for row in rows] == ([5, 7] if artifact.mapped[step] else [])
        for track_id, x, y, _ in rows:
            assert (x / 10, y / 10) == pytest.approx(tuple(found[track_id][step]), abs=0.051)
