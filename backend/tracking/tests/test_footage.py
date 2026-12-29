import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from tracking.datasets import splits
from tracking.footage import (
    FootageError,
    check_frames,
    check_sampling,
    groups_shown,
    load_footage,
)

FILM, CUT, CLIP, LATE_CLIP, OTHER = ("1" * 64, "2" * 64, "3" * 64, "4" * 64, "5" * 64)


def group(video, start, end, frames, use="training"):
    return {"video": "x.mp4", "video_sha256": video, "start_s": start, "end_s": end,
            "frames": frames, "use": use}


def same(video, start, end, of, at):
    return {"video_sha256": video, "start_s": start, "end_s": end, "of": of, "at_s": at}


def registry():
    """A 1000 s film at 10 fps. Its first 300 s are also a file, and so are two short clips."""
    return {
        "groups": {
            "a": group(CUT, 0.0, 200.0, [0, 1999]),
            "b": group(CUT, 205.0, None, [2050, 2999], "evaluation"),
            "c": group(FILM, 305.0, 600.0, [3050, 5999]),
            "d": group(FILM, 600.0, 900.0, [6000, 8999], "evaluation"),
        },
        "same_footage": [
            same(CUT, 0.0, 300.0, FILM, 0.0),
            same(CLIP, 0.0, 30.0, CUT, 0.0),
            same(LATE_CLIP, 0.5, 60.5, FILM, 700.0),
        ],
    }


@pytest.fixture
def load(tmp_path):
    def write(data, held_out=("b", "d")):
        groups, quarantine = tmp_path / "groups.yaml", tmp_path / "quarantine.yaml"
        groups.write_text(yaml.safe_dump(data), encoding="utf-8")
        quarantine.write_text(yaml.safe_dump({"groups": list(held_out)}), encoding="utf-8")
        return load_footage(groups, quarantine)

    return write


@pytest.fixture
def footage(load):
    return load(registry())


# --- sampling -----------------------------------------------------------------------


def test_sampling_inside_the_group_passes(footage):
    found = check_sampling(CUT, "a", [(0.0, 100.0), (100.0, None)], footage)
    assert (found.id, found.held_out, found.frames) == ("a", False, (0, 1999))
    assert check_sampling(CUT, "b", [(205.0, None)], footage).held_out is True


@pytest.mark.parametrize("video, group_id, spans, message", [
    (CUT, "zz", [(0, 10)], "not registered"),
    (OTHER, "a", [(0, 10)], "same_footage"),
    (CUT, "d", [(0, 10)], "It shows a, b"),
    (CUT, "a", [(0, 201)], "0 to 200 s"),
    (CUT, "a", [(150, 210)], "b .held out."),
    (CUT, "a", [(0, 10), (210, 220)], "b .held out."),
    (CUT, "b", [(199, None)], "from 205 s on"),
    (FILM, "c", [(500, 601)], "d .held out."),
    (FILM, "c", [(700, None)], "empty"),
    (CUT, "a", [(50, 40)], "empty"),
    (CUT, "a", [(float("nan"), 40)], "empty"),
])
def test_sampling_outside_the_group_is_refused(footage, video, group_id, spans, message):
    with pytest.raises(FootageError, match=message):
        check_sampling(video, group_id, spans, footage)


def test_a_group_ends_in_the_film_where_its_cut_ends(footage):
    # The cut simply ends after b. In the whole film, c follows, which is for training.
    found = check_sampling(FILM, "b", [(205.0, None)], footage)
    assert (found.video_sha256, found.start_s, found.end_s) == (FILM, 205.0, 300.0)
    assert found.frames == (2050, 2999)
    with pytest.raises(FootageError):
        check_sampling(FILM, "b", [(205.0, 310.0)], footage)


def test_times_are_those_of_the_file_given(footage):
    found = check_sampling(LATE_CLIP, "d", [], footage)
    assert (found.start_s, found.end_s, found.frames) == (0.5, 60.5, None)
    check_sampling(LATE_CLIP, "d", [(10.0, 60.5)], footage)
    with pytest.raises(FootageError):
        check_sampling(LATE_CLIP, "d", [(700.0, 710.0)], footage)


# --- existing frames ----------------------------------------------------------------


def test_frames_of_the_group_pass(footage):
    assert check_frames(CUT, "a", [(0, 0.0), (1999, 199.9)], footage).id == "a"
    check_frames(FILM, "a", [(1999, 199.9)], footage)
    check_frames(LATE_CLIP, "d", [(5, 0.5), (604, 60.4)], footage)


@pytest.mark.parametrize("video, group_id, frame", [
    (CUT, "a", (2060, 206.0)),  # a held-out frame renamed to a training group
    (CUT, "a", (2060, 100.0)),  # only the number gives it away
    (CUT, "a", (1000, 206.0)),  # only the time does
    (CUT, "a", (2000, 200.0)),  # the end is exclusive
    (FILM, "c", (7000, 700.0)),
    (FILM, "a", (2060, 206.0)),
    (LATE_CLIP, "c", (5, 0.5)),
    (LATE_CLIP, "d", (610, 61.0)),
    (OTHER, "a", (0, 0.0)),
])
def test_frames_of_other_footage_are_refused(footage, video, group_id, frame):
    with pytest.raises(FootageError):
        check_frames(video, group_id, [(1000, 100.0), frame] if video == CUT else [frame], footage)


# --- which groups a stretch shows ---------------------------------------------------


def test_groups_shown_sees_through_copies(footage):
    assert groups_shown(CLIP, [(0, None)], footage) == {"a"}  # a clip of the cut
    assert groups_shown(LATE_CLIP, [(0, None)], footage) == {"d"}
    assert groups_shown(FILM, [(0, None)], footage) == {"a", "b", "c", "d"}
    assert groups_shown(FILM, [(190, 210), (650, 651)], footage) == {"a", "b", "d"}
    assert groups_shown(FILM, [(201, 204)], footage) == set()
    assert groups_shown(OTHER, [(0, None)], footage) == set()
    with pytest.raises(FootageError, match="empty"):
        groups_shown(FILM, [(650, 650)], footage)


# --- a registry that contradicts itself ---------------------------------------------


def edited(change):
    data = registry()
    change(data)
    return data


@pytest.mark.parametrize("change, message", [
    (lambda d: d["groups"]["c"].update(end_s=600.5), "c and d show the same"),
    (lambda d: d["groups"]["c"].update(start_s=299.0), "same footage"),  # b, through the cut
    (lambda d: d["groups"]["a"].update(video_sha256="1234"), "sha256"),
    (lambda d: d["groups"]["c"].update(end_s=300.0), "impossible times"),
    (lambda d: d["same_footage"][0].update(of=OTHER), "Check the hash"),
    (lambda d: d["same_footage"].append(same(FILM, 0, 30, CLIP, 0)), "copy of itself"),
    (lambda d: d["same_footage"].append(same(CLIP, 20, 30, FILM, 500)), "two entries"),
    (lambda d: d["same_footage"][0].update(end_s=0.0), "impossible times"),
])
def test_contradictions_are_refused(load, change, message):
    with pytest.raises(FootageError, match=message):
        load(edited(change))


def test_use_and_quarantine_must_agree(load):
    with pytest.raises(FootageError, match="d: .*not in quarantine"):
        load(registry(), held_out=["b"])
    with pytest.raises(FootageError, match="a: .*is in quarantine"):
        load(registry(), held_out=["a", "b", "d"])


def test_a_key_pasted_twice_is_refused(tmp_path):
    path = tmp_path / "quarantine.yaml"
    path.write_text("groups: [b]\ngroups: [d]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="listed twice"):
        splits.load_quarantine(path)


@pytest.mark.parametrize("text", [None, "", "- b\n", "groups:\n"])
def test_a_missing_or_damaged_quarantine_list_protects_nothing_so_it_is_refused(tmp_path, text):
    path = tmp_path / "quarantine.yaml"
    if text is not None:
        path.write_text(text, encoding="utf-8")
    with pytest.raises((FileNotFoundError, TypeError)):
        splits.load_quarantine(path)


# --- the real registry --------------------------------------------------------------


def test_the_real_registry_protects_the_held_out_film():
    footage = load_footage()
    held_out = {g.id for g in footage.groups.values() if g.held_out}
    assert held_out == {"g001-b", "g002-b", "g003", "g004", "g005", "g006-b"}

    replay = footage.groups["g006-a"].video_sha256
    assert groups_shown(replay, [(2760, 2790)], footage) == set()
    check_frames(replay, "g006-a", [(165434, 2759.991)], footage)
    check_frames(replay, "g006-b", [(167233, 2790.004), (249337, 4159.772)], footage)
    with pytest.raises(FootageError, match="g006-b"):
        check_sampling(replay, "g006-a", [(2780, 2800)], footage)

    film, cut = (footage.groups[g].video_sha256 for g in ("g005", "g001-a"))
    assert groups_shown(film, [(0, 200)], footage) == {"g001-a"}
    assert groups_shown(film, [(205, 308.5)], footage) == {"g001-b"}
    assert groups_shown(film, [(3572, 3700)], footage) == set()  # game 2's players warm up
    assert groups_shown(film, [(3970, 7750)], footage) == {"g005"}
    assert groups_shown(film, [(7750.5, None)], footage) == set()  # the replay screen
    with pytest.raises(FootageError, match="g005"):
        check_sampling(film, "g001-c", [(5000, 5060)], footage)
    # Frames of the oldest batches still belong to their groups.
    check_frames(cut, "g001-a", [(1, 0.033333), (5988, 199.6)], footage)
    check_frames(cut, "g001-b", [(6152, 205.066667), (9231, 307.7)], footage)


def test_frame_ranges_of_the_real_registry_match_the_times():
    for item in load_footage().groups.values():
        if item.id in ("g001-c", "g005"):  # exactly 30 fps
            assert item.frames == (round(item.start_s * 30), round(item.end_s * 30) - 1)


def test_the_registry_needs_neither_torch_nor_a_video_library():
    code = "import sys, tracking.footage; print({'torch', 'av', 'cv2'} & set(sys.modules))"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            cwd=Path(splits.__file__).parents[2], check=True)
    assert result.stdout.strip() == "set()"
