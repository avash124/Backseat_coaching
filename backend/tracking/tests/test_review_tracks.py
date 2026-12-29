import json
import threading
import time
from collections import Counter

import av
import numpy as np
import pytest

from tracking.labeling import corrected_import, read_mot, sha256_file, write_mot
from tracking.review import tracks
from tracking.review.serve import BadRequest
from tracking.review.tracks import (
    FILLED,
    HAND,
    KEY,
    NONE,
    Clip,
    TracksApp,
    apply,
    find_moments,
    runs,
    seed_state,
)

CLIP = Clip(first=0, last=299, fps=30.0, width=1000, height=600)


def rows(id, frames, x=300.0, y=200.0, w=40.0, h=100.0, step=0.0, role=1):
    """A person who moves ``step`` pixels to the right in each frame."""
    return [(f + 1, id, x + step * f, y, w, h, 1, role, 1) for f in frames]


def state_of(*people, clip=CLIP):
    return seed_state(clip, np.array([row for person in people for row in person], dtype=float))


def do(state, op, clip=CLIP, **args):
    return apply(clip, state, {"op": op, **args})[0]


def confirm_all(state, clip=CLIP):
    for k in range(len(clip.stretches)):
        state = do(state, "confirm", clip, stretch=k)
    return state


def x_of(state, id):
    return state.people[id].boxes[:, 0]


def check_whole(state):
    """What must hold after any change: a box wherever there is a kind, runs end with key boxes."""
    for person in state.people.values():
        assert person.kinds.any()
        assert np.array_equal(np.isnan(person.boxes).any(axis=1), person.kinds == NONE)
        assert (person.boxes[person.kinds > NONE][:, 2:] > 0).all()
        for first, last in runs(person.kinds > NONE):
            assert person.kinds[first] >= KEY and person.kinds[last] >= KEY


# --------------------------------------------------------------------------- seed


def test_seed_keeps_the_trackers_boxes_and_fills_short_gaps_only():
    frames = [*range(3, 50), *range(60, 100), *range(200, 300)]
    state = state_of(rows(7, frames, step=1.0), rows(9, range(300), y=400, role=2))
    kinds = state.people[7].kinds
    assert (kinds[3:50] == KEY).all() and (kinds[50:60] == FILLED).all()
    assert (kinds[100:200] == NONE).all()  # over 2 s: a straight line would be a guess
    assert kinds[0] == KEY and x_of(state, 7)[0] == 303  # the tracker shows nobody before that
    assert x_of(state, 7)[55] == pytest.approx(355)
    assert [person.role for person in state.people.values()] == ["player", "referee"]
    check_whole(state)


def test_a_gap_at_the_pictures_edge_is_somebody_who_left():
    inside = state_of(rows(1, [*range(100), *range(140, 300)]))
    outside = state_of(rows(1, [*range(100), *range(140, 300)], x=5))
    assert (inside.people[1].kinds[100:140] == FILLED).all()
    assert (outside.people[1].kinds[100:140] == NONE).all()


def test_stretches_cover_every_frame_once():
    for last in (0, 80, 149, 299, 310, 380, 1799):
        clip = Clip(0, last, 30.0, 100, 100)
        assert [f for a, b in clip.stretches for f in range(a, b + 1)] == list(range(last + 1))
    assert len(Clip(0, 1799, 30.0, 100, 100).stretches) == 12
    assert Clip(0, 310, 30.0, 100, 100).stretches[-1] == (150, 310)


# --------------------------------------------------------------------------- one person's boxes


def test_a_box_by_hand_pulls_its_neighbours_up_to_its_reach():
    old = state_of(rows(1, range(300)))
    new = do(old, "box", id=1, frame=100, box=[400, 200, 40, 100], reach=10)
    x = x_of(new, 1)
    assert x[100] == 400 and x[89] == x[111] == 300
    assert x[95] == pytest.approx(300 + 100 * 6 / 11)
    changed = np.flatnonzero(x != 300)
    assert (changed[0], changed[-1]) == (90, 110)
    assert x_of(old, 1)[100] == 300  # the old state is still what it was
    check_whole(new)


def test_a_box_never_pulls_past_another_box_by_hand():
    state = state_of(rows(1, range(300)))
    state = do(state, "box", id=1, frame=100, box=[400, 200, 40, 100], reach=0)
    state = do(state, "box", id=1, frame=106, box=[500, 200, 40, 100], reach=10)
    x = x_of(state, 1)
    assert x[100] == 400 and x[99] == 300 and x[103] == pytest.approx(450)
    assert (state.people[1].kinds[[100, 106]] == HAND).all()


def test_a_box_near_the_end_leaves_the_last_box_alone():
    state = do(state_of(rows(1, range(200))), "box", id=1, frame=195, box=[400, 200, 40, 100],
               reach=10)
    assert state.people[1].kinds[199] == KEY and x_of(state, 1)[199] == 300
    check_whole(state)


def test_a_box_outside_the_visible_part_extends_it_or_starts_a_new_one():
    state = state_of(rows(1, range(100, 150)))
    near = do(state, "box", id=1, frame=180, box=[600, 200, 40, 100], reach=10)
    assert (near.people[1].kinds[150:180] == FILLED).all() and x_of(near, 1)[149] == 300
    far = do(state, "box", id=1, frame=250, box=[600, 200, 40, 100], reach=10)
    assert runs(far.people[1].kinds > NONE) == [(100, 149), (250, 250)]
    before = do(state, "box", id=1, frame=60, box=[600, 200, 40, 100], reach=10)
    assert (before.people[1].kinds[61:100] == FILLED).all()
    for one in (near, far, before):
        check_whole(one)


def test_boxes_are_cut_at_the_picture_and_must_have_a_size():
    state = state_of(rows(1, range(300)))
    state = do(state, "box", id=1, frame=5, box=[-20, 550, 60, 100], reach=0)
    assert state.people[1].boxes[5].tolist() == [0, 550, 40, 50]
    with pytest.raises(BadRequest):
        do(state, "box", id=1, frame=5, box=[1200, 10, 60, 100], reach=0)


def test_fill_replaces_everything_between_two_good_boxes():
    wobbly = rows(1, range(300))
    for f in range(100, 120):
        wobbly[f] = (f + 1, 1, 700, 200, 40, 50, 1, 1, 1)
    state = state_of(wobbly)
    state = do(state, "box", id=1, frame=110, box=[720, 200, 40, 50], reach=0)
    state = do(state, "fill", id=1, first=97, last=123)
    assert np.allclose(state.people[1].boxes, [300, 200, 40, 100])
    assert (state.people[1].kinds[98:123] == FILLED).all()
    # Correcting one of the two afterwards moves what was filled in between.
    state = do(state, "box", id=1, frame=123, box=[326, 200, 40, 100], reach=0)
    assert x_of(state, 1)[110] == pytest.approx(313)


def test_not_visible_keeps_the_filled_boxes_around_it_in_place():
    state = state_of(rows(1, [*range(100), *range(150, 300)], step=1.0))
    before = x_of(state, 1).copy()
    state = do(state, "hide", id=1, first=120, last=130)
    visible = state.people[1].kinds > NONE
    assert runs(~visible) == [(120, 130)]
    assert np.allclose(x_of(state, 1)[visible], before[visible])
    check_whole(state)
    with pytest.raises(BadRequest):
        do(state, "hide", id=1, first=120, last=130)
    with pytest.raises(BadRequest):
        do(state, "hide", id=1, first=0, last=299)
    # Filling is also the way back.
    again = do(state, "fill", id=1, first=119, last=131)
    assert np.allclose(x_of(again, 1), before)


# --------------------------------------------------------------------------- who is who


def test_split_and_join_give_back_the_same_person():
    old = state_of(rows(1, [*range(100), *range(120, 300)], step=1.0))
    parts = do(old, "split", id=1, frame=110)  # inside a filled part
    assert sorted(parts.people) == [1, 2]
    assert runs(parts.people[1].kinds > NONE) == [(0, 109)]
    assert runs(parts.people[2].kinds > NONE) == [(110, 299)]
    check_whole(parts)
    whole = do(parts, "merge", keep=1, gone=2)
    assert np.allclose(whole.people[1].boxes, old.people[1].boxes)
    for frame in (0, 299):
        with pytest.raises(BadRequest):
            do(state_of(rows(1, range(10, 200))), "split", id=1, frame=frame)


def test_numbers_are_never_used_twice():
    state = do(state_of(rows(1, range(300))), "split", id=1, frame=100)
    state = do(state, "delete", id=2)
    state = do(state, "add", frame=5, box=[10, 10, 50, 50], role="player")
    assert sorted(state.people) == [1, 3]


def test_joining_fills_the_gap_and_the_better_box_wins():
    first = rows(1, range(100))
    second = rows(2, range(90, 200), x=310.0) + rows(2, range(230, 300), x=310.0)
    state = state_of(first, second)
    state = do(state, "box", id=2, frame=95, box=[320, 200, 40, 100], reach=0)
    state = do(state, "name", id=2, name=" white 23 ")
    joined = do(state, "merge", keep=1, gone=2)
    x = x_of(joined, 1)
    assert sorted(joined.people) == [1] and joined.people[1].name == "white 23"
    assert x[94] == 300 and x[95] == 320 and x[100] == 310  # by hand, else the one who stays
    assert not np.isnan(x).any()
    check_whole(joined)


def test_people_in_different_places_cannot_be_joined():
    state = state_of(rows(1, range(100)), rows(2, range(80, 200), x=700.0))
    with pytest.raises(BadRequest, match="different places at 0:02.6"):
        do(state, "merge", keep=1, gone=2)
    # A tracker that let go a few frames late is no reason to refuse.
    state = state_of(rows(1, range(100)), rows(2, range(96, 200), x=420.0))
    assert (do(state, "merge", keep=1, gone=2).people[1].kinds[:200] > NONE).all()


def test_changing_places_from_a_frame_on():
    state = state_of(rows(1, range(300)), rows(2, range(200), x=700.0))
    state = do(state, "swap", id=1, other=2, frame=150)
    assert x_of(state, 1)[[0, 149]].tolist() == [300, 300] and x_of(state, 1)[150] == 700
    assert np.isnan(x_of(state, 1)[200:]).all()
    assert x_of(state, 2)[149] == 700 and x_of(state, 2)[299] == 300
    check_whole(state)
    with pytest.raises(BadRequest):
        do(state_of(rows(1, range(100)), rows(2, range(100), x=700.0)), "swap", id=1, other=2,
           frame=150)


def test_changing_places_with_somebody_who_starts_there():
    state = state_of(rows(1, range(140)), rows(2, range(150, 300), x=310.0))
    state = do(state, "swap", id=1, other=2, frame=145)
    assert sorted(state.people) == [1] and (state.people[1].kinds > NONE).all()
    check_whole(state)


def test_random_changes_never_break_a_person():
    random = np.random.default_rng(0)
    state = state_of(rows(1, range(300)), rows(2, range(50, 250), x=330), rows(3, range(80), x=600))
    done = 0
    for _ in range(600):
        ids = list(state.people)
        first, last = sorted(random.integers(0, 300, 2).tolist())
        a, b = random.choice(ids, 2).tolist()
        box = [*random.uniform(0, 500, 2), *random.uniform(5, 200, 2)]
        op = [
            {"op": "box", "id": a, "frame": first, "box": box, "reach": int(random.integers(30))},
            {"op": "add", "frame": first, "box": box, "role": "player"},
            {"op": "hide", "id": a, "first": first, "last": last},
            {"op": "fill", "id": a, "first": first, "last": last},
            {"op": "split", "id": a, "frame": first},
            {"op": "swap", "id": a, "other": b, "frame": first},
            {"op": "merge", "keep": a, "gone": b},
        ][int(random.integers(7))]
        try:
            state, _ = apply(CLIP, state, op)
        except BadRequest:
            continue
        done += 1
        check_whole(state)
        if done % 25 == 0:
            find_moments(CLIP, state.people)
    assert done > 200


# --------------------------------------------------------------------------- confirming


@pytest.mark.parametrize(("op", "open_again"), [
    ({"op": "box", "id": 1, "frame": 145, "box": [400, 200, 40, 100], "reach": 10}, {0, 1}),
    ({"op": "box", "id": 1, "frame": 200, "box": [400, 200, 40, 100], "reach": 10}, {1}),
    ({"op": "hide", "id": 1, "first": 10, "last": 20}, {0}),
    ({"op": "split", "id": 1, "frame": 200}, {1}),
    ({"op": "swap", "id": 1, "other": 2, "frame": 20}, {0}),
    ({"op": "merge", "keep": 1, "gone": 3}, {1}),
    ({"op": "delete", "id": 3}, {1}),
    ({"op": "role", "id": 1, "role": "referee"}, {0, 1}),
    ({"op": "role", "id": 1, "role": "player"}, set()),
    ({"op": "name", "id": 1, "name": "blue 4"}, set()),
    ({"op": "reopen", "stretch": 1}, {1}),
])
def test_a_change_opens_the_stretches_it_touches(op, open_again):
    state = confirm_all(state_of(rows(1, range(220)), rows(2, range(300), x=700),
                                 rows(3, range(230, 300))))
    assert state.confirmed == {0, 1}
    assert apply(CLIP, state, op)[0].confirmed == {0, 1} - open_again


def test_joining_opens_the_stretch_in_which_a_filled_box_moves():
    # 3 brings key boxes into a part of 1 that was filled in, so the line up to them bends.
    state = state_of(rows(1, [*range(130), *range(180, 300)]),
                     rows(3, range(155, 170), x=310.0))
    state = do(confirm_all(state), "merge", keep=1, gone=3)
    assert x_of(state, 1)[140] > 300 and state.confirmed == set()


def test_joining_a_piece_into_a_long_filled_part_opens_the_stretch_before_it():
    clip = Clip(0, 299, 10.0, 1280, 720)  # the first stretch ends at 49, before the piece starts
    random = np.random.default_rng(0)
    wobbly = [(f + 1, 1, 300 + 6 * np.sin(f / 7) + random.normal(0, 1), 200, 40, 100, 1, 1, 1)
              for f in range(300)]
    state = state_of(wobbly, rows(3, range(60, 81), x=306.0), clip=clip)
    state = do(state, "fill", clip, id=1, first=30, last=95)
    before = confirm_all(state, clip)
    state = do(before, "merge", clip, keep=1, gone=3)
    assert abs(x_of(state, 1) - x_of(before, 1))[31:50].max() > 1
    assert 0 not in state.confirmed and state.confirmed == {2, 3, 4, 5}


def boxes_in(state, first, last):
    """Who has which box and role in these frames, whatever their numbers are."""
    return [sorted((*person.boxes[frame].round(6), person.role)
                   for person in state.people.values() if person.kinds[frame])
            for frame in range(first, last + 1)]


@pytest.mark.parametrize("number", range(8))
def test_no_change_alters_a_stretch_that_stays_confirmed(number):
    clip = Clip(0, 199, 5.0, 1280, 720)  # eight stretches
    random = np.random.default_rng(number)
    done = Counter()
    for _ in range(12):
        people = []
        for id in range(1, 7):
            # In pieces, with gaps to fill, every other one in a few short pieces only. All in
            # the same place, so that any two can be joined.
            ends = np.cumsum(random.integers(1, 9, 80))
            on = np.searchsorted(ends, np.arange(200), side="right") % (2 if id % 2 else 5) == 0
            people += [(f + 1, id, *(200 + random.normal(0, 3, 2)), 40, 100, 1, 1 + (id == 5), 1)
                       for f in np.flatnonzero(on).tolist()]
        state = seed_state(clip, np.array(people, dtype=float))
        for _ in range(10):
            a, b = random.choice(list(state.people), 2).tolist()
            first, last = sorted(random.integers(0, 200, 2).tolist())
            box = [*(200 + random.normal(0, 9, 2)), 40, 100]
            op = [
                {"op": "merge", "keep": a, "gone": b},
                {"op": "box", "id": a, "frame": first, "box": box, "reach": last % 12},
                {"op": "hide", "id": a, "first": first, "last": min(199, first + 6)},
                {"op": "fill", "id": a, "first": first, "last": min(last, first + 30)},
                {"op": "split", "id": a, "frame": first},
                {"op": "swap", "id": a, "other": b, "frame": first},
                {"op": "add", "frame": first, "box": box, "role": "player"},
                {"op": "delete", "id": a},
                {"op": "role", "id": a, "role": "referee"},
            ][max(0, int(random.integers(-4, 9)))]
            before = confirm_all(state, clip)
            try:
                state, _ = apply(clip, before, op)
            except BadRequest:
                continue
            done[op["op"]] += 1
            for k in state.confirmed:
                span = clip.stretches[k]
                assert boxes_in(before, *span) == boxes_in(state, *span), op
    assert done["merge"] >= 15 and sum(done.values()) > 60


def test_impossible_changes_are_refused():
    state = state_of(rows(1, range(300)))
    for op in (
        {"op": "nothing"}, {"op": "delete", "id": 5}, {"op": "merge", "keep": 1, "gone": 1},
        {"op": "split", "id": 1, "frame": 300}, {"op": "role", "id": 1, "role": "coach"},
        {"op": "confirm", "stretch": 2}, {"op": "fill", "id": 1, "first": 5, "last": 6},
    ):
        with pytest.raises(BadRequest):
            apply(CLIP, state, op)


def test_saved_steps_still_lead_to_the_same_tracks():
    """If this fails, today's code would turn somebody's saved work into something else. Raise
    VERSION in tracks.py, then bring this test up to date."""
    state = state_of(
        rows(1, [*range(3, 100), *range(140, 180)], step=1.0), rows(2, range(112, 290), x=420.0),
        rows(3, [*range(40, 90), *range(120, 300)], x=5.0), rows(4, range(94, 140), x=304.0, step=1.0))
    for op in (
        {"op": "merge", "keep": 1, "gone": 4},
        {"op": "box", "id": 1, "frame": 60, "box": [380, 190, 44, 110], "reach": 10},
        {"op": "box", "id": 2, "frame": 60, "box": [420, 200, 40, 100], "reach": 10},
        {"op": "split", "id": 2, "frame": 200},
        {"op": "swap", "id": 1, "other": 2, "frame": 150},
        {"op": "confirm", "stretch": 0}, {"op": "confirm", "stretch": 1},
        {"op": "fill", "id": 5, "first": 210, "last": 230},
        {"op": "hide", "id": 3, "first": 60, "last": 69},
    ):
        state, _ = apply(CLIP, state, op)
    parts = {id: [(int(p.kinds[a]), a, b) for kind in (FILLED, KEY, HAND)
                  for a, b in runs(p.kinds == kind)] for id, p in state.people.items()}
    assert tracks.VERSION == 1
    assert parts == {
        1: [(1, 1, 2), (1, 50, 59), (1, 61, 70), (2, 0, 0), (2, 3, 49), (2, 71, 199), (3, 60, 60)],
        2: [(1, 61, 111), (2, 112, 179), (3, 60, 60)],
        3: [(2, 40, 59), (2, 70, 89), (2, 120, 299)],
        5: [(1, 211, 229), (2, 200, 210), (2, 230, 289)],
    }
    assert x_of(state, 1)[[0, 55, 99, 100, 149, 150]] == pytest.approx(
        [303, 365.91, 399, 404, 449, 420], abs=0.01)
    assert state.confirmed == frozenset()


# --------------------------------------------------------------------------- moments


def kinds_of(state, clip=CLIP):
    return [(m["kind"], m["people"], m["frame"], m["join"])
            for m in find_moments(clip, state.people) if m["kind"] != "count"]


def test_moments_show_where_a_track_breaks_and_who_goes_on():
    state = state_of(rows(1, range(100)), rows(2, range(112, 300), x=320.0),
                     rows(3, range(300), x=800.0), rows(4, range(50, 250), x=2.0, y=20))
    assert kinds_of(state) == [("end", [1], 99, 2), ("start", [2], 112, 1)]  # 4 is at the edge
    assert kinds_of(do(state, "merge", keep=1, gone=2)) == []
    # Somebody of another size is somebody else.
    taller = state_of(rows(1, range(100)), rows(2, range(112, 300), x=320.0, h=170.0))
    assert [join for *_, join in kinds_of(taller)] == [None, None]


def test_moments_show_overlaps_jumps_and_long_guesses():
    crossing = state_of(rows(1, range(300), step=1.0), rows(2, range(300), x=600.0, step=-1.0))
    [(kind, people, frame, _)] = kinds_of(crossing)
    assert (kind, people) == ("overlap", [1, 2]) and 135 <= frame <= 145
    jumping = rows(1, range(300))
    jumping[150:] = rows(1, range(150, 300), x=380.0)
    assert kinds_of(state_of(jumping)) == [("jump", [1], 150, None)]
    shrinking = rows(1, range(300))
    shrinking[150:] = rows(1, range(150, 300), h=60.0)
    assert kinds_of(state_of(shrinking)) == [("jump", [1], 150, None)]
    guess = state_of(rows(1, [*range(100), *range(130, 300)]))
    assert kinds_of(guess) == [("filled", [1], 114, None)]


def test_moments_show_when_there_are_not_ten_players():
    ten = [rows(id, range(300), x=80.0 * id) for id in range(1, 11)]
    referee = rows(11, range(300), x=900, role=2)
    assert find_moments(CLIP, state_of(*ten, referee).people) == []
    ten[3] = rows(4, range(60), x=320)
    [moment] = [m for m in find_moments(CLIP, state_of(*ten, referee).people)
                if m["kind"] == "count"]
    assert (moment["frame"], moment["last"], moment["text"]) == (60, 299, "9 players, not 10")


# --------------------------------------------------------------------------- the app


@pytest.fixture
def seed(tmp_path):
    """A 4 s clip whose pictures tell their own number, and the tracker's output for it."""
    video = tmp_path / "clip.mp4"
    with av.open(str(video), "w") as container:
        stream = container.add_stream("libx264", rate=10)
        stream.width, stream.height, stream.pix_fmt = 320, 192, "yuv420p"
        stream.options = {"g": "12", "qp": "10"}
        for index in range(101):
            image = np.zeros((192, 320, 3), dtype=np.uint8)
            for bit in range(7):
                image[:, 40 * bit : 40 * bit + 40] = 255 * (index >> bit & 1)
            container.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="bgr24")))
        container.mux(stream.encode())
    folder = tmp_path / "seed"
    write_mot(folder / "gt" / "gt.txt", [
        *rows(1, range(100), x=100, y=60, w=20, h=50),
        *rows(2, range(60), x=200, y=60, w=20, h=50, role=2),
    ])
    (folder / "seed.json").write_text(json.dumps({
        "group_id": "g009", "width": 320, "height": 192, "fps": 10.0, "frame_range": [0, 99],
        "frame_stride": 1, "video_sha256": sha256_file(video),
    }), encoding="utf-8")
    return video, folder


def loaded(app):
    end = time.monotonic() + 20
    while app.get("progress", {})["loaded"] < 100 and time.monotonic() < end:
        time.sleep(0.02)
    return app


def restart(app):
    app.lock.close()  # the operating system does this when the server ends
    return TracksApp(app.pictures.video, app.dir)


def contents(folder):
    return {p: p.read_bytes() for p in folder.rglob("*") if p.is_file() and p.name != "lock"}


def post(app, path="change", **op):
    return app.post(path, {"revision": app.saved["revision"], **({"op": op} if op else {})})


def finish(app):
    for moment in app.get("state", {})["moments"]:
        app.post("seen", {**moment, "seen": True, "revision": app.saved["revision"]})
    for k in range(2):
        view = post(app, op="confirm", stretch=k)
    return view


def test_every_picture_is_the_frame_it_says(seed):
    import cv2

    app = loaded(TracksApp(*seed))
    assert app.pictures.error == "" and len(app.pictures.jpegs) == 100
    for index in range(100):
        jpeg, content_type = app.get("frame", {"i": str(index)})
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
        bits = image[96, 20:300:40] > 127
        assert sum(int(on) << bit for bit, on in enumerate(bits)) == index
    assert content_type == "image/jpeg"


def test_pictures_stay_within_the_memory_limit(tmp_path, monkeypatch):
    # Noise, because the size of a plain picture hardly depends on its quality.
    random = np.random.default_rng(0)
    video = tmp_path / "noise.mp4"
    with av.open(str(video), "w") as container:
        stream = container.add_stream("libx264", rate=10)
        stream.width, stream.height, stream.pix_fmt = 160, 96, "yuv420p"
        stream.options = {"qp": "10"}
        for _ in range(40):
            image = random.integers(0, 255, (96, 160, 3), dtype=np.uint8)
            container.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="bgr24")))
        container.mux(stream.encode())

    def sizes():
        pictures = tracks.Pictures(video, Clip(0, 39, 10.0, 160, 96))
        pictures.thread.join()
        assert pictures.error == "" and len(pictures.jpegs) == 40
        return [len(jpeg) for jpeg in pictures.jpegs.values()]

    full = sizes()
    limit = int(0.7 * sum(full))
    monkeypatch.setattr(tracks, "CACHE_BYTES", limit)
    # The quality follows one picture late, so it can end one picture above the limit.
    assert 0.8 * limit < sum(sizes()) < limit + max(full)


def test_work_survives_a_restart_and_the_seed_stays_as_it_is(seed):
    video, folder = seed
    before = {p: p.read_bytes() for p in (folder / "seed.json", folder / "gt" / "gt.txt")}
    app = TracksApp(video, folder)
    post(app, op="split", id=1, frame=30)
    post(app, op="box", id=3, frame=40, box=[110, 60, 20, 50], reach=5)
    app.post("time", {"stretch": 0, "seconds": 12.5})
    old = app.get("state", {})
    new = restart(app)
    assert new.get("state", {}) == old and new.saved["seconds"] == {"0": 12.5}
    post(new, "undo")
    post(new, "undo")
    assert sorted(new.state.people) == [1, 2] and x_of(new.state, 1)[40] == 100
    assert {p: p.read_bytes() for p in before} == before


def test_undo_and_redo_go_through_every_change(seed):
    app = TracksApp(*seed)
    states = [app.get("state", {})["people"]]
    for op in (
        {"op": "role", "id": 1, "role": "referee"}, {"op": "name", "id": 1, "name": "x"},
        {"op": "hide", "id": 1, "first": 5, "last": 9}, {"op": "split", "id": 1, "frame": 50},
        {"op": "swap", "id": 1, "other": 2, "frame": 20}, {"op": "delete", "id": 3},
        {"op": "add", "frame": 3, "box": [5, 5, 20, 20], "role": "player"},
        {"op": "fill", "id": 2, "first": 30, "last": 40}, {"op": "merge", "keep": 1, "gone": 4},
    ):
        try:
            post(app, **op)
        except BadRequest:
            assert op["op"] == "merge"  # they are apart: refused, so nothing to undo either
            continue
        states.append(app.get("state", {})["people"])
    for expected in reversed(states[:-1]):
        view = post(app, "undo")
        assert app.get("state", {})["people"] == expected
        for id, person in view["people"].items():
            assert expected.get(id) == person
    with pytest.raises(BadRequest, match="Nothing to undo"):
        post(app, "undo")
    for expected in states[1:]:
        post(app, "redo")
        assert app.get("state", {})["people"] == expected


def test_confirming_everything_writes_the_tracks_and_a_change_takes_them_away(seed):
    video, folder = seed
    app, gt = TracksApp(video, folder), folder / "corrected" / "gt.txt"
    post(app, op="hide", id=1, first=90, last=99)
    with pytest.raises(BadRequest, match="still to look at"):
        post(app, op="confirm", stretch=0)
    assert finish(app)["finished"]
    record = corrected_import(gt)
    assert record["kind"] == "review" and record["group_id"] == "g009"
    assert record["video_sha256"] == sha256_file(video) and record["frame_range"] == [0, 99]
    assert record["boxes"] == {"player": 90, "referee": 60} and record["ids"] == 2
    written = read_mot(gt)
    assert written[written[:, 1] == 1][:, 0].tolist() == list(range(1, 91))
    assert written[0].tolist() == [1, 1, 100, 60, 20, 50, 1, 1, 1]
    # A restart leaves them, a change removes them, undo brings them back.
    app = restart(app)
    assert corrected_import(gt) is not None
    post(app, op="split", id=1, frame=30)
    assert not gt.exists() and not gt.with_name("import.json").exists()
    assert app.state.confirmed == {1}
    post(app, "undo")
    assert corrected_import(gt)["gt_sha256"] == record["gt_sha256"]


def test_finished_tracks_go_away_before_the_change_is_saved(seed, monkeypatch):
    app, gt = TracksApp(*seed), seed[1] / "corrected" / "gt.txt"
    post(app, op="hide", id=1, first=90, last=99)
    finish(app)
    assert gt.exists()

    def die(path, data):
        assert not gt.exists() and not gt.with_name("import.json").exists()
        raise OSError("killed here")

    monkeypatch.setattr(tracks, "save_json", die)
    with pytest.raises(OSError, match="killed here"):
        post(app, op="split", id=1, frame=30)


def test_a_crash_while_finished_tracks_are_written_or_removed_is_repaired(seed):
    app, gt = TracksApp(*seed), seed[1] / "corrected" / "gt.txt"
    post(app, op="hide", id=1, first=90, last=99)
    finish(app)
    whole = gt.read_bytes()
    gt.with_name("import.json").unlink()
    gt.write_text("1,1,0,0,5,5,1,1,1\n", encoding="utf-8")
    restart(app)
    assert corrected_import(gt) is not None and gt.read_bytes() == whole


def test_finished_tracks_without_their_review_folder_are_kept(seed):
    app, folder = TracksApp(*seed), seed[1]
    post(app, op="hide", id=1, first=90, last=99)
    finish(app)
    app.lock.close()
    (folder / "review").rename(folder.parent / "elsewhere")
    before = contents(folder)
    with pytest.raises(ValueError, match="Nothing was changed"):
        TracksApp(*seed)
    # Not even an empty folder, which would be in the way when the right one is put back.
    assert contents(folder) == before and not (folder / "review").exists()
    (folder.parent / "elsewhere").rename(folder / "review")
    assert TracksApp(*seed).state.confirmed == {0, 1}


@pytest.mark.parametrize("what", ["older", "older, no record", "other changes",
                                  "edited by hand"])
def test_finished_tracks_that_the_history_does_not_lead_to_are_kept(seed, what):
    video, folder = seed
    app, corrected = TracksApp(video, folder), folder / "corrected"
    post(app, op="hide", id=1, first=90, last=99)
    finish(app)
    state_file = folder / "review" / "tracks.json"
    saved = json.loads(state_file.read_text(encoding="utf-8"))
    if what.startswith("older"):
        saved["ops"].pop()
        if what.endswith("no record"):
            (corrected / "import.json").unlink()
    elif what == "other changes":
        saved["ops"][0]["first"] = 80
    else:
        gt = corrected / "gt.txt"
        gt.write_text(gt.read_text(encoding="utf-8").replace("100.00", "101.00"), "utf-8")
    state_file.write_text(json.dumps(saved), encoding="utf-8")
    before = contents(folder)
    app.lock.close()
    for _ in range(2):  # a refused start gives the folder free again
        with pytest.raises(ValueError, match="Nothing was changed"):
            TracksApp(video, folder)
    assert contents(folder) == before


def test_a_second_server_on_the_same_folder_is_refused(seed):
    app = TracksApp(*seed)
    post(app, op="split", id=1, frame=30)
    before = contents(seed[1])
    with pytest.raises(ValueError, match="already open in another review page"):
        TracksApp(*seed)
    assert contents(seed[1]) == before
    assert sorted(restart(app).state.people) == [1, 2, 3]


@pytest.mark.parametrize("change", ["none", "name", "reverted"])
def test_the_trackers_own_output_is_not_accepted_as_corrected(seed, change):
    app = TracksApp(*seed)
    if change == "name":
        post(app, op="name", id=1, name="blue 4")
    elif change == "reverted":
        post(app, op="role", id=1, role="referee")
        post(app, op="role", id=1, role="player")
    with pytest.raises(BadRequest, match="Nothing was corrected"):
        finish(app)
    assert not (seed[1] / "corrected" / "gt.txt").exists() and app.state.confirmed == {0}


def test_a_failed_save_changes_nothing(seed, monkeypatch):
    app = TracksApp(*seed)
    before = app.get("state", {})

    def fail(path, data):
        raise OSError("locked")

    monkeypatch.setattr(tracks, "save_json", fail)
    with pytest.raises(OSError, match="locked"):
        post(app, op="delete", id=1)
    assert app.get("state", {}) == before


def test_a_locked_summary_does_not_undo_a_saved_change(seed, monkeypatch):
    app = TracksApp(*seed)
    real, summary = tracks.save_json, seed[1] / "review" / "summary.json"

    def locked(path, data):
        if path == summary:
            raise PermissionError("locked")
        real(path, data)

    monkeypatch.setattr(tracks, "save_json", locked)
    assert "3 goes on" in post(app, op="split", id=1, frame=30)["message"]
    assert not summary.exists()
    monkeypatch.setattr(tracks, "save_json", real)
    post(app, op="name", id=3, name="blue 4")
    assert json.loads(summary.read_text(encoding="utf-8"))["changes"] == {"split": 1, "name": 1}


def test_finished_tracks_that_cannot_be_written_are_not_called_unsaved(seed, monkeypatch):
    app = TracksApp(*seed)
    post(app, op="hide", id=1, first=90, last=99)

    def locked(*args, **kwargs):
        raise PermissionError("locked")

    monkeypatch.setattr("tracking.review.serve.RETRY_DELAYS_S", ())
    monkeypatch.setattr(tracks, "write_corrected_tracks", locked)
    with pytest.raises(BadRequest, match="Your work is saved"):
        finish(app)
    monkeypatch.undo()
    app = restart(app)
    assert app.state.confirmed == {0, 1}
    assert corrected_import(seed[1] / "corrected" / "gt.txt") is not None


def test_work_of_another_version_is_not_opened(seed):
    app, path = TracksApp(*seed), seed[1] / "review" / "tracks.json"
    post(app, op="split", id=1, frame=30)
    saved = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**saved, "version": tracks.VERSION + 1}), encoding="utf-8")
    before = contents(seed[1])
    with pytest.raises(ValueError, match="version 2 of this page, this is version 1"):
        restart(app)
    assert contents(seed[1]) == before


def test_pulling_one_edge_leaves_the_other_three_where_they_are(seed):
    """The page makes the next box out of the one in the server's last answer."""
    video, folder = seed
    write_mot(folder / "gt" / "gt.txt", rows(1, range(100), x=100.13, y=60.27, w=20.38, h=50.46))
    app = TracksApp(video, folder)
    person = app.get("state", {})["people"][1]
    for pull in range(1, 21):
        x, y, w, h = person["boxes"][200:204]
        left = x - 1 / 7
        view = post(app, op="box", id=1, frame=50, box=[left, y, x + w - left, h], reach=0)
        person = view["people"][1]
        x, y, w, h = person["boxes"][200:204]
        assert (x, y, x + w, y + h) == pytest.approx(
            (100.13 - pull / 7, 60.27, 100.13 + 20.38, 60.27 + 50.46), abs=1e-6)


def test_a_second_tab_cannot_change_what_it_has_not_seen(seed):
    app = TracksApp(*seed)
    old = app.saved["revision"]
    post(app, op="name", id=1, name="blue 4")
    with pytest.raises(BadRequest, match="another tab"):
        app.post("change", {"revision": old, "op": {"op": "delete", "id": 1}})
    assert 1 in app.state.people


def test_time_left_shows_after_ten_seconds_of_the_clip(seed):
    app = TracksApp(*seed)
    app.clip = Clip(0, 99, 5.0, 320, 192)  # four stretches of 5 s
    for k, seconds in enumerate((60, 100, 7)):
        app.post("time", {"stretch": k, "seconds": seconds})
    assert app.get("state", {})["estimate"] == {"spent_s": 167, "left_s": None}
    for moment in app.get("state", {})["moments"]:
        app.post("seen", {**moment, "seen": True, "revision": app.saved["revision"]})
    post(app, op="confirm", stretch=0)
    assert post(app, op="confirm", stretch=1)["estimate"] == {"spent_s": 167, "left_s": 160}


def test_the_wrong_clip_or_seed_is_refused(seed, tmp_path):
    video, folder = seed
    other = tmp_path / "other.mp4"
    other.write_bytes(video.read_bytes() + b"\0")
    with pytest.raises(ValueError, match="isn't the video that was tracked"):
        TracksApp(other, folder)
    app = TracksApp(video, folder)
    post(app, op="delete", id=2)
    app.lock.close()
    write_mot(folder / "gt" / "gt.txt", rows(1, range(100), x=100, y=60, w=20, h=50))
    with pytest.raises(ValueError, match="another clip or another seed"):
        TracksApp(video, folder)


def test_the_page_and_its_files_are_served(seed):
    from urllib.request import urlopen

    from tracking.review.serve import Server

    server = Server(TracksApp(*seed), 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        address = f"http://127.0.0.1:{server.server_port}"
        with urlopen(f"{address}/", timeout=10) as page:
            html = page.read().decode()
        for name in ("tracks.js", "tracks.css", "common.js", "frames.css"):
            assert f'"/{name}"' in html
            with urlopen(f"{address}/{name}", timeout=10) as file:
                assert file.status == 200
        with urlopen(f"{address}/api/state", timeout=10) as answer:
            assert sorted(json.load(answer)["people"]) == ["1", "2"]
    finally:
        server.shutdown()
        server.server_close()
