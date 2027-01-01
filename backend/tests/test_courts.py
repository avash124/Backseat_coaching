"""Setting up a court: checking clicks, mapping a game, and keeping the court for the next one."""

import json
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import modal
import pytest
from conftest import SOLUTION, Gate, checked, wait_until_blocked
from sqlalchemy import func, select, update

from app import launcher, outcomes, storage
from app.court_landmarks import LANDMARKS
from app.db import SessionLocal
from app.main import MAX_BODY_BYTES
from app.models import Artifact, Calibration, Job, SavedCourt, Video
from app.routers import courts, jobs
from tracking.court_model import SPECS
from tracking.remote import job as gpu_job

BOB = {"x-test-user": "bob"}
POINTS = {
    "center": [960.5, 540.0],
    "halfcourt_near": [958.0, 1010.25],
    "halfcourt_far": [963.0, 310.0],
    "right_elbow_near": [1500.0, 700.0],
    "right_elbow_far": [1470.0, 450.0],
    "right_corner_far": [1880.0, 330.0],
}
CLICKS = {
    "level": "hs",
    "length_ft": None,
    "image_size": [1920, 1080],
    "keyframes": [{"timestamp_s": 12.5, "landmarks": POINTS}],
}
ONLY_SAVED = {**CLICKS, "keyframes": []}


@pytest.fixture
def check(client, gpu):
    """Sends clicks. Returns the calibration, and the call id of its check."""

    def _check(vid: str, body: dict = CLICKS, **changes) -> tuple[dict, str]:
        resp = client.post(f"/videos/{vid}/court/calibrations", json={**body, **changes})
        assert resp.status_code == 202, resp.text
        assert gpu.functions[-1] == "check_court"
        return resp.json(), f"fc-{len(gpu.requests)}"

    return _check


@pytest.fixture
def look(client):
    """Polls a calibration, as if the last poll was long ago."""

    def _look(vid: str, calibration: dict) -> dict:
        _change(Calibration, calibration["id"], last_checked_at=None)
        resp = client.get(f"/videos/{vid}/court/calibrations/{calibration['id']}")
        assert resp.status_code == 200, resp.text
        return resp.json()

    return _look


@pytest.fixture
def ready(gpu, check, look):
    """A calibration that the coach can use."""

    def _ready(vid: str, body: dict = CLICKS, solution: dict = SOLUTION, **changes) -> dict:
        calibration, call_id = check(vid, body, **changes)
        gpu.results[call_id] = checked(gpu.requests[-1], solution=solution)
        calibration = look(vid, calibration)
        assert calibration["status"] == "ready"
        return calibration

    return _ready


@pytest.fixture
def apply(client):
    def _apply(vid: str, calibration: dict, save_as: str | None = None, **kwargs):
        url = f"/videos/{vid}/court/calibrations/{calibration['id']}/apply"
        return client.post(url, json={"save_as": save_as}, **kwargs)

    return _apply


def _report(outcome: dict) -> None:
    with SessionLocal() as db:
        outcomes.apply_outcome(db, outcome)


def _change(model, row_id, **values) -> None:
    """Changes a stored row, as time or another process would."""
    with SessionLocal() as db:
        db.execute(update(model).where(model.id == uuid.UUID(str(row_id))).values(**values))
        db.commit()


def _stored(model, row_id):
    with SessionLocal() as db:
        return db.get(model, uuid.UUID(str(row_id)))


def _setup(client, vid: str) -> dict:
    resp = client.get(f"/videos/{vid}/court")
    assert resp.status_code == 200, resp.text
    return resp.json()


def _solution(length_ft: float) -> dict:
    return {**SOLUTION, "court": {**SOLUTION["court"], "length_ft": length_ft}}


# --- What a coach may send ---


def test_the_landmarks_are_those_of_the_court_model():
    assert {level: set(spec.landmarks()) for level, spec in SPECS.items()} == LANDMARKS


def _keyframes(*frames) -> dict:
    return {"keyframes": [{"timestamp_s": t, "landmarks": points} for t, points in frames]}


@pytest.mark.parametrize(
    "changes",
    [
        {"level": "college"},
        {"level": None},
        {"length_ft": 60},
        {"length_ft": 100.5},
        {"length_ft": float("nan")},
        {"length_ft": -84},
        {"image_size": [1920]},
        {"image_size": [0, 1080]},
        {"image_size": [1e9, 1080]},
        _keyframes((12.5, {**POINTS, "middle": [1, 1]})),
        _keyframes((12.5, {**POINTS, "\ud800": [1, 1]})),
        _keyframes((12.5, {"right_three_join_near": [1, 1]})),  # in high school there is none
        _keyframes((12.5, {"center": [1920.5, 540]})),
        _keyframes((12.5, {"center": [960, -0.1]})),
        _keyframes((12.5, {"center": [960, float("nan")]})),
        _keyframes((12.5, {"center": [960, float("inf")]})),
        _keyframes((12.5, {"center": [960]})),
        _keyframes((12.5, {})),
        _keyframes((-1, POINTS)),
        _keyframes((float("nan"), POINTS)),
        _keyframes((12.5, POINTS), (12.5, POINTS)),
        _keyframes(*((t, POINTS) for t in range(13))),
        {"keyframes": []},
        {"keyframes": [], "saved_court_id": "gym"},
    ],
)
def test_clicks_that_make_no_sense_are_422(client, gpu, game, changes):
    vid = game("done")
    body = json.dumps({**CLICKS, **changes})  # Python writes NaN too, unlike a browser
    resp = client.post(
        f"/videos/{vid}/court/calibrations",
        content=body,
        headers={"content-type": "application/json"},
    )
    assert resp.status_code == 422, resp.text
    [problem] = resp.json()["detail"]
    assert set(problem) == {"type", "loc", "msg"}
    assert len(gpu.requests) == 1  # only the analysis


def test_the_most_a_coach_can_click_fits(client, game, check):
    points = {name: [1234.567890123456, 987.6543210987654] for name in LANDMARKS["nba"]}
    body = {**CLICKS, "level": "nba", "length_ft": 94, "saved_court_id": None}
    body |= _keyframes(*((1000 / 3 + t, points) for t in range(12)))
    assert len(json.dumps(body)) < MAX_BODY_BYTES * 0.8
    calibration, _ = check(game("done"), body)
    assert calibration["keyframes"] == body["keyframes"]


@pytest.mark.parametrize("name", ["", "   ", "x" * 101])
def test_a_name_has_to_be_one(gpu, game, ready, apply, name):
    vid = game("done")
    calibration = ready(vid)
    assert apply(vid, calibration, save_as=name).status_code == 422
    assert gpu.functions[-1] == "check_court"


# --- Checking ---


def test_a_check_from_the_clicks_to_the_preview(client, gpu, game, check, look):
    vid = game("done")
    calibration, call_id = check(vid)
    assert calibration == {
        "id": calibration["id"],
        "status": "checking",
        "created_at": calibration["created_at"],
        "applied": False,
        "level": "hs",
        "length_ft": None,
        "keyframes": CLICKS["keyframes"],
        "saved_court_id": None,
        "problems": [],
        "preview": [],
        "court": None,
        "mapping": None,
    }
    assert gpu.requests[-1] == {
        "calibration_id": calibration["id"],
        "video_id": vid,
        "video_url": f"https://s3.test/videos/{vid}/raw.mp4",
        "clicks": CLICKS,
        "saved": None,
    }
    assert look(vid, calibration) == calibration  # still running

    gpu.results[call_id] = outcome = checked(gpu.requests[-1])
    solved = {
        **calibration,
        "status": "ready",
        "preview": outcome["preview"],
        "court": {"length_ft": 85.5, "width_ft": 50.0, "length_source": "measured"},
    }
    assert look(vid, calibration) == solved
    assert _stored(Calibration, calibration["id"]).solution == SOLUTION
    assert _setup(client, vid) == {
        "video_id": vid,
        "status": "done",
        "video_url": f"https://s3.test/videos/{vid}/raw.mp4",
        "latest": solved,
        "applied": None,
        "saved_courts": [],
    }


def test_a_rejection_says_why(gpu, game, check, look):
    vid = game("done")
    calibration, call_id = check(vid)
    problem = {"code": "wrong_level", "timestamp_s": None, "landmarks": ["center"],
               "better_level": "ncaa", "better_length_ft": None}  # fmt: skip
    gpu.results[call_id] = checked(
        gpu.requests[-1], status="rejected", solution=None, preview=[],
        problems=[{**problem, "detail": "arc residual 2.4 ft"}],
    )  # fmt: skip
    rejected = look(vid, calibration)
    assert (rejected["status"], rejected["court"]) == ("rejected", None)
    assert rejected["problems"] == [problem]  # the detail is for us
    assert _stored(Calibration, calibration["id"]).problems[0]["detail"] == "arc residual 2.4 ft"


@pytest.mark.parametrize(
    ("result", "error"),
    [
        (modal.exception.RemoteError("Runner ran out of memory"), "out of memory"),
        ({"status": "failed", "error": "ValueError: b\0ad", "problems": []}, "ValueError: bad"),
        ({"status": "solved", "solution": None, "preview": []}, "solution"),
        ({"status": "solved", "solution": {**SOLUTION, "court": {}}, "preview": []}, "level"),
        ({"status": "solved", "solution": _solution(9), "preview": []}, "length_ft"),
        ({"status": "solved", "solution": _solution(float("nan")), "preview": []}, "length_ft"),
        ({"status": "rejected", "problems": []}, "problems"),
        ({"status": "perhaps"}, "perhaps"),
        ("solved", "dict"),
        # In the part that we don't look at, but have to store.
        ({"status": "solved", "solution": {**SOLUTION, "x": float("nan")}, "preview": []}, "store"),
        ({"status": "solved", "solution": {**SOLUTION, "x": "\0"}, "preview": []}, "store"),
        ({"status": "solved", "solution": {**SOLUTION, "x": "x" * 2**22}, "preview": []}, "more"),
    ],
)
def test_a_check_that_went_wrong_is_our_fault(gpu, game, check, look, result, error):
    vid = game("done")
    calibration, call_id = check(vid)
    gpu.results[call_id] = result
    failed = look(vid, calibration)
    assert (failed["status"], failed["court"], failed["problems"]) == ("failed", None, [])
    assert error in _stored(Calibration, calibration["id"]).error


def test_modal_cannot_be_reached(client, gpu, game, check, look):
    vid = game("done")
    calibration, call_id = check(vid)
    gpu.results[call_id] = modal.exception.ConnectionError("Could not connect")
    assert look(vid, calibration)["status"] == "checking"

    gpu.launch_error = modal.exception.NotFoundError("Lookup failed for Function 'check_court'")
    resp = client.post(f"/videos/{vid}/court/calibrations", json=CLICKS)
    assert (resp.status_code, resp.json()["status"]) == (202, "failed")
    assert "check_court" in _stored(Calibration, resp.json()["id"]).error


def test_modal_is_asked_at_most_every_2_seconds(client, gpu, game, check, monkeypatch):
    vid = game("done")
    calibration, call_id = check(vid)
    asked = []
    monkeypatch.setattr(launcher, "fetch_outcome", asked.append)
    url = f"/videos/{vid}/court/calibrations/{calibration['id']}"
    for seconds, times in ((None, 1), (1.5, 1), (2.5, 2)):
        if seconds:
            ago = func.now() - timedelta(seconds=seconds)
            _change(Calibration, calibration["id"], last_checked_at=ago)
        for _ in range(2):
            assert client.get(url).json()["status"] == "checking"
        assert asked == [call_id] * times


@pytest.mark.parametrize("launched", [True, False])
def test_a_check_is_given_up_after_25_minutes(gpu, game, check, look, launched):
    """Also one that was never launched, because the API crashed at that moment."""
    vid = game("done")
    calibration, call_id = check(vid)
    if not launched:
        _change(Calibration, calibration["id"], modal_call_id=None)
    _change(Calibration, calibration["id"], created_at=func.now() - timedelta(minutes=24.8))
    assert look(vid, calibration)["status"] == "checking"

    _change(Calibration, calibration["id"], created_at=func.now() - timedelta(minutes=25.1))
    assert look(vid, calibration)["status"] == "failed"
    assert gpu.cancelled == ([call_id] if launched else [])


def test_a_result_that_is_there_counts_however_late(gpu, game, check, look):
    vid = game("done")
    calibration, call_id = check(vid)
    gpu.results[call_id] = checked(gpu.requests[-1])
    _change(Calibration, calibration["id"], created_at=func.now() - timedelta(hours=3))
    assert look(vid, calibration)["status"] == "ready"
    assert gpu.cancelled == []


def test_a_newer_check_replaces_one_that_is_running(client, gpu, game, check, look):
    vid = game("done")
    old, old_call = check(vid)
    new, new_call = check(vid, length_ft=84)
    assert gpu.cancelled == [old_call]

    gpu.results[old_call] = checked(gpu.requests[-2])
    gpu.results[new_call] = checked(gpu.requests[-1])
    assert look(vid, old)["status"] == "failed"
    assert look(vid, new)["status"] == "ready"
    assert _setup(client, vid)["latest"]["id"] == new["id"]


def test_a_newer_check_leaves_finished_ones_and_other_games_alone(client, gpu, game, check, ready):
    vid, other = game("done"), game("done")
    done = ready(vid)
    elsewhere, _ = check(other)
    check(vid)
    assert gpu.cancelled == []
    assert _stored(Calibration, done["id"]).status == "ready"
    assert _stored(Calibration, elsewhere["id"]).status == "checking"


def test_a_check_that_is_replaced_while_modal_answers(gpu, game, check, look, monkeypatch):
    vid = game("done")
    old, _ = check(vid)

    def fetch_outcome(call_id):
        _change(Calibration, old["id"], status="failed", error="Replaced by a newer check")
        return checked(gpu.requests[-1])

    with monkeypatch.context() as patch:
        patch.setattr(launcher, "fetch_outcome", fetch_outcome)
        assert look(vid, old)["status"] == "failed"
    assert _stored(Calibration, old["id"]).solution is None


def test_two_checks_at_once_leave_one_running(client, s3, gpu, game, monkeypatch):
    vid = game("done")
    exists = Gate(s3.object_exists)
    monkeypatch.setattr(storage, "object_exists", exists)
    url = f"/videos/{vid}/court/calibrations"
    with ThreadPoolExecutor() as pool:
        first = pool.submit(client.post, url, json=CLICKS)
        assert exists.reached.wait(10)
        second = pool.submit(client.post, url, json=CLICKS)
        wait_until_blocked()
        exists.opened.set()
        old, new = first.result(10).json(), second.result(10).json()

    with SessionLocal() as db:
        running = db.scalars(select(Calibration).where(Calibration.status == "checking")).all()
        assert [str(c.id) for c in running] == [new["id"]]
    assert _setup(client, vid)["latest"]["id"] == new["id"] != old["id"]
    # And the call of the other one was stopped, whichever way the launches overlapped.
    call_of = {r["calibration_id"]: f"fc-{n}" for n, r in enumerate(gpu.requests[1:], start=2)}
    assert gpu.cancelled == [call_of[old["id"]]]


def test_a_check_begins_when_its_wait_is_over(db, game):
    """As for jobs (test_launcher.py). The time decides which one is the newest."""
    video = db.get(Video, uuid.UUID(game("done")))
    began = db.scalar(select(func.now()))
    assert launcher.start_check(db, video, CLICKS, None).created_at > began


@pytest.mark.parametrize("meanwhile", ["replaced", "deleted"])
def test_a_check_nobody_needs_any_more_when_modal_has_it(
    client, gpu, game, monkeypatch, meanwhile
):
    """The replacing check, or the delete, found no call id to cancel."""
    vid = game("done")
    spawn = gpu._spawn
    url = f"/videos/{vid}/court/calibrations"

    def slow_spawn(request):
        monkeypatch.setattr(gpu, "_spawn", spawn)
        call = spawn(request)
        if meanwhile == "replaced":
            assert client.post(url, json=CLICKS).status_code == 202
        else:
            assert client.delete(f"/videos/{vid}").status_code == 204
        return call

    monkeypatch.setattr(gpu, "_spawn", slow_spawn)
    answer = client.post(url, json=CLICKS)
    assert gpu.cancelled == ["fc-2"]
    if meanwhile == "replaced":
        assert answer.json()["status"] == "failed"
    else:
        assert answer.status_code == 404


def test_a_poll_holds_no_lock_while_modal_answers(client, gpu, game, check, look, monkeypatch):
    vid = game("done")
    calibration, _ = check(vid)

    def fetch_outcome(call_id):
        with SessionLocal() as other:
            other.get(Video, uuid.UUID(vid), with_for_update={"nowait": True})
            other.get(Calibration, uuid.UUID(calibration["id"]), with_for_update={"nowait": True})

    monkeypatch.setattr(launcher, "fetch_outcome", fetch_outcome)
    assert look(vid, calibration)["status"] == "checking"


@pytest.mark.parametrize(
    ("status", "answer"),
    [("uploading", 409), ("processing", 202), ("failed", 202), ("cancelled", 409)],
)
def test_checking_needs_the_film_but_no_analysis(client, game, status, answer):
    vid = game(status)
    assert client.post(f"/videos/{vid}/court/calibrations", json=CLICKS).status_code == answer


# --- Mapping the game ---


def test_applying_maps_a_game_that_was_analyzed(client, s3, gpu, game, finish, ready, apply):
    vid = game("done")
    calibration = ready(vid)
    resp = apply(vid, calibration)
    assert resp.status_code == 200, resp.text
    job_id = resp.json()["job_id"]

    request = gpu.requests[-1]
    assert gpu.functions[-1] == "map_court"
    assert (request["job_id"], request["court"]) == (job_id, SOLUTION)
    assert set(request["uploads"]) == {*launcher.ARTIFACTS, *launcher.COURT_ARTIFACTS}
    assert request["uploads"]["topdown.json"]["headers"]["Content-Encoding"] == "gzip"
    job = client.get(f"/jobs/{job_id}").json()
    assert (job["status"], job["kind"]) == ("processing", "court")
    during = _setup(client, vid)
    assert during["status"] == "processing"
    assert (during["applied"]["id"], during["applied"]["mapping"]) == (calibration["id"], None)
    assert client.get(f"/videos/{vid}/results").json()["topdown_url"] is None

    _report(finish(request))
    after = _setup(client, vid)
    mapping = {
        "mapped_fraction": 0.9,
        "gaps": [{"start_s": 10.0, "end_s": 16.0, "reason": "drifted"}],
    }
    assert after["latest"] == after["applied"] == {
        **calibration, "applied": True, "mapping": mapping
    }  # fmt: skip
    results = client.get(f"/videos/{vid}/results").json()
    tracking = f"https://s3.test/videos/{vid}/%s/decode1.detect1.reg1.track1.post1"
    assert results["overlay_url"] == tracking % "overlay" + ".overlay-1/overlay.json"
    assert results["topdown_url"] == tracking % "topdown" + ".topdown-1/topdown.json"
    assert not [key for key in s3.objects if key.startswith("staging/")]


def test_a_game_never_analyzed_goes_through_the_gpu_job(client, gpu, game, finish, ready, apply):
    vid = game("failed")
    job_id = apply(vid, ready(vid)).json()["job_id"]
    assert gpu.functions[-1] == "process_video"
    assert gpu.requests[-1]["court"] == SOLUTION
    assert client.get(f"/jobs/{job_id}").json()["kind"] == "analysis"
    _report(finish(gpu.requests[-1]))
    assert client.get(f"/videos/{vid}/results").json()["topdown_url"]


@pytest.mark.parametrize("status", ["checking", "rejected", "failed"])
def test_only_a_ready_calibration_can_be_applied(gpu, game, check, apply, status):
    vid = game("done")
    calibration, _ = check(vid)
    _change(Calibration, calibration["id"], status=status)
    assert apply(vid, calibration, save_as="Gym").status_code == 409
    assert gpu.functions[-1] == "check_court"
    with SessionLocal() as db:
        assert db.scalars(select(SavedCourt)).all() == []


def test_applying_is_refused_while_the_game_is_busy_or_gone(s3, gpu, game, ready, apply):
    vid = game("processing")
    calibration = ready(vid)
    assert apply(vid, calibration).status_code == 409
    _change(Video, vid, status="done")
    del s3.objects[storage.raw_key(vid)]
    assert apply(vid, calibration).status_code == 409
    assert gpu.functions[-1] == "check_court"


def test_clicking_apply_twice_starts_one_job(client, s3, gpu, game, ready, apply, monkeypatch):
    vid = game("done")
    calibration = ready(vid)
    exists = Gate(s3.object_exists)
    monkeypatch.setattr(storage, "object_exists", exists)
    with ThreadPoolExecutor() as pool:
        first = pool.submit(apply, vid, calibration, "Gym")
        assert exists.reached.wait(10)
        second = pool.submit(apply, vid, calibration, "Gym")
        wait_until_blocked()
        exists.opened.set()
        assert (first.result(10).status_code, second.result(10).status_code) == (200, 409)
    assert gpu.functions.count("map_court") == 1
    assert len(client.get("/courts").json()) == 1


def test_apply_and_analyze_again_at_once_start_one_job(
    client, s3, gpu, game, ready, apply, monkeypatch
):
    vid = game("done")
    calibration = ready(vid)
    exists = Gate(s3.object_exists)
    monkeypatch.setattr(storage, "object_exists", exists)
    with ThreadPoolExecutor() as pool:
        first = pool.submit(client.post, f"/videos/{vid}/reprocess")
        assert exists.reached.wait(10)
        second = pool.submit(apply, vid, calibration)
        wait_until_blocked()
        exists.opened.set()
        assert (first.result(10).status_code, second.result(10).status_code) == (200, 409)
    assert "map_court" not in gpu.functions


def test_an_orphaned_court_job_is_launched_as_one(client, gpu, game, ready, apply, monkeypatch):
    vid = game("done")
    calibration = ready(vid)
    with monkeypatch.context() as patch:
        patch.setattr(launcher, "launch", lambda *_: None)  # the API crashed
        job_id = apply(vid, calibration).json()["job_id"]
    _change(Job, job_id, created_at=func.now() - timedelta(minutes=11))
    assert client.get(f"/jobs/{job_id}").json()["status"] == "processing"
    assert (gpu.functions[-1], gpu.requests[-1]["court"]) == ("map_court", SOLUTION)


def test_a_poll_collects_a_court_job_too(client, gpu, game, finish, ready, apply):
    vid = game("done")
    job_id = apply(vid, ready(vid)).json()["job_id"]
    gpu.results[f"fc-{len(gpu.requests)}"] = finish(gpu.requests[-1])
    assert client.get(f"/jobs/{job_id}").json()["status"] == "done"
    assert _setup(client, vid)["applied"]["mapping"]["mapped_fraction"] == 0.9


# --- When mapping fails ---


@pytest.mark.parametrize("how", ["reported", "crashed", "not deployed"])
def test_a_failed_court_job_leaves_the_earlier_result(
    client, gpu, game, finish, ready, apply, how
):
    """And the same calibration can be applied again."""
    vid = game("done")
    before = client.get(f"/videos/{vid}/results").json()
    calibration = ready(vid)
    if how == "not deployed":
        gpu.launch_error = modal.exception.NotFoundError("Lookup failed for Function 'map_court'")
    job_id = apply(vid, calibration).json()["job_id"]
    gpu.launch_error = None
    gpu.results[f"fc-{len(gpu.requests)}"] = (
        # An older job refuses a request that names a court.
        finish(gpu.requests[-1], status="failed", error="ValidationError: court: Extra inputs")
        if how == "reported"
        else modal.exception.RemoteError("out of memory")
    )

    job = client.get(f"/jobs/{job_id}").json()
    assert (job["status"], job["error"], job["can_retry"]) == ("failed", jobs.COURT_FAILED, False)
    assert client.get(f"/videos/{vid}/results").json() == before
    setup = _setup(client, vid)
    assert (setup["status"], setup["applied"], setup["latest"]) == ("done", None, calibration)

    assert apply(vid, calibration).status_code == 200


def _without(key):
    def change(outcome):
        del outcome[key]

    return change


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (_without("court"), "how much of it was mapped"),
        (lambda o: o["artifacts"].pop(), "topdown.json"),
        (lambda o: o["court"].update(mapped_fraction=1.5), "mapped_fraction"),
        (lambda o: o["court"].update(gaps=[{"start_s": float("nan")}]), "gaps"),
        (lambda o: o["court"].pop("gaps"), "gaps"),
    ],
)
def test_a_court_job_has_to_report_the_court(client, gpu, game, finish, ready, apply, change, problem):
    vid = game("done")
    job_id = apply(vid, ready(vid)).json()["job_id"]
    outcome = finish(gpu.requests[-1])
    change(outcome)
    _report(outcome)
    job = _stored(Job, job_id)
    assert job.status == "failed"
    assert problem in job.error
    assert _setup(client, vid)["status"] == "done"
    assert client.get(f"/videos/{vid}/results").json()["topdown_url"] is None


# --- Analyzed again ---


def test_analyzing_again_keeps_the_court(client, gpu, game, finish, ready, apply):
    """The one the game is mapped with: neither a newer one that was never applied, nor one whose
    job failed."""
    vid = game("done")
    client.post(f"/videos/{vid}/reprocess")
    assert "court" not in gpu.requests[-1]  # an older job would refuse the key, even with null
    _report(finish(gpu.requests[-1]))

    good = ready(vid)
    apply(vid, good)
    _report(finish(gpu.requests[-1]))
    broken = ready(vid, solution=_solution(94.0))
    apply(vid, broken)
    assert _setup(client, vid)["applied"]["id"] == broken["id"]
    _report(finish(gpu.requests[-1], status="failed", error="RuntimeError: boom"))
    ready(vid, solution=_solution(84.0))
    assert _setup(client, vid)["applied"]["id"] == good["id"]

    client.post(f"/videos/{vid}/reprocess")
    assert (gpu.functions[-1], gpu.requests[-1]["court"]) == ("process_video", SOLUTION)
    _report(finish(gpu.requests[-1]))
    assert client.get(f"/videos/{vid}/results").json()["topdown_url"]


def test_the_top_down_file_belongs_to_the_overlay(client, db, gpu, game, finish, ready, apply):
    """Its track ids mean nothing in the overlay of another run."""
    vid = game("done")
    apply(vid, ready(vid))
    _report(finish(gpu.requests[-1]))
    mapped = client.get(f"/videos/{vid}/results").json()
    assert mapped["topdown_url"]

    # A newer run without a court. The versions of its files are others, so the old ones stay.
    with SessionLocal() as session:
        launcher.start_job(session, session.get(Video, uuid.UUID(vid)))
    _report(finish(gpu.requests[-1]))
    newer = client.get(f"/videos/{vid}/results").json()
    assert newer["overlay_url"] != mapped["overlay_url"]
    assert newer["topdown_url"] is None
    assert db.scalar(select(func.count()).where(Artifact.type == "topdown")) == 1


# --- Saved courts ---


@pytest.fixture
def saved(client, game, ready, apply) -> dict:
    vid = game("done")
    assert apply(vid, ready(vid), save_as="  Home gym ").status_code == 200
    [court] = client.get("/courts").json()
    return court


def test_a_saved_court_finds_itself_in_the_next_game(client, gpu, game, saved, check, look):
    assert saved == {
        "id": saved["id"],
        "name": "Home gym",
        "level": "hs",
        "length_ft": 85.5,
        "created_at": saved["created_at"],
    }
    vid = game("done")
    assert _setup(client, vid)["saved_courts"] == [saved]

    calibration, call_id = check(vid, ONLY_SAVED, level="nba", saved_court_id=saved["id"])
    assert (calibration["level"], calibration["keyframes"]) == ("hs", [])
    assert calibration["saved_court_id"] == saved["id"]
    assert (gpu.requests[-1]["clicks"], gpu.requests[-1]["saved"]) == (None, SOLUTION)
    gpu.results[call_id] = checked(gpu.requests[-1])
    assert look(vid, calibration)["status"] == "ready"


def test_clicks_and_a_saved_court_both_go_along(gpu, game, saved, check):
    check(game("done"), saved_court_id=saved["id"])
    assert (gpu.requests[-1]["clicks"], gpu.requests[-1]["saved"]) == (CLICKS, SOLUTION)


def test_a_saved_court_outlives_its_game_and_a_calibration_its_saved_court(
    client, gpu, game, saved, ready, apply
):
    with SessionLocal() as db:
        first = str(db.scalars(select(Calibration.video_id)).one())
    assert client.delete(f"/videos/{first}").status_code == 204
    assert client.get("/courts").json() == [saved]

    vid = game("done")
    calibration = ready(vid, ONLY_SAVED, saved_court_id=saved["id"])
    assert client.delete(f"/courts/{saved['id']}").status_code == 204
    assert client.get("/courts").json() == []
    assert _setup(client, vid)["latest"] == {**calibration, "saved_court_id": None}
    assert apply(vid, calibration).status_code == 200
    assert gpu.requests[-1]["court"] == SOLUTION


def test_deleting_a_saved_court_while_a_check_with_it_starts(
    client, s3, gpu, game, saved, check, monkeypatch
):
    """The check holds the video, the court and the check it replaces, which names the court too.
    A delete that locked them the other way round could deadlock with it."""
    vid = game("done")
    check(vid, ONLY_SAVED, saved_court_id=saved["id"])
    exists = Gate(s3.object_exists)
    monkeypatch.setattr(storage, "object_exists", exists)
    body = {**ONLY_SAVED, "saved_court_id": saved["id"]}
    with ThreadPoolExecutor() as pool:
        started = pool.submit(client.post, f"/videos/{vid}/court/calibrations", json=body)
        assert exists.reached.wait(10)
        deleted = pool.submit(client.delete, f"/courts/{saved['id']}")
        wait_until_blocked()
        exists.opened.set()
        assert started.result(10).status_code == 202
        assert deleted.result(10).status_code == 204
    assert _setup(client, vid)["latest"]["saved_court_id"] is None


def test_deleting_a_saved_court_waits_for_a_game_that_is_being_deleted(
    client, s3, game, saved, ready, monkeypatch
):
    """Both change the game's calibrations, and in opposite orders they could deadlock."""
    vid = game("done")
    for _ in range(2):
        ready(vid, ONLY_SAVED, saved_court_id=saved["id"])
    delete = Gate(s3.delete_objects)
    monkeypatch.setattr(storage, "delete_objects", delete)
    with ThreadPoolExecutor() as pool:
        game_deleted = pool.submit(client.delete, f"/videos/{vid}")
        assert delete.reached.wait(10)
        court_deleted = pool.submit(client.delete, f"/courts/{saved['id']}")
        try:
            wait_until_blocked()
        finally:
            delete.opened.set()
        assert game_deleted.result(10).status_code == 204
        assert court_deleted.result(10).status_code == 204


# --- Whose it is ---


def test_nobody_sees_or_uses_another_coachs_court(client, gpu, game, saved, ready, apply):
    vid = game("done")
    calibration = ready(vid)
    url = f"/videos/{vid}/court"
    launched = len(gpu.requests)

    assert client.get(url, headers=BOB).status_code == 404
    assert client.post(f"{url}/calibrations", json=CLICKS, headers=BOB).status_code == 404
    one = f"{url}/calibrations/{calibration['id']}"
    assert client.get(one, headers=BOB).status_code == 404
    assert apply(vid, calibration, headers=BOB).status_code == 404
    assert client.get("/courts", headers=BOB).json() == []
    assert client.delete(f"/courts/{saved['id']}", headers=BOB).status_code == 404
    assert client.get("/courts").json() == [saved]

    # Bob's own game, with Alice's court.
    alices = client.headers["x-test-user"]
    client.headers["x-test-user"] = "bob"
    bobs = game("done")
    launched += 1
    assert _setup(client, bobs)["saved_courts"] == []
    body = {**ONLY_SAVED, "saved_court_id": saved["id"]}
    assert client.post(f"/videos/{bobs}/court/calibrations", json=body).status_code == 404
    # And his own video with the id of her calibration.
    crossed = f"/videos/{bobs}/court/calibrations/{calibration['id']}"
    assert client.get(crossed).status_code == 404
    assert client.post(f"{crossed}/apply", json={}).status_code == 404
    client.headers["x-test-user"] = alices
    assert len(gpu.requests) == launched


def test_a_calibration_belongs_to_one_game(client, gpu, game, ready, apply):
    calibration, other = ready(game("done")), game("done")
    url = f"/videos/{other}/court/calibrations/{calibration['id']}"
    assert client.get(url).status_code == 404
    assert apply(other, calibration).status_code == 404
    assert "map_court" not in gpu.functions


def test_a_solution_never_reaches_the_browser(client, gpu, game, ready, apply, finish):
    vid = game("done")
    calibration = ready(vid)
    apply(vid, calibration, save_as="Gym")
    _report(finish(gpu.requests[-1]))
    for path in (f"/videos/{vid}/court", f"/videos/{vid}/court/calibrations/{calibration['id']}",
                 "/courts", f"/videos/{vid}/results"):  # fmt: skip
        answer = client.get(path).text
        assert "camera" not in answer
        assert "solution" not in answer


# --- Deleting the game ---


def test_deleting_a_game_deletes_what_its_court_left(
    client, s3, gpu, game, ready, apply, finish, check
):
    vid, other = game("done"), game("done")
    kept = {key for key in s3.objects if other in key}
    gpu.stages = {f"/{vid}", f"/{other}"}
    calibration = ready(vid)
    apply(vid, calibration)
    _report(finish(gpu.requests[-1]))
    apply(vid, calibration)
    finish(gpu.requests[-1])  # has uploaded its files, but not reported
    mapping_call = f"fc-{len(gpu.requests)}"
    _, check_call = check(vid)

    assert client.delete(f"/videos/{vid}").status_code == 204
    assert set(s3.objects) == kept
    assert gpu.cancelled == [mapping_call, check_call]
    assert gpu.stages == {f"/{other}"}
    with SessionLocal() as db:
        assert db.scalars(select(Calibration)).all() == []


def test_the_film_is_gone_before_the_folder(client, s3, gpu, game, monkeypatch):
    """A job that is still running sees by the film that it has to delete the folder itself."""
    vid = game("done")
    film = f"videos/{vid}/raw.mp4"
    assert film in s3.objects
    seen = []
    monkeypatch.setattr(gpu, "_remove_file", lambda path, recursive: seen.append(film in s3.objects))
    assert client.delete(f"/videos/{vid}").status_code == 204
    assert seen == [False]


def test_trouble_with_the_volume_is_only_logged(client, gpu, game, caplog):
    assert client.delete(f"/videos/{game('done')}").status_code == 204  # there was no folder
    assert not caplog.records
    gpu.volume_error = modal.exception.ConnectionError("Could not connect")
    vid = game("done")
    assert client.delete(f"/videos/{vid}").status_code == 204
    assert f"Couldn't delete the saved stages of video {vid}" in caplog.text


@pytest.mark.parametrize("first", ["apply", "delete"])
def test_applying_while_the_game_is_deleted(client, s3, gpu, game, ready, apply, monkeypatch, first):
    vid = game("done")
    calibration = ready(vid)
    name = "object_exists" if first == "apply" else "delete_objects"
    gate = Gate(getattr(s3, name))
    monkeypatch.setattr(storage, name, gate)
    steps = {
        "apply": lambda: apply(vid, calibration),
        "delete": lambda: client.delete(f"/videos/{vid}"),
    }
    with ThreadPoolExecutor() as pool:
        answers = {first: pool.submit(steps.pop(first))}
        assert gate.reached.wait(10)
        [(then, step)] = steps.items()
        answers[then] = pool.submit(step)
        wait_until_blocked()
        gate.opened.set()
        codes = {name: answer.result(10).status_code for name, answer in answers.items()}
    assert codes == {"apply": 200 if first == "apply" else 404, "delete": 204}
    # Either it never started, or it was stopped: by the delete, or by the launcher that found
    # the game gone.
    assert gpu.cancelled == (["fc-3"] if first == "apply" else [])
    assert s3.objects == {}
    with SessionLocal() as db:
        assert db.scalars(select(Job)).all() == []


def test_the_give_up_time_covers_the_checks_own_limit():
    waiting_s = 3 * 60  # for a free machine and the container's start
    assert courts.GIVE_UP_AFTER.total_seconds() >= gpu_job.CHECK_TIMEOUT_S + waiting_s
