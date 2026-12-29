import json

import pytest

from tracking import gates
from tracking.evaluate import run_detection_eval, run_tracking_eval
from tracking.gates import detection_gates, format_table, run_gates, tracking_gates
from tracking.labeling import parse_yolo_text, write_corrected_labels
from tracking.tests.test_evaluate import (
    LABELS,
    _clip,
    _evalset,
    _registry,
    _training_set,
    _weights,
    perfect_predictor,
    pick_threshold,
    preds,
    sure_at_062,
)


def rate(count, of, low, high):
    return {"value": count / of, "interval": [low, high], "count": count, "of": of}


def chosen(recall, far, precision, pictures=20):
    return {"threshold": 0.5, "images": dict.fromkeys(range(pictures)),
            "labels_import": None, "far_cut_px": 90.0,
            "recall": recall, "recall_far": far, "precision": precision}


def statuses(results):
    return {gate["gate"]: gate["status"] for gate in results}


# --------------------------------------------------------------------------- the rules


def test_detection_targets_by_hand():
    # Exactly at the target passes: 90 of 100, 17 of 20 = 0.85, 9 of 10.
    results = detection_gates(chosen(rate(90, 100, 0.9, 0.95), rate(17, 20, 0.85, 0.9),
                                     rate(9, 10, 0.9, 0.99)))
    assert statuses(results) == {1: "pass", 2: "pass", 3: "pass"}
    assert "reaches across" not in results[0]["reason"]
    results = detection_gates(chosen(rate(89, 100, 0.8, 0.95), rate(16, 20, 0.7, 0.84),
                                     rate(89, 100, 0.8, 0.95)))
    # Without a court filter precision can only be too low, so below the target decides nothing.
    assert statuses(results) == {1: "fail", 2: "fail", 3: "not measured"}
    assert results[2]["value"] == 0.89 and "Needs court mapping (M4)" in results[2]["reason"]
    # 0.80 to 0.95 holds the target 0.90, 0.70 to 0.84 doesn't hold 0.85.
    assert "reaches across the target" in results[0]["reason"]
    assert "reaches across the target" not in results[1]["reason"]


def test_a_pass_is_decided_on_the_number_not_on_the_interval():
    result = detection_gates(chosen(rate(91, 100, 0.85, 0.95), rate(9, 10, 0.86, 0.95),
                                    rate(95, 100, 0.91, 0.97)))[0]
    assert result["status"] == "pass" and "reaches across the target" in result["reason"]


def frames_record(blind=0.82, shown=0.97, **boxes):
    """What the frames page leaves beside its labels: 200 boxes, 190 of them suggestions."""
    return {"kind": "review", "boxes": {"player": 150, "referee": 50}, "review": {
        "seconds": {"median_per_frame": 0.3}, "boxes": {"unchanged": 190} | boxes,
        "blind_comparison": {
            "blind": {"frames": 0 if blind is None else 5, "labels_the_model_had": blind},
            "with_suggestions": {"frames": 21, "labels_the_model_had": shown}}}}


def test_detection_says_how_carefully_the_labels_were_checked():
    def reasons(record):
        rates = chosen(rate(95, 100, 0.9, 1), rate(34, 34, 1, 1), rate(95, 100, 0.9, 1))
        results = detection_gates(rates | {"labels_import": record})
        assert set(statuses(results).values()) == {"pass"}  # said, but no reason to refuse
        return [gate["reason"] for gate in results]

    for reason in reasons(frames_record()):
        assert "Of the 200 labeled boxes of all classes, 95.0% are a model's suggestion" in reason
        assert "the median time per frame was 0.3 s" in reason
        assert ("On the 5 frames drawn without suggestions the model had 82.0% of the boxes, on "
                "the others 97.0%.") in reason
    assert all("No frame drawn without suggestions" in r for r in reasons(frames_record(None)))
    for record in (None, {"kind": "cvat", "boxes": {"player": 200}}, {"kind": "review"}):
        assert all("It is unknown how carefully" in reason for reason in reasons(record))


def test_nothing_to_count_is_not_measured():
    empty = {"value": None, "interval": None, "count": 0, "of": 0}
    results = detection_gates(chosen(empty, empty, empty))
    assert set(statuses(results).values()) == {"not measured"}


def tracking_report(**changes):
    """A clip that meets every target by a hair."""
    values = {"IDF1": 0.75, "HOTA": 0.60, "switches": 10, "shown": 4, "referees": 100,
              "survived": 6, "scored": 10, "not_scored": 2, "untracked": 0, "gt_boxes": 18000,
              "seconds": 60.0, "frames": 600, "lost": 0, "unknown": 0} | changes
    return {
        "labels_import": values.get("record"),
        "metrics": {"IDF1": values["IDF1"], "HOTA": values["HOTA"], "IDSW": values["switches"],
                    "idsw_per_player_minute": values["switches"] / 10, "CLR_FN": values["lost"]},
        "referees": {"boxes": values["referees"], "shown_as_player": values["shown"],
                     "not_tracked": values["untracked"], "shown_as_unknown": values["unknown"],
                     "value": values["shown"] / values["referees"] if values["referees"] else None},
        "screens": {"scored": values["scored"], "survived": values["survived"],
                    "not_tracked_before": values["not_scored"],
                    "value": values["survived"] / values["scored"] if values["scored"] else None},
        "frames": {"evaluated": values["frames"], "labeled_s": values["seconds"]},
        "counts": {"gt_boxes": values["gt_boxes"], "player_minutes": 10.0},
        "intervals": {key: [0.0, 9.0] for key in (
            "IDF1", "HOTA", "idsw_per_player_minute", "referees_shown_as_players",
            "screens_survived")},
    }


@pytest.mark.parametrize(("changes", "gate", "status"), [
    ({}, 5, "pass"),
    ({"IDF1": 0.7499}, 5, "fail"),  # both numbers have to reach their target
    ({"HOTA": 0.5999}, 5, "fail"),
    ({}, 4, "pass"),
    ({"shown": 5}, 4, "fail"),  # 5 of 100 isn't under 0.05
    ({"referees": 0, "shown": 0}, 4, "not measured"),
    ({}, 6, "pass"),
    ({"survived": 5}, 6, "fail"),  # 5 of 10: half isn't most
    ({"survived": 0, "scored": 0}, 6, "not measured"),
    ({}, 7, "pass"),  # 10 switches in 10 player-minutes
    ({"switches": 11}, 7, "fail"),
    ({"gt_boxes": 0}, 5, "not measured"),
])
def test_tracking_targets_by_hand(changes, gate, status):
    assert statuses(tracking_gates(tracking_report(**changes)))[gate] == status


@pytest.mark.parametrize(("pictures", "players", "enough"), [
    (20, 100, True), (26, 300, True), (19, 100, False), (20, 99, False),
])
def test_detection_needs_20_pictures_and_100_players(pictures, players, enough):
    for found, status in ((players, "pass"), (0, "fail")):  # for a pass and for a fail alike
        results = detection_gates(chosen(rate(found, players, 0, 1), rate(found, players, 0, 1),
                                         rate(found, players, 0, 1), pictures))
        assert statuses(results) == dict.fromkeys((1, 2), status if enough else "not measured") | {
            3: "pass" if enough and found else "not measured"}
        assert all(gate["value"] == found / players for gate in results)  # still shown
        assert enough or all("Not enough to decide: the set has" in g["reason"] for g in results)


@pytest.mark.parametrize(("limit", "below", "numbers", "reason"), [
    # 100 referee boxes in 500 frames of 50 s are 10 s.
    ({"seconds": 50.0, "frames": 500}, {"seconds": 49.9, "frames": 499}, (4, 5, 6, 7),
     "49.9 s of film"),
    # One frame lasts 0.1 s.
    ({"referees": 100}, {"referees": 99}, (4,), "labeled for 9.9 s"),
    ({"referees": 300, "untracked": 100}, {"referees": 300, "untracked": 101}, (4,),
     "more than a third"),
    ({"scored": 10}, {"scored": 9}, (6,), "9 screens could be scored"),
    ({"scored": 10, "not_scored": 10}, {"scored": 10, "not_scored": 11}, (6,),
     "only 10 of the 21"),
    ({"lost": 9000}, {"lost": 9001}, (7,), "more than half of the player boxes"),  # of 18000
])
def test_tracking_needs_enough_film(limit, below, numbers, reason):
    good = {"IDF1": 1.0, "HOTA": 1.0, "switches": 0, "shown": 0}
    bad = {"IDF1": 0.1, "HOTA": 0.1, "switches": 99, "shown": 90, "survived": 0}
    for values, status in ((good, "pass"), (bad, "fail")):  # for a pass and for a fail alike
        results = tracking_gates(tracking_report(**values, **limit))
        assert statuses(results) == dict.fromkeys((4, 5, 6, 7), status)
        for gate in tracking_gates(tracking_report(**values, **below)):
            assert gate["value"] is not None  # still shown
            assert gate["status"] == ("not measured" if gate["gate"] in numbers else status)
            assert (reason in gate["reason"]) is (gate["gate"] in numbers)


def test_the_share_of_untracked_referees_is_always_stated():
    for untracked, share in ((0, "0 of them (0.0%)"), (25, "25 of them (25.0%)"),
                             (100, "100 of them (100.0%)")):
        gate = tracking_gates(tracking_report(untracked=untracked))[0]
        assert f"No track covered {share}" in gate["reason"]


def test_referees_nobody_recognized_are_always_stated():
    for unknown, share in ((0, "0 (0.0%)"), (57, "57 (57.0%)")):
        gate = tracking_gates(tracking_report(unknown=unknown))[0]
        assert gate["status"] == "pass"  # said, but no condition
        assert f'{share} have the role "unknown"' in gate["reason"]


def test_the_share_of_untracked_players_is_always_stated():
    for lost, share in ((0, "0 of the 18000 labeled player boxes (0.0%)"),
                        (4500, "4500 of the 18000 labeled player boxes (25.0%)")):
        result = tracking_gates(tracking_report(lost=lost))[3]
        assert f"No track covered {share}" in result["reason"]


def test_identity_says_how_much_nobody_touched():
    def reason(record):
        gate = tracking_gates(tracking_report(record=record))[1]
        assert gate["status"] == "pass"  # said, but no reason to refuse
        return gate["reason"]

    boxes = {"tracker": 750, "by_hand": 200, "filled_in": 50}
    assert ("Of the 1000 labeled boxes, referees included, 75.0% are the tracker's own"
            in reason({"kind": "review", "review": {"boxes": boxes}}))
    assert "5.0% are filled in" in reason({"kind": "review", "review": {"boxes": boxes}})
    assert "It is unknown how many" in reason({"kind": "cvat"})  # CVAT doesn't count them
    # The others say it in a few words.
    for record, share in (({"review": {"boxes": boxes}}, "75.0%"),
                          ({"kind": "cvat"}, "It is unknown how many")):
        note = f"{share} of the labeled boxes are the tracker's own (see gate 5)."
        results = {gate["gate"]: gate for gate in tracking_gates(tracking_report(record=record))}
        assert all(note in results[number]["reason"] for number in (4, 6, 7))
        assert note not in results[5]["reason"]


def test_the_spread_is_not_called_a_margin_of_error():
    table = format_table({"gates": tracking_gates(tracking_report()), "notes": []})
    assert "Spread in clip" in table and "too narrow as a margin of error" in table
    assert "95%" not in table and "interval" not in table


def test_every_tracking_number_comes_with_its_reason():
    results = {gate["gate"]: gate for gate in tracking_gates(tracking_report())}
    assert results[5]["value"] == {"IDF1": 0.75, "HOTA": 0.6}
    assert "6 of 10 screens survived. 2 more can't be scored" in results[6]["reason"]
    assert all("reaches across the target" in gate["reason"] for gate in results.values())


# --------------------------------------------------------------------------- cost


def cost_file(tmp_path, **changes):
    # 1,800 s of a card at 1.20 dollars an hour are 0.60 dollars, for 90 minutes of film.
    run = {"status": "succeeded", "gpu_seconds": 1800.0, "usd_per_gpu_hour": 1.2,
           "est_cost_usd": 0.6, "video": {"duration_s": 5400.0}, "film_s": 5401.0} | changes
    path = tmp_path / "cost.json"
    path.write_text(json.dumps({key: value for key, value in run.items() if value is not None}))
    return path


def test_cost_per_hour_of_film(tmp_path):
    result = run_gates(cost=cost_file(tmp_path))["gates"][7]
    assert result["status"] == "pass" and result["value"] == pytest.approx(0.4)


@pytest.mark.parametrize(("changes", "reason"), [
    ({"status": "failed", "error": "RuntimeError"}, "didn't succeed"),
    ({"film_s": None}, "film_s"),
    ({"film_s": 7200.0}, "isn't the whole game"),  # stopped after 90 of 120 minutes
    ({"film_s": 60.0, "video": {"duration_s": 60.0}}, "clip"),
    ({"est_cost_usd": 0.06}, "as it is"),
    ({"gpu_seconds": float("nan")}, "as it is"),
    ({"gpu_seconds": None}, "KeyError"),
])
def test_a_clip_or_a_cut_off_run_is_no_full_game(tmp_path, changes, reason):
    result = run_gates(cost=cost_file(tmp_path, **changes))["gates"][7]
    assert result["status"] == "not measured" and result["value"] is None
    assert reason in result["reason"]


# --------------------------------------------------------------------------- whole reports


def test_without_reports_all_eight_say_what_is_missing(tmp_path, capsys):
    gates.main(["--out", str(tmp_path / "gates.json")])
    saved = json.loads((tmp_path / "gates.json").read_text())
    assert [gate["gate"] for gate in saved["gates"]] == list(range(1, 9))
    assert all(gate["status"] == "not measured" for gate in saved["gates"])
    missing = {k: name for name, numbers in (("--detection", (1, 2, 3)),
                                             ("--tracking", (4, 5, 6, 7)), ("--cost", (8,)))
               for k in numbers}
    assert all(missing[gate["gate"]] in gate["reason"] for gate in saved["gates"])
    printed = capsys.readouterr().out
    assert "0 pass, 0 fail, 8 not measured" in printed
    assert printed.isascii()  # a Windows console can't print everything


@pytest.fixture
def detection(tmp_path, monkeypatch):
    """A corrected held-out set, the report of a model that finds everybody, and the gates."""
    monkeypatch.setattr(gates, "MIN_PICTURES", 2)  # two pictures with one player each
    monkeypatch.setattr(gates, "MIN_PLAYER_BOXES", 2)
    evalsets = _evalset(tmp_path)
    files = {"evalsets_dir": evalsets, "base_dir": tmp_path,
             "quarantine_file": evalsets / "quarantine.yaml",
             "groups_file": evalsets / "groups.yaml"}
    report = tmp_path / "detection.json"

    def score(predictor=perfect_predictor, **kwargs):
        run_detection_eval("t001-b", _weights(tmp_path), report, predictor=predictor,
                           **files, **({"threshold": "product"} | kwargs))

    def check():
        return run_gates(detection=report, out=tmp_path / "gates.json", **files)["gates"][:3]

    score()
    return tmp_path, report, score, check


def refused(results, text):
    assert {gate["status"] for gate in results} == {"not measured"}, results
    assert all(gate["value"] is None for gate in results)
    assert text in results[0]["reason"], results[0]["reason"]


def test_detection_gates_from_a_real_report(detection):
    _, _, score, check = detection
    assert statuses(check()) == {1: "pass", 2: "pass", 3: "pass"}
    # The note comes from the record beside the labels, not from the report.
    record = detection[0] / "t001-b" / "corrected" / "import.json"
    assert "It is unknown how carefully" in check()[0]["reason"]
    record.write_text(json.dumps(json.loads(record.read_text())
                                 | {"review": frames_record(unchanged=1)["review"]}))
    assert "Of the 4 labeled boxes of all classes, 25.0% are" in check()[0]["reason"]
    # One of two pictures: recall 0.5 for all and for the far side, everything drawn is right.
    score(lambda paths: [preds([10, 10, 40, 90, 0.9, 0]), preds()])
    results = check()
    assert statuses(results) == {1: "fail", 2: "fail", 3: "pass"}
    assert results[0]["value"] == 0.5 and "1 of 2 labeled players" in results[0]["reason"]


def test_a_tiny_set_neither_passes_nor_fails(detection, monkeypatch):
    monkeypatch.undo()
    results = detection[3]()
    assert set(statuses(results).values()) == {"not measured"}
    assert [gate["value"] for gate in results] == [1.0, 1.0, 1.0]
    assert ("the set has 2 pictures, it takes 20; the set has 2 labeled player boxes, it takes "
            "100") in results[0]["reason"]


def test_gates_check_the_image_size_behind_the_products_threshold(detection):
    _, report, _, check = detection
    data = json.loads(report.read_text())
    data["model"]["imgsz"] = 640
    report.write_text(json.dumps(data))
    refused(check(), "at image size 640; the product runs at 1280")


def test_an_edited_detection_report_never_passes(detection):
    _, report, score, check = detection
    score(lambda paths: [preds([10, 10, 40, 90, 0.9, 0]), preds()])
    original = json.loads(report.read_text())

    def edited(change):
        data = json.loads(json.dumps(original))
        change(data)
        report.write_text(json.dumps(data))
        return check()

    refused(edited(lambda r: r["chosen"]["recall"].update(value=0.99)), "recall.value")
    refused(edited(lambda r: r["chosen"].update(threshold=0.3)), "threshold is 0.3")
    refused(edited(lambda r: r.update(chosen=None)), "no chosen threshold")
    refused(edited(lambda r: r["chosen"].pop("images")), "images")
    refused(edited(lambda r: r["evalset"].update(name="other")), "FileNotFoundError")
    refused(edited(lambda r: r.pop("model")), "model")
    # Written by hand, with nothing behind it.
    report.write_text(json.dumps({
        "kind": "detection", "diagnostic": False, "diagnostic_reasons": [],
        "summary": {"player.chosen.recall": 0.99}, "evalset": {"name": "t001-b"}}))
    refused(check(), "KeyError")
    report.write_text("not json")
    refused(check(), "can't be checked")


def test_a_set_that_is_not_held_out_or_corrected_any_more(detection):
    tmp_path, report, _, check = detection
    evalsets = _registry(tmp_path, ())
    refused(check(), "not in quarantine.yaml")
    _registry(tmp_path, ("t001-b",))
    corrected = tmp_path / "t001-b" / "corrected"
    label = next((corrected / "labels").glob("*.txt"))
    label.write_text("")
    refused(check(), "changed since")
    # Corrected once more and imported again: valid labels, but not the ones that were scored.
    stems = [p.stem for p in (corrected / "labels").glob("*.txt")]
    write_corrected_labels(
        corrected, {s: parse_yolo_text(LABELS.splitlines()[0]) for s in stems}, kind="review",
        names=["player", "referee"], group_id="t001-b", source={})
    refused(check(), "changed since this report")
    manifest = evalsets / "t001-b.yaml"
    manifest.write_text(manifest.read_text().replace("corrected\n", "prelabel\n"))
    refused(check(), "uncorrected")
    report.unlink()
    refused(check(), "FileNotFoundError")


def test_a_diagnostic_report_decides_nothing(detection):
    tmp_path, _, score, check = detection
    _registry(tmp_path, ())
    score(diagnostic=True)
    _registry(tmp_path, ("t001-b",))  # held out now, but the report was made before
    refused(check(), "diagnostic")


def test_gates_need_the_model_as_the_product_runs_it(detection):
    _, _, score, check = detection
    score(person_as_player=True)
    refused(check(), "--person-as-player")
    score(nms=True)
    refused(check(), "--nms")


def test_a_threshold_report_is_checked_again(detection):
    tmp_path, _, score, check = detection
    dataset, evalsets = _training_set(tmp_path)
    picked = tmp_path / "threshold.json"

    def pick_and_score():
        pick_threshold(dataset, _weights(tmp_path), picked, predictor=sure_at_062,
                       quarantine_file=evalsets / "quarantine.yaml")
        score(sure_at_062, threshold=picked)

    pick_and_score()
    results = check()
    assert statuses(results)[1] == "pass" and "at threshold 0.6" in results[0]["reason"]
    # Not the product's settings: that is said, but no reason to refuse.
    assert json.loads((tmp_path / "gates.json").read_text())["notes"] == [(
        "The detection report isn't about the product's settings: tracker.track_threshold is 0.6, "
        "in the product 0.5.")]
    # The threshold report changed after the model was scored.
    data = json.loads(picked.read_text())
    picked.write_text(json.dumps(data | {"created_utc": "later"}))
    refused(check(), "report_sha256")
    picked.write_text(json.dumps(data | {"threshold": 0.3}))
    refused(check(), "doesn't follow from its own sweep")
    pick_and_score()
    # Its training set changed, or is gone.
    next((dataset / "val" / "labels").glob("*.txt")).write_text("")
    refused(check(), "changed after it was built")
    (dataset / "dataset_manifest.json").unlink()
    refused(check(), "FileNotFoundError")


@pytest.fixture
def tracking(tmp_path, monkeypatch):
    monkeypatch.setattr(gates, "MIN_CLIP_S", 2.0)  # 20 frames at 10 fps
    gt, tracks, files = _clip(tmp_path)
    report = tmp_path / "tracking.json"

    def score(**kwargs):
        return run_tracking_eval(gt, tracks, report, **files, **kwargs)

    def check():
        return run_gates(tracking=report, **files)["gates"][3:7]

    score()
    return gt, tracks, report, score, check


def test_tracking_gates_from_a_real_report(tracking):
    results = tracking[4]()
    # Two players, perfect tracks, no referee and no screen in the clip.
    assert statuses(results) == {4: "not measured", 5: "pass", 6: "not measured", 7: "pass"}
    assert "No referee is labeled" in results[0]["reason"]


def test_a_clip_of_two_seconds_neither_passes_nor_fails(tracking, monkeypatch):
    monkeypatch.undo()
    results = tracking[4]()
    assert set(statuses(results).values()) == {"not measured"}
    assert results[1]["value"] == {"IDF1": 1.0, "HOTA": 1.0} and results[3]["value"] == 0
    assert "2.0 s of film are labeled, it takes 50" in results[1]["reason"]


def test_a_tracker_that_finds_nobody_has_no_good_switch_rate(tracking):
    _, tracks, _, score, check = tracking
    original = json.loads(tracks.read_text())

    def keep(players):
        """Only tracks of these players, of two, in every frame."""
        artifact = json.loads(json.dumps(original))
        for frame in artifact["frames"]:
            frame["tracks"] = frame["tracks"][:players]
        tracks.write_text(json.dumps(artifact))
        score()
        return check()

    results = keep(0)
    assert statuses(results)[5] == "fail" and statuses(results)[7] == "not measured"
    assert results[3]["value"] == 0 and "40 of the 40 labeled player boxes" in results[3]["reason"]
    results = keep(1)  # half of them is still enough
    assert statuses(results)[7] == "pass" and "(50.0%)" in results[3]["reason"]


def test_a_tracking_report_is_scored_again(tracking):
    gt, tracks, report, score, check = tracking
    original = json.loads(report.read_text())
    better = json.loads(json.dumps(original))
    better["metrics"]["HOTA"] = 0.99
    report.write_text(json.dumps(better))
    refused(check(), "metrics.HOTA is 0.99")
    # From before the screens counted every track.
    report.write_text(json.dumps(original | {"report_version": "1"}))
    refused(check(), "report_version is 1")
    # From before the gates existed.
    report.write_text(json.dumps({k: v for k, v in original.items() if k != "blocks"}))
    refused(check(), "blocks is missing")
    report.write_text(json.dumps({"kind": "tracking", "diagnostic": False,
                                  "diagnostic_reasons": [], "metrics": {"IDF1": 1, "HOTA": 1}}))
    refused(check(), "KeyError")
    # Scored in another way, or only where it looks good.
    score(iou_threshold=0.3)
    refused(check(), "iou_threshold")
    score(include_all_roles=True)
    refused(check(), "role_filter")
    score(frame_range=(0, 9))
    refused(check(), "not all labeled ones")
    score()
    assert statuses(check())[5] == "pass"
    # The tracker ran again.
    tracks.write_text(tracks.read_text() + "\n")
    refused(check(), "tracks_sha256")
    score()
    gt.write_text(gt.read_text() + "1,9,1,1,5,5,1,1,1\n")
    refused(check(), "changed since")


def test_a_seed_or_another_film_never_passes(tracking):
    gt, tracks, report, score, check = tracking
    original = tracks.read_text()
    tracks.write_text(original.replace("a" * 64, "b" * 64))
    score()
    refused(check(), "another video")
    # The lie "not diagnostic" doesn't help.
    data = json.loads(report.read_text())
    report.write_text(json.dumps(data | {"diagnostic": False, "diagnostic_reasons": []}))
    refused(check(), "another video")
    tracks.write_text(original)
    seed = {"gt_sha256": json.loads(gt.with_name("import.json").read_text())["gt_sha256"]}
    gt.with_name("seed.json").write_text(json.dumps(seed))
    score()
    refused(check(), "uncorrected tracker seed")


def test_reports_about_two_models_are_pointed_out(detection, tracking):
    tmp_path, detection_report, _, _ = detection
    report = run_gates(detection_report, tracking[2], evalsets_dir=tmp_path / "evalsets",
                       base_dir=tmp_path, quarantine_file=tmp_path / "evalsets/quarantine.yaml",
                       groups_file=tmp_path / "evalsets/groups.yaml")
    assert statuses(report["gates"])[1] == statuses(report["gates"])[5] == "pass"
    assert "different models" in report["notes"][0]
    assert report["notes"][1].startswith("The tracking report isn't about the product's settings")
    assert "NOTE: " in format_table(report)
