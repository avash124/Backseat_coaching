import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from tracking import registry
from tracking.datasets.common import file_sha256, read_manifest
from tracking.datasets.splits import load_quarantine

PLAYERS_V1_DATASET = registry.BACKEND_ROOT.parent / "datasets" / "ebard" / "players_v1"


def record(name="cand-1", sha="a" * 64, **overrides) -> registry.WeightsRecord:
    fields = {"name": name, "sha256": sha, "path": f"tracking/weights/{name}.pt",
              "imgsz": 1280, "classes": ("player", "referee")}
    return registry.WeightsRecord(**{**fields, **overrides})


def write_report(path: Path, candidate: str, current: str, **changes) -> Path:
    """What `evaluate detect --baseline` writes, as far as promotion reads it."""
    from tracking.evaluate import load_evalset, load_evalset_images

    base = path.parent
    evalset = load_evalset("g001-b", base / "tracking/evalsets", base)
    _, hashes = load_evalset_images(evalset)
    path.write_text(json.dumps({
        "kind": "detection", "diagnostic": False, "diagnostic_reasons": [],
        "evalset": {"name": "g001-b", "groups": ["g001-b"], **hashes},
        "model": {"weights_sha256": candidate, "imgsz": 1280},
        "baseline": {"comparable": True, "reasons": [], "weights_sha256": current},
        **changes}), encoding="utf-8")
    return path


@pytest.fixture
def workspace(tmp_path):
    """A backend-like base dir with a weights file, an eval report and a registry."""
    import numpy as np
    from PIL import Image

    from tracking.footage import load_footage
    from tracking.labeling import write_corrected_labels

    group = load_footage().groups["g001-b"]
    sets = tmp_path / "tracking/evalsets"
    sets.mkdir(parents=True)
    (sets / "g001-b.yaml").write_text(
        "name: g001-b\ngroups: [g001-b]\nlabels_status: corrected\n"
        "images: images\nlabels: corrected/labels\n", encoding="utf-8")
    stem = f"g001-b_{group.frames[0]:07d}"
    (tmp_path / "images").mkdir()
    Image.new("RGB", (10, 10)).save(tmp_path / "images" / f"{stem}.jpg")
    (tmp_path / "batch.json").write_text(json.dumps({
        "video": {"sha256": group.video_sha256}, "group_id": group.id,
        "frames": [{"image": f"{stem}.jpg", "timestamp_s": group.start_s,
                    "frame_index": group.frames[0]}]}), encoding="utf-8")
    write_corrected_labels(tmp_path / "corrected", {stem: np.array([[0, .5, .5, .2, .4]])},
                           kind="review", names=["player", "referee"], group_id=group.id,
                           source={"video_sha256": group.video_sha256})
    weights = tmp_path / "tracking" / "weights"
    weights.mkdir(parents=True)
    old = weights / "old.pt"
    old.write_bytes(b"old weights")
    new = weights / "new.pt"
    new.write_bytes(b"new weights")
    report = write_report(tmp_path / "report.json", file_sha256(new), file_sha256(old))
    path = tmp_path / "weights_registry.json"
    registry.save_registry(registry.Registry(models=(
        record("old", file_sha256(old), status="promoted"),
        record("new", file_sha256(new), label_quality="corrected"),
    )), path)
    return tmp_path, path, report


def _add_candidate(base, path, name, **overrides):
    weights = base / "tracking" / "weights" / f"{name}.pt"
    weights.write_bytes(name.encode())
    registry.add_candidate(record(name, file_sha256(weights), **overrides), path=path)
    write_report(base / "report.json", file_sha256(weights),
                 file_sha256(base / "tracking" / "weights" / "old.pt"))


@pytest.mark.parametrize("quality", [None, "pseudo-label", "prelabel", "unknown"])
def test_promote_refuses_weights_trained_on_uncorrected_labels(workspace, quality):
    base, path, report = workspace
    _add_candidate(base, path, "pseudo", label_quality=quality)
    before = path.read_bytes()
    with pytest.raises(registry.LabelQualityError, match="human-corrected"):
        registry.promote("pseudo", eval_report=report, promoted_by="me", path=path, base=base)
    assert path.read_bytes() == before


def test_promote_reads_label_quality_from_the_dataset_manifest(workspace):
    base, path, report = workspace
    manifest = base / "dataset_manifest.json"
    manifest.write_text(json.dumps({"kind": "own-games", "label_quality": {
        "groups": {"g002-a": "pseudo-label"}, "overall": "pseudo-label"}}), encoding="utf-8")
    # The registry field claims corrected, the manifest disagrees: refused.
    _add_candidate(base, path, "liar", label_quality="corrected",
                   dataset_manifest="dataset_manifest.json")
    with pytest.raises(registry.LabelQualityError, match="dataset manifest says"):
        registry.promote("liar", eval_report=report, promoted_by="me", path=path, base=base)
    # Worse than its dataset is no contradiction: it comes from the start weights.
    manifest.write_text(json.dumps({"kind": "own-games", "label_quality": {
        "overall": "corrected"}}), encoding="utf-8")
    _add_candidate(base, path, "heir", label_quality="pseudo-label",
                   dataset_manifest="dataset_manifest.json")
    with pytest.raises(registry.LabelQualityError, match="trained on pseudo-label"):
        registry.promote("heir", eval_report=report, promoted_by="me", path=path, base=base)
    # An own-footage manifest from before label_quality was recorded proves nothing.
    manifest.write_text(json.dumps({"kind": "own-footage"}), encoding="utf-8")
    _add_candidate(base, path, "legacy", dataset_manifest="dataset_manifest.json")
    with pytest.raises(registry.LabelQualityError, match="unknown"):
        registry.promote("legacy", eval_report=report, promoted_by="me", path=path, base=base)
    manifest.write_text(json.dumps({"kind": "own-games", "label_quality": {
        "groups": {"g002-a": "corrected"}, "overall": "corrected"}}), encoding="utf-8")
    updated = registry.promote("legacy", eval_report=report, promoted_by="me", path=path,
                               base=base)
    assert updated.get("legacy").status == "promoted"


@pytest.mark.parametrize("changes,match", [
    ({"diagnostic": True, "diagnostic_reasons": ["labels are prelabel"]},
     "diagnostic.*labels are prelabel"),
    ({"diagnostic": None}, "diagnostic"),
    ({"kind": "tracking"}, "tracking report"),
    ({"model": {"weights_sha256": "b" * 64}}, "other weights .bbbbbbbbbbbb"),
    ({"model": {}}, "other weights"),
    ({"model": {"imgsz": 1920}}, "image size 1920, not 1280"),
    ({"baseline": None}, "no comparison with old"),
    ({"baseline": {"comparable": True, "weights_sha256": "b" * 64}}, "no comparison with old"),
    ({"baseline": {"comparable": False, "reasons": ["labels differ"]}}, "labels differ"),
    ({"evalset": {"groups": ["g001-a", "g001-b"]}}, "isn't held out: .'g001-a'. not in"),
    ({"evalset": {"groups": []}}, "isn't held out"),
])
def test_promote_refuses_reports_that_prove_nothing(workspace, changes, match):
    base, path, report = workspace
    weights = base / "tracking" / "weights"
    old, new = file_sha256(weights / "old.pt"), file_sha256(weights / "new.pt")
    if (changes.get("baseline") or {}).get("reasons"):
        changes["baseline"]["weights_sha256"] = old
    if (changes.get("model") or {}).get("imgsz"):
        changes["model"]["weights_sha256"] = new
    write_report(report, new, old, **changes)
    before = path.read_bytes()
    with pytest.raises(registry.EvalReportError, match=match) as error:
        registry.promote("new", eval_report=report, promoted_by="me", path=path, base=base)
    assert path.read_bytes() == before
    # It says what to run: the promoted model first, then the candidate against it.
    assert "--weights tracking/weights/old.pt --out current.json" in str(error.value)
    assert "--weights tracking/weights/new.pt --out candidate.json --baseline current.json" in (
        str(error.value))


def test_promote_refuses_a_set_the_candidate_was_trained_on(workspace):
    base, path, report = workspace
    held_out = min(load_quarantine())
    (base / "dataset_manifest.json").write_text(json.dumps({
        "kind": "own-games", "label_quality": {"overall": "corrected"},
        "groups": {"train": ["g001-a"], "val": [held_out]}}), encoding="utf-8")
    _add_candidate(base, path, "early", dataset_manifest="dataset_manifest.json")
    written = json.loads(report.read_text(encoding="utf-8"))
    report.write_text(json.dumps({**written, "evalset": {"groups": [held_out]}}), "utf-8")
    with pytest.raises(registry.EvalReportError, match="was trained on"):
        registry.promote("early", eval_report=report, promoted_by="me", path=path, base=base)


def test_first_model_of_a_role_needs_no_comparison(workspace):
    base, path, report = workspace
    _add_candidate(base, path, "first", role="other-detector", label_quality="public")
    written = json.loads(report.read_text(encoding="utf-8"))
    report.write_text(json.dumps({**written, "baseline": None}), encoding="utf-8")
    updated = registry.promote("first", eval_report=report, promoted_by="me", path=path,
                               base=base)
    assert updated.promoted("other-detector").name == "first"


def test_registry_never_names_the_user(tmp_path, monkeypatch):
    monkeypatch.setattr(registry.Path, "home", classmethod(lambda cls: tmp_path / "somebody"))
    inside = tmp_path / "somebody" / "nextup-data" / "runs" / "r1"
    assert registry._relative(inside, tmp_path / "backend") == "~/nextup-data/runs/r1"


def test_local_path_expands_a_home_relative_record(tmp_path):
    stored = record(path="~/nextup-data/runs/r1/best.pt")
    assert registry.local_path(stored, tmp_path) == Path.home() / "nextup-data/runs/r1/best.pt"


@pytest.mark.parametrize("part", ["labels", "image", "record"])
def test_promotion_rechecks_the_evidence_at_decision_time(workspace, part):
    base, path, report = workspace
    original = path.read_bytes()
    if part == "labels":
        next((base / "corrected/labels").glob("*.txt")).write_text("", encoding="utf-8")
    elif part == "image":
        from PIL import Image

        Image.new("RGB", (10, 10), "white").save(next((base / "images").glob("*.jpg")))
    else:
        (base / "corrected/import.json").unlink()
    with pytest.raises(registry.EvalReportError, match="changed|import.json"):
        registry.promote("new", eval_report=report, promoted_by="me", path=path, base=base)
    assert path.read_bytes() == original


@pytest.mark.parametrize("dataset,start", [
    ("pseudo-label", "public"), ("corrected", "pseudo-label")])
def test_record_from_local_run_keeps_the_worse_label_quality(tmp_path, dataset, start):
    from tracking import training

    run = tmp_path / "runs" / "ft"
    (run / "weights").mkdir(parents=True)
    best = run / "weights" / "best.pt"
    best.write_bytes(b"best")
    (run / "weights" / "last.pt").write_bytes(b"last")
    (run / "dataset_manifest.json").write_text(json.dumps({
        "kind": "own-games", "label_quality": {"overall": dataset}}), encoding="utf-8")
    (run / training.RESOLVED_CONFIG_NAME).write_text(json.dumps({
        "started_at": "2026-11-13T00:00:00+00:00", "start_weights": {
            "model": str(tmp_path / "tracking" / "weights" / "players-v1.pt"),
            "label_quality": start},
        "versions": {"ultralytics": "8.4.155", "gpu": "RTX 4060"}}), encoding="utf-8")
    result = training.RunResult(
        run_id="ft", phase="finetune", run_dir=run, best_weights=best,
        last_weights=run / "weights" / "last.pt", best_sha256=file_sha256(best),
        last_sha256=file_sha256(run / "weights" / "last.pt"), classes=["player", "referee"],
        imgsz=1280, dataset_sha256="c" * 64, epochs_completed=3, metrics={},
        per_class_map50_95={}, metrics_source="test", resolved_config_path=run / "r.json")
    (run / training.RESULT_NAME).write_text(result.model_dump_json(), encoding="utf-8")
    added = registry.record_from_run(run, name="ft-pseudo", base=tmp_path)
    assert added.path == "tracking/weights/ft-pseudo/best.pt"
    assert (tmp_path / added.path).read_bytes() == b"best"
    assert added.label_quality == "pseudo-label" and added.status == "candidate"
    assert added.dataset_manifest == "tracking/weights/ft-pseudo/dataset_manifest.json"
    # Relative: the registry is committed, so it must not publish local folder names.
    assert added.training_run_id == "local:runs/ft"
    assert added.base_model == "tracking/weights/players-v1.pt"
    with pytest.raises(registry.LabelQualityError):
        registry.check_label_quality(added, base=tmp_path)
    with pytest.raises(FileExistsError):
        registry.record_from_run(run, name="ft-pseudo", base=tmp_path)


def test_seeded_registry_is_valid_and_promotes_players_v1():
    loaded = registry.load_registry()
    promoted = loaded.promoted("player-detector")
    assert promoted.name == "players-v1"
    assert promoted.sha256.startswith("8ea31d1e")
    assert promoted.imgsz == 1280 and promoted.classes == ("player", "referee")
    assert promoted.dataset_sha256 == (
        "9484779986800943513c4e143d37fe686260641cb6fc637efa20f6919ecae32a")
    raw = registry.REGISTRY_PATH.read_bytes()
    assert b"\r\n" not in raw and raw.endswith(b"}\n")


def test_config_default_weights_is_the_promoted_record():
    from tracking.config import DEFAULT_WEIGHTS

    promoted = registry.load_registry().promoted("player-detector")
    assert Path(DEFAULT_WEIGHTS).resolve() == registry.local_path(promoted)


def test_seeded_hashes_match_local_files_when_present():
    promoted = registry.load_registry().promoted("player-detector")
    weights = registry.local_path(promoted)
    if not weights.is_file():
        pytest.skip("players-v1.pt is not on this machine (weights are gitignored)")
    assert registry.verify_record(promoted) == weights
    if PLAYERS_V1_DATASET.is_dir():
        assert read_manifest(PLAYERS_V1_DATASET)["dataset_sha256"] == promoted.dataset_sha256


def test_round_trip_and_invariants(tmp_path):
    path = tmp_path / "r.json"
    original = registry.Registry(models=(record("a"), record("b", status="promoted")))
    registry.save_registry(original, path)
    assert registry.load_registry(path) == original
    with pytest.raises(ValidationError, match="Duplicate"):
        registry.Registry(models=(record("a"), record("a")))
    with pytest.raises(ValidationError, match="More than one promoted"):
        registry.Registry(models=(record("a", status="promoted"), record("b", status="promoted")))
    with pytest.raises(ValidationError, match="path, volume_key or s3_key"):
        record("x", path=None)
    with pytest.raises(ValidationError):
        record("x", sha="not-a-sha")
    with pytest.raises(KeyError):
        original.get("missing")


def test_promote_is_gated_and_retires_previous(workspace):
    base, path, report = workspace
    with pytest.raises(FileNotFoundError, match="Eval report"):
        registry.promote("new", eval_report=base / "nope.json", promoted_by="me",
                         path=path, base=base)
    with pytest.raises(ValueError, match="promoted_by"):
        registry.promote("new", eval_report=report, promoted_by=" ", path=path, base=base)
    (base / "tracking" / "weights" / "new.pt").write_bytes(b"tampered")
    with pytest.raises(registry.WeightsIntegrityError):
        registry.promote("new", eval_report=report, promoted_by="me", path=path, base=base)
    (base / "tracking" / "weights" / "new.pt").write_bytes(b"new weights")
    updated = registry.promote("new", eval_report=report, promoted_by="me", path=path,
                               base=base, now="2026-11-11T00:00:00+00:00")
    assert updated.get("new").status == "promoted"
    assert updated.get("new").eval_report == "report.json"
    assert updated.get("old").status == "retired"
    assert registry.load_registry(path) == updated
    with pytest.raises(ValueError, match="only candidates"):
        registry.promote("old", eval_report=report, promoted_by="me", path=path, base=base)


def test_promote_cli_requires_confirmation(workspace, capsys):
    _, path, report = workspace
    before = path.read_bytes()
    code = registry.main(["--registry", str(path), "promote", "new", "--eval-report",
                          str(report), "--confirm", "nwe", "--by", "me"])
    assert code == 2 and path.read_bytes() == before
    assert "--confirm" in capsys.readouterr().err


def test_promote_cli_shows_the_comparison_before_anybody_confirms(workspace, capsys):
    _, path, report = workspace
    before = path.read_bytes()
    content = json.loads(report.read_text(encoding="utf-8"))
    content["baseline"]["deltas"] = {
        "player_recall": {"baseline": 0.95, "current": 0.1, "delta": -0.85},
        "threshold_from": {"baseline": "a", "current": "b", "delta": None}}
    report.write_text(json.dumps(content), encoding="utf-8")
    code = registry.main(["--registry", str(path), "promote", "new", "--eval-report",
                          str(report), "--by", "me"])
    assert code == 2 and path.read_bytes() == before
    shown = capsys.readouterr()
    assert "player_recall" in shown.out and "0.950 -> 0.100  (-0.850)" in shown.out
    assert "--confirm new" in shown.err

    del content["baseline"]
    report.write_text(json.dumps(content), encoding="utf-8")
    assert registry.main(["--registry", str(path), "promote", "new", "--eval-report", str(report),
                          "--by", "me"]) == 2
    assert "no comparison" in capsys.readouterr().out


def test_add_candidate_from_weights_manifest(tmp_path):
    path = tmp_path / "r.json"
    registry.save_registry(registry.Registry(), path)
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"trained")
    manifest = {
        "name": "players-ft-own-v1", "run_id": "players-ft-own-v1", "imgsz": 1280,
        "classes": ["player", "referee"], "dataset": {"sha256": "b" * 64},
        "weights": {"best": {"sha256": file_sha256(weights),
                             "volume_key": "nextup-checkpoints:/players-ft-own-v1/weights/best.pt"}},
        "start_weights": {"model": "yolo26s.pt"}, "versions": {"ultralytics": "8.4.155"},
        "created_at": "2026-11-11T00:00:00+00:00", "status": "candidate",
    }
    manifest_path = tmp_path / "weights_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    code = registry.main(["--registry", str(path), "add-candidate", "--manifest",
                          str(manifest_path), "--path", str(weights)])
    assert code == 0
    added = registry.load_registry(path).get("players-ft-own-v1")
    assert added.status == "candidate" and added.dataset_sha256 == "b" * 64
    assert added.volume_key.endswith("/weights/best.pt") and added.base_model == "yolo26s.pt"
    with pytest.raises(ValueError, match="already registered"):
        registry.add_candidate(added, path=path)
    weights.write_bytes(b"other")
    with pytest.raises(registry.WeightsIntegrityError):
        registry.record_from_manifest(manifest, weights_path=weights)
