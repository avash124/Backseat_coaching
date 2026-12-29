"""Weights registry: which detector checkpoints exist, what produced them, which one ships.

`weights_registry.json` (tracked in git) holds one record per model: where the file is
(local path relative to backend/, volume key, or S3 key), its sha256, the imgsz it was
trained at, its classes, the dataset hash behind it, the training run id, the eval
report that justified it, and a status:

    candidate  produced by a training run; never used by the pipeline
    promoted   the one model per role the pipeline should use
    retired    previously promoted

Training jobs only ever add candidates. `promote` is a deliberate human CLI step (PLAN.md
M4) that requires typing the model name back and an eval report which compares the candidate
with the promoted model on held-out film (`check_eval_report`). Whether the numbers are good
enough is for that person to judge: without --confirm it only prints them.

    python -m tracking.registry list
    python -m tracking.registry verify
    python -m tracking.registry add-candidate --manifest tracking/weights/<run>/weights_manifest.json \
        --path tracking/weights/<run>/best.pt
    python -m tracking.registry promote <name> --eval-report <report.json> --confirm <name> --by "<you>"

After promoting, point `tracking/config.py` at the new weights and bump DETECT_VERSION
(the pipeline's cache keys depend on it).
"""

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tracking.datasets.common import (
    MANIFEST_NAME,
    PROMOTABLE_LABEL_QUALITIES,
    file_sha256,
    label_quality,
    run_label_quality,
    training_groups,
    worst_label_quality,
)
from tracking.datasets.splits import QUARANTINE_PATH, load_quarantine

BACKEND_ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = Path(__file__).resolve().parent / "weights_registry.json"
SHA256 = r"^[0-9a-f]{64}$"
Status = Literal["candidate", "promoted", "retired"]


class WeightsIntegrityError(ValueError):
    """A weights file is missing or does not match its recorded sha256."""


class LabelQualityError(ValueError):
    """Weights trained on uncorrected (or unproven) labels cannot be promoted."""


class EvalReportError(ValueError):
    """The eval report is no valid comparison with the promoted weights on held-out film."""


class WeightsRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")
    role: str = Field(default="player-detector", pattern=r"^[a-z0-9-]+$")
    status: Status = "candidate"
    sha256: str = Field(pattern=SHA256)
    path: str | None = None  # POSIX, relative to backend/
    volume_key: str | None = None  # "<volume>:/<path>"
    s3_key: str | None = None
    imgsz: int = Field(ge=32)
    classes: tuple[str, ...]
    base_model: str | None = None
    dataset_sha256: str | None = Field(default=None, pattern=SHA256)
    dataset_manifest: str | None = None
    training_groups: tuple[str, ...] = ()
    training_run_id: str | None = None
    weights_manifest: str | None = None
    eval_report: str | None = None
    ultralytics_version: str | None = None
    # Worst label quality behind the weights (datasets.common.LABEL_QUALITIES). promote()
    # refuses anything but human labels, re-reading the dataset manifest when it can.
    label_quality: str | None = None
    created_at: str | None = None
    promoted_at: str | None = None
    promoted_by: str | None = None
    notes: str | None = None

    @model_validator(mode="after")
    def _has_location(self):
        if not (self.path or self.volume_key or self.s3_key):
            raise ValueError(f"{self.name}: record needs a path, volume_key or s3_key")
        return self


class Registry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    schema_version: Literal[1] = 1
    models: tuple[WeightsRecord, ...] = ()

    @model_validator(mode="after")
    def _invariants(self):
        names = [record.name for record in self.models]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"Duplicate model names: {duplicates}")
        roles = [record.role for record in self.models if record.status == "promoted"]
        doubled = sorted({role for role in roles if roles.count(role) > 1})
        if doubled:
            raise ValueError(f"More than one promoted model for roles: {doubled}")
        return self

    def get(self, name: str) -> WeightsRecord:
        for record in self.models:
            if record.name == name:
                return record
        raise KeyError(f"No model named {name!r} in the registry")

    def promoted(self, role: str = "player-detector") -> WeightsRecord | None:
        return next((r for r in self.models if r.role == role and r.status == "promoted"), None)

    def replace(self, *records: WeightsRecord) -> "Registry":
        updated = {record.name: record for record in records}
        models = [updated.pop(record.name, record) for record in self.models]
        return Registry(models=(*models, *updated.values()))


def load_registry(path: Path = REGISTRY_PATH) -> Registry:
    return Registry.model_validate_json(Path(path).read_text(encoding="utf-8"))


def save_registry(registry: Registry, path: Path = REGISTRY_PATH) -> None:
    path = Path(path)
    temporary = path.with_name(f".{path.name}.partial")
    temporary.write_text(registry.model_dump_json(indent=2) + "\n", encoding="utf-8",
                         newline="\n")
    temporary.replace(path)


def local_path(record: WeightsRecord, base: Path = BACKEND_ROOT) -> Path | None:
    return (Path(base) / Path(record.path).expanduser()).resolve() if record.path else None


def verify_record(record: WeightsRecord, base: Path = BACKEND_ROOT) -> Path:
    """Return the local weights path after checking its sha256."""
    path = local_path(record, base)
    if path is None:
        raise WeightsIntegrityError(f"{record.name} has no local path (download it first)")
    if not path.is_file():
        raise WeightsIntegrityError(f"{record.name}: {path} does not exist")
    actual = file_sha256(path)
    if actual != record.sha256:
        raise WeightsIntegrityError(f"{record.name}: {path} is {actual}, expected {record.sha256}")
    return path


def promoted_weights(role: str = "player-detector", *, path: Path = REGISTRY_PATH,
                     base: Path = BACKEND_ROOT, verify: bool = True) -> Path:
    """Local path of the promoted model for `role` (sha256-verified by default)."""
    record = load_registry(path).promoted(role)
    if record is None:
        raise KeyError(f"No promoted model for role {role!r}")
    return verify_record(record, base) if verify else local_path(record, base)


def _relative(path: Path, base: Path) -> str:
    """Relative to backend/ or to `~`: the registry is public, a full path names the user."""
    path = Path(path).resolve()
    for root, prefix in ((Path(base).resolve(), ""), (Path.home().resolve(), "~/")):
        if path.is_relative_to(root):
            return prefix + path.relative_to(root).as_posix()
    return path.as_posix()


def record_from_manifest(manifest: dict, *, weights_path: Path | None = None,
                         manifest_path: Path | None = None, name: str | None = None,
                         role: str = "player-detector",
                         base: Path = BACKEND_ROOT) -> WeightsRecord:
    """A candidate record from a remote/train.py weights_manifest.json."""
    best = manifest["weights"]["best"]
    if weights_path is not None and file_sha256(weights_path) != best["sha256"]:
        raise WeightsIntegrityError(f"{weights_path} is not the best.pt in the manifest")
    start = manifest.get("start_weights") or {}
    return WeightsRecord(
        name=name or manifest["name"],
        role=role,
        status="candidate",
        sha256=best["sha256"],
        path=_relative(weights_path, base) if weights_path else None,
        volume_key=best.get("volume_key"),
        imgsz=manifest["imgsz"],
        classes=tuple(manifest["classes"]),
        base_model=start.get("model"),
        dataset_sha256=manifest["dataset"]["sha256"],
        training_groups=tuple(manifest["dataset"].get("training_groups", ())),
        training_run_id=manifest.get("run_id"),
        weights_manifest=_relative(manifest_path, base) if manifest_path else None,
        ultralytics_version=(manifest.get("versions") or {}).get("ultralytics"),
        label_quality=run_label_quality(manifest["dataset"].get("label_quality"), start),
        created_at=manifest.get("created_at"),
    )


def record_from_run(run_dir: Path, *, name: str, role: str = "player-detector",
                    base: Path = BACKEND_ROOT, weights_root: Path | None = None) -> WeightsRecord:
    """A candidate record from a LOCAL tracking.training run (no Modal, no volume).

    Copies best.pt, run_result.json, resolved_config.json and the dataset manifest into
    `tracking/weights/<name>/` so the record survives cleaning tracking/runs/ (scratch).
    """
    import shutil

    from tracking.training import RESOLVED_CONFIG_NAME, RESULT_NAME, load_run_result

    run_dir = Path(run_dir).resolve()
    result = load_run_result(run_dir)
    resolved = json.loads((run_dir / RESOLVED_CONFIG_NAME).read_text(encoding="utf-8"))
    target = Path(weights_root or Path(base) / "tracking" / "weights") / name
    if target.exists():
        raise FileExistsError(f"{target} exists; choose another name")
    if file_sha256(result.best_weights) != result.best_sha256:
        raise WeightsIntegrityError(f"{result.best_weights} changed after the run finished")
    target.mkdir(parents=True)
    best = target / "best.pt"
    shutil.copy2(result.best_weights, best)
    for filename in (RESULT_NAME, RESOLVED_CONFIG_NAME, MANIFEST_NAME):
        shutil.copy2(run_dir / filename, target / filename)
    dataset_manifest = json.loads((target / MANIFEST_NAME).read_text(encoding="utf-8"))
    base_model = (resolved.get("start_weights") or {}).get("model")
    if base_model and Path(base_model).is_absolute():
        base_model = _relative(base_model, base)
    return WeightsRecord(
        name=name,
        role=role,
        status="candidate",
        sha256=result.best_sha256,
        path=_relative(best, base),
        imgsz=result.imgsz,
        classes=tuple(result.classes),
        base_model=base_model,
        dataset_sha256=result.dataset_sha256,
        dataset_manifest=_relative(target / MANIFEST_NAME, base),
        training_groups=tuple(resolved.get("dataset", {}).get("training_groups", ())),
        training_run_id=f"local:{_relative(run_dir, base)}",
        ultralytics_version=(resolved.get("versions") or {}).get("ultralytics"),
        label_quality=run_label_quality(label_quality(dataset_manifest),
                                        resolved.get("start_weights")),
        created_at=resolved.get("started_at"),
        notes=f"Local GPU run ({(resolved.get('versions') or {}).get('gpu')}).",
    )


def _dataset_manifest(record: WeightsRecord, base: Path) -> dict | None:
    if not record.dataset_manifest:
        return None
    path = Path(base) / Path(record.dataset_manifest).expanduser()
    if not path.is_file():
        raise EvalReportError(f"Missing dataset manifest for {record.name}: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def check_label_quality(record: WeightsRecord, base: Path = BACKEND_ROOT) -> str:
    """Raise LabelQualityError unless the weights were trained on human labels only.

    The record may be worse than the dataset manifest it points at, because the start weights
    count too, but never better. Without a manifest (it may be on a Modal volume) the record
    decides, and without a quality in the record the manifest.
    """
    quality = record.label_quality
    manifest = _dataset_manifest(record, base)
    if manifest is not None:
        recorded = label_quality(manifest)
        quality = quality or recorded
        if quality != worst_label_quality([quality, recorded]):
            raise LabelQualityError(f"{record.name}: registry says label_quality "
                                    f"{quality!r}, its dataset manifest says {recorded!r}")
    if quality not in PROMOTABLE_LABEL_QUALITIES:
        raise LabelQualityError(
            f"{record.name} was trained on {quality or 'unrecorded'} labels; only weights "
            f"trained on human-corrected labels ({sorted(PROMOTABLE_LABEL_QUALITIES)}) can be "
            f"promoted. Correct the labels, rebuild the dataset and retrain."
        )
    return quality


def add_candidate(record: WeightsRecord, *, path: Path = REGISTRY_PATH) -> Registry:
    registry = load_registry(path)
    if any(existing.name == record.name for existing in registry.models):
        raise ValueError(f"{record.name} is already registered")
    registry = registry.replace(record.model_copy(update={"status": "candidate",
                                                          "promoted_at": None,
                                                          "promoted_by": None}))
    save_registry(registry, path)
    return registry


def check_eval_report(report: dict, record: WeightsRecord, current: WeightsRecord | None, *,
                      quarantine_path: Path = QUARANTINE_PATH, base: Path = BACKEND_ROOT) -> None:
    """Raise EvalReportError unless `report` compares `record` with the promoted model `current`
    on film that is held out: in the quarantine list, and not in the candidate's training data."""
    problems = []
    if report.get("kind") != "detection":
        problems.append(f"it is a {report.get('kind') or 'nameless'} report, not a detection one")
    if report.get("diagnostic") is not False or report.get("diagnostic_reasons"):
        reasons = "; ".join(report.get("diagnostic_reasons") or ["it doesn't say otherwise"])
        problems.append(f"it is diagnostic, not a measurement ({reasons})")
    model = report.get("model") or {}
    scored = model.get("weights_sha256")
    if scored != record.sha256:
        problems.append(f"it scored other weights ({str(scored)[:12]}, not {record.sha256[:12]})")
    elif model.get("imgsz") != record.imgsz:
        problems.append(f"it scored {record.name} at image size {model.get('imgsz')}, not "
                        f"{record.imgsz}")
    scored_set = report.get("evalset") or {}
    groups = set(scored_set.get("groups") or [])
    quarantine = load_quarantine(quarantine_path)
    open_groups = sorted(groups - quarantine)
    if not groups or open_groups:
        problems.append(f"its set isn't held out: {open_groups or 'no groups'} not in "
                        f"quarantine.yaml")
    trained_on = training_groups(_dataset_manifest(record, base) or {})
    trained_on.update(record.training_groups)
    seen = sorted(groups & trained_on)
    if seen:
        problems.append(f"{record.name} was trained on {seen}, which it is scored on")
    if current is not None:
        baseline = report.get("baseline") or {}
        if baseline.get("weights_sha256") != current.sha256:
            problems.append(f"it has no comparison with {current.name}, the promoted model")
        elif baseline.get("comparable") is not True:
            reasons = "; ".join(baseline.get("reasons") or ["no reason given"])
            problems.append(f"its comparison with {current.name} isn't valid ({reasons})")
    if not problems:
        # The reviewer may have reopened a frame or replaced the labels after scoring.
        from tracking.evaluate import (
            evalset_footage_reasons,
            evalset_policy_reasons,
            load_evalset,
            load_evalset_images,
        )

        try:
            live = load_evalset(scored_set.get("name"), Path(base) / "tracking/evalsets", base)
            problems.extend(evalset_policy_reasons(live, quarantine))
            problems.extend(evalset_footage_reasons(
                live, quarantine_path.with_name("groups.yaml"), quarantine_path))
            if not problems:
                _, hashes = load_evalset_images(live)
                if set(live.groups) != groups or any(
                    scored_set.get(key) != value for key, value in hashes.items()
                ):
                    problems.append("the evaluation groups, pictures or labels changed")
        except (OSError, ValueError, KeyError, TypeError) as error:
            problems.append(f"the evaluation set cannot be verified ({error})")
    if problems:
        detect = "python -m tracking.evaluate detect --evalset SET --weights"
        steps = [f"{detect} {record.path or 'CANDIDATE'} --out candidate.json"]
        if current is not None:
            steps = [f"{detect} {current.path} --out current.json",
                     f"{steps[0]} --baseline current.json"]
        raise EvalReportError(
            f"This report can't promote {record.name}: " + "; ".join(problems)
            + ". Run on a held-out set with corrected labels, without --diagnostic:\n  "
            + "\n  ".join(steps))


def promote(name: str, *, eval_report: Path, promoted_by: str, path: Path = REGISTRY_PATH,
            base: Path = BACKEND_ROOT, quarantine_path: Path = QUARANTINE_PATH,
            now: str | None = None) -> Registry:
    """Make `name` the promoted model of its role; the previous one becomes retired."""
    if not promoted_by.strip():
        raise ValueError("promoted_by is required: promotion is a human decision")
    registry = load_registry(path)
    record = registry.get(name)
    if record.status != "candidate":
        raise ValueError(f"{name} is {record.status}; only candidates can be promoted")
    report = Path(eval_report).expanduser()
    report = report if report.is_absolute() else Path(base) / report
    if not report.is_file():
        raise FileNotFoundError(f"Eval report {report} not found; promotion needs one (M4)")
    previous = registry.promoted(record.role)
    check_eval_report(json.loads(report.read_text(encoding="utf-8")), record, previous,
                      quarantine_path=quarantine_path, base=base)
    check_label_quality(record, base)
    verify_record(record, base)
    now = now or datetime.now(UTC).isoformat(timespec="seconds")
    updates = [record.model_copy(update={
        "status": "promoted", "eval_report": _relative(report, base),
        "promoted_at": now, "promoted_by": promoted_by,
    })]
    if previous is not None:
        updates.append(previous.model_copy(update={"status": "retired"}))
    registry = registry.replace(*updates)  # re-validates: one promoted model per role
    save_registry(registry, path)
    return registry


def _print_comparison(eval_report: Path) -> None:
    report = json.loads(Path(eval_report).expanduser().read_text(encoding="utf-8"))
    deltas = (report.get("baseline") or {}).get("deltas")
    if not deltas:
        print("The report has no comparison with the promoted model. Score the candidate again "
              "with --baseline and the promoted model's report.")
        return
    print("Promoted model -> this candidate, as the report says:")
    for key, change in deltas.items():
        if change["delta"] is not None:
            print(f"  {key:32} {change['baseline']:.3f} -> {change['current']:.3f}  "
                  f"({change['delta']:+.3f})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--registry", type=Path, default=REGISTRY_PATH)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    verify = commands.add_parser("verify", help="check local files against recorded sha256")
    verify.add_argument("--name", default=None)
    add = commands.add_parser("add-candidate")
    add.add_argument("--manifest", type=Path, required=True)
    add.add_argument("--path", type=Path, required=True, help="downloaded best.pt")
    add.add_argument("--name", default=None)
    add.add_argument("--role", default="player-detector")
    local = commands.add_parser("add-local-run", help="register a local tracking.training run")
    local.add_argument("--run-dir", type=Path, required=True)
    local.add_argument("--name", required=True)
    local.add_argument("--role", default="player-detector")
    local.add_argument("--notes", default=None)
    promote_cmd = commands.add_parser("promote")
    promote_cmd.add_argument("name")
    promote_cmd.add_argument("--eval-report", type=Path, required=True)
    promote_cmd.add_argument("--confirm", help="type the model name again; without it, "
                             "the command only shows the comparison")
    promote_cmd.add_argument("--by", required=True, help="who is promoting")
    args = parser.parse_args(argv)

    if args.command == "list":
        for r in load_registry(args.registry).models:
            print(f"{r.status:9} {r.role:16} {r.name:24} imgsz={r.imgsz} {r.sha256[:12]} "
                  f"{r.path or r.volume_key or r.s3_key}")
    elif args.command == "verify":
        registry = load_registry(args.registry)
        records = [registry.get(args.name)] if args.name else list(registry.models)
        failed = 0
        for record in records:
            try:
                print(f"ok      {record.name}: {verify_record(record)}")
            except WeightsIntegrityError as error:
                failed += 1
                print(f"FAILED  {error}")
        return 1 if failed else 0
    elif args.command == "add-candidate":
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        record = record_from_manifest(manifest, weights_path=args.path,
                                      manifest_path=args.manifest, name=args.name,
                                      role=args.role)
        add_candidate(record, path=args.registry)
        print(f"Registered candidate {record.name} ({record.sha256[:12]})")
    elif args.command == "add-local-run":
        record = record_from_run(args.run_dir, name=args.name, role=args.role)
        if args.notes:
            record = record.model_copy(update={"notes": f"{record.notes} {args.notes}"})
        add_candidate(record, path=args.registry)
        promotable = record.label_quality in PROMOTABLE_LABEL_QUALITIES
        print(f"Registered candidate {record.name} ({record.sha256[:12]}) -> {record.path}; "
              f"label_quality={record.label_quality} "
              f"({'promotable after eval' if promotable else 'NEVER promotable'})")
    elif args.command == "promote":
        if args.confirm != args.name:
            _print_comparison(args.eval_report)
            print(f"Nothing changed. To promote it, add --confirm {args.name}", file=sys.stderr)
            return 2
        registry = promote(args.name, eval_report=args.eval_report, promoted_by=args.by,
                           path=args.registry)
        record = registry.get(args.name)
        print(f"Promoted {record.name} for {record.role}.")
        print(f"Next (manual): point tracking/config.py at {record.path} and bump DETECT_VERSION.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
