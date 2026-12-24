"""Build the own-footage detector dataset from labeling batches of several games.

`own_footage.py` splits whole groups into train/val/test, which needs several training
groups. Today there are two (g001-a, g002-a), and the honest test sets are the quarantined
eval groups scored by evaluate.py, not a split of this dataset. So this builder:

- takes a spec file (YAML) listing inputs: one labeling batch each, with its group id, a
  sampling weight, and label alternatives in priority order (the CVAT-corrected folder
  first, the pre-labeled batch last). The first alternative that exists is used, so the
  same spec rebuilds with corrected labels as soon as they are imported;
- refuses quarantined groups, and any frame whose stem names a different group;
- refuses uncorrected labels (prelabel / pseudo-label) unless `allow_pseudo_labels`.
  Datasets built that way record it in `label_quality`, and registry.promote refuses
  weights trained on them;
- holds out the LAST `val_fraction` of each group's frames (by time) as val, dropping
  train frames within `val_guard_s` of that boundary. Val only selects best.pt and drives
  early stopping; it is the same game as train, so its numbers are optimistic;
- oversamples by listing each train image `weight` times in train.txt (merge.py's
  convention), so a 50-frame game is not drowned out by a 600-frame one.

Run from backend:
    python -m tracking.datasets.own_games --spec tracking/train_requests/players_2game.yaml \
        --destination ../datasets/own/players_2game_v1 [--allow-pseudo-labels]

Spec paths resolve against backend/. Output: the common.py layout without a test split
(`train.txt` + `val/`), and a dataset_manifest.json.
"""

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from tracking.datasets import taxonomy
from tracking.datasets.common import (
    IMAGE_SUFFIXES,
    MANIFEST_NAME,
    PROMOTABLE_LABEL_QUALITIES,
    data_yaml_text,
    dataset_sha256,
    parse_frame_stem,
    remap_label_text,
    validate_group_id,
    worst_label_quality,
    write_manifest,
)
from tracking.datasets.own_footage import detect_label_quality
from tracking.datasets.splits import (
    QuarantineError,
    check_splits,
    load_quarantine,
    quarantine_record,
)

BACKEND_DIR = Path(__file__).resolve().parents[2]
TRAIN_LIST = "train.txt"
USABLE_WITH_FLAG = frozenset({"prelabel", "pseudo-label"})


class LabelQualityError(ValueError):
    """Uncorrected labels would enter a dataset without an explicit opt-in."""


class InputSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    group: str
    labels: tuple[Path, ...] = Field(min_length=1)  # alternatives, best first
    images: Path
    weight: int = Field(default=1, ge=1, le=50)
    name: str | None = None

    @field_validator("group")
    @classmethod
    def _group(cls, value: str) -> str:
        return validate_group_id(value)


class BuildSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    classes: tuple[str, ...] = taxonomy.DEFAULT_CLASSES
    license: str
    source_version: str | None = None
    val_fraction: float = Field(default=0.15, gt=0, lt=0.5)
    val_guard_s: float = Field(default=8.0, ge=0)
    inputs: tuple[InputSpec, ...] = Field(min_length=1)

    @field_validator("classes")
    @classmethod
    def _classes(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return taxonomy.select_classes(value)


def load_spec(path: Path) -> BuildSpec:
    return BuildSpec.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def _resolve(path: Path, base: Path) -> Path:
    path = Path(path)
    return (path if path.is_absolute() else Path(base) / path).resolve()


def _source_names(directory: Path, images_dir: Path) -> list[str]:
    """Class names a label folder was annotated with (import.json, else the batch)."""
    for candidate in (directory / "import.json", directory.parent / "import.json"):
        if candidate.is_file():
            names = json.loads(candidate.read_text(encoding="utf-8")).get("export_names")
            if names:
                return [name for name in names if name in taxonomy.CLASS_ID]
    for root in (directory, images_dir.parent):
        data_yaml = root / "data.yaml"
        if data_yaml.is_file():
            names = yaml.safe_load(data_yaml.read_text(encoding="utf-8")).get("names")
            return list(names.values()) if isinstance(names, dict) else list(names)
    raise FileNotFoundError(f"Cannot tell which classes {directory} labels (no import.json "
                            f"or data.yaml)")


def _timestamps(images_dir: Path) -> tuple[dict[str, float], float | None]:
    """image stem -> timestamp_s from the batch.json beside the images folder."""
    path = images_dir.parent / "batch.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing: frame times are needed for the val guard")
    batch = json.loads(path.read_text(encoding="utf-8"))
    times = {Path(frame["image"]).stem: float(frame["timestamp_s"]) for frame in batch["frames"]}
    return times, (batch.get("video") or {}).get("fps")


def resolve_input(spec: InputSpec, base: Path = BACKEND_DIR) -> dict:
    images_dir = _resolve(spec.images, base)
    if not images_dir.is_dir():
        raise FileNotFoundError(images_dir)
    tried = []
    for alternative in spec.labels:
        directory = _resolve(alternative, base)
        tried.append(str(directory))
        if (directory / "labels").is_dir():
            return {
                "spec": spec,
                "name": spec.name or f"{spec.group}:{directory.parent.name}/{directory.name}",
                "labels_dir": directory,
                "images_dir": images_dir,
                "quality": detect_label_quality(directory),
                "names": _source_names(directory, images_dir),
                "alternatives_tried": tried,
            }
    raise FileNotFoundError(f"None of the label alternatives exist for {spec.group}: {tried}")


def _frames(resolved: dict) -> list[dict]:
    spec, images_dir, labels_dir = resolved["spec"], resolved["images_dir"], resolved["labels_dir"]
    times, _ = _timestamps(images_dir)
    images = {p.stem: p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES}
    labels = {p.stem: p for p in (labels_dir / "labels").glob("*.txt")}
    if set(images) != set(labels):
        missing, orphans = sorted(set(images) - set(labels)), sorted(set(labels) - set(images))
        raise ValueError(f"{labels_dir}: images without labels {missing[:5]}, labels without "
                         f"images {orphans[:5]} (an empty .txt means no objects)")
    frames = []
    for stem in sorted(images):
        group, frame_index = parse_frame_stem(stem)
        if group != spec.group:
            raise ValueError(f"{images[stem]} belongs to group {group}, input says {spec.group}")
        if stem not in times:
            raise ValueError(f"{stem} is not in {images_dir.parent / 'batch.json'}")
        frames.append({"stem": stem, "group": group, "frame_index": frame_index,
                       "timestamp_s": times[stem], "image": images[stem], "label": labels[stem],
                       "input": resolved["name"], "weight": spec.weight})
    return frames


def split_by_time(frames: list[dict], val_fraction: float, guard_s: float) -> dict:
    """Per group: the last val_fraction of frames -> val; train frames near it -> guard."""
    assignment = {}
    boundaries = {}
    for group in sorted({frame["group"] for frame in frames}):
        ordered = sorted((f for f in frames if f["group"] == group),
                         key=lambda f: f["timestamp_s"])
        if len(ordered) < 4:
            raise ValueError(f"Group {group} has {len(ordered)} frames; need >= 4 for a val block")
        val_count = max(1, round(len(ordered) * val_fraction))
        boundary = ordered[-val_count]["timestamp_s"]
        boundaries[group] = boundary
        for frame in ordered:
            if frame["timestamp_s"] >= boundary:
                assignment[frame["stem"]] = "val"
            elif frame["timestamp_s"] > boundary - guard_s:
                assignment[frame["stem"]] = "guard"
            else:
                assignment[frame["stem"]] = "train"
    return {"assignment": assignment, "val_start_s": boundaries}


def build(
    spec: BuildSpec,
    destination: Path,
    *,
    allow_pseudo_labels: bool = False,
    quarantine_path: Path | None = None,
    base: Path = BACKEND_DIR,
) -> dict:
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite {destination}")
    quarantine = load_quarantine(quarantine_path)
    names = list(spec.classes)

    resolved = [resolve_input(item, base) for item in spec.inputs]
    quarantined = sorted({r["spec"].group for r in resolved} & quarantine)
    if quarantined:
        raise QuarantineError(f"Quarantined eval groups in the training inputs: {quarantined}. "
                              f"They never enter a training dataset.")
    for r in resolved:
        if r["quality"] == "unknown":
            raise LabelQualityError(f"{r['labels_dir']}: label provenance unknown (no "
                                    f"import.json or batch.json); import it with labeling tools")
        if r["quality"] in USABLE_WITH_FLAG and not allow_pseudo_labels:
            raise LabelQualityError(
                f"{r['labels_dir']} holds uncorrected {r['quality']} labels. Correct and import "
                f"them (labeling import-cvat), or pass allow_pseudo_labels / "
                f"--allow-pseudo-labels for an experiment whose weights can never be promoted."
            )
        missing = [name for name in names if name not in r["names"]]
        if missing:
            raise ValueError(f"{r['labels_dir']} does not label {missing}; they would be "
                             f"learned as background")

    frames = [frame for r in resolved for frame in _frames(r)]
    stems = Counter(frame["stem"] for frame in frames)
    duplicates = sorted(stem for stem, count in stems.items() if count > 1)
    if duplicates:
        raise ValueError(f"Frames listed by two inputs: {duplicates[:10]}")
    for frame in frames:
        if frame["group"] in quarantine:  # belt and braces: per-frame check
            raise QuarantineError(f"{frame['stem']} is from a quarantined group")
    split = split_by_time(frames, spec.val_fraction, spec.val_guard_s)
    assignment = split["assignment"]
    groups_by_split = {"train": sorted({f["group"] for f in frames
                                        if assignment[f["stem"]] == "train"}),
                       "val": sorted({f["group"] for f in frames
                                      if assignment[f["stem"]] == "val"})}
    # Groups legitimately sit in train AND val here (time blocks of one group), so the
    # leak check runs on block ids, and the quarantine check on the real group ids.
    check_splits({"train": [f"{g}-train" for g in groups_by_split["train"]],
                  "val": [f"{g}-val" for g in groups_by_split["val"]]})
    check_splits({"train": groups_by_split["train"]}, quarantine)
    check_splits({"val": groups_by_split["val"]}, quarantine)

    class_map = taxonomy.class_map("own-footage", taxonomy.CANONICAL_CLASSES, names)
    destination.mkdir(parents=True)
    for part in ("train", "val"):
        (destination / part / "images").mkdir(parents=True)
        (destination / part / "labels").mkdir()
    train_lines = []
    images = Counter()
    boxes = {"train": Counter(), "val": Counter()}
    effective = Counter()
    dropped = Counter()
    excluded = []
    per_group = {}
    for frame in sorted(frames, key=lambda f: f["stem"]):
        part = assignment[frame["stem"]]
        stats = per_group.setdefault(frame["group"], Counter())
        stats[part] += 1
        if part == "guard":
            continue
        remapped = remap_label_text(frame["label"].read_text(encoding="utf-8"), class_map,
                                    label_ref=str(frame["label"]))
        excluded.extend(remapped.excluded)
        dropped.update({taxonomy.CANONICAL_CLASSES[c]: n for c, n in remapped.dropped.items()})
        image_name = f"{frame['stem']}{frame['image'].suffix.lower()}"
        shutil.copy2(frame["image"], destination / part / "images" / image_name)
        (destination / part / "labels" / f"{frame['stem']}.txt").write_text(
            remapped.text, encoding="utf-8", newline="\n")
        images[part] += 1
        counts = Counter({names[c]: n for c, n in remapped.counts.items()})
        boxes[part].update(counts)
        if part == "train":
            train_lines += [f"./train/images/{image_name}"] * frame["weight"]
            effective.update({name: n * frame["weight"] for name, n in counts.items()})
            stats["train_list_entries"] += frame["weight"]
    if not images["train"] or not images["val"]:
        raise ValueError(f"Empty split: {dict(images)}")
    (destination / TRAIN_LIST).write_text("\n".join(sorted(train_lines)) + "\n",
                                          encoding="utf-8", newline="\n")
    (destination / "data.yaml").write_text(
        data_yaml_text(destination.name, names, train=TRAIN_LIST, test=None),
        encoding="utf-8", newline="\n")

    group_quality = {}
    for r in resolved:
        group = r["spec"].group
        group_quality[group] = worst_label_quality(
            [q for q in (group_quality.get(group), r["quality"]) if q])
    overall = worst_label_quality(group_quality.values())
    total_entries = sum(s["train_list_entries"] for s in per_group.values())
    manifest = {
        "kind": "own-games",
        "builder": "tracking.datasets.own_games",
        "inputs": [
            {
                "name": r["name"],
                "group": r["spec"].group,
                "labels_dir": str(r["labels_dir"]),
                "images_dir": str(r["images_dir"]),
                "label_alternatives_tried": r["alternatives_tried"],
                "label_quality": r["quality"],
                "source_names": r["names"],
                "weight": r["spec"].weight,
                "frames": sum(1 for f in frames if f["input"] == r["name"]),
            }
            for r in resolved
        ],
        "label_quality": {
            "groups": group_quality,
            "overall": overall,
            "promotable": overall in PROMOTABLE_LABEL_QUALITIES,
            "allow_pseudo_labels": allow_pseudo_labels,
        },
        "source_version": spec.source_version,
        "source_license": spec.license,
        "names": names,
        "split_unit": "time block within group",
        "split_policy": (f"per group: last {spec.val_fraction} of frames by time -> val "
                         f"(best.pt selection only; same game, optimistic); train frames "
                         f"within {spec.val_guard_s} s before it dropped"),
        "val_start_s": split["val_start_s"],
        "evaluation_domain": "none: score candidates with evaluate.py on quarantined eval sets",
        "quarantine": quarantine_record(quarantine_path),
        "groups": {**groups_by_split, "test": []},
        "frames_per_group": {g: dict(sorted(s.items())) for g, s in sorted(per_group.items())},
        "train_share_per_group": {
            g: round(s["train_list_entries"] / total_entries, 4)
            for g, s in sorted(per_group.items())
        },
        "images": dict(images),
        "train_list_entries": len(train_lines),
        "boxes": {part: dict(sorted(c.items())) for part, c in boxes.items()},
        "effective_train_boxes": dict(sorted(effective.items())),
        "dropped_boxes": dict(sorted(dropped.items())),
        "excluded_annotations": excluded,
        "oversampling": {r["name"]: r["spec"].weight for r in resolved},
        "dataset_sha256": dataset_sha256(destination),
    }
    write_manifest(destination, manifest)
    return manifest


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--allow-pseudo-labels", action="store_true",
                        help="accept uncorrected labels; the weights can never be promoted")
    parser.add_argument("--quarantine", type=Path, default=None)
    args = parser.parse_args(argv)
    manifest = build(load_spec(args.spec), args.destination,
                     allow_pseudo_labels=args.allow_pseudo_labels,
                     quarantine_path=args.quarantine)
    print(f"Built {args.destination.resolve()} ({MANIFEST_NAME} beside data.yaml)")
    print(f"Label quality: {manifest['label_quality']}")
    print(f"Frames per group: {manifest['frames_per_group']}")
    print(f"Train share per group: {manifest['train_share_per_group']}")
    print(f"Boxes: {manifest['boxes']}")
    print(f"Dataset SHA256: {manifest['dataset_sha256']}")
    return manifest


if __name__ == "__main__":
    main()
