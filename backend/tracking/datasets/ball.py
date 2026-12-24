"""Ball (+ hoop) detector dataset at inference scale (roadmap 2.3b).

The ball is ~29 px in E-BARD's 1280x720 frames, ~15 px in our 1080p tripod film, and
6-10 px in 360p streams that ball_detect.py upsamples 3x before inference (blurry 20-30 px).
YOLO resizes every training image so its long side equals `imgsz`, so the only reliable
way to control the ball's size in network pixels is to train on fixed-size crops at the
scale the detector sees at inference, at `imgsz` = crop size, with mild scale jitter.

Each source frame becomes up to three renderings, each cut into crops:
    native  E-BARD as-is                          (ball ~29 px)
    half    downscaled 0.5 with area filtering    (ball ~14 px, like our 1080p film)
    blur3   downscaled 1/3, upscaled 3x linearly  (ball ~29 px but soft, like upsampled 360p)
Own-footage frames are rendered exactly as ball_detect.py renders them at inference
(`inference_scale`), so they need no synthetic variants.

Crops: one around each labeled ball at a random offset, plus `negatives` random crops
per rendering (ball-free context: heads, shoes, scoreboard icons). Boxes are clipped to
the crop and dropped when less than `MIN_VISIBLE` of their area survives.

Classes: a canonical-order subset (default `basketball,hoop`), compacted to 0..n-1 as
taxonomy.py prescribes, so this dataset's `names` list is authoritative.

Splits: E-BARD keeps its whole-game train/val/test split. Own-footage frames go to train
only, and quarantined groups are refused. Label quality follows datasets/common.py:
E-BARD is `public`; own footage is detected from import.json / batch.json, and anything
below `corrected` needs --allow-uncorrected and makes the dataset unpromotable.

LICENSE: E-BARD frames are NBA broadcast footage with unresolved rights. Weights trained
on this dataset are internal-use only, the same as players-v1 (sources.yaml).

    python -m tracking.datasets.ball --output ../datasets/ball/ball_v1
    python -m tracking.datasets.ball --output ../datasets/ball/ball_v2 \\
        --own ../datasets/own/labeling/g001-batch2/g001-a --own ...
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

from tracking.datasets.common import (
    SPLITS,
    data_yaml_text,
    dataset_names,
    dataset_sha256,
    load_data_yaml,
    read_manifest,
    worst_label_quality,
    write_manifest,
)
from tracking.datasets.taxonomy import output_ids, parse_class_list

REPO_ROOT = Path(__file__).resolve().parents[3]
EBARD_FULL = REPO_ROOT / "datasets" / "ebard" / "full_v1"
DEFAULT_CLASSES = ("basketball", "hoop")
VARIANTS = ("native", "half", "blur3")
MIN_VISIBLE = {"basketball": 0.6, "hoop": 0.3, "player": 0.5, "referee": 0.5}
JPEG_QUALITY = 90


def render(image: np.ndarray, variant: str) -> tuple[np.ndarray, float]:
    """(rendered image, coordinate scale) for a synthetic size/blur variant."""
    import cv2

    height, width = image.shape[:2]
    if variant == "native":
        return image, 1.0
    if variant == "half":
        size = (round(width / 2), round(height / 2))
        return cv2.resize(image, size, interpolation=cv2.INTER_AREA), size[0] / width
    if variant == "blur3":
        small = cv2.resize(image, (round(width / 3), round(height / 3)),
                           interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR), 1.0
    raise ValueError(f"Unknown variant {variant!r}; choose from {VARIANTS}")


def crop_windows(
    width: int, height: int, crop: int, centers: np.ndarray, negatives: int,
    rng: np.random.Generator,
) -> list[tuple[int, int, int, int]]:
    """(x0, y0, x1, y1) windows: one containing each center, plus random negatives."""
    w, h = min(crop, width), min(crop, height)
    if (w, h) == (width, height):
        return [(0, 0, width, height)]
    windows = []

    def place(center: float, size: int, limit: int) -> int:
        margin = min(32, size // 4)
        low = max(0, int(center) - size + margin)
        high = min(limit - size, int(center) - margin)
        return int(rng.integers(low, high + 1)) if high >= low else int(
            np.clip(center - size / 2, 0, limit - size))

    for cx, cy in np.asarray(centers, float).reshape(-1, 2):
        x0, y0 = place(cx, w, width), place(cy, h, height)
        windows.append((x0, y0, x0 + w, y0 + h))
    for _ in range(negatives):
        x0 = int(rng.integers(0, width - w + 1))
        y0 = int(rng.integers(0, height - h + 1))
        windows.append((x0, y0, x0 + w, y0 + h))
    return windows


def crop_labels(
    boxes: np.ndarray, classes: list[str], window: tuple[int, int, int, int],
) -> list[tuple[str, float, float, float, float]]:
    """Clip pixel xyxy boxes to the window; YOLO-normalized (name, cx, cy, w, h) rows."""
    x0, y0, x1, y1 = window
    width, height = x1 - x0, y1 - y0
    rows = []
    for name, box in zip(classes, np.asarray(boxes, float).reshape(-1, 4)):
        area = (box[2] - box[0]) * (box[3] - box[1])
        clipped = np.array([max(box[0], x0), max(box[1], y0), min(box[2], x1), min(box[3], y1)])
        visible = max(0.0, clipped[2] - clipped[0]) * max(0.0, clipped[3] - clipped[1])
        if area <= 0 or visible / area < MIN_VISIBLE.get(name, 0.5):
            continue
        cx = ((clipped[0] + clipped[2]) / 2 - x0) / width
        cy = ((clipped[1] + clipped[3]) / 2 - y0) / height
        rows.append((name, cx, cy, (clipped[2] - clipped[0]) / width,
                     (clipped[3] - clipped[1]) / height))
    return rows


def read_labels(path: Path, names: list[str], width: int, height: int):
    """(class names, (N, 4) pixel xyxy) from a YOLO label file."""
    classes, boxes = [], []
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            class_id, cx, cy, w, h = line.split()
            cx, cy, w, h = float(cx) * width, float(cy) * height, float(w) * width, \
                float(h) * height
            classes.append(names[int(class_id)])
            boxes.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
    return classes, np.asarray(boxes, float).reshape(-1, 4)


class Writer:
    def __init__(self, output: Path, classes: tuple[str, ...]):
        self.output = output
        self.ids = output_ids(classes)
        self.counts: dict[str, Counter] = {split: Counter() for split in SPLITS}
        self.images: Counter = Counter()

    def write(self, split, stem, image, rows):
        import cv2

        folder = self.output / split
        (folder / "images").mkdir(parents=True, exist_ok=True)
        (folder / "labels").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(folder / "images" / f"{stem}.jpg"), image,
                    [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        lines = []
        for name, cx, cy, w, h in rows:
            if name in self.ids:
                lines.append(f"{self.ids[name]} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
                self.counts[split][name] += 1
        (folder / "labels" / f"{stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        self.images[split] += 1


def _emit(writer, split, stem, image, names, boxes, crop, negatives, rng):
    height, width = image.shape[:2]
    centers = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
               for n, b in zip(names, boxes) if n == "basketball"]
    for k, window in enumerate(crop_windows(width, height, crop, np.asarray(centers),
                                            negatives, rng)):
        x0, y0, x1, y1 = window
        writer.write(split, f"{stem}__{k}", image[y0:y1, x0:x1],
                     crop_labels(boxes, names, window))


def build(
    output: Path,
    *,
    ebard: Path | None = EBARD_FULL,
    own: list[Path] = (),
    classes: tuple[str, ...] = DEFAULT_CLASSES,
    crop: int = 640,
    variants: tuple[str, ...] = VARIANTS,
    negatives: int = 1,
    seed: int = 42,
    allow_uncorrected: bool = False,
    overwrite: bool = False,
) -> dict:
    import cv2

    from tracking.ball_detect import inference_scale
    from tracking.config import BallDetectConfig
    from tracking.datasets.common import parse_frame_stem
    from tracking.datasets.own_footage import detect_label_quality
    from tracking.labeling import load_quarantine

    classes = parse_class_list(",".join(classes))
    output = Path(output)
    if output.exists():
        if not overwrite:
            raise FileExistsError(f"{output} exists; pass --overwrite to rebuild it")
        shutil.rmtree(output)
    output.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    writer = Writer(output, classes)
    sources: dict[str, dict] = {}
    if ebard is not None:
        ebard = Path(ebard)
        manifest = read_manifest(ebard)
        names = dataset_names(load_data_yaml(ebard))
        for split in SPLITS:
            for path in sorted((ebard / split / "images").glob("*.jpg")):
                image = cv2.imread(str(path))
                height, width = image.shape[:2]
                frame_names, boxes = read_labels(ebard / split / "labels" / f"{path.stem}.txt",
                                                 names, width, height)
                for variant in variants:
                    rendered, scale = render(image, variant)
                    _emit(writer, split, f"{path.stem}__{variant}", rendered, frame_names,
                          boxes * scale, crop, negatives, rng)
        sources["ebard"] = {
            "path": str(ebard),
            "dataset_sha256": manifest.get("dataset_sha256"),
            "source_version": manifest.get("source_version"),
            "license": manifest.get("source_license"),
            "label_quality": "public",
            "variants": list(variants),
        }
    quarantine = load_quarantine()
    detect_config = BallDetectConfig()
    for root in map(Path, own):
        quality = detect_label_quality(root)
        if quality != "corrected" and not allow_uncorrected:
            raise ValueError(
                f"{root} labels are {quality!r}, not corrected; correct them in CVAT and run "
                "labeling import-cvat, or pass --allow-uncorrected (dataset becomes unpromotable)")
        names = dataset_names(load_data_yaml(root))
        if "basketball" not in names:
            raise ValueError(f"{root} is not ball-labeled (classes {names})")
        used = Counter()
        for path in sorted((root / "images").glob("*.jpg")):
            group, _ = parse_frame_stem(path.stem)
            if group in quarantine:
                raise ValueError(f"{path.name}: group {group!r} is quarantined (eval only)")
            image = cv2.imread(str(path))
            height, width = image.shape[:2]
            frame_names, boxes = read_labels(root / "labels" / f"{path.stem}.txt", names,
                                             width, height)
            scale = inference_scale(height, detect_config)
            if scale != 1:
                image = cv2.resize(image, (round(width * scale), round(height * scale)),
                                   interpolation=cv2.INTER_LINEAR)
            _emit(writer, "train", path.stem, image, frame_names, boxes * scale, crop,
                  negatives, rng)
            used[group] += 1
        sources[f"own:{root.name}"] = {"path": str(root), "label_quality": quality,
                                       "frames": dict(used), "inference_scale_rule":
                                       f"min_height {detect_config.min_height}"}
    if not writer.images["train"]:
        raise ValueError("No training images were written")
    (output / "data.yaml").write_text(
        data_yaml_text(output.name, list(classes),
                       test="test/images" if writer.images["test"] else None),
        encoding="utf-8")
    qualities = [s["label_quality"] for s in sources.values()]
    manifest = {
        "kind": "ball",
        "names": list(classes),
        "crop": crop,
        "negatives_per_rendering": negatives,
        "seed": seed,
        "sources": sources,
        "label_quality": {"overall": worst_label_quality(qualities),
                          "per_source": {k: s["label_quality"] for k, s in sources.items()}},
        "license": "internal use only: E-BARD frames are NBA broadcast footage with unresolved "
                   "rights (sources.yaml); no shipped weights without legal sign-off"
                   if "ebard" in sources else None,
        "split_policy": "E-BARD whole-game splits; own footage train only; quarantine enforced",
        "images": dict(writer.images),
        "boxes": {split: dict(c) for split, c in writer.counts.items() if c},
    }
    manifest["dataset_sha256"] = dataset_sha256(output)
    write_manifest(output, manifest)
    return manifest


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ebard", type=Path, default=EBARD_FULL)
    parser.add_argument("--no-ebard", action="store_true")
    parser.add_argument("--own", type=Path, action="append", default=[],
                        help="Own-footage folder with images/, labels/, data.yaml")
    parser.add_argument("--classes", default=",".join(DEFAULT_CLASSES))
    parser.add_argument("--crop", type=int, default=640)
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--negatives", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-uncorrected", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    manifest = build(
        args.output,
        ebard=None if args.no_ebard else args.ebard,
        own=args.own,
        classes=tuple(c.strip() for c in args.classes.split(",") if c.strip()),
        crop=args.crop,
        variants=tuple(v.strip() for v in args.variants.split(",") if v.strip()),
        negatives=args.negatives,
        seed=args.seed,
        allow_uncorrected=args.allow_uncorrected,
        overwrite=args.overwrite,
    )
    print(json.dumps({k: manifest[k] for k in ("images", "boxes", "label_quality",
                                               "dataset_sha256")}, indent=2))
    return manifest


if __name__ == "__main__":
    main()
