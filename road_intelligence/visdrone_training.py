"""Prepare and fine-tune the project-class VisDrone DET detector."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

from .object_detection import DETECTION_CLASSES, VISDRONE_CATEGORY_TO_CLASS
from .runtime import select_device


def _normalized_yolo_box(
    bbox: list[int] | tuple[int, ...], image_width: int, image_height: int
) -> tuple[float, float, float, float] | None:
    """Convert VisDrone xywh coordinates to clipped normalized YOLO xywh."""
    if len(bbox) != 4 or image_width <= 0 or image_height <= 0:
        return None
    left, top, width, height = (float(value) for value in bbox)
    if not all(math.isfinite(value) for value in (left, top, width, height)):
        return None
    right, bottom = left + width, top + height
    left = min(max(left, 0.0), float(image_width))
    right = min(max(right, 0.0), float(image_width))
    top = min(max(top, 0.0), float(image_height))
    bottom = min(max(bottom, 0.0), float(image_height))
    if right <= left or bottom <= top:
        return None
    center_x = (left + right) / (2 * image_width)
    center_y = (top + bottom) / (2 * image_height)
    normalized_width = (right - left) / image_width
    normalized_height = (bottom - top) / image_height
    return center_x, center_y, normalized_width, normalized_height


def prepare_visdrone_yolo_dataset(
    parquet_dir: str | Path,
    output_dir: str | Path,
    *,
    validation_fraction: float = 0.1,
    seed: int = 521,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Convert DET training Parquet shards to a deterministic YOLO dataset.

    The public VisDrone DET validation set is intentionally not used here; the
    train split is divided into train and internal-validation subsets instead.
    """
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    source_dir = Path(parquet_dir).expanduser().resolve()
    destination = Path(output_dir).expanduser().resolve()
    if source_dir == destination or source_dir in destination.parents:
        raise ValueError("The YOLO output directory must not be inside the Parquet source directory")
    parquet_paths = sorted(source_dir.glob("*.parquet"))
    if not parquet_paths:
        raise FileNotFoundError(f"No VisDrone training Parquet files found in {source_dir}")

    try:
        import pyarrow.parquet as parquet
    except ImportError as error:
        raise RuntimeError(
            "Parquet conversion requires PyArrow; install the project requirements."
        ) from error

    source_files = [
        {"name": path.name, "size_bytes": path.stat().st_size}
        for path in parquet_paths
    ]
    configuration = {
        "source_dir": str(source_dir),
        "source_files": source_files,
        "validation_fraction": validation_fraction,
        "seed": seed,
        "classes": DETECTION_CLASSES,
    }
    manifest_path = destination / "manifest.json"
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if any(existing.get(key) != value for key, value in configuration.items()):
            raise ValueError(
                f"Existing VisDrone conversion at {destination} uses different inputs "
                "or split settings."
            )
        if not (destination / "dataset.yaml").is_file() or any(
            len(list((destination / kind / split).glob("*.jpg" if kind == "images" else "*.txt")))
            != existing.get("images_by_split", {}).get(split)
            for kind in ("images", "labels")
            for split in ("train", "val")
        ):
            raise RuntimeError(f"Existing VisDrone conversion is incomplete: {destination}")
        return existing
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite an incomplete or untracked dataset at {destination}"
        )

    image_ids: list[str] = []
    for path in parquet_paths:
        for record_batch in parquet.ParquetFile(path).iter_batches(
            columns=["id"], batch_size=batch_size
        ):
            image_ids.extend(str(value) for value in record_batch.column(0).to_pylist())
    stems = [Path(image_id).stem for image_id in image_ids]
    if not image_ids or len(image_ids) != len(set(image_ids)) or len(stems) != len(set(stems)):
        raise ValueError("VisDrone training IDs must be non-empty and unique")

    shuffled_ids = image_ids.copy()
    random.Random(seed).shuffle(shuffled_ids)
    validation_count = max(1, round(len(image_ids) * validation_fraction))
    validation_ids = set(shuffled_ids[:validation_count])
    class_to_index = {name: index for index, name in enumerate(DETECTION_CLASSES)}
    for split in ("train", "val"):
        (destination / "images" / split).mkdir(parents=True, exist_ok=True)
        (destination / "labels" / split).mkdir(parents=True, exist_ok=True)

    image_count = {"train": 0, "val": 0}
    box_count = {"train": 0, "val": 0}
    skipped_count = {"unsupported_or_unscored": 0, "invalid_box": 0}
    for path in parquet_paths:
        for record_batch in parquet.ParquetFile(path).iter_batches(batch_size=batch_size):
            for record in record_batch.to_pylist():
                image_id = str(record["id"])
                split = "val" if image_id in validation_ids else "train"
                stem = Path(image_id).stem
                image_bytes = record["image"]["bytes"]
                if not image_bytes:
                    raise ValueError(f"Missing embedded image bytes for {image_id}")
                image_path = destination / "images" / split / f"{stem}.jpg"
                label_path = destination / "labels" / split / f"{stem}.txt"
                image_path.write_bytes(image_bytes)

                width, height = int(record["width"]), int(record["height"])
                objects = record["objects"]
                categories = objects["category"]
                boxes = objects["bbox"]
                scores = objects["score"]
                if not (len(categories) == len(boxes) == len(scores)):
                    raise ValueError(f"Mismatched annotations for VisDrone image {image_id}")
                labels: list[str] = []
                for category, bbox, score in zip(categories, boxes, scores):
                    class_name = VISDRONE_CATEGORY_TO_CLASS.get(int(category))
                    if class_name is None or int(score) == 0:
                        skipped_count["unsupported_or_unscored"] += 1
                        continue
                    normalized_box = _normalized_yolo_box(bbox, width, height)
                    if normalized_box is None:
                        skipped_count["invalid_box"] += 1
                        continue
                    labels.append(
                        f"{class_to_index[class_name]} "
                        + " ".join(f"{coordinate:.8f}" for coordinate in normalized_box)
                    )
                label_path.write_text(
                    "\n".join(labels) + ("\n" if labels else ""), encoding="utf-8"
                )
                image_count[split] += 1
                box_count[split] += len(labels)

    yaml_lines = [
        f"path: {json.dumps(str(destination))}",
        "train: images/train",
        "val: images/val",
        "names:",
        *[f"  {index}: {name}" for index, name in enumerate(DETECTION_CLASSES)],
    ]
    (destination / "dataset.yaml").write_text(
        "\n".join(yaml_lines) + "\n", encoding="utf-8"
    )
    manifest = {
        **configuration,
        "num_images": sum(image_count.values()),
        "images_by_split": image_count,
        "boxes_by_split": box_count,
        "skipped_annotations": skipped_count,
        "validation_ids": sorted(validation_ids),
        "dataset_yaml": str(destination / "dataset.yaml"),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def train_visdrone_detector(
    dataset_yaml: str | Path,
    output_dir: str | Path,
    *,
    weights: str | Path = "yolo11n.pt",
    epochs: int = 20,
    image_size: int = 640,
    batch_size: int = 8,
    workers: int = 4,
    seed: int = 521,
) -> dict[str, Any]:
    """Fine-tune a pretrained YOLO model on the internal train/validation split."""
    if epochs < 1 or image_size < 1 or batch_size < 1 or workers < 0:
        raise ValueError(
            "epochs, image_size and batch_size must be positive; workers non-negative"
        )
    yaml_path = Path(dataset_yaml).expanduser().resolve()
    if not yaml_path.is_file():
        raise FileNotFoundError(f"YOLO dataset configuration not found: {yaml_path}")

    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise RuntimeError(
            "Detector fine-tuning requires Ultralytics; install the project requirements."
        ) from error

    device = select_device()
    model = YOLO(str(Path(weights).expanduser()))
    results = model.train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=image_size,
        batch=batch_size,
        workers=workers,
        device=str(device),
        seed=seed,
        patience=5,
        close_mosaic=min(10, max(0, epochs - 1)),
        max_det=1000,
        cos_lr=True,
        amp=device.type == "cuda",
        project=str(Path(output_dir).expanduser().resolve().parent),
        name=Path(output_dir).name,
        exist_ok=False,
        pretrained=True,
        plots=True,
    )
    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    if not best_weights.is_file():
        raise RuntimeError(f"Training completed without a best checkpoint at {best_weights}")
    return {
        "best_weights": str(best_weights),
        "training_results_dir": str(Path(results.save_dir)),
        "device": str(device),
        "epochs_requested": epochs,
        "image_size": image_size,
        "batch_size": batch_size,
        "max_detections_per_image": 1000,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet-dir", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args()

    dataset = prepare_visdrone_yolo_dataset(
        arguments.parquet_dir, arguments.dataset_dir
    )
    print(json.dumps(dataset, indent=2))
    result = train_visdrone_detector(
        dataset["dataset_yaml"],
        arguments.run_dir,
        weights=arguments.weights,
        epochs=arguments.epochs,
        image_size=arguments.image_size,
        batch_size=arguments.batch_size,
        workers=arguments.workers,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
