"""Run road-user detection and export shared-schema handoffs.

The module combines a saved multi-label scene classifier with a pretrained
object detector. Detector classes are explicitly mapped to the project's smaller
road-user vocabulary; exported boxes use pixel-space ``xyxy`` coordinates and
are persisted for the tracking stage. Optional VisDrone metrics are a
class-mapped diagnostic, not the official benchmark protocol.
"""

from __future__ import annotations

import csv
import json
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import transforms

from .paths import resolve_camvid_root
from .runtime import select_device


# Reduce the pretrained detector's larger COCO vocabulary to classes shared by
# the project schema and tracker.
COCO_TO_PROJECT_CLASS = {
    "person": "pedestrian",
    "car": "car",
    "bus": "bus",
    "truck": "truck",
    "motorcycle": "motorcycle",
    "bicycle": "bicycle",
}

# Map only the VisDrone categories represented in the shared project vocabulary;
# the evaluation reports how many annotation rows this deliberately excludes.
VISDRONE_CATEGORY_TO_CLASS = {
    1: "pedestrian",
    2: "pedestrian",
    3: "bicycle",
    4: "car",
    5: "car",
    6: "truck",
    9: "bus",
    10: "motorcycle",
}

# Use the same class set for per-class evaluation and per-image count diagnostics.
DETECTION_CLASSES = sorted(set(COCO_TO_PROJECT_CLASS.values()))
DETECTOR_CLASS_TO_PROJECT_CLASS = {
    **COCO_TO_PROJECT_CLASS,
    **{class_name: class_name for class_name in DETECTION_CLASSES},
}

TEST_SEQUENCE_ID = "0001TP"

RANDOM_SEED = 521


class BaselineCNN(nn.Module):
    """Recreate the saved multi-label CNN for checkpoint-compatible inference.

    The layer order and widths deliberately mirror the training notebook so
    ``load_state_dict(..., strict=True)`` detects incompatible checkpoints.
    """

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.4),
            nn.Linear(128, num_classes),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.global_pool(self.features(image)))

def box_iou(first: list[float], second: list[float]) -> float:
    """Compute intersection-over-union for pixel-space ``(x1, y1, x2, y2)`` boxes."""
    # Clamp intersection dimensions to zero so disjoint boxes do not produce a
    # negative area; callers provide validated, positive-area boxes.
    left, top = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    if intersection == 0:
        return 0.0
    area_first = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    area_second = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    return intersection / (area_first + area_second - intersection)

def average_precision_at_iou(
    ground_truth: dict[str, list[dict[str, Any]]],
    predictions: dict[str, list[dict[str, Any]]],
    class_name: str,
    iou_threshold: float = 0.5,
    ignored_boxes: Mapping[str, list[list[float]]] | None = None,
) -> tuple[float | None, int, float | None, float | None]:
    """Calculate interpolated AP and precision/recall for one class.

    Predictions are considered from highest confidence to lowest. A prediction
    can match only one still-unmatched ground-truth box in the same image, which
    prevents duplicate detections from increasing recall.
    """
    gt_by_image = {
        image_id: [item for item in items if item["class"] == class_name]
        for image_id, items in ground_truth.items()
    }
    gt_count = sum(len(items) for items in gt_by_image.values())
    if gt_count == 0:
        return None, 0, None, None
    candidates = [
        (float(item["confidence"]), image_id, item)
        for image_id, items in predictions.items()
        for item in items
        if item["class"] == class_name
    ]
    candidates.sort(key=lambda candidate: candidate[0], reverse=True)
    # Track matched ground-truth indices per image; identical coordinates in
    # different images are independent objects.
    matched: dict[str, set[int]] = defaultdict(set)
    true_positive = np.zeros(len(candidates), dtype=np.float64)
    false_positive = np.zeros(len(candidates), dtype=np.float64)
    for index, (_, image_id, prediction) in enumerate(candidates):
        truths = gt_by_image.get(image_id, [])
        overlaps = [box_iou(prediction["bbox"], truth["bbox"]) for truth in truths]
        best_index = int(np.argmax(overlaps)) if overlaps else -1
        if (
            best_index >= 0
            and overlaps[best_index] >= iou_threshold
            and best_index not in matched[image_id]
        ):
            true_positive[index] = 1
            matched[image_id].add(best_index)
        elif any(
            box_iou(prediction["bbox"], ignored_box) >= iou_threshold
            for ignored_box in (ignored_boxes or {}).get(image_id, [])
        ):
            continue
        else:
            false_positive[index] = 1
    cumulative_tp = np.cumsum(true_positive)
    cumulative_fp = np.cumsum(false_positive)
    recall = cumulative_tp / gt_count
    precision = cumulative_tp / np.maximum(
        cumulative_tp + cumulative_fp, np.finfo(float).eps
    )
    # Add endpoint sentinels, then form the monotonically non-increasing precision
    # envelope used by interpolated area-under-curve AP.
    recall_curve = np.concatenate(([0.0], recall, [1.0]))
    precision_curve = np.concatenate(([0.0], precision, [0.0]))
    for index in range(len(precision_curve) - 2, -1, -1):
        precision_curve[index] = max(precision_curve[index], precision_curve[index + 1])
    changes = np.where(recall_curve[1:] != recall_curve[:-1])[0]
    ap = float(
        np.sum(
            (recall_curve[changes + 1] - recall_curve[changes])
            * precision_curve[changes + 1]
        )
    )
    final_precision = (
        float(cumulative_tp[-1] / max(cumulative_tp[-1] + cumulative_fp[-1], 1))
        if candidates
        else 0.0
    )
    final_recall = float(cumulative_tp[-1] / gt_count) if candidates else 0.0
    return ap, gt_count, final_precision, final_recall

def read_visdrone_annotation(
    path: Path,
) -> tuple[list[dict[str, Any]], int]:
    """Read mapped VisDrone DET rows and count rows outside the scored subset."""
    objects, _, skipped = _read_visdrone_annotation_details(path)
    return objects, skipped


def _read_visdrone_annotation_details(
    path: Path,
) -> tuple[list[dict[str, Any]], list[list[float]], int]:
    """Read mapped targets and boxes excluded from the class-mapped evaluation.

    VisDrone rows begin with ``x, y, width, height`` and a category ID. The
    project uses corner coordinates, so width and height are converted to
    ``(x1, y1, x2, y2)`` here. Ignored rows and unsupported categories are
    retained as regions so overlapping predictions are not counted as false
    positives in this deliberately class-mapped diagnostic.
    """
    objects: list[dict[str, Any]] = []
    ignored_boxes: list[list[float]] = []
    skipped = 0
    if not path.is_file():
        raise FileNotFoundError(f"Missing VisDrone annotation file: {path}")
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        values = [value.strip() for value in line.split(",")]
        if len(values) < 8:
            raise ValueError(f"Malformed VisDrone row {path}:{line_number}")
        left, top, width, height = (float(value) for value in values[:4])
        score = int(values[4])
        category = int(values[5])
        class_name = VISDRONE_CATEGORY_TO_CLASS.get(category)
        if width <= 0 or height <= 0:
            raise ValueError(f"Non-positive VisDrone box at {path}:{line_number}")
        bbox = [left, top, left + width, top + height]
        if score == 0 or class_name is None:
            ignored_boxes.append(bbox)
            skipped += 1
            continue
        objects.append({"class": class_name, "bbox": bbox})
    return objects, ignored_boxes, skipped

def evaluate_visdrone_detection(
    detector: Any,
    visdrone_root: Path,
    *,
    device: torch.device,
    image_size: int = 640,
    confidence: float = 0.25,
    iou: float = 0.45,
    max_images: int | None = 200,
    max_detections: int = 1000,
) -> dict[str, Any]:
    """Run the class-mapped AP@0.5 diagnostic on VisDrone DET.

    The optional image cap is sampled deterministically for repeatability.
    Predictions overlapping ignored or unsupported boxes are omitted, but
    category mapping and scoring still differ from the official evaluator.
    """
    images_dir, annotations_dir = visdrone_root / "images", visdrone_root / "annotations"
    if not images_dir.is_dir() or not annotations_dir.is_dir():
        return {
            "status": "not_run",
            "reason": f"VisDrone DET images/annotations not found under {visdrone_root}",
        }
    image_files = sorted(
        path
        for path in images_dir.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not image_files:
        raise ValueError(f"No VisDrone validation images found in {images_dir}")
    if max_detections < 1:
        raise ValueError("max_detections must be positive")
    if max_images is not None and len(image_files) > max_images:
        image_files = random.Random(RANDOM_SEED).sample(image_files, max_images)
        image_files.sort()
    ground_truth: dict[str, list[dict[str, Any]]] = {}
    predictions: dict[str, list[dict[str, Any]]] = {}
    ignored_boxes: dict[str, list[list[float]]] = {}
    ignored_rows = 0
    inference_seconds = 0.0
    for image_path in image_files:
        image_id = image_path.stem
        (
            ground_truth[image_id],
            ignored_boxes[image_id],
            skipped,
        ) = _read_visdrone_annotation_details(annotations_dir / f"{image_id}.txt")
        ignored_rows += skipped
        inference_start = time.perf_counter()
        result = detector.predict(
            source=str(image_path),
            imgsz=image_size,
            conf=confidence,
            iou=iou,
            max_det=max_detections,
            device=str(device),
            verbose=False,
        )[0]
        inference_seconds += time.perf_counter() - inference_start
        frame_predictions: list[dict[str, Any]] = []
        if result.boxes is not None:
            for box in result.boxes:
                class_name = DETECTOR_CLASS_TO_PROJECT_CLASS.get(
                    result.names[int(box.cls.item())]
                )
                if class_name is not None:
                    frame_predictions.append(
                        {
                            "class": class_name,
                            "confidence": float(box.conf.item()),
                            "bbox": [
                                float(value) for value in box.xyxy[0].cpu().tolist()
                            ],
                        }
                    )
        predictions[image_id] = frame_predictions
    per_class: dict[str, Any] = {}
    for class_name in DETECTION_CLASSES:
        ap, support, precision, recall = average_precision_at_iou(
            ground_truth,
            predictions,
            class_name,
            ignored_boxes=ignored_boxes,
        )
        if support:
            per_class[class_name] = {
                "ap50": ap,
                "ground_truth_instances": support,
                "precision": precision,
                "recall": recall,
            }
    valid_aps = [
        item["ap50"] for item in per_class.values() if item["ap50"] is not None
    ]
    count_errors = []
    for image_id in ground_truth:
        for class_name in DETECTION_CLASSES:
            actual = sum(item["class"] == class_name for item in ground_truth[image_id])
            predicted = sum(item["class"] == class_name for item in predictions[image_id])
            count_errors.append(abs(actual - predicted))
    return {
        "status": "evaluated",
        "dataset": "VisDrone DET validation",
        "images_evaluated": len(image_files),
        "max_detections_per_image": max_detections,
        "inference_seconds": inference_seconds,
        "images_per_second": (
            len(image_files) / inference_seconds if inference_seconds else None
        ),
        "map50": float(np.mean(valid_aps)) if valid_aps else None,
        "count_mae_per_image_class": (
            float(np.mean(count_errors)) if count_errors else None
        ),
        "ignored_or_unsupported_annotation_rows": ignored_rows,
        "per_class": per_class,
        "evaluation_note": (
            "Class-mapped AP@0.5 diagnostic, not the official VisDrone evaluator. "
            "Categories outside the shared project vocabulary are excluded; "
            "predictions overlapping ignored or unsupported boxes at IoU >= 0.5 "
            "are not scored."
        ),
    }

def run_object_detection_demo(
    project_root: str | Path | None = None,
    *,
    sequence_id: str = TEST_SEQUENCE_ID,
    frame_limit: int = 12,
    run_visdrone: bool = True,
    visdrone_max_images: int | None = 200,
    visdrone_root: str | Path | None = None,
    confidence: float = 0.25,
    iou: float = 0.45,
    image_size: int = 640,
    detector_weights: str | Path | None = None,
) -> dict[str, Any]:
    """Run the CamVid road-user demo and export handoff files for tracking.

    The saved scene classifier supplies frame-level labels, the detector supplies
    mapped instance boxes, and the previous segmentation stage supplies class
    area context. The three sources stay separate in the shared frame record;
    semantic segmentation masks are not treated as instance annotations.
    """
    root, camvid = resolve_camvid_root(project_root)
    image_dir = camvid / "images"
    scene_checkpoint_path = camvid / "models" / "baseline_cnn_best.pth"
    schema_path = root / "common_schema.json"
    output_dir = camvid / "outputs" / "object_intelligence"
    context_path = output_dir / "camvid_segmentation_context.json"
    for required in (image_dir, scene_checkpoint_path, schema_path, context_path):
        if not required.exists():
            raise FileNotFoundError(
                f"Required detection input is missing: {required}. "
                "Run the preceding segmentation-evaluation notebook first."
            )
    output_dir.mkdir(parents=True, exist_ok=True)
    device = select_device()
    # Load the schema and segmentation output before inference so a stale or
    # mismatched stage handoff fails before expensive model execution.
    common_schema = json.loads(schema_path.read_text(encoding="utf-8"))
    required_record_fields = set(common_schema["required"])
    context_data = json.loads(context_path.read_text(encoding="utf-8"))
    if context_data.get("sequence_id") != sequence_id or not isinstance(
        context_data.get("frames"), dict
    ):
        raise ValueError("Segmentation context does not match the requested test sequence")
    segmentation_context = context_data["frames"]

    # Reconstruct the scene-classification network with the exact checkpoint
    # class order; the class order determines which sigmoid score means "Road".
    scene_checkpoint = torch.load(
        scene_checkpoint_path, map_location=device, weights_only=False
    )
    scene_classes = scene_checkpoint["classes"]
    if "Road" not in scene_classes:
        raise ValueError("Scene checkpoint does not contain the Road class")
    scene_model = BaselineCNN(len(scene_classes)).to(device)
    scene_model.load_state_dict(scene_checkpoint["model_state_dict"], strict=True)
    scene_model.eval()
    scene_transform = transforms.Compose(
        [
            transforms.Resize((168, 224)),
            transforms.Pad((0, 28, 0, 28), fill=(124, 116, 104)),
            transforms.ToTensor(),
        ]
    )

    image_paths = sorted(
        path
        for path in image_dir.iterdir()
        if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
        and path.stem.rsplit("_", 1)[0] == sequence_id
    )
    if len(image_paths) != 124:
        raise ValueError(
            f"Expected 124 images for held-out sequence {sequence_id}, found {len(image_paths)}"
        )
    if frame_limit < 1 or frame_limit > len(image_paths):
        raise ValueError(f"frame_limit must be between 1 and {len(image_paths)}")
    demo_image_paths = image_paths[:frame_limit]
    missing_context = [
        path.stem for path in demo_image_paths if path.stem not in segmentation_context
    ]
    if missing_context:
        raise ValueError(
            f"Segmentation context is missing demo frames: {missing_context[:5]}"
        )

    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise RuntimeError(
            "Install Ultralytics in this environment with `python -m pip install ultralytics`."
        ) from error
    weights = detector_weights or os.environ.get("VISDRONE_DET_WEIGHTS")
    if weights:
        detector = YOLO(str(Path(weights).expanduser()))
    else:
        detector_cache = Path.home() / ".cache" / "ultralytics" / "aai521"
        detector_cache.mkdir(parents=True, exist_ok=True)
        previous_directory = Path.cwd()
        try:
            os.chdir(detector_cache)
            detector = YOLO("yolo11n.pt")
        finally:
            os.chdir(previous_directory)

    visdrone_root = (
        Path(visdrone_root).expanduser()
        if visdrone_root is not None
        else Path(
            os.environ.get(
                "VISDRONE_DET_ROOT",
                str(camvid.parent / "visdrone" / "VisDrone2019-DET-val"),
            )
        ).expanduser()
    )
    visdrone_metrics = (
        evaluate_visdrone_detection(
            detector,
            visdrone_root,
            device=device,
            image_size=image_size,
            confidence=confidence,
            iou=iou,
            max_images=visdrone_max_images,
        )
        if run_visdrone
        else {"status": "not_run", "reason": "Disabled by configuration"}
    )
    metrics_filename = (
        "visdrone_detection_finetuned_metrics.json"
        if weights
        else "visdrone_detection_metrics.json"
    )
    (output_dir / metrics_filename).write_text(
        json.dumps(visdrone_metrics, indent=2) + "\n", encoding="utf-8"
    )

    def predict_scene(image_rgb: np.ndarray) -> dict[str, Any]:
        """Return frame-level scene scores from the saved multi-label model."""
        image = Image.fromarray(image_rgb)
        tensor = scene_transform(image).unsqueeze(0).to(device)
        with torch.inference_mode():
            probabilities = torch.sigmoid(scene_model(tensor))[0].cpu().numpy()
        # Multi-label outputs are independent sigmoid probabilities, so multiple
        # scene labels may pass the threshold for one frame.
        labels = [
            {"class": class_name, "confidence": float(score)}
            for class_name, score in zip(scene_classes, probabilities)
            if score >= 0.5
        ]
        return {
            "category": "road_scene",
            "confidence": float(probabilities[scene_classes.index("Road")]),
            "predicted_labels": labels,
            "model": "saved multi-label CNN; category is fixed road_scene, labels are class-presence predictions",
        }

    frame_records: list[dict[str, Any]] = []
    detection_rows: list[dict[str, Any]] = []
    counts_by_frame: list[dict[str, Any]] = []
    annotated_dir = output_dir / "annotated_frames"
    annotated_dir.mkdir(parents=True, exist_ok=True)
    # Preserve sorted source-frame order; frame_index is a zero-based sequence
    # index used by the downstream detection CSV and tracker.
    for frame_index, image_path in enumerate(demo_image_paths):
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(f"Could not read CamVid image: {image_path}")
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        result = detector.predict(
            source=str(image_path),
            imgsz=image_size,
            conf=confidence,
            iou=iou,
            device=str(device),
            verbose=False,
        )[0]
        # Discard detector categories outside the shared vocabulary. Each
        # remaining box receives an ID unique within this demo sequence.
        objects: list[dict[str, Any]] = []
        if result.boxes is not None:
            for box in result.boxes:
                class_name = DETECTOR_CLASS_TO_PROJECT_CLASS.get(
                    result.names[int(box.cls.item())]
                )
                if class_name is None:
                    continue
                x1, y1, x2, y2 = (
                    float(value) for value in box.xyxy[0].cpu().tolist()
                )
                width, height = x2 - x1, y2 - y1
                objects.append(
                    {
                        "object_id": frame_index * 1000 + len(objects),
                        "class": class_name,
                        "confidence": float(box.conf.item()),
                        "bbox": [x1, y1, x2, y2],
                        "tracking_id": None,
                        "features": {
                            "width_px": width,
                            "height_px": height,
                            "area_px2": width * height,
                            "center_x_px": (x1 + x2) / 2,
                            "center_y_px": (y1 + y2) / 2,
                            "aspect_ratio": width / height,
                        },
                    }
                )
        counts = Counter(item["class"] for item in objects)
        for item in objects:
            x1, y1, x2, y2 = item["bbox"]
            detection_rows.append(
                {
                    "frame_index": frame_index,
                    "class_name": item["class"],
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "confidence": item["confidence"],
                }
            )
        counts_by_frame.extend(
            {"frame_index": frame_index, "class_name": name, "count": count}
            for name, count in sorted(counts.items())
        )
        # This is the contract boundary between stages: detector objects,
        # semantic context, and scene predictions remain separately named.
        record = {
            "sequence_id": sequence_id,
            "frame_id": frame_index,
            "source_frame_id": image_path.name,
            "image_size": [int(image_rgb.shape[0]), int(image_rgb.shape[1])],
            "scene": predict_scene(image_rgb),
            "segmentation_context": {
                "model": "U-Net with pretrained ResNet-18 encoder",
                "predicted_class_areas": segmentation_context[image_path.stem],
            },
            "objects": objects,
            "safety_indicators": {
                "proximity_alert": False,
                "potential_risk": None,
                "events": [],
                "interpretation": "Tracking-stage safety indicators are not yet evaluated.",
            },
        }
        missing = required_record_fields - record.keys()
        if missing:
            raise ValueError(f"Frame record is missing schema fields: {sorted(missing)}")
        for item in objects:
            box = item["bbox"]
            if len(box) != 4 or box[2] <= box[0] or box[3] <= box[1]:
                raise ValueError(f"Invalid xyxy box in frame {frame_index}: {box}")
        frame_records.append(record)
        annotated = image_bgr.copy()
        for item in objects:
            x1, y1, x2, y2 = (int(round(value)) for value in item["bbox"])
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 220, 0), 2)
            cv2.putText(
                annotated,
                f"{item['class']} {item['confidence']:.2f}",
                (x1, max(18, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 220, 0),
                2,
            )
        if not cv2.imwrite(str(annotated_dir / image_path.name), annotated):
            raise OSError(f"Failed to write annotated image for {image_path.name}")

    # Write both compact tracker input and richer common-schema records; these
    # files intentionally serve different downstream consumers.
    detection_csv = output_dir / "frame_detections.csv"
    with detection_csv.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(
            destination,
            fieldnames=[
                "frame_index",
                "class_name",
                "x1",
                "y1",
                "x2",
                "y2",
                "confidence",
            ],
        )
        writer.writeheader()
        writer.writerows(detection_rows)
    with (output_dir / "object_counts.csv").open(
        "w", newline="", encoding="utf-8"
    ) as destination:
        writer = csv.DictWriter(
            destination, fieldnames=["frame_index", "class_name", "count"]
        )
        writer.writeheader()
        writer.writerows(counts_by_frame)
    with (output_dir / "frame_records.jsonl").open("w", encoding="utf-8") as destination:
        for record in frame_records:
            destination.write(json.dumps(record) + "\n")

    # The demo video keeps the same ordered frames as the CSV so tracker frame
    # indices refer to the correct images.
    first_image = cv2.imread(str(demo_image_paths[0]), cv2.IMREAD_COLOR)
    height, width = first_image.shape[:2]
    demo_video_path = output_dir / "camvid_object_demo.mp4"
    writer = cv2.VideoWriter(
        str(demo_video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        1.0,
        (width, height),
    )
    if not writer.isOpened():
        raise OSError(f"Could not create CamVid demo video: {demo_video_path}")
    try:
        for image_path in demo_image_paths:
            frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if frame is None or frame.shape[:2] != (height, width):
                raise ValueError(f"Unreadable frame or inconsistent dimensions: {image_path}")
            writer.write(frame)
    finally:
        writer.release()

    segmentation_report_path = output_dir / "camvid_segmentation_metrics.json"
    summary = {
        "camvid_test_sequence": sequence_id,
        "camvid_demo_frames_detected": len(frame_records),
        "mapped_demo_detections": len(detection_rows),
        "segmentation_metrics": str(segmentation_report_path),
        "visdrone_detection_evaluation": visdrone_metrics,
        # CamVid provides semantic masks here, not instance-level detection
        # boxes, so detection benchmark metrics are deliberately not fabricated.
        "camvid_detection_note": (
            "Semantic masks are not instance boxes; no CamVid detection mAP "
            "or instance-count MAE is reported."
        ),
        "traffic_movement_inputs": {
            "video": str(demo_video_path),
            "detections_csv": str(detection_csv),
            "frame_records_jsonl": str(output_dir / "frame_records.jsonl"),
            "schema": str(schema_path),
        },
    }
    (output_dir / "object_intelligence_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Detected {len(detection_rows)} mapped objects across "
        f"{len(frame_records)} CamVid demo frames."
    )
    return summary
