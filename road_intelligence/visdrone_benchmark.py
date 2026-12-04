"""Run class-mapped detection and tracking diagnostics on VisDrone-MOT.

The runner uses a supplied YOLO detector and the project IoU tracker. VisDrone
categories are mapped to the smaller shared project vocabulary, so these
validation numbers are transparent project diagnostics, not official challenge
scores.
"""

from __future__ import annotations

import csv
import json
import math
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import torch

from .object_detection import (
    DETECTOR_CLASS_TO_PROJECT_CLASS,
    VISDRONE_CATEGORY_TO_CLASS,
    box_iou,
)
from .tracking import Detection, IoUTracker, TrackObservation, evaluate_mot


VISDRONE_MOT_CATEGORY_TO_CLASS = VISDRONE_CATEGORY_TO_CLASS


def read_visdrone_mot_annotations(
    path: str | Path,
) -> tuple[
    dict[int, list[Detection]],
    dict[int, list[tuple[float, float, float, float]]],
    dict[str, int],
]:
    """Read sequence labels, returning valid targets and unscored regions.

    VisDrone-MOT rows contain frame, identity, ``x,y,w,h``, score, category,
    truncation and occlusion. Frame numbers are converted to zero-based indices.
    Unsupported categories are treated as unscored regions so they do not
    inflate false-positive counts in this mapped-category diagnostic.
    """
    annotation_path = Path(path)
    if not annotation_path.is_file():
        raise FileNotFoundError(f"Missing VisDrone-MOT annotation file: {annotation_path}")

    ground_truth: dict[int, list[Detection]] = defaultdict(list)
    ignored_boxes: dict[int, list[tuple[float, float, float, float]]] = defaultdict(list)
    counts = Counter()
    for line_number, line in enumerate(
        annotation_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        values = [value.strip() for value in line.split(",")]
        if len(values) != 10:
            raise ValueError(
                f"Expected 10 VisDrone-MOT columns at {annotation_path}:{line_number}"
            )
        try:
            frame_number = int(values[0])
            track_id = int(values[1])
            left, top, width, height = (float(value) for value in values[2:6])
            score = int(values[6])
            category = int(values[7])
        except ValueError as error:
            raise ValueError(
                f"Invalid VisDrone-MOT row at {annotation_path}:{line_number}"
            ) from error
        if frame_number < 1 or track_id < 0:
            raise ValueError(
                f"Invalid frame or track ID at {annotation_path}:{line_number}"
            )
        if score not in {0, 1}:
            raise ValueError(
                f"Invalid VisDrone-MOT score at {annotation_path}:{line_number}"
            )
        if width <= 0 or height <= 0 or not all(
            math.isfinite(value) for value in (left, top, width, height)
        ):
            counts["invalid_rows"] += 1
            continue

        frame_index = frame_number - 1
        bbox = (left, top, left + width, top + height)
        class_name = VISDRONE_MOT_CATEGORY_TO_CLASS.get(category)
        if score == 0:
            ignored_boxes[frame_index].append(bbox)
            counts["ignored_rows"] += 1
        elif class_name is None:
            ignored_boxes[frame_index].append(bbox)
            counts["unsupported_rows"] += 1
        else:
            ground_truth[frame_index].append(
                Detection(class_name, bbox, track_id=track_id)
            )
            counts["mapped_rows"] += 1

    return dict(ground_truth), dict(ignored_boxes), dict(counts)


def _filter_ignored_predictions(
    ground_truth: list[Detection],
    predictions: list[TrackObservation],
    ignored_boxes: list[tuple[float, float, float, float]],
    iou_threshold: float,
) -> list[TrackObservation]:
    """Exclude predictions on unscored regions unless they overlap a target."""
    filtered = []
    for prediction in predictions:
        overlaps_target = any(
            box_iou(list(prediction.bbox), list(target.bbox)) >= iou_threshold
            for target in ground_truth
        )
        overlaps_ignored = any(
            box_iou(list(prediction.bbox), list(box)) >= iou_threshold
            for box in ignored_boxes
        )
        if overlaps_target or not overlaps_ignored:
            filtered.append(prediction)
    return filtered


def _write_tracking_preview(
    image_path: Path,
    observations: list[TrackObservation],
    output_path: Path,
) -> None:
    """Write one annotated frame from the selected validation sequence."""
    frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if frame is None:
        raise OSError(f"Could not read VisDrone preview frame: {image_path}")
    for item in observations:
        x1, y1, x2, y2 = (int(round(value)) for value in item.bbox)
        color = (
            (37 * item.track_id) % 255,
            (97 * item.track_id) % 255,
            (173 * item.track_id) % 255,
        )
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            f"{item.class_name} ID:{item.track_id}",
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
        )
    if not cv2.imwrite(str(output_path), frame):
        raise OSError(f"Could not write VisDrone tracking preview: {output_path}")


def _write_trajectory_preview(
    image_path: Path,
    observations: list[TrackObservation],
    output_path: Path,
) -> None:
    """Draw the longest observed image-space tracks on a final sequence frame."""
    frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if frame is None:
        raise OSError(f"Could not read VisDrone trajectory frame: {image_path}")
    by_track: dict[int, list[TrackObservation]] = defaultdict(list)
    for item in observations:
        by_track[item.track_id].append(item)
    longest_tracks = sorted(
        by_track.items(), key=lambda entry: len(entry[1]), reverse=True
    )[:15]
    for track_id, track in longest_tracks:
        track.sort(key=lambda item: item.frame_index)
        points = [(int(round(item.x)), int(round(item.y))) for item in track]
        color = ((37 * track_id) % 255, (97 * track_id) % 255, (173 * track_id) % 255)
        for start, end in zip(points, points[1:]):
            cv2.line(frame, start, end, color, 2)
        if points:
            cv2.putText(
                frame,
                f"ID:{track_id}",
                points[-1],
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
            )
    if not cv2.imwrite(str(output_path), frame):
        raise OSError(f"Could not write VisDrone trajectory preview: {output_path}")


def run_visdrone_mot_benchmark(
    detector: Any,
    dataset_root: str | Path,
    output_dir: str | Path,
    *,
    device: torch.device,
    image_size: int = 640,
    confidence: float = 0.25,
    nms_iou: float = 0.45,
    match_iou: float = 0.5,
    max_detections: int = 1000,
    max_lost_frames: int = 8,
    batch_size: int = 8,
    fps: float = 30.0,
    preview_sequence: str = "uav0000137_00458_v",
) -> dict[str, Any]:
    """Run the detector and tracker across all annotated VisDrone-MOT sequences."""
    root = Path(dataset_root).expanduser()
    sequences_dir = root / "sequences"
    annotations_dir = root / "annotations"
    if not sequences_dir.is_dir() or not annotations_dir.is_dir():
        raise FileNotFoundError(
            f"Expected VisDrone-MOT sequences/ and annotations/ under {root}"
        )
    if batch_size < 1 or max_detections < 1 or max_lost_frames < 0 or fps <= 0:
        raise ValueError(
            "batch_size, max_detections and fps must be positive; "
            "max_lost_frames must be non-negative"
        )

    annotation_files = sorted(annotations_dir.glob("*.txt"))
    if not annotation_files:
        raise ValueError(f"No VisDrone-MOT annotations found in {annotations_dir}")
    sequence_names = [path.stem for path in annotation_files]
    if preview_sequence not in sequence_names:
        preview_sequence = sequence_names[0]

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    global_ground_truth: dict[int, list[Detection]] = {}
    global_predictions: dict[int, list[TrackObservation]] = {}
    per_sequence: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    next_frame_offset = 0
    next_ground_truth_id = 0
    next_prediction_id = 0
    total_images = 0
    total_inference_seconds = 0.0
    total_annotation_counts: Counter[str] = Counter()
    preview_data: tuple[Path, list[TrackObservation], Path, list[TrackObservation]] | None = None
    wall_start = time.perf_counter()

    for annotation_path in annotation_files:
        sequence_name = annotation_path.stem
        sequence_dir = sequences_dir / sequence_name
        if not sequence_dir.is_dir():
            raise FileNotFoundError(f"Missing VisDrone-MOT sequence: {sequence_dir}")
        frame_paths = sorted(
            (
                path
                for path in sequence_dir.iterdir()
                if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
            ),
            key=lambda path: int(path.stem),
        )
        if not frame_paths:
            raise ValueError(f"No frames found in VisDrone-MOT sequence {sequence_dir}")
        numbered_frames = [(int(path.stem) - 1, path) for path in frame_paths]
        if numbered_frames[0][0] < 0 or len({index for index, _ in numbered_frames}) != len(
            numbered_frames
        ):
            raise ValueError(f"Invalid frame filenames in sequence {sequence_name}")

        ground_truth, ignored_boxes, annotation_counts = read_visdrone_mot_annotations(
            annotation_path
        )
        available_frame_indices = {index for index, _ in numbered_frames}
        missing_frames = sorted(set(ground_truth) - available_frame_indices)
        if missing_frames:
            raise ValueError(
                f"Ground-truth frames have no image in {sequence_name}: {missing_frames[:10]}"
            )
        total_annotation_counts.update(annotation_counts)

        tracker = IoUTracker(fps=fps, max_lost_frames=max_lost_frames)
        predictions: dict[int, list[TrackObservation]] = {}
        all_sequence_observations: list[TrackObservation] = []
        observations_by_frame: dict[int, list[TrackObservation]] = {}
        sequence_inference_seconds = 0.0

        for batch_start in range(0, len(numbered_frames), batch_size):
            batch = numbered_frames[batch_start : batch_start + batch_size]
            inference_start = time.perf_counter()
            results = detector.predict(
                source=[str(path) for _, path in batch],
                imgsz=image_size,
                conf=confidence,
                iou=nms_iou,
                max_det=max_detections,
                device=str(device),
                verbose=False,
            )
            elapsed = time.perf_counter() - inference_start
            sequence_inference_seconds += elapsed
            total_inference_seconds += elapsed
            if len(results) != len(batch):
                raise RuntimeError(
                    f"Detector returned {len(results)} results for {len(batch)} frames"
                )

            for (frame_index, _), result in zip(batch, results):
                detections: list[Detection] = []
                if result.boxes is not None:
                    for box in result.boxes:
                        class_name = DETECTOR_CLASS_TO_PROJECT_CLASS.get(
                            result.names[int(box.cls.item())]
                        )
                        if class_name is None:
                            continue
                        coordinates = [
                            float(value) for value in box.xyxy[0].cpu().tolist()
                        ]
                        if len(coordinates) != 4:
                            raise ValueError("Detector produced a box with invalid coordinates")
                        bbox = (
                            coordinates[0],
                            coordinates[1],
                            coordinates[2],
                            coordinates[3],
                        )
                        detections.append(
                            Detection(
                                class_name,
                                bbox,
                                confidence=float(box.conf.item()),
                            )
                        )
                observations = tracker.update(frame_index, detections)
                observations_by_frame[frame_index] = observations
                all_sequence_observations.extend(observations)
                frame_ground_truth = ground_truth.get(frame_index, [])
                scored_observations = _filter_ignored_predictions(
                    frame_ground_truth,
                    observations,
                    ignored_boxes.get(frame_index, []),
                    match_iou,
                )
                predictions[frame_index] = scored_observations

        sequence_metrics = evaluate_mot(
            ground_truth,
            predictions,
            iou_threshold=match_iou,
        )
        per_sequence.append(
            {
                "sequence": sequence_name,
                "frames": len(frame_paths),
                "mapped_ground_truth_instances": sum(map(len, ground_truth.values())),
                "scored_predictions": sum(map(len, predictions.values())),
                "ignored_annotation_rows": annotation_counts.get("ignored_rows", 0),
                "unsupported_annotation_rows": annotation_counts.get(
                    "unsupported_rows", 0
                ),
                "inference_seconds": sequence_inference_seconds,
                "metrics": sequence_metrics,
            }
        )

        for frame_index in sorted(set(ground_truth) | set(predictions)):
            global_frame_index = next_frame_offset + frame_index
            global_ground_truth[global_frame_index] = [
                replace(item, track_id=item.track_id + next_ground_truth_id)
                for item in ground_truth.get(frame_index, [])
                if item.track_id is not None
            ]
            global_predictions[global_frame_index] = [
                replace(
                    item,
                    frame_index=global_frame_index,
                    track_id=item.track_id + next_prediction_id,
                )
                for item in predictions.get(frame_index, [])
            ]
            for item in predictions.get(frame_index, []):
                prediction_rows.append(
                    {
                        "sequence": sequence_name,
                        "frame_index": frame_index,
                        "track_id": item.track_id,
                        "class_name": item.class_name,
                        "confidence": item.confidence,
                        "x1": item.bbox[0],
                        "y1": item.bbox[1],
                        "x2": item.bbox[2],
                        "y2": item.bbox[3],
                    }
                )

        next_ground_truth_id += (
            max(
                (
                    item.track_id
                    for items in ground_truth.values()
                    for item in items
                    if item.track_id is not None
                ),
                default=-1,
            )
            + 1
        )
        next_prediction_id += (
            max((item.track_id for item in all_sequence_observations), default=0) + 1
        )

        if sequence_name == preview_sequence:
            preview_frame_index, preview_frame_path = numbered_frames[
                len(numbered_frames) // 2
            ]
            preview_data = (
                preview_frame_path,
                observations_by_frame.get(preview_frame_index, []),
                frame_paths[-1],
                all_sequence_observations,
            )
        next_frame_offset += max(index for index, _ in numbered_frames) + 1
        total_images += len(frame_paths)

    overall_metrics = evaluate_mot(
        global_ground_truth,
        global_predictions,
        iou_threshold=match_iou,
    )
    if preview_data is None:
        raise RuntimeError("No VisDrone-MOT preview sequence was processed")
    tracking_preview = destination / "visdrone_mot_tracking_preview.jpg"
    trajectory_preview = destination / "visdrone_mot_trajectories.jpg"
    _write_tracking_preview(preview_data[0], preview_data[1], tracking_preview)
    _write_trajectory_preview(preview_data[2], preview_data[3], trajectory_preview)

    tracks_path = destination / "visdrone_mot_tracks.csv"
    with tracks_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=[
                "sequence",
                "frame_index",
                "track_id",
                "class_name",
                "confidence",
                "x1",
                "y1",
                "x2",
                "y2",
            ],
        )
        writer.writeheader()
        writer.writerows(prediction_rows)

    inference_fps = (
        total_images / total_inference_seconds if total_inference_seconds else None
    )
    summary: dict[str, Any] = {
        "status": "evaluated",
        "dataset": "VisDrone2019-MOT-val",
        "sequences_evaluated": len(per_sequence),
        "frames_evaluated": total_images,
        "mapped_ground_truth_instances": total_annotation_counts.get("mapped_rows", 0),
        "ignored_annotation_rows": total_annotation_counts.get("ignored_rows", 0),
        "unsupported_annotation_rows": total_annotation_counts.get(
            "unsupported_rows", 0
        ),
        "invalid_annotation_rows": total_annotation_counts.get("invalid_rows", 0),
        "model": "Supplied YOLO detector mapped to project road-user classes",
        "tracker": "IoUTracker",
        "device": str(device),
        "confidence_threshold": confidence,
        "max_detections_per_frame": max_detections,
        "match_iou_threshold": match_iou,
        "nms_iou_threshold": nms_iou,
        "nominal_fps_for_motion_fields": fps,
        "inference_seconds": total_inference_seconds,
        "inference_frames_per_second": inference_fps,
        "wall_seconds": time.perf_counter() - wall_start,
        "metrics": overall_metrics,
        "per_sequence": per_sequence,
        "protocol_note": (
            "Class-mapped project diagnostic using MOTA, IDF1, identity switches, "
            "precision, recall, and footpoint error at IoU >= 0.5. VisDrone "
            "categories outside the shared vocabulary and their overlapping "
            "predictions are excluded. This is not the official VisDrone "
            "evaluation toolkit; HOTA and official ignored-region scoring are "
            "not reported."
        ),
        "artifacts": {
            "tracks_csv": str(tracks_path),
            "tracking_preview": str(tracking_preview),
            "trajectory_preview": str(trajectory_preview),
        },
    }
    summary_path = destination / "visdrone_mot_metrics.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
