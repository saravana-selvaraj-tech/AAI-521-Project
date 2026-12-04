"""Associate detections across video frames and export track observations.

Boxes and footpoints remain in image-pixel coordinates unless an optional
image-to-world homography is provided. In that case, world coordinates, speed,
and heading use the homography's output units. The output labels transformed
speed as metres/second, so the supplied transform must be calibrated in metres;
without that calibration, leave it unset and retain pixel/second output.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence


BBox = tuple[float, float, float, float]

Homography = tuple[tuple[float, float, float], ...]


@dataclass(frozen=True)
class Detection:
    """One validated detection in pixel-space ``xyxy`` box coordinates.

    ``track_id`` is optional and is populated only when the detection represents
    labeled ground truth; tracker-generated IDs live on observations.
    """

    class_name: str
    bbox: BBox
    confidence: float = 1.0
    track_id: int | None = None

    def __post_init__(self) -> None:
        if not self.class_name.strip():
            raise ValueError("class_name must not be empty")
        if len(self.bbox) != 4 or not all(math.isfinite(value) for value in self.bbox):
            raise ValueError("bbox must contain four finite coordinates")
        x1, y1, x2, y2 = self.bbox
        if x2 <= x1 or y2 <= y1:
            raise ValueError("bbox must have positive width and height")
        if not math.isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be between 0 and 1")

@dataclass(frozen=True)
class TrackObservation:
    """One detection associated with a track at a specific video frame.

    ``x`` and ``y`` always store the image-space bottom-center point, while
    ``world_x`` and ``world_y`` are populated only when a homography is applied.
    """

    track_id: int
    frame_index: int
    class_name: str
    confidence: float
    bbox: BBox
    x: float
    y: float
    world_x: float | None
    world_y: float | None
    speed: float | None
    speed_unit: str
    direction_angle_deg: float | None

@dataclass
class _ActiveTrack:
    """Mutable state retained between consecutive tracker updates."""

    track_id: int
    class_name: str
    bbox: BBox
    frame_index: int
    history: list[TrackObservation] = field(default_factory=list)

def _bottom_center(box: BBox) -> tuple[float, float]:
    """Use the box footpoint as a more stable road-plane location than its center."""
    return (box[0] + box[2]) / 2, box[3]

def _box_iou(first: BBox, second: BBox) -> float:
    """Return IoU for two positive-area pixel-space boxes."""
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    if intersection == 0:
        return 0.0
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    return intersection / (first_area + second_area - intersection)

def _maximum_weight_assignment(weights: Sequence[Sequence[float]]) -> list[tuple[int, int]]:
    """Return a maximum-weight one-to-one assignment for a rectangular matrix.

    This is the Hungarian algorithm expressed as a minimum-cost problem by
    negating weights. Transposing tall matrices keeps its internal requirement
    (rows no greater than columns) valid; zero-weight matches are omitted.
    """
    row_count = len(weights)
    if row_count == 0:
        return []
    column_count = len(weights[0])
    if column_count == 0:
        return []
    if any(len(row) != column_count for row in weights):
        raise ValueError("assignment weights must form a rectangular matrix")

    transposed = row_count > column_count
    matrix = (
        [list(row) for row in zip(*weights)]
        if transposed
        else [list(row) for row in weights]
    )
    rows = len(matrix)
    columns = len(matrix[0])
    u = [0.0] * (rows + 1)
    v = [0.0] * (columns + 1)
    matched_row = [0] * (columns + 1)
    path = [0] * (columns + 1)

    for row in range(1, rows + 1):
        matched_row[0] = row
        current_column = 0
        minimum_cost = [math.inf] * (columns + 1)
        used = [False] * (columns + 1)
        while True:
            used[current_column] = True
            current_row = matched_row[current_column]
            delta = math.inf
            next_column = 0
            for column in range(1, columns + 1):
                if used[column]:
                    continue
                cost = -matrix[current_row - 1][column - 1]
                reduced_cost = cost - u[current_row] - v[column]
                if reduced_cost < minimum_cost[column]:
                    minimum_cost[column] = reduced_cost
                    path[column] = current_column
                if minimum_cost[column] < delta:
                    delta = minimum_cost[column]
                    next_column = column
            for column in range(columns + 1):
                if used[column]:
                    u[matched_row[column]] += delta
                    v[column] -= delta
                else:
                    minimum_cost[column] -= delta
            current_column = next_column
            if matched_row[current_column] == 0:
                break
        while True:
            previous_column = path[current_column]
            matched_row[current_column] = matched_row[previous_column]
            current_column = previous_column
            if current_column == 0:
                break

    assignments: list[tuple[int, int]] = []
    for column in range(1, columns + 1):
        if matched_row[column] == 0:
            continue
        row_index, column_index = matched_row[column] - 1, column - 1
        if transposed:
            row_index, column_index = column_index, row_index
        if weights[row_index][column_index] > 0:
            assignments.append((row_index, column_index))
    return assignments

def _validate_homography(matrix: Homography | None) -> Homography | None:
    """Check that the optional 3x3 projective transform is finite and invertible."""
    if matrix is None:
        return None
    if len(matrix) != 3 or any(len(row) != 3 for row in matrix):
        raise ValueError("world_transform must be a 3 by 3 homography")
    if not all(math.isfinite(value) for row in matrix for value in row):
        raise ValueError("world_transform values must be finite")
    # Normalize before computing the determinant to reduce overflow/underflow
    # risk; a homography is unchanged by multiplying every element by a scalar.
    scale = max(abs(value) for row in matrix for value in row)
    if scale == 0:
        raise ValueError("world_transform must be invertible")
    normalized = tuple(
        tuple(value / scale for value in row)
        for row in matrix
    )
    a, b, c = normalized[0]
    d, e, f = normalized[1]
    g, h, i = normalized[2]
    determinant = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if abs(determinant) < 1e-12:
        raise ValueError("world_transform must be invertible")
    return matrix

def _transform_point(
    point: tuple[float, float], matrix: Homography
) -> tuple[float, float]:
    """Project an image point through a homography using homogeneous division."""
    x, y = point
    denominator = matrix[2][0] * x + matrix[2][1] * y + matrix[2][2]
    if abs(denominator) < 1e-12:
        raise ValueError("world_transform maps a point to infinity")
    return (
        (matrix[0][0] * x + matrix[0][1] * y + matrix[0][2]) / denominator,
        (matrix[1][0] * x + matrix[1][1] * y + matrix[1][2]) / denominator,
    )

class IoUTracker:
    """Associate frame detections into tracks using motion-predicted IoU.

    Matching requires the same class and is globally one-to-one per frame.
    IoU is combined with normalized footpoint distance, and a track expires
    after the configured number of missed frames.
    """

    def __init__(
        self,
        fps: float,
        *,
        max_lost_frames: int = 8,
        iou_threshold: float = 0.1,
        max_center_distance: float = 1.5,
        world_transform: Homography | None = None,
    ) -> None:
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("fps must be a positive finite number")
        if max_lost_frames < 0:
            raise ValueError("max_lost_frames must be non-negative")
        if not 0 <= iou_threshold <= 1:
            raise ValueError("iou_threshold must be between 0 and 1")
        if not math.isfinite(max_center_distance) or max_center_distance <= 0:
            raise ValueError("max_center_distance must be a positive finite number")
        self.fps = fps
        self.max_lost_frames = max_lost_frames
        self.iou_threshold = iou_threshold
        self.max_center_distance = max_center_distance
        self.world_transform = _validate_homography(world_transform)
        self._active: dict[int, _ActiveTrack] = {}
        self._next_track_id = 1
        self._last_frame_index = -1

    def update(
        self, frame_index: int, detections: Sequence[Detection]
    ) -> list[TrackObservation]:
        if frame_index < 0 or frame_index <= self._last_frame_index:
            raise ValueError("frame_index must be non-negative and strictly increasing")
        self._last_frame_index = frame_index
        # Drop stale tracks before matching; keeping a short gap allows a track
        # to survive temporary detector misses without reusing its identity.
        self._active = {
            track_id: track
            for track_id, track in self._active.items()
            if frame_index - track.frame_index <= self.max_lost_frames + 1
        }

        tracks = list(self._active.values())
        weights = [
            [self._association_score(track, frame_index, detection) for detection in detections]
            for track in tracks
        ]
        # Global assignment avoids two detections independently claiming the
        # same track, unlike a greedy per-detection choice.
        assignments = _maximum_weight_assignment(weights)
        track_for_detection = {
            detection_index: tracks[track_index]
            for track_index, detection_index in assignments
        }
        observations: list[TrackObservation] = []

        for detection_index, detection in enumerate(detections):
            track = track_for_detection.get(detection_index)
            if track is None:
                track = _ActiveTrack(
                    track_id=self._next_track_id,
                    class_name=detection.class_name,
                    bbox=detection.bbox,
                    frame_index=frame_index,
                )
                self._next_track_id += 1
                self._active[track.track_id] = track

            observation = self._make_observation(track, detection, frame_index)
            track.bbox = detection.bbox
            track.frame_index = frame_index
            track.history.append(observation)
            observations.append(observation)
        return observations

    def _association_score(
        self, track: _ActiveTrack, frame_index: int, detection: Detection
    ) -> float:
        if track.class_name.casefold() != detection.class_name.casefold():
            return 0.0
        # Extrapolate the last observed footpoint with constant velocity when
        # history allows; early observations fall back to the last box.
        predicted_box = track.bbox
        if len(track.history) >= 2:
            previous, latest = track.history[-2], track.history[-1]
            elapsed = latest.frame_index - previous.frame_index
            if elapsed > 0:
                dx = (latest.x - previous.x) / elapsed * (frame_index - latest.frame_index)
                dy = (latest.y - previous.y) / elapsed * (frame_index - latest.frame_index)
                predicted_box = (
                    track.bbox[0] + dx,
                    track.bbox[1] + dy,
                    track.bbox[2] + dx,
                    track.bbox[3] + dy,
                )
        iou = _box_iou(predicted_box, detection.bbox)
        predicted_point = _bottom_center(predicted_box)
        detection_point = _bottom_center(detection.bbox)
        box_diagonal = max(
            math.hypot(
                predicted_box[2] - predicted_box[0],
                predicted_box[3] - predicted_box[1],
            ),
            1.0,
        )
        normalized_distance = math.dist(predicted_point, detection_point) / box_diagonal
        # Reject only when both overlap and distance evidence are weak; otherwise
        # combine them into a positive weight for the assignment solver.
        if iou < self.iou_threshold and normalized_distance > self.max_center_distance:
            return 0.0
        distance_score = max(0.0, 1.0 - normalized_distance / self.max_center_distance)
        return iou + 0.25 * distance_score

    def _make_observation(
        self, track: _ActiveTrack, detection: Detection, frame_index: int
    ) -> TrackObservation:
        """Create an observation and estimate motion from the previous point."""
        image_point = _bottom_center(detection.bbox)
        world_point = (
            _transform_point(image_point, self.world_transform)
            if self.world_transform is not None
            else None
        )
        # Compute motion consistently in one coordinate system. Without a
        # homography this is pixels/second; with one, the caller must calibrate
        # the matrix in metres because the output unit label is m/s.
        measurement_point = world_point or image_point
        previous = track.history[-1] if track.history else None
        speed: float | None = None
        direction: float | None = None
        if previous is not None:
            elapsed = (frame_index - previous.frame_index) / self.fps
            previous_image_point = (previous.x, previous.y)
            previous_point = previous_image_point
            if self.world_transform is not None:
                previous_point = _transform_point(
                    previous_image_point, self.world_transform
                )
            dx = measurement_point[0] - previous_point[0]
            dy = measurement_point[1] - previous_point[1]
            speed = math.hypot(dx, dy) / elapsed
            direction = math.degrees(math.atan2(dy, dx)) % 360
        return TrackObservation(
            track_id=track.track_id,
            frame_index=frame_index,
            class_name=detection.class_name,
            confidence=detection.confidence,
            bbox=detection.bbox,
            x=image_point[0],
            y=image_point[1],
            world_x=world_point[0] if world_point is not None else None,
            world_y=world_point[1] if world_point is not None else None,
            speed=speed,
            speed_unit="m/s" if self.world_transform is not None else "px/s",
            direction_angle_deg=direction,
        )

def read_detections_csv(path: str | Path) -> dict[int, list[Detection]]:
    """Read zero-based frame detections; ``track_id`` is optional for GT data.

    The CSV uses pixel-space ``xyxy`` columns. Errors include the physical row
    number so malformed handoff data can be traced to its source.
    """
    required = {"frame_index", "class_name", "x1", "y1", "x2", "y2"}
    detections: dict[int, list[Detection]] = defaultdict(list)
    with Path(path).open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"detections CSV is missing columns: {sorted(missing)}")
        for row_number, row in enumerate(reader, start=2):
            try:
                frame_index = int(row["frame_index"])
                if frame_index < 0:
                    raise ValueError("frame_index must be non-negative")
                track_id = int(row["track_id"]) if row.get("track_id", "").strip() else None
                detection = Detection(
                    class_name=row["class_name"].strip(),
                    bbox=(
                        float(row["x1"]),
                        float(row["y1"]),
                        float(row["x2"]),
                        float(row["y2"]),
                    ),
                    confidence=float(row.get("confidence") or 1.0),
                    track_id=track_id,
                )
            except (TypeError, ValueError) as error:
                raise ValueError(f"invalid detection on CSV row {row_number}: {error}") from error
            detections[frame_index].append(detection)
    return dict(detections)

def evaluate_mot(
    ground_truth: Mapping[int, Sequence[Detection]],
    predictions: Mapping[int, Sequence[TrackObservation]],
    *,
    iou_threshold: float = 0.5,
    switch_gap_frames: int = 1,
) -> dict[str, int | float | None]:
    """Compute frame-matched MOTA/IDF1, ID switches, and footpoint error.

    A per-frame IoU/class assignment supplies detection matches. IDF1 then uses
    a second global assignment over ground-truth/predicted identity co-occurrence
    counts. Position error is reported in pixels, independent of homography.
    """
    if not 0 <= iou_threshold <= 1:
        raise ValueError("iou_threshold must be between 0 and 1")
    if switch_gap_frames < 1:
        raise ValueError("switch_gap_frames must be at least 1")

    true_positives = false_positives = false_negatives = identity_switches = 0
    position_errors: list[float] = []
    last_identity: dict[int, tuple[int, int]] = {}
    identity_pair_counts: Counter[tuple[int, int]] = Counter()
    total_ground_truth = sum(len(items) for items in ground_truth.values())
    total_predictions = sum(len(items) for items in predictions.values())

    for frame_index in sorted(set(ground_truth) | set(predictions)):
        actual = list(ground_truth.get(frame_index, ()))
        predicted = list(predictions.get(frame_index, ()))
        if any(item.track_id is None for item in actual):
            raise ValueError("every ground-truth detection must include track_id")
        # Only same-class boxes meeting the IoU threshold can be matched; zero
        # weights represent forbidden pairs to the assignment routine.
        weights = [
            [
                _box_iou(actual_item.bbox, predicted_item.bbox)
                if actual_item.class_name.casefold() == predicted_item.class_name.casefold()
                and _box_iou(actual_item.bbox, predicted_item.bbox) >= iou_threshold
                else 0.0
                for predicted_item in predicted
            ]
            for actual_item in actual
        ]
        assignments = _maximum_weight_assignment(weights)
        true_positives += len(assignments)
        false_negatives += len(actual) - len(assignments)
        false_positives += len(predicted) - len(assignments)
        for actual_index, predicted_index in assignments:
            actual_item = actual[actual_index]
            predicted_item = predicted[predicted_index]
            ground_truth_id = actual_item.track_id
            previous = last_identity.get(ground_truth_id)
            identity_pair_counts[(ground_truth_id, predicted_item.track_id)] += 1
            if (
                previous is not None
                and frame_index - previous[1] <= switch_gap_frames
                and previous[0] != predicted_item.track_id
            ):
                identity_switches += 1
            last_identity[ground_truth_id] = (predicted_item.track_id, frame_index)
            position_errors.append(
                math.dist(
                    _bottom_center(actual_item.bbox),
                    _bottom_center(predicted_item.bbox),
                )
            )

    denominator = total_ground_truth
    mota = (
        1.0 - (false_negatives + false_positives + identity_switches) / denominator
        if denominator
        else None
    )
    precision = (
        true_positives / (true_positives + false_positives)
        if true_positives + false_positives
        else None
    )
    recall = true_positives / (true_positives + false_negatives) if denominator else None
    # IDF1 scores whole-track identity consistency, so maximize accumulated
    # frame matches for each GT/predicted identity pair across the sequence.
    ground_truth_ids = sorted({item.track_id for items in ground_truth.values() for item in items})
    predicted_ids = sorted({item.track_id for items in predictions.values() for item in items})
    identity_weights = [
        [identity_pair_counts[(gt_id, predicted_id)] for predicted_id in predicted_ids]
        for gt_id in ground_truth_ids
    ]
    identity_assignments = _maximum_weight_assignment(identity_weights)
    id_true_positives = sum(identity_weights[row][column] for row, column in identity_assignments)
    id_false_negatives = total_ground_truth - id_true_positives
    id_false_positives = total_predictions - id_true_positives
    id_denominator = 2 * id_true_positives + id_false_positives + id_false_negatives
    idf1 = 2 * id_true_positives / id_denominator if id_denominator else None
    return {
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "identity_switches": identity_switches,
        "id_true_positives": id_true_positives,
        "id_false_positives": id_false_positives,
        "id_false_negatives": id_false_negatives,
        "idf1": idf1,
        "mota": mota,
        "precision": precision,
        "recall": recall,
        "mean_position_error_px": (
            sum(position_errors) / len(position_errors) if position_errors else None
        ),
    }

def _observation_row(item: TrackObservation) -> dict[str, int | float | str | None]:
    """Flatten the typed observation into the stable CSV column contract."""
    return {
        "frame_index": item.frame_index,
        "track_id": item.track_id,
        "class_name": item.class_name,
        "confidence": item.confidence,
        "x1": item.bbox[0],
        "y1": item.bbox[1],
        "x2": item.bbox[2],
        "y2": item.bbox[3],
        "x": item.x,
        "y": item.y,
        "world_x": item.world_x,
        "world_y": item.world_y,
        "speed": item.speed,
        "speed_unit": item.speed_unit,
        "direction_angle_deg": item.direction_angle_deg,
    }

def _write_csv(
    path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, object]]
) -> None:
    """Write a header-first CSV so even empty result sets retain their schema."""
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

def _draw_tracks(
    cv2: object,
    frame: object,
    observations: Sequence[TrackObservation],
    events: Sequence[Mapping[str, int | float | str]],
) -> None:
    """Draw current-frame boxes and proximity links onto an OpenCV frame."""
    by_id = {item.track_id: item for item in observations}
    for item in observations:
        x1, y1, x2, y2 = (int(round(value)) for value in item.bbox)
        color = (
            (37 * item.track_id) % 255,
            (97 * item.track_id) % 255,
            (173 * item.track_id) % 255,
        )
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{item.class_name} ID:{item.track_id}"
        cv2.putText(
            frame,
            label,
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
        )
    for event in events:
        pedestrian = by_id[event["pedestrian_track_id"]]
        vehicle = by_id[event["vehicle_track_id"]]
        pedestrian_point = (int(round(pedestrian.x)), int(round(pedestrian.y)))
        vehicle_point = (int(round(vehicle.x)), int(round(vehicle.y)))
        cv2.line(frame, pedestrian_point, vehicle_point, (0, 0, 255), 3)
        cv2.putText(
            frame,
            "PROXIMITY",
            pedestrian_point,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            2,
        )

def _draw_trajectory(
    cv2: object, frame: object, observations: Sequence[TrackObservation]
) -> None:
    """Draw each track's observed image-space footpoint path on one frame."""
    points_by_track: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for item in observations:
        points_by_track[item.track_id].append(
            (int(round(item.x)), int(round(item.y)))
        )
    for track_id, points in points_by_track.items():
        color = (
            (37 * track_id) % 255,
            (97 * track_id) % 255,
            (173 * track_id) % 255,
        )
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

def _read_homography(path: Path | None) -> Homography | None:
    """Parse the JSON matrix and apply the same validation as the public API."""
    if path is None:
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("homography JSON must contain a 3 by 3 array")
    matrix = tuple(tuple(float(value) for value in row) for row in raw)
    return _validate_homography(matrix)

def read_homography(path: str | Path | None) -> Homography | None:
    """Load and validate an optional image-to-world homography JSON file."""
    return _read_homography(Path(path) if path is not None else None)

def track_video(
    video_path: str | Path,
    detections_csv: str | Path,
    output_dir: str | Path,
    *,
    max_lost_frames: int = 8,
    world_transform: Homography | None = None,
    ground_truth_csv: str | Path | None = None,
    annotate: bool = True,
) -> dict[str, object]:
    """Assign track IDs and write tracking artifacts for the full input video.

    Detection rows and source-video frames are matched by zero-based frame
    index. The routine validates that all references fall within the video,
    releases capture/writer resources even on failure, and writes optional
    benchmark metrics only when ground-truth track IDs are supplied.
    """
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError("Video processing requires OpenCV; install opencv-python.") from error

    video_path = Path(video_path)
    detections_csv = Path(detections_csv)
    output_dir = Path(output_dir)
    if not video_path.is_file():
        raise FileNotFoundError(f"video does not exist: {video_path}")
    if not detections_csv.is_file():
        raise FileNotFoundError(f"detections CSV does not exist: {detections_csv}")
    detections_by_frame = read_detections_csv(detections_csv)
    ground_truth = read_detections_csv(ground_truth_csv) if ground_truth_csv else None
    if ground_truth is not None and any(
        item.track_id is None
        for items in ground_truth.values()
        for item in items
    ):
        raise ValueError("every ground-truth detection must include track_id")
    output_dir.mkdir(parents=True, exist_ok=True)
    annotated_path = output_dir / "annotated_tracking.mp4" if annotate else None
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise OSError(f"could not open video: {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(fps) or fps <= 0:
        capture.release()
        raise ValueError(f"video reports invalid FPS: {fps}")

    # Initialize the tracker once FPS and the actual video stream are known.
    # Rows with no detections still update the tracker, allowing tracks to age.
    tracker = None
    observations: list[TrackObservation] = []
    count_rows: list[dict[str, int | str]] = []
    writer = None
    last_frame = None
    frame_count = 0
    classes = sorted({item.class_name for items in detections_by_frame.values() for item in items})
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            last_frame = frame.copy()
            if tracker is None:
                tracker = IoUTracker(
                    fps,
                    max_lost_frames=max_lost_frames,
                    world_transform=world_transform,
                )
            current = tracker.update(frame_count, detections_by_frame.get(frame_count, ()))
            observations.extend(current)
            count_rows.extend(
                {
                    "frame_index": frame_count,
                    "class_name": class_name,
                    "count": sum(item.class_name == class_name for item in current),
                }
                for class_name in classes
            )
            if writer is None and annotated_path is not None:
                height, width = frame.shape[:2]
                writer = cv2.VideoWriter(
                    str(annotated_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (width, height),
                )
                if not writer.isOpened():
                    raise OSError(f"could not create annotated video: {annotated_path}")
            if writer is not None:
                _draw_tracks(cv2, frame, current, ())
                writer.write(frame)
            frame_count += 1
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    if frame_count == 0:
        raise ValueError(f"video contains no readable frames: {video_path}")
    # Catch off-by-one or mismatched-video handoffs before writing final reports.
    for label, grouped in (("detections", detections_by_frame), ("ground truth", ground_truth or {})):
        outside = sorted(index for index in grouped if index >= frame_count)
        if outside:
            raise ValueError(f"{label} reference frame indices outside the video: {outside[:10]}")

    # Keep one row per observed object/frame; count rows include every known
    # class for every frame, including zero counts.
    track_fields = [
        "frame_index", "track_id", "class_name", "confidence", "x1", "y1", "x2", "y2",
        "x", "y", "world_x", "world_y", "speed", "speed_unit", "direction_angle_deg",
    ]
    track_rows = [_observation_row(item) for item in observations]
    tracks_path = output_dir / "tracks.csv"
    counts_path = output_dir / "object_counts.csv"
    _write_csv(tracks_path, track_fields, track_rows)
    _write_csv(counts_path, ["frame_index", "class_name", "count"], count_rows)

    trajectory_path = None
    if observations and last_frame is not None:
        trajectory_path = output_dir / "trajectory_visualization.jpg"
        _draw_trajectory(cv2, last_frame, observations)
        if not cv2.imwrite(str(trajectory_path), last_frame):
            raise OSError(f"could not write trajectory visualization: {trajectory_path}")

    summary: dict[str, object] = {
        "video": str(video_path),
        "detections_csv": str(detections_csv),
        "frames_processed": frame_count,
        "fps": fps,
        "detections_processed": len(observations),
        "unique_tracks": len({item.track_id for item in observations}),
        "speed_unit": "m/s" if world_transform is not None else "px/s",
        "world_transform_applied": world_transform is not None,
        "outputs": {
            "tracks": str(tracks_path),
            "counts": str(counts_path),
            "annotated_video": str(annotated_path) if annotated_path else None,
            "trajectory_visualization": str(trajectory_path) if trajectory_path else None,
        },
    }
    # Benchmark values are omitted rather than guessed when no labeled tracks
    # are available.
    if ground_truth is not None:
        prediction_frames: dict[int, list[TrackObservation]] = defaultdict(list)
        for item in observations:
            prediction_frames[item.frame_index].append(item)
        summary["tracking_metrics"] = evaluate_mot(ground_truth, prediction_frames)
        metrics_path = output_dir / "tracking_metrics.json"
        metrics_path.write_text(json.dumps(summary["tracking_metrics"], indent=2) + "\n", encoding="utf-8")
        summary["outputs"]["tracking_metrics"] = str(metrics_path)
    summary_path = output_dir / "tracking_summary.json"
    summary["outputs"]["tracking_summary"] = str(summary_path)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
