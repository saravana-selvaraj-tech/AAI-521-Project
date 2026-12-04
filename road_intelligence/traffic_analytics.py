"""Derive movement indicators and integrate stage outputs.

The analytics operate on tracker footpoints and configured polygons in image
coordinates. Proximity and heading changes are screening indicators only; they
are not calibrated collision-risk predictions. Per-frame records preserve the
detection-stage schema and add tracking and movement fields.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Mapping, Sequence

from .tracking import TrackObservation, _write_csv


def proximity_events(
    frame_index: int,
    observations: Sequence[TrackObservation],
    *,
    threshold_px: float = 50.0,
    pedestrian_classes: frozenset[str] = frozenset(
        {"pedestrian", "person", "people"}
    ),
    vehicle_classes: frozenset[str] = frozenset(
        {"car", "truck", "bus", "van", "motorcycle", "motorbike", "bicycle", "bike"}
    ),
) -> list[dict[str, int | float | str]]:
    """Flag close pedestrian/vehicle footpoint pairs in image space, not risk.

    Euclidean distance is measured between bottom-center points in pixels. The
    configured threshold therefore depends on camera scale and perspective and
    must not be interpreted as a physical safety distance.
    """
    if not math.isfinite(threshold_px) or threshold_px <= 0:
        raise ValueError("threshold_px must be a positive finite number")
    pedestrians = [
        item
        for item in observations
        if item.class_name.casefold() in pedestrian_classes
    ]
    vehicles = [
        item for item in observations if item.class_name.casefold() in vehicle_classes
    ]
    events: list[dict[str, int | float | str]] = []
    for pedestrian in pedestrians:
        for vehicle in vehicles:
            distance = math.dist((pedestrian.x, pedestrian.y), (vehicle.x, vehicle.y))
            if distance <= threshold_px:
                events.append(
                    {
                        "frame_index": frame_index,
                        "pedestrian_track_id": pedestrian.track_id,
                        "vehicle_track_id": vehicle.track_id,
                        "distance_px": distance,
                        "threshold_px": threshold_px,
                        "indicator": "image_space_proximity",
                    }
                )
    return events

def abrupt_direction_change_events(
    observations: Sequence[TrackObservation],
    *,
    angle_threshold_deg: float = 60.0,
    min_speed_px_s: float = 5.0,
) -> list[dict[str, int | float | str]]:
    """Flag large consecutive image-space heading changes, not collisions.

    Only adjacent-frame observations with defined headings and sufficient speed
    are compared; filtering low-speed observations reduces noisy angle changes
    when an object is nearly stationary.
    """
    if not 0 < angle_threshold_deg <= 180:
        raise ValueError("angle_threshold_deg must be in (0, 180]")
    if not math.isfinite(min_speed_px_s) or min_speed_px_s < 0:
        raise ValueError("min_speed_px_s must be finite and non-negative")
    tracks: dict[int, list[TrackObservation]] = defaultdict(list)
    for item in observations:
        tracks[item.track_id].append(item)
    events: list[dict[str, int | float | str]] = []
    for track_id, history in tracks.items():
        history.sort(key=lambda item: item.frame_index)
        for previous, current in zip(history, history[1:]):
            if current.frame_index != previous.frame_index + 1:
                continue
            if previous.direction_angle_deg is None or current.direction_angle_deg is None:
                continue
            if min(previous.speed or 0.0, current.speed or 0.0) < min_speed_px_s:
                continue
            # Wrap angular difference into [0, 180], so a change from 359 to 1
            # degrees is treated as 2 degrees rather than 358 degrees.
            change = abs((current.direction_angle_deg - previous.direction_angle_deg + 180) % 360 - 180)
            if change >= angle_threshold_deg:
                events.append({
                    "frame_index": current.frame_index,
                    "track_id": track_id,
                    "angle_change_deg": change,
                    "indicator": "abrupt_image_space_direction_change",
                })
    return events

def _point_in_polygon(point: tuple[float, float], polygon: Sequence[tuple[float, float]]) -> bool:
    """Return whether an image-space point lies inside a configured polygon.

    The ray-crossing test toggles the inside state whenever a horizontal ray
    from the point crosses a polygon edge.
    """
    x, y = point
    inside = False
    previous_x, previous_y = polygon[-1]
    for current_x, current_y in polygon:
        crosses_y = (current_y > y) != (previous_y > y)
        if crosses_y:
            intersection_x = (previous_x - current_x) * (y - current_y) / (previous_y - current_y) + current_x
            if x < intersection_x:
                inside = not inside
        previous_x, previous_y = current_x, current_y
    return inside

def _validate_regions(
    regions: Mapping[str, Sequence[tuple[float, float]]]
) -> None:
    """Reject invalid polygons before processing the video."""
    for name, polygon in regions.items():
        if not name.strip() or len(polygon) < 3:
            raise ValueError("Each configured region needs a name and at least three points")
        if any(len(point) != 2 or not all(math.isfinite(value) for value in point) for point in polygon):
            raise ValueError(f"Region {name!r} contains a non-finite or malformed point")

def region_occupancy_rows(
    frame_index: int,
    observations: Sequence[TrackObservation],
    regions: Mapping[str, Sequence[tuple[float, float]]],
) -> list[dict[str, int | str]]:
    """Count tracked road users by class inside each configured image polygon."""
    occupancy: Counter[tuple[str, str]] = Counter()
    for item in observations:
        for name, polygon in regions.items():
            if _point_in_polygon((item.x, item.y), polygon):
                occupancy[(name, item.class_name)] += 1
    return [
        {"frame_index": frame_index, "region": name, "class_name": class_name, "count": count}
        for (name, class_name), count in sorted(occupancy.items())
    ]

def region_transition_events(
    frame_index: int,
    observations: Sequence[TrackObservation],
    regions: Mapping[str, Sequence[tuple[float, float]]],
    previous_regions: dict[int, set[str]],
) -> list[dict[str, int | str]]:
    """Record track entry/exit transitions for configured polygons.

    ``previous_regions`` is updated in place so the caller can carry each
    track's membership state from one frame to the next.
    """
    events: list[dict[str, int | str]] = []
    for item in observations:
        current_regions = {
            name for name, polygon in regions.items()
            if _point_in_polygon((item.x, item.y), polygon)
        }
        for name in sorted(current_regions - previous_regions.get(item.track_id, set())):
            events.append({"frame_index": frame_index, "track_id": item.track_id, "region": name, "event": "entered"})
        for name in sorted(previous_regions.get(item.track_id, set()) - current_regions):
            events.append({"frame_index": frame_index, "track_id": item.track_id, "region": name, "event": "exited"})
        previous_regions[item.track_id] = current_regions
    return events

def _load_common_records(
    records_path: str | Path, schema_path: str | Path
) -> dict[int, dict[str, object]]:
    """Load frame JSONL and validate its schema and cross-stage data contract.

    Validation is intentionally performed before integration so invalid boxes,
    IDs, confidence values, or scene metadata cannot be silently rewritten as
    apparently valid combined records.
    """
    schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
    required = schema.get("required")
    if not isinstance(required, list):
        raise ValueError("common schema must define required frame fields")
    records: dict[int, dict[str, object]] = {}
    with Path(records_path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict) or not set(required).issubset(record):
                raise ValueError(f"frame record line {line_number} is missing required fields")
            frame_id = record.get("frame_id")
            if type(frame_id) is not int or frame_id < 0 or frame_id in records:
                raise ValueError(f"frame record line {line_number} has invalid or duplicate frame_id")
            scene = record.get("scene")
            if (
                not isinstance(record.get("sequence_id"), str)
                or not record["sequence_id"].strip()
                or not isinstance(scene, dict)
                or not isinstance(scene.get("category"), str)
                or type(scene.get("confidence")) not in (int, float)
                or not math.isfinite(scene["confidence"])
                or not 0 <= scene["confidence"] <= 1
            ):
                raise ValueError(f"frame record line {line_number} has invalid sequence or scene data")
            objects = record.get("objects")
            if not isinstance(objects, list) or not isinstance(record.get("safety_indicators"), dict):
                raise ValueError(f"frame record line {line_number} has invalid object or safety fields")
            for obj in objects:
                box = obj.get("bbox") if isinstance(obj, dict) else None
                if (
                    not isinstance(obj, dict)
                    or not isinstance(obj.get("class"), str)
                    or not obj["class"].strip()
                    or type(obj.get("confidence")) not in (int, float)
                    or not math.isfinite(obj["confidence"])
                    or not 0 <= obj["confidence"] <= 1
                    or not isinstance(box, list)
                    or len(box) != 4
                    or any(type(value) not in (int, float) or not math.isfinite(value) for value in box)
                    or box[2] <= box[0]
                    or box[3] <= box[1]
                    or type(obj.get("object_id")) is not int
                    or obj["object_id"] < 0
                    or (obj.get("tracking_id") is not None and (type(obj["tracking_id"]) is not int or obj["tracking_id"] < 0))
                ):
                    raise ValueError(f"frame record line {line_number} has an invalid object")
            safety = record["safety_indicators"]
            if (
                type(safety.get("proximity_alert")) is not bool
                or (safety.get("potential_risk") is not None and type(safety["potential_risk"]) is not bool)
                or not isinstance(safety.get("events"), list)
            ):
                raise ValueError(f"frame record line {line_number} has invalid safety indicators")
            records[frame_id] = record
    return records

def _integrate_frame_records(
    frame_count: int,
    observations: Sequence[TrackObservation],
    base_records: Mapping[int, Mapping[str, object]],
    proximity_rows: Sequence[Mapping[str, int | float | str]],
    direction_rows: Sequence[Mapping[str, int | float | str]],
    region_rows: Sequence[Mapping[str, int | str]],
    sequence_id: str,
) -> list[dict[str, object]]:
    """Merge scene, detection, tracking, and movement data per video frame.

    Existing detector records are copied before mutation. Tracker observations
    are attached to those objects by class and near-exact box equality, matching
    the detector-to-tracker CSV handoff; unmatched tracker observations remain
    represented by the frame's tracking summary.
    """
    observations_by_frame: dict[int, list[TrackObservation]] = defaultdict(list)
    for item in observations:
        observations_by_frame[item.frame_index].append(item)
    proximity_by_frame: dict[int, list[Mapping[str, int | float | str]]] = defaultdict(list)
    direction_by_frame: dict[int, list[Mapping[str, int | float | str]]] = defaultdict(list)
    regions_by_frame: dict[int, list[Mapping[str, int | str]]] = defaultdict(list)
    for item in proximity_rows:
        proximity_by_frame[int(item["frame_index"])].append(item)
    for item in direction_rows:
        direction_by_frame[int(item["frame_index"])].append(item)
    for item in region_rows:
        regions_by_frame[int(item["frame_index"])].append(item)

    records = []
    # Emit every video frame, including frames with no detections, so integrated
    # JSONL frame IDs remain a complete zero-based sequence.
    for frame_index in range(frame_count):
        if frame_index in base_records:
            record = dict(base_records[frame_index])
            record["objects"] = [dict(item) for item in record["objects"]]
            record["safety_indicators"] = dict(record["safety_indicators"])
        else:
            record = {
                "sequence_id": sequence_id,
                "frame_id": frame_index,
                "scene": {"category": "unavailable", "confidence": 0.0},
                "objects": [],
                "safety_indicators": {},
            }
            for object_id, item in enumerate(observations_by_frame.get(frame_index, [])):
                record["objects"].append({
                    "object_id": object_id, "class": item.class_name,
                    "confidence": item.confidence, "bbox": list(item.bbox),
                    "tracking_id": item.track_id,
                })
        # Match each detector object at most once to its corresponding track
        # observation; remove matched items to avoid duplicate identity reuse.
        available = list(observations_by_frame.get(frame_index, []))
        for obj in record["objects"]:
            if not isinstance(obj, dict):
                raise ValueError(f"frame {frame_index} contains an invalid object record")
            box, class_name = obj.get("bbox"), obj.get("class")
            if isinstance(box, list) and len(box) == 4 and isinstance(class_name, str):
                match = next((item for item in available if
                    item.class_name.casefold() == class_name.casefold() and
                    all(abs(left - right) <= 1e-3 for left, right in zip(item.bbox, box))), None)
                if match is not None:
                    obj["tracking_id"] = match.track_id
                    available.remove(match)
        frame_proximity = proximity_by_frame.get(frame_index, [])
        frame_direction = direction_by_frame.get(frame_index, [])
        # Keep "potential_risk" unknown: these heuristics have not been
        # calibrated or validated as risk labels.
        record["safety_indicators"].update({
            "proximity_alert": bool(frame_proximity),
            "potential_risk": None,
            "events": list(frame_proximity) + list(frame_direction),
            "interpretation": "Image-space proximity and direction changes are screening signals, not validated risk alerts.",
        })
        record["region_movement"] = list(regions_by_frame.get(frame_index, []))
        frame_observations = observations_by_frame.get(frame_index, [])
        record["tracking"] = {
            "track_count": len(frame_observations),
            "active_track_ids": sorted({item.track_id for item in frame_observations}),
        }
        records.append(record)
    return records

def read_track_observations(path: str | Path) -> list[TrackObservation]:
    """Load tracker observations from the CSV written by :func:`track_video`.

    Empty cells for optional world coordinates, speed, or heading are converted
    back to ``None`` so the typed record preserves the tracker's coordinate
    availability and first-frame motion state.
    """
    required = {
        "frame_index", "track_id", "class_name", "confidence", "x1", "y1", "x2", "y2",
        "x", "y", "world_x", "world_y", "speed", "speed_unit", "direction_angle_deg",
    }
    observations = []
    with Path(path).open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"tracks CSV is missing columns: {sorted(missing)}")
        for row_number, row in enumerate(reader, start=2):
            try:
                optional_float = lambda key: float(row[key]) if row[key].strip() else None
                observation = TrackObservation(
                    track_id=int(row["track_id"]),
                    frame_index=int(row["frame_index"]),
                    class_name=row["class_name"].strip(),
                    confidence=float(row["confidence"]),
                    bbox=(float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])),
                    x=float(row["x"]),
                    y=float(row["y"]),
                    world_x=optional_float("world_x"),
                    world_y=optional_float("world_y"),
                    speed=optional_float("speed"),
                    speed_unit=row["speed_unit"],
                    direction_angle_deg=optional_float("direction_angle_deg"),
                )
                if observation.frame_index < 0 or observation.track_id < 0:
                    raise ValueError("frame_index and track_id must be non-negative")
                if not observation.class_name or not all(math.isfinite(value) for value in observation.bbox):
                    raise ValueError("class_name and bbox must be valid")
            except (TypeError, ValueError, AttributeError) as error:
                raise ValueError(f"invalid track observation on CSV row {row_number}: {error}") from error
            observations.append(observation)
    return observations

def analyze_traffic_movement(
    output_dir: str | Path,
    *,
    proximity_threshold_px: float = 50.0,
    regions: Mapping[str, Sequence[tuple[float, float]]] | None = None,
    frame_records_jsonl: str | Path | None = None,
    common_schema_path: str | Path | None = None,
    sequence_id: str | None = None,
) -> dict[str, object]:
    """Generate movement indicators and integrated records from tracker outputs.

    The tracking summary defines the expected frame range and FPS. This function
    validates all frame records, computes time-ordered indicators, then writes
    both focused CSV artifacts and a complete per-frame JSONL handoff.
    """
    output_dir = Path(output_dir)
    summary_path = output_dir / "tracking_summary.json"
    tracks_path = output_dir / "tracks.csv"
    if not summary_path.is_file() or not tracks_path.is_file():
        raise FileNotFoundError("Run the preceding multi-object tracking notebook first")
    tracking_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    frame_count = tracking_summary.get("frames_processed")
    fps = tracking_summary.get("fps")
    if type(frame_count) is not int or frame_count <= 0 or not isinstance(fps, (int, float)) or fps <= 0:
        raise ValueError("tracking summary has invalid frame_count or FPS")
    observations = read_track_observations(tracks_path)
    if any(item.frame_index >= frame_count for item in observations):
        raise ValueError("tracks CSV contains frame indices outside the processed video")
    observations_by_frame: dict[int, list[TrackObservation]] = defaultdict(list)
    for item in observations:
        observations_by_frame[item.frame_index].append(item)
    configured_regions = regions or {}
    _validate_regions(configured_regions)
    # Generate proximity per frame to preserve the source frame index, then
    # compute heading events across each track's consecutive observations.
    proximity_rows = [
        event
        for frame_index in range(frame_count)
        for event in proximity_events(
            frame_index,
            observations_by_frame.get(frame_index, ()),
            threshold_px=proximity_threshold_px,
        )
    ]
    direction_rows = abrupt_direction_change_events(observations)
    occupancy_rows: list[dict[str, int | str]] = []
    transition_rows: list[dict[str, int | str]] = []
    previous_regions_by_track: dict[int, set[str]] = {}
    for frame_index in range(frame_count):
        current = observations_by_frame.get(frame_index, ())
        occupancy_rows.extend(region_occupancy_rows(frame_index, current, configured_regions))
        transition_rows.extend(
            region_transition_events(
                frame_index, current, configured_regions, previous_regions_by_track
            )
        )

    _write_csv(
        output_dir / "proximity_events.csv",
        ["frame_index", "pedestrian_track_id", "vehicle_track_id", "distance_px", "threshold_px", "indicator"],
        proximity_rows,
    )
    _write_csv(
        output_dir / "direction_change_events.csv",
        ["frame_index", "track_id", "angle_change_deg", "indicator"],
        direction_rows,
    )
    _write_csv(
        output_dir / "region_occupancy.csv",
        ["frame_index", "region", "class_name", "count"],
        occupancy_rows,
    )
    _write_csv(
        output_dir / "region_transitions.csv",
        ["frame_index", "track_id", "region", "event"],
        transition_rows,
    )

    # A supplied detector handoff must cover exactly the processed video before
    # it can be merged; otherwise missing frames could be mistaken for empties.
    if frame_records_jsonl is not None:
        if common_schema_path is None:
            raise ValueError("common_schema_path is required with frame_records_jsonl")
        base_records = _load_common_records(frame_records_jsonl, common_schema_path)
        expected_frames = set(range(frame_count))
        if set(base_records) != expected_frames:
            raise ValueError(
                "frame records must cover every video frame exactly once; "
                f"missing={sorted(expected_frames - set(base_records))[:10]}, "
                f"out_of_range={sorted(set(base_records) - expected_frames)[:10]}"
            )
    else:
        base_records = {}
    # Merge always emits a complete sequence, even when detector records are
    # omitted, by constructing minimal records from tracker observations.
    merged = _integrate_frame_records(
        frame_count,
        observations,
        base_records,
        proximity_rows,
        direction_rows,
        transition_rows,
        sequence_id or Path(tracking_summary["video"]).stem,
    )
    integrated_path = output_dir / "integrated_frame_records.jsonl"
    with integrated_path.open("w", encoding="utf-8") as destination:
        for record in merged:
            destination.write(json.dumps(record, allow_nan=False) + "\n")

    summary: dict[str, object] = {
        **tracking_summary,
        "proximity_events": len(proximity_rows),
        "abrupt_direction_changes": len(direction_rows),
        "region_transitions": len(transition_rows),
        "configured_regions": sorted(configured_regions),
        "safety_interpretation": (
            "Image-space proximity and direction changes are screening signals, not validated risk alerts."
        ),
        "outputs": {
            **tracking_summary.get("outputs", {}),
            "proximity_events": str(output_dir / "proximity_events.csv"),
            "direction_change_events": str(output_dir / "direction_change_events.csv"),
            "region_occupancy": str(output_dir / "region_occupancy.csv"),
            "region_transitions": str(output_dir / "region_transitions.csv"),
            "integrated_frame_records": str(integrated_path),
            "summary": str(output_dir / "summary.json"),
        },
    }
    final_summary_path = output_dir / "summary.json"
    final_summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
