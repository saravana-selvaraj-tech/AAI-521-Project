import tempfile
import unittest
from pathlib import Path

from road_intelligence.object_detection import average_precision_at_iou
from road_intelligence.tracking import Detection, TrackObservation
from road_intelligence.visdrone_benchmark import (
    _filter_ignored_predictions,
    read_visdrone_mot_annotations,
)


class VisDroneAnnotationTests(unittest.TestCase):
    def test_detector_predictions_inside_ignored_regions_do_not_count_as_fp(self) -> None:
        ground_truth = {
            "frame": [{"class": "car", "bbox": [0, 0, 10, 10]}]
        }
        predictions = {
            "frame": [
                {
                    "class": "car",
                    "bbox": [20, 20, 30, 30],
                    "confidence": 0.99,
                },
                {
                    "class": "car",
                    "bbox": [0, 0, 10, 10],
                    "confidence": 0.8,
                },
            ]
        }

        ap, support, precision, recall = average_precision_at_iou(
            ground_truth,
            predictions,
            "car",
            ignored_boxes={"frame": [[20, 20, 30, 30]]},
        )

        self.assertEqual((support, precision, recall), (1, 1.0, 1.0))
        self.assertEqual(ap, 1.0)

    def test_reads_mapped_targets_and_keeps_unscored_regions(self) -> None:
        rows = "\n".join(
            [
                "1,5,10,20,30,40,1,1,0,0",
                "1,0,0,0,50,50,0,0,0,0",
                "1,7,5,5,10,10,1,7,0,0",
                "2,8,1,2,0,5,1,4,0,0",
            ]
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "sequence.txt"
            path.write_text(rows, encoding="utf-8")

            ground_truth, ignored_boxes, counts = read_visdrone_mot_annotations(path)

        self.assertEqual(ground_truth[0][0].class_name, "pedestrian")
        self.assertEqual(ground_truth[0][0].track_id, 5)
        self.assertEqual(ground_truth[0][0].bbox, (10, 20, 40, 60))
        self.assertEqual(len(ignored_boxes[0]), 2)
        self.assertEqual(
            counts,
            {
                "mapped_rows": 1,
                "ignored_rows": 1,
                "unsupported_rows": 1,
                "invalid_rows": 1,
            },
        )

    def test_filters_predictions_on_unscored_regions_only(self) -> None:
        target = Detection("car", (0, 0, 10, 10), track_id=3)
        matching = TrackObservation(
            track_id=1,
            frame_index=0,
            class_name="car",
            confidence=0.9,
            bbox=(0, 0, 10, 10),
            x=5,
            y=10,
            world_x=None,
            world_y=None,
            speed=None,
            speed_unit="px/s",
            direction_angle_deg=None,
        )
        ignored_region_detection = TrackObservation(
            track_id=2,
            frame_index=0,
            class_name="bicycle",
            confidence=0.8,
            bbox=(20, 20, 30, 30),
            x=25,
            y=30,
            world_x=None,
            world_y=None,
            speed=None,
            speed_unit="px/s",
            direction_angle_deg=None,
        )
        unrelated_detection = TrackObservation(
            track_id=3,
            frame_index=0,
            class_name="bus",
            confidence=0.7,
            bbox=(40, 40, 50, 50),
            x=45,
            y=50,
            world_x=None,
            world_y=None,
            speed=None,
            speed_unit="px/s",
            direction_angle_deg=None,
        )

        scored = _filter_ignored_predictions(
            [target],
            [matching, ignored_region_detection, unrelated_detection],
            [(20, 20, 30, 30)],
            0.5,
        )

        self.assertEqual(
            [item.track_id for item in scored],
            [matching.track_id, unrelated_detection.track_id],
        )


if __name__ == "__main__":
    unittest.main()
