import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from road_intelligence.object_detection import DETECTOR_CLASS_TO_PROJECT_CLASS
from road_intelligence.object_detection import evaluate_visdrone_detection
from road_intelligence.visdrone_training import _normalized_yolo_box


class VisDroneTrainingTests(unittest.TestCase):
    def test_normalizes_and_clips_visdrone_boxes(self) -> None:
        self.assertEqual(
            _normalized_yolo_box([-10, 5, 40, 25], 100, 50),
            (0.15, 0.35, 0.3, 0.5),
        )

    def test_rejects_invalid_or_outside_boxes(self) -> None:
        self.assertIsNone(_normalized_yolo_box([20, 20, 0, 10], 100, 50))
        self.assertIsNone(_normalized_yolo_box([200, 0, 10, 10], 100, 50))
        self.assertIsNone(_normalized_yolo_box([0, 0, 10], 100, 50))

    def test_detector_mapping_accepts_coco_and_project_class_names(self) -> None:
        self.assertEqual(DETECTOR_CLASS_TO_PROJECT_CLASS["person"], "pedestrian")
        self.assertEqual(DETECTOR_CLASS_TO_PROJECT_CLASS["pedestrian"], "pedestrian")
        self.assertEqual(DETECTOR_CLASS_TO_PROJECT_CLASS["car"], "car")
        self.assertNotIn("dog", DETECTOR_CLASS_TO_PROJECT_CLASS)

    def test_detection_evaluator_passes_dense_scene_limit_and_maps_project_names(self) -> None:
        class FakeDetector:
            def __init__(self) -> None:
                self.predict_options = {}

            def predict(self, **options):
                self.predict_options = options
                box = SimpleNamespace(
                    cls=torch.tensor(0),
                    conf=torch.tensor(0.9),
                    xyxy=torch.tensor([[0.0, 0.0, 10.0, 10.0]]),
                )
                return [SimpleNamespace(names={0: "car"}, boxes=[box])]

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "images").mkdir()
            (root / "annotations").mkdir()
            Image.fromarray(np.zeros((20, 20, 3), dtype=np.uint8)).save(
                root / "images" / "frame.jpg"
            )
            (root / "annotations" / "frame.txt").write_text(
                "0,0,10,10,1,4,0,0\n", encoding="utf-8"
            )
            detector = FakeDetector()

            result = evaluate_visdrone_detection(
                detector,
                root,
                device=torch.device("cpu"),
                max_images=None,
            )

        self.assertEqual(detector.predict_options["max_det"], 1000)
        self.assertEqual(result["per_class"]["car"]["ap50"], 1.0)
        self.assertEqual(result["max_detections_per_image"], 1000)


if __name__ == "__main__":
    unittest.main()
