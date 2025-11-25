import unittest
from src.detection.yolo_detector import YOLODetector
from src.detection.pantograph_classifier import PantographClassifier

class TestDetection(unittest.TestCase):

    def setUp(self):
        self.yolo_detector = YOLODetector()
        self.classifier = PantographClassifier()

    def test_yolo_detection(self):
        test_frame = "path/to/test/frame.jpg"
        detections = self.yolo_detector.detect(test_frame)
        self.assertIsInstance(detections, list)
        self.assertGreater(len(detections), 0)

    def test_pantograph_classification(self):
        test_features = {"feature1": 0.5, "feature2": 1.2}
        classification = self.classifier.classify(test_features)
        self.assertIn(classification, ["type1", "type2", "type3"])

if __name__ == '__main__':
    unittest.main()