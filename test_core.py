import unittest

from core import GreenWaveController


class GreenWaveControllerTests(unittest.TestCase):
    def setUp(self):
        self.controller = GreenWaveController()

    def test_requires_detection_before_start(self):
        with self.assertRaises(ValueError):
            self.controller.start({"start": "A", "destination": "D"})

    def test_detection_and_route_activation(self):
        detection = self.controller.detect({"detected": True, "confidence": 0.96})
        self.assertTrue(detection["detected"])

        start = self.controller.start({"start": "A", "destination": "D"})
        self.assertTrue(start["active"])
        self.assertEqual(start["route"][0], "A")
        self.assertEqual(start["route"][-1], "D")
        self.assertEqual(len(start["congestion"]), len(start["route"]))

    def test_reset_restores_normal_signals(self):
        self.controller.detect({"detected": True, "confidence": 0.9})
        self.controller.start({"start": "A", "destination": "D"})
        self.controller.reset()

        status = self.controller.status()
        self.assertFalse(status["active"])
        self.assertFalse(status["detected"])
        self.assertTrue(all(item["phase"] == "normal" for item in status["junctions"]))

    def test_dijkstra_rejects_unknown_junction(self):
        with self.assertRaises(ValueError):
            self.controller.dijkstra("X", "D")


if __name__ == "__main__":
    unittest.main()
