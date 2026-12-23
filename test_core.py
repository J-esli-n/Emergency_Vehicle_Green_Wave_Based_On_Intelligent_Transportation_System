import unittest
from unittest.mock import patch

from core import GreenWaveController


class GreenWaveControllerTests(unittest.TestCase):
    def setUp(self):
        self.controller = GreenWaveController()

    def test_requires_detection_before_start(self):
        with self.assertRaises(ValueError):
            self.controller.start({"start": "A", "destination": "D"})

    def test_detection_requires_boolean_value(self):
        with self.assertRaisesRegex(ValueError, "must be a boolean"):
            self.controller.detect({"detected": "false"})

    def test_detection_and_route_activation(self):
        detection = self.controller.detect({"detected": True, "confidence": 0.96})
        self.assertTrue(detection["detected"])

        start = self.controller.start({"start": "A", "destination": "D"})
        self.assertTrue(start["active"])
        self.assertEqual(start["route"][0], "A")
        self.assertEqual(start["route"][-1], "D")
        self.assertEqual(len(start["congestion"]), len(start["route"]))
        self.assertEqual(start["estimated_time_source"], "route_baseline")
        self.assertEqual(start["estimated_time_unit"], "sec")

        green_junctions = [
            item["id"]
            for item in self.controller.status()["junctions"]
            if item["phase"] == "green"
        ]
        self.assertEqual(green_junctions, [start["route"][0]])

    def test_start_uses_trained_eta_model_when_available(self):
        self.controller.detect({"detected": True, "confidence": 0.96})
        with patch("core.predict_arrival_time", return_value=8.4) as predict:
            start = self.controller.start({"start": "A", "destination": "D"})

        self.assertEqual(start["estimated_time"], 8.4)
        self.assertEqual(start["estimated_time_source"], "random_forest")
        self.assertEqual(start["estimated_time_unit"], "min")
        self.assertEqual(
            predict.call_args.args[0]["route_length_segments"],
            len(start["route"]) - 1,
        )

    def test_signal_priority_moves_forward_and_restores_normal(self):
        self.controller.detect({"detected": True, "confidence": 0.9})
        started = self.controller.start({"start": "A", "destination": "D"})
        first, second = started["route"][:2]

        status = self.controller.tick()

        green_junctions = [
            item["id"] for item in status["junctions"] if item["phase"] == "green"
        ]
        self.assertEqual(green_junctions, [second])
        self.assertIn(self.controller.junctions[first].name, status["event"])

        while status["active"]:
            status = self.controller.tick()

        self.assertTrue(all(item["phase"] == "normal" for item in status["junctions"]))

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

    def test_congestion_scores_are_clamped_to_unit_range(self):
        predictions = self.controller.predict_congestion(["A"] * 16)

        self.assertEqual(predictions["A"], 0.0)

    def test_crew_trip_starts_and_tracks_location(self):
        result = self.controller.crew_start({
            "ambulance_id": "AMB-101",
            "crew_name": "Crew A",
            "hospital": "Central Hospital",
            "start": "A",
            "destination": "D",
        })

        self.assertTrue(result["active"])
        self.assertEqual(result["crew"]["ambulance_id"], "AMB-101")
        location = self.controller.crew_location({
            "latitude": 12.97,
            "longitude": 77.59,
            "speed": 48,
            "accuracy": 7,
        })
        self.assertEqual(location["location"]["latitude"], 12.97)
        self.assertEqual(self.controller.status()["crew"]["location"]["speed"], 48)

    def test_crew_report_and_hospital_notification(self):
        self.controller.crew_start({
            "ambulance_id": "AMB-101",
            "crew_name": "Crew A",
            "hospital": "Central Hospital",
            "start": "A",
            "destination": "D",
        })

        report = self.controller.crew_report({
            "type": "roadblock",
            "message": "Vehicle blocking the left lane",
        })
        notified = self.controller.crew_notify_hospital()

        self.assertEqual(report["report"]["type"], "roadblock")
        self.assertTrue(notified["ok"])
        status = self.controller.status()
        self.assertTrue(status["crew"]["hospital_notified"])
        self.assertEqual(status["crew"]["reports"][0]["message"], "Vehicle blocking the left lane")


if __name__ == "__main__":
    unittest.main()
