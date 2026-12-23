from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Tuple

from eta_model import ETAModelNotTrainedError, predict_arrival_time


@dataclass
class Junction:
    id: str
    name: str
    x: float
    y: float
    normal_green: int = 45
    phase: str = "normal"
    countdown: int = 45
    vehicle_count: int = 12

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "x": self.x,
            "y": self.y,
            "phase": self.phase,
            "countdown": self.countdown,
            "normal_green": self.normal_green,
            "vehicle_count": self.vehicle_count,
        }


@dataclass
class Edge:
    destination: str
    travel_time: float
    base_congestion: float = 0.25


class GreenWaveController:
    def __init__(self):
        self.junctions: Dict[str, Junction] = {
            "A": Junction("A", "North Junction", 0.10, 0.18),
            "B": Junction("B", "Central Avenue", 0.34, 0.18),
            "C": Junction("C", "Market Junction", 0.58, 0.18),
            "D": Junction("D", "Hospital Access", 0.82, 0.18),
            "E": Junction("E", "East Junction", 0.58, 0.58),
            "F": Junction("F", "South Junction", 0.34, 0.58),
        }
        self.graph: Dict[str, List[Edge]] = {
            "A": [Edge("B", 5.0), Edge("F", 8.0)],
            "B": [Edge("A", 5.0), Edge("C", 5.5), Edge("F", 4.5), Edge("E", 7.0)],
            "C": [Edge("B", 5.5), Edge("D", 4.5), Edge("E", 4.0)],
            "D": [Edge("C", 4.5), Edge("E", 6.5)],
            "E": [Edge("B", 7.0), Edge("C", 4.0), Edge("D", 6.5), Edge("F", 5.0)],
            "F": [Edge("A", 8.0), Edge("B", 4.5), Edge("E", 5.0)],
        }
        self.reset()

    def reset(self):
        self.detected = False
        self.confidence = 0.0
        self.route: List[str] = []
        self.route_step = 0
        self.active = False
        self.predictions: Dict[str, float] = {}
        self.last_event = "System ready"
        self.crew = {
            "active": False,
            "ambulance_id": "",
            "crew_name": "",
            "hospital": "",
            "start": "",
            "destination": "",
            "started_at": "",
            "location": None,
            "hospital_notified": False,
            "notified_at": "",
            "reports": [],
        }
        for junction in self.junctions.values():
            junction.phase = "normal"
            junction.countdown = junction.normal_green
        return {"ok": True, "message": "System reset"}

    def crew_start(self, body: dict) -> dict:
        required = ("ambulance_id", "crew_name", "hospital", "start", "destination")
        missing = [field_name for field_name in required if not str(body.get(field_name, "")).strip()]
        if missing:
            raise ValueError(f"Missing required crew fields: {', '.join(missing)}")

        start = str(body["start"]).upper()
        destination = str(body["destination"]).upper()
        if start not in self.graph or destination not in self.graph:
            raise ValueError("Unknown junction")

        self.detected = True
        self.confidence = 1.0
        self.crew.update({
            "active": True,
            "ambulance_id": str(body["ambulance_id"]).strip(),
            "crew_name": str(body["crew_name"]).strip(),
            "hospital": str(body["hospital"]).strip(),
            "start": start,
            "destination": destination,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "location": None,
            "hospital_notified": False,
            "notified_at": "",
            "reports": [],
        })
        result = self.start({"start": start, "destination": destination})
        self.last_event = (
            f"Crew trip started for {self.crew['ambulance_id']} "
            f"to {self.crew['hospital']}"
        )
        result["crew"] = self.crew
        return result

    def crew_location(self, body: dict) -> dict:
        if not self.crew["active"]:
            raise ValueError("Crew trip is not active")

        try:
            latitude = float(body["latitude"])
            longitude = float(body["longitude"])
        except (KeyError, TypeError, ValueError):
            raise ValueError("Valid latitude and longitude are required")

        if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
            raise ValueError("Latitude or longitude is outside the valid range")

        speed = body.get("speed", 0)
        accuracy = body.get("accuracy", 0)
        try:
            speed = max(0.0, float(speed))
            accuracy = max(0.0, float(accuracy))
        except (TypeError, ValueError):
            raise ValueError("Speed and accuracy must be numbers")

        self.crew["location"] = {
            "latitude": latitude,
            "longitude": longitude,
            "speed": speed,
            "accuracy": accuracy,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        self.last_event = "Live crew location updated"
        return {"ok": True, "location": self.crew["location"]}

    def crew_report(self, body: dict) -> dict:
        if not self.crew["active"]:
            raise ValueError("Crew trip is not active")

        report_type = str(body.get("type", "")).strip().lower()
        message = str(body.get("message", "")).strip()
        allowed_types = {"roadblock", "severe_congestion", "accident", "other"}
        if report_type not in allowed_types:
            raise ValueError("Unknown report type")
        if not message:
            raise ValueError("Report message is required")

        report = {
            "id": len(self.crew["reports"]) + 1,
            "type": report_type,
            "message": message,
            "reported_at": datetime.now(timezone.utc).isoformat(),
        }
        self.crew["reports"].append(report)
        self.crew["reports"] = self.crew["reports"][-10:]
        self.last_event = f"Crew report submitted: {report_type.replace('_', ' ')}"
        return {"ok": True, "report": report}

    def crew_notify_hospital(self) -> dict:
        if not self.crew["active"]:
            raise ValueError("Crew trip is not active")

        self.crew["hospital_notified"] = True
        self.crew["notified_at"] = datetime.now(timezone.utc).isoformat()
        self.last_event = f"Hospital notified: {self.crew['hospital']}"
        return {
            "ok": True,
            "hospital": self.crew["hospital"],
            "notified_at": self.crew["notified_at"],
        }

    def detect(self, body: dict) -> dict:
        if "detected" not in body:
            raise ValueError("Missing detected field")
        if not isinstance(body["detected"], bool):
            raise ValueError("detected must be a boolean")

        self.detected = body["detected"]
        self.confidence = max(0.0, min(1.0, float(body.get("confidence", 0.92))))
        self.last_event = (
            f"Ambulance detected ({self.confidence:.0%} confidence)"
            if self.detected
            else "No ambulance detected"
        )
        return {"ok": True, "detected": self.detected, "confidence": self.confidence}

    def predict_congestion(self, route: List[str]) -> Dict[str, float]:
        predictions = {}
        for index, junction_id in enumerate(route):
            base = self.junctions[junction_id].vehicle_count
            route_factor = 1.0 - (index * 0.07)
            score = max(0.0, min(1.0, (base / 40.0) * route_factor))
            predictions[junction_id] = round(score, 2)
        self.predictions = predictions
        return predictions

    def dijkstra(self, start: str, destination: str) -> Tuple[List[str], float]:
        if start not in self.graph or destination not in self.graph:
            raise ValueError("Unknown junction")

        queue = [(0.0, start)]
        distances = {start: 0.0}
        previous = {}
        congestion_multiplier = {
            edge.destination: 1.0 + edge.base_congestion
            for edges in self.graph.values()
            for edge in edges
        }

        while queue:
            distance, node = heapq.heappop(queue)
            if distance != distances[node]:
                continue
            if node == destination:
                break
            for edge in self.graph[node]:
                congestion = 1.0 + (0.15 * congestion_multiplier.get(edge.destination, 1.0))
                new_distance = distance + edge.travel_time * congestion
                if new_distance < distances.get(edge.destination, float("inf")):
                    distances[edge.destination] = new_distance
                    previous[edge.destination] = node
                    heapq.heappush(queue, (new_distance, edge.destination))

        if destination not in distances:
            raise ValueError("No route found")

        route = [destination]
        while route[-1] != start:
            route.append(previous[route[-1]])
        route.reverse()
        return route, round(distances[destination], 1)

    def start(self, body: dict) -> dict:
        start = str(body.get("start", "A")).upper()
        destination = str(body.get("destination", "D")).upper()

        if not self.detected:
            raise ValueError("An ambulance must be detected before starting the green wave")

        route, estimated_time = self.dijkstra(start, destination)
        congestion = self.predict_congestion(route)
        route_vehicle_counts = [
            self.junctions[junction_id].vehicle_count for junction_id in route
        ]
        eta_features = {
            "route_length_segments": float(max(0, len(route) - 1)),
            "average_vehicle_count": (
                sum(route_vehicle_counts) / len(route_vehicle_counts)
            ),
            "max_vehicle_count": float(max(route_vehicle_counts)),
            "mean_congestion": sum(congestion.values()) / len(congestion),
        }
        try:
            estimated_time = round(predict_arrival_time(eta_features), 1)
            estimated_time_source = "random_forest"
            estimated_time_unit = "min"
        except ETAModelNotTrainedError:
            estimated_time_source = "route_baseline"
            estimated_time_unit = "sec"

        self.route = route
        self.route_step = 0
        self.active = True
        self.last_event = "Green corridor activated"

        for junction in self.junctions.values():
            junction.phase = "normal"
            junction.countdown = junction.normal_green
        self.junctions[route[0]].phase = "green"
        self.junctions[route[0]].countdown = 20

        return {
            "ok": True,
            "route": route,
            "estimated_time": estimated_time,
            "estimated_time_source": estimated_time_source,
            "estimated_time_unit": estimated_time_unit,
            "congestion": congestion,
            "active": True,
        }

    def tick(self) -> dict:
        if not self.active:
            raise ValueError("Green wave is not active")

        current_junction = self.route[self.route_step]
        self.junctions[current_junction].phase = "normal"
        self.junctions[current_junction].countdown = self.junctions[
            current_junction
        ].normal_green
        self.route_step += 1

        if self.route_step < len(self.route):
            next_junction = self.route[self.route_step]
            self.junctions[next_junction].phase = "green"
            self.junctions[next_junction].countdown = 20
            self.last_event = (
                f"Ambulance passed {self.junctions[current_junction].name}; "
                f"{self.junctions[next_junction].name} is green"
            )
        else:
            self.active = False
            self.last_event = "Ambulance passed; normal control restored"
            for junction in self.junctions.values():
                junction.phase = "normal"
                junction.countdown = junction.normal_green

        for junction in self.junctions.values():
            if junction.phase == "green":
                junction.countdown = max(5, junction.countdown - 5)

        return self.status()

    def network(self) -> dict:
        edges = [
            {"from": source, "to": edge.destination, "time": edge.travel_time}
            for source, targets in self.graph.items()
            for edge in targets
        ]
        return {
            "junctions": [junction.as_dict() for junction in self.junctions.values()],
            "edges": edges,
        }

    def status(self) -> dict:
        return {
            "ok": True,
            "detected": self.detected,
            "confidence": self.confidence,
            "active": self.active,
            "route": self.route,
            "route_step": self.route_step,
            "congestion": self.predictions,
            "event": self.last_event,
            "junctions": [junction.as_dict() for junction in self.junctions.values()],
            "crew": self.crew,
        }
