# Emergency Vehicle Green Wave Using ITS

## Introduction

The Emergency Vehicle Green Wave is an intelligent traffic management system intended to reduce delays faced by ambulances and fire engines in congested roads. Fixed-time signals do not recognize approaching emergency vehicles, so a response vehicle can lose valuable time waiting at intersections.

The proposed system combines AI, Machine Learning, and IoT to detect emergency vehicles, estimate route congestion, select a suitable path, and coordinate traffic signals. It aims to minimize emergency response time and unnecessary stops while limiting disruption to regular traffic.

## Aim

Develop an AI- and IoT-based ITS that detects emergency vehicles, predicts traffic congestion, identifies an optimized route, and coordinates successive signals to create a green corridor.

## Key terms

- **ITS:** Technology-based traffic management using communications, sensors, and intelligent control.
- **AI:** Camera-based emergency vehicle identification, planned with YOLOv8.
- **ML:** Congestion prediction, planned with LSTM and Random Forest models.
- **IoT:** Real-time information exchange between GPS devices, signals, and a central server.
- **Green wave:** A coordinated sequence of green signals that minimizes emergency-vehicle stops.
- **Dijkstra's algorithm:** Shortest-path algorithm used to select a route to the hospital.

## Prototype implementation

- Ambulance detection is represented by a dashboard control with configurable confidence.
- Congestion prediction currently produces a heuristic score for each junction on the selected route.
- Dijkstra's algorithm selects the lowest-cost route through a simulated junction network.
- The control server gives priority to one junction at a time, advancing the green phase as the ambulance passes and restoring normal operation afterward.

This is a local demonstration, not yet connected to a camera, trained YOLOv8/LSTM/Random Forest models, live GPS, or physical traffic signals. It uses no external packages; these components can be integrated behind the existing prototype interfaces.

## Run

```powers
python app.py
```

Open `http://127.0.0.1:8000`.

## Demonstration flow

1. Adjust the detection confidence.
2. Select an origin and destination.
3. Click **Detect ambulance**.
4. Click **Start green wave**.
5. Use **Advance vehicle** to move through the corridor.
6. Use **Reset system** to restore normal signals.

## Test

```powers
python -m unittest -v
```
