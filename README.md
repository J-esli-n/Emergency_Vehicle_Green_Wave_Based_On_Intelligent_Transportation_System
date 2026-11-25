# Emergency Vehicle Green Wave Prototype

A runnable web prototype that demonstrates the project pipeline:

- Ambulance detection is represented by a dashboard control with configurable confidence.
- Congestion prediction produces a heuristic score for each junction on the selected route.
- Dijkstra's algorithm selects the lowest-cost route through a simulated junction network.
- The control server activates green signals along the route and restores normal operation after passage.

This version is designed as a full local demonstration. It uses no external packages, so YOLOv8, LSTM, Random Forest, real GPS, and hardware signal adapters can replace the current interfaces later.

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
