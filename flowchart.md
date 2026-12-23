# Emergency Vehicle Green Wave — Project Flowchart

```mermaid
flowchart TD
    A([Start]) --> B{Choose dashboard}

    B -->|Ambulance crew| C[Enter ambulance, crew, hospital, start and destination]
    C --> D[Start trip]
    D --> E[Server registers active ambulance and starts route]
    E -.-> E1[Optional: share browser GPS, report road issues, notify hospital]

    B -->|Traffic admin| F[Upload or capture an image]
    F --> G[YOLO model detects ambulance and returns confidence]
    G --> H{Detection meets threshold?}
    H -->|No| I[Show no-priority status]
    H -->|Yes| J[Select start and destination]
    J --> K[Start green wave]

    E --> L[Find route through junction network using Dijkstra]
    K --> L
    L --> M[Estimate route congestion]
    M --> N{ETA model trained?}
    N -->|Yes| O[Predict arrival time with Random Forest]
    N -->|No| P[Use route-time baseline]
    O --> Q[Activate green corridor]
    P --> Q

    Q --> R[Turn current route junction green]
    R --> S{Advance vehicle?}
    S -->|No| S
    S -->|Yes| T[Restore previous junction to normal]
    T --> U{More junctions on route?}
    U -->|Yes| V[Turn next route junction green]
    V --> S
    U -->|No| W[Restore all signals to normal]
    W --> X([Corridor complete])
```

> **Prototype scope:** The app simulates junctions and signal changes. It does not yet control physical traffic lights or connect to live traffic sensors or dedicated vehicle GPS hardware.
