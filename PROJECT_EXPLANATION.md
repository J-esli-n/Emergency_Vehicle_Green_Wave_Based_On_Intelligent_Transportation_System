# Emergency Vehicle Green Wave Using Intelligent Transportation System

## 1. Project Overview

The project develops an intelligent traffic-management system that gives
ambulances and other emergency vehicles a clear route through traffic. When an
emergency vehicle approaches, the system detects it, predicts traffic
congestion, calculates the best route, and prepares traffic signals on that
route to turn green in sequence.

The goal is to reduce emergency response time, minimize unnecessary stops at
intersections, and limit disruption to normal traffic.

**One-line explanation:**
The system uses AI to detect an ambulance, ML to predict congestion, IoT/GPS to
track it, Dijkstra's algorithm to find the best route, and coordinated signal
control to create a route-level green wave.

## 2. Problem Statement

Emergency vehicles often lose valuable time at traffic signals. Existing
traffic lights generally operate on fixed timers and do not know when an
ambulance is approaching. Drivers depend mainly on sirens and horns, and normal
road users may not clear the route quickly enough.

The main problem is to provide a fast, uninterrupted corridor for an emergency
vehicle without unnecessarily disturbing normal traffic.

## 3. Existing System

### Manual siren-based control

- The ambulance driver uses a siren or horn.
- Traffic police or road users manually clear the road.
- There is no automatic signal coordination.

### Fixed-time traffic signals

- Signals operate on fixed green/red timers.
- The system does not know that an emergency vehicle is approaching.
- An ambulance may still wait at a red signal.

### RFID or IR-based priority

- An RFID tag in the ambulance activates a nearby signal.
- It generally works for one junction and has a short range of approximately
  50-100 m.
- It does not create a green wave for the complete route.

### GPS and centralized control

- Some smart-city projects use GPS and a central traffic-control room.
- These systems can be expensive and may have high network latency.
- They may fail if the internet or cellular network becomes unavailable.

### Limitations

- No complete route-level green wave
- No advance congestion prediction
- No reliable AI-based ambulance confirmation
- High delay for normal traffic
- No priority policy for multiple emergency vehicles
- Limited consideration of real-time traffic density

**Viva line:**
The existing system is mainly manual or single-junction based. It is not
predictive, fully intelligent, or route-level.

## 4. Proposed System

The proposed system combines three technologies:

### AI: Ambulance detection

- A camera at a junction captures traffic frames.
- YOLOv8 detects an ambulance and produces a bounding box and confidence score.
- A confidence threshold, such as 85%, can be used to reduce false triggers.
- Detection identifies the ambulance and its lane.

### ML: Congestion prediction

- A Random Forest or LSTM model predicts congestion on upcoming junctions.
- Inputs can include vehicle count, time, day, historical traffic, and weather.
- The output predicts whether a junction will be congested when the ambulance
  reaches it.
- Prediction allows the system to prepare the green wave in advance.

### IoT and Dijkstra: Location and route

- An ESP32 with a GPS module such as Neo-6M is installed in the emergency
  vehicle.
- The device sends latitude, longitude, speed, and route information to the
  server through GSM, Wi-Fi, or another IoT communication method.
- Junctions are represented as graph nodes and roads as edges.
- Dijkstra's algorithm finds the shortest or fastest route using road distance,
  travel time, and congestion as weights.

### ITS server: Green-wave control

- The server combines detection, location, congestion, and route information.
- It identifies the signals that the vehicle will reach.
- It turns the relevant emergency lane green before the vehicle arrives.
- Cross traffic receives red or reduced priority.
- After the vehicle passes, signals return to normal adaptive timing.

## 5. Complete Working Flow

1. The ambulance starts its trip.
2. The GPS/IoT module sends live location and speed to the server.
3. A camera at a junction captures the traffic frame.
4. YOLOv8 detects the ambulance and provides a confidence score.
5. The server confirms the event using detection and vehicle/GPS information.
6. Dijkstra's algorithm calculates the best route from the ambulance's location
   to the destination.
7. The ML model predicts congestion on the route and upcoming junctions.
8. The server prepares the signals along the route.
9. Each junction turns green in sequence as the ambulance approaches.
10. The vehicle passes without stopping.
11. Signals return to normal operation after the ambulance leaves the corridor.

**Viva flow:**
Camera detects the ambulance -> GPS/IoT sends location -> Dijkstra finds the
best route -> ML predicts congestion -> the ITS server activates the green
wave -> the vehicle passes -> normal signal control resumes.

## 6. Why AI, ML, and IoT Are Used

### AI - Detection

- Confirms that the vehicle is actually an ambulance.
- Can detect an ambulance in a crowded traffic frame.
- Reduces dependence on sirens alone.
- YOLO is fast enough for real-time camera processing.

### ML - Prediction

- Predicts traffic conditions before the vehicle reaches a junction.
- Supports advance signal preparation.
- Helps reduce disruption to normal traffic.

### IoT - Communication and location

- Provides live GPS location and vehicle data.
- Connects the emergency vehicle, server, and roadside signal units.
- Supports communication through GSM, Wi-Fi, LoRa, or Zigbee.

## 7. YOLOv8 for Ambulance Detection

YOLO means “You Only Look Once.” It examines a camera frame and returns object
classes, bounding boxes, and confidence scores in one pass.

### Planned implementation

1. Collect 500-1000 ambulance images from front, side, back, day, night, and
   rainy conditions.
2. Label the ambulance region in the images.
3. Train YOLOv8 for approximately 50 epochs in Google Colab.
4. Use YOLOv8n for a low-power or Raspberry Pi deployment.
5. Use YOLOv8s for a laptop or higher-performance demonstration.
6. Send a green-wave request only when detection confidence exceeds the chosen
   threshold.

**Viva line:**
The camera captures a frame, YOLOv8 detects the ambulance with a bounding box,
and if the confidence exceeds the selected threshold, the server receives a
priority request.

## 8. Hardware and Software Plan

### Emergency vehicle unit

- ESP32
- GPS module such as Neo-6M
- GSM/Wi-Fi/LoRa communication module
- Power supply

### Roadside unit

- ESP32 or Arduino
- Signal-control interface
- Wireless receiver
- Local fallback mode

### Server and dashboard

- Python server
- Web dashboard
- GPS/location processing
- Route calculation
- Congestion prediction
- Signal-status display

### Software technologies

- Python
- YOLOv8
- Random Forest or LSTM
- Dijkstra's algorithm
- SUMO for traffic simulation
- OpenCV for camera processing
- Firebase/ThingSpeak or a similar IoT backend

## 9. Novelty

The project does not activate only one signal. It creates a coordinated green
route for multiple junctions.

The proposed novelty is:

- AI-based ambulance confirmation
- ML-based congestion prediction
- GPS/IOT-based live location
- Dijkstra route selection
- Predictive, route-level green-wave coordination
- A design that attempts to reduce disruption to normal traffic
- A hardware prototype supported by SUMO simulation

## 10. Research Papers and Literature Survey

The following papers were discussed as a starting literature base. Their
metadata and links should be verified before adding them to the final report.

1. **Real-Time Green Corridor Optimization for Emergency Vehicles Using
   Machine Learning and Adaptive Traffic Signal Control** - Ujjwal et al.,
   2026. It uses GPS, real-time traffic density, ML, and a modified Dijkstra
   algorithm. Gap: full V2I and multi-junction green-wave coordination can be
   added.

2. **Modelling Green Waves for Emergency Vehicles Using Connected Traffic
   Data** - Bieker-Walz and Behrisch, German Aerospace Center. It uses
   connected traffic data and SUMO. Gap: it is mainly simulation-based; a
   hardware prototype can be added.

3. **Design and Implementation of an Intelligent Green Corridor System for
   Emergency Vehicle Preemption** - Suhasini et al., 2026. It uses ESP32,
   Arduino, and Zigbee for signal preemption. Gap: it mainly addresses a single
   junction; route-level coordination can be added.

4. **Decentralized Emergency Service Vehicle Pre-Emption System Using RF
   Communication and GNSS-Based Geo-Fencing** - Rosayyan et al., 2021. It uses
   RF and GNSS geo-fencing and reported reduced travel time. Gap: AI and
   adaptive traffic-density prediction can be added.

**Base-paper statement:**
The base paper uses ML and Dijkstra-based routing. The proposed project extends
it by adding route-level green-wave coordination, V2I communication, SUMO
simulation, and an ESP32 hardware prototype.

## 11. Demerits and Defenses

### High implementation cost

- Cameras, GPS, ESP32, roadside units, and signal interfaces are required.
- Defense: Use existing CCTV and low-cost ESP32 modules; deploy a prototype on
  a limited route first.

### Network dependency

- GSM, Wi-Fi, or internet failure can prevent GPS data from reaching the server.
- Defense: Use local RFID/Zigbee fallback at the junction and store essential
  information locally.

### False AI detection

- A van or other vehicle may be mistaken for an ambulance, especially in rain
  or at night.
- Defense: Combine AI detection with GPS identity and siren confirmation.
  Activate the system only after the required confidence/confirmation threshold.

### Privacy concerns

- Cameras and GPS can raise tracking concerns.
- Defense: Track only registered emergency vehicles, avoid storing unnecessary
  public-vehicle data, and use the data only for traffic priority.

### Disruption to normal traffic

- Giving a long green phase to one route can delay cross traffic.
- Defense: Use ML congestion prediction and limit green extension to a practical
  period, then restore balanced adaptive timing.

### Multiple emergency vehicles

- Two ambulances from opposite directions may request priority at the same
  junction.
- Defense: Use a priority policy based on arrival time, criticality, or
  distance; this can be added as future work.

### Hardware maintenance

- GPS, cameras, and signal interfaces may fail due to power cuts, weather, or
  maintenance problems.
- Defense: Use low-power modules, local fallback, regular maintenance, and
  simulation-based validation.

**Viva line:**
The main demerits are cost, network dependency, and false detection. They are
reduced by using low-cost IoT, dual confirmation with AI and GPS, and a local
fallback mode.

## 12. Limitations and Future Scope

### Current limitations

- The prototype uses a small simulated junction network and does not control
  physical traffic signals.
- Live GPS is available from the browser dashboard, but it is not yet
  integrated with an in-vehicle GPS/IoT unit.
- Congestion is currently estimated with a heuristic and route-time prediction
  requires real historical trip data.
- The green-wave controller is designed mainly for one active emergency
  vehicle.
- Real deployment requires permission, compatibility testing, a diverse
  ambulance dataset, and reliable communication with the traffic authority.

### Future scope

1. **Real vehicle and roadside integration:** Connect ESP32 or a vehicle
   telematics unit with GPS and GSM/4G/5G communication, then interface with
   roadside controllers using approved traffic-signal protocols.
2. **SUMO and field validation:** Evaluate the system in SUMO using realistic
   traffic scenarios, followed by controlled trials on a limited route before
   city-wide deployment.
3. **Multi-emergency-vehicle coordination:** Add conflict detection and a
   priority policy for two or more ambulances or other emergency vehicles,
   considering distance, arrival time, vehicle type, and patient criticality.
4. **Adaptive congestion prediction:** Train and continuously update ML models
   using real vehicle counts, journey times, weather, time of day, road
   incidents, and historical traffic data.
5. **Dynamic route planning:** Recalculate routes when congestion, roadblocks,
   accidents, or signal failures occur, while keeping the destination and
   emergency priority in mind.
6. **Edge and low-latency processing:** Run detection and location processing
   on roadside or onboard edge devices, with 5G or other low-latency links,
   while retaining a local fallback when the internet is unavailable.
7. **Improved ambulance detection:** Expand the training set to cover day,
   night, rain, fog, side/rear views, and different ambulance designs, and
   validate the detector using a separate test set.
8. **Hospital and dispatch integration:** Share estimated arrival times,
   ambulance identity, crew status, patient criticality, and route updates with
   dispatch centers and hospitals.
9. **Safety, security, and privacy:** Add authentication, authorization,
   encrypted communication, secure device registration, audit logs, and
   privacy controls for GPS and public-camera data.
10. **Traffic-disruption management:** Use adaptive signal timing, maximum green
    extensions, and a clear recovery policy so normal traffic is delayed only
    for a safe and acceptable period.
11. **Scalable city deployment:** Move from the simulated network to a
    geographic road graph, central monitoring, fault-tolerant services, and
    deployment across multiple routes and traffic-control zones.
12. **Performance measurement:** Measure response-time reduction, waiting
    time, number of stopped intersections, false detections, traffic delay, and
    system reliability in simulation and real-world trials.

The next practical development stage should be SUMO-based multi-junction
validation together with real GPS and traffic-density data collection. This
would establish whether the green-wave strategy is safe and effective before
hardware and traffic-infrastructure integration.

## 13. Short Project Explanation for Presentation

The project is an intelligent traffic-management system for emergency vehicles.
It uses a camera and YOLOv8 to detect an ambulance, an IoT/GPS module to send
the vehicle's live location, Dijkstra's algorithm to find the best route, and
an ML model to predict congestion on upcoming junctions. The ITS server then
coordinates the traffic signals so that each signal turns green in sequence
before the ambulance reaches it. After the ambulance passes, normal signal
operation resumes. The system aims to reduce emergency response time while
keeping disruption to regular traffic as low as possible.
