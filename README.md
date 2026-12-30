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

- Ambulance detection uses a YOLOv8 object detector.
- The detector expects ambulance photos directly in `ambulance_dataset/` and non-ambulance photos in `ambulance_dataset/not_ambulance/`.
- Ambulance arrival time can be predicted with a Random Forest regressor trained from actual trip records; until a model is trained, the dashboard clearly labels its existing route-time baseline.
- Congestion prediction currently produces a heuristic score for each junction on the selected route.
- Dijkstra's algorithm selects the lowest-cost route through a simulated junction network.
- The control server gives priority to one junction at a time, advancing the green phase as the ambulance passes and restoring normal operation afterward.

This is a local demonstration, not yet connected to a camera, live GPS, or physical traffic signals. The checked-in ambulance photos are positive examples only; add at least two non-ambulance images before training. A larger, diverse negative class is recommended for useful results. The detector identifies ambulance objects in uploaded images and videos. Video uploads are analyzed frame by frame and the dashboard lists detection timestamps that can be selected to seek to that frame.

## Technology stack and services

| Category | Technology or service | Purpose |
|---|---|---|
| Programming language | Python | Implements the backend server, route control, APIs, and machine-learning scripts. |
| Web backend | Python `http.server` / `ThreadingHTTPServer` | Runs the application, serves the dashboard and static files, and handles REST API requests. |
| Frontend | HTML5, CSS, and JavaScript | Provides the dashboard, controls, image upload, route display, and system status. |
| Visualization | SVG and JavaScript | Displays junctions, network connections, selected routes, and green signal states. |
| API communication | REST APIs with `fetch()` | Connects dashboard actions to backend detection and green-wave operations. |
| Image processing | OpenCV (`opencv-python-headless`) | Decodes uploaded images for YOLO inference. |
| Ambulance detection | YOLOv8 object detector | Detects ambulance objects and returns their confidence scores. |
| Arrival-time prediction | Scikit-learn Random Forest regressor | Estimates arrival time from route length, vehicle counts, and congestion. |
| Model storage | Ultralytics `.pt` weights and Joblib | Stores YOLO detector weights and the ETA regressor. |
| Numerical processing | NumPy | Handles image arrays and machine-learning feature vectors. |
| Path planning | Dijkstra's algorithm | Finds the lowest-cost route through the simulated junction network. |
| Congestion estimation | Python heuristic | Calculates congestion scores for junctions on the selected route. |
| Green-wave control | Custom `GreenWaveController` | Coordinates junction priority, ambulance progress, and reset behavior. |
| Training data | CSV | Stores completed trip records for arrival-time model training. |
| Source repository | GitHub | Stores source code and deployment configuration. |
| Deployment platform | [Render](https://render.com/) | Hosts the complete Python web service and API in the cloud. |
| Render web service | `emergency-vehicle-green-wave` | Runs the public dashboard and backend application on Render. |
| Render service tier | Free plan | Provides no-cost hosting; the service may sleep and need time to wake. |
| Render build command | `pip install -r requirements.txt && python train_ambulance_model.py` | Installs dependencies and trains the YOLO ambulance detector during deployment. |
| Render start command | `python app.py` | Starts the web server using the port assigned by Render. |
| Render configuration | `render.yaml` | Defines the Python web service, build command, and start command. |
| Static hosting | GitHub Pages | Can host static files only; it cannot run this Python server or API. |
| Dependency management | `requirements.txt` | Lists Joblib, NumPy, OpenCV, Scikit-learn, and Ultralytics dependencies. |
| Testing | Python `unittest` | Tests the ambulance model and green-wave control logic. |

The project is currently a local prototype. It uses a simulated junction network and is not yet connected to live cameras, GPS devices, IoT sensors, or physical traffic signals.

## Future scope

- Integrate ESP32 or telematics hardware with GPS and GSM/4G/5G communication,
  then connect the system to approved roadside signal controllers.
- Test and tune the green-wave strategy in SUMO using realistic traffic
  scenarios before controlled field deployment.
- Extend the controller for multiple emergency vehicles and add a priority
  policy based on arrival time, vehicle type, distance, and patient criticality.
- Train adaptive congestion and arrival-time models using real vehicle counts,
  travel times, weather, incidents, and historical traffic data.
- Recalculate routes dynamically when congestion, roadblocks, accidents, or
  signal failures occur.
- Move detection and location processing to roadside or onboard edge devices,
  with a local fallback when network connectivity fails.
- Expand ambulance detection data for day/night, rain/fog, and multiple vehicle
  views and designs, then validate it on an independent test set.
- Integrate with ambulance dispatch and hospital systems to share ETA,
  vehicle status, and patient-criticality information securely.
- Add authentication, encryption, device registration, audit logging, privacy
  controls, and fail-safe signal recovery.
- Scale the simulated network to a geographic road graph and deploy it across
  multiple routes and traffic-control zones.
- Measure response-time reduction, waiting time, stopped intersections, false
  detections, normal traffic delay, and system reliability.

The immediate next stage should be SUMO-based validation with real GPS and
traffic-density data, followed by a limited real-world pilot on one corridor.

## Train the YOLOv8 ambulance detector

The repository includes a local box annotator for ambulance images. Draw a tight
rectangle around each ambulance, save YOLO-format labels, and mark background
images that contain no ambulance:

```powershell
python -m pip install -r requirements.txt
python annotate_ambulance_dataset.py
python prepare_yolo_dataset.py
python train_yolo.py
```

The preparation script requires labels and separates images into training,
validation, and test folders. It creates `ambulance_yolo/data.yaml`.
It deterministically samples
non-ambulance images so their count matches the ambulance images, preventing
the negative class from dominating training. The training script uses a longer
schedule with night-color, scale, perspective, and traffic-background
augmentation. It saves the best YOLO weights under
`models/yolo/ambulance/weights/`. Generated YOLO datasets and downloaded base
weights are intentionally ignored by Git.

Dataset preparation reserves separate train, validation, and test splits
(70/15/15 per class). It removes perceptual near-duplicates before splitting,
so duplicate-looking images cannot leak between train, validation, and test.
Thresholds from 0.05 through 0.95 are tuned on validation F1. The selected
threshold is used exactly once on the separate test set. Metrics and the
selected threshold are saved to
`models/yolo/ambulance/threshold_report.json`.

## Train the YOLO ambulance detector

Keep the existing ambulance photos directly in `ambulance_dataset/`, and put non-ambulance photos in `ambulance_dataset/not_ambulance/`. Install the dependencies and prepare and train the detector:

```powershell
python -m pip install -r requirements.txt
python train_ambulance_model.py
```

The script prepares the YOLO dataset and saves the best weights to `models/yolo/ambulance/weights/best.pt`. After training, run the web app and upload an image to **Analyze image**. The app returns a clear message if the model has not yet been trained.

## Train the arrival-time regressor

The project does not include historical trip times. Gather actual trip records and fill in [arrival_times_template.csv](./arrival_times_template.csv), one completed trip per row:

- `route_length_segments`: number of road segments in the route.
- `average_vehicle_count` and `max_vehicle_count`: traffic counts observed along the route when the trip began.
- `mean_congestion`: average congestion score along that route at departure (0 to 1).
- `actual_arrival_time_min`: measured elapsed time from departure to arrival, in minutes.

Use at least 10 complete records to train and evaluate the model. For meaningful results, collect many more trips across different routes and traffic levels. Do not use simulated labels as real measurements.

```powershell
python train_eta_model.py --csv arrival_times.csv
```

The trainer reports held-out MAE, RMSE, and R² and saves the model to `models/eta_regressor.joblib`. Once present, the dashboard uses it to predict arrival time in minutes. Without a trained model, it continues showing the existing route baseline and labels it accordingly. The current simulated network has no physical distances, so route length is measured in segments, not kilometres. Traffic inputs in the demo are simulated junction values; useful real-world predictions require real traffic measurements at departure that match the training features.

## Run

```powers
python -m pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:8000` to choose a dashboard:

- `/crew` - mobile-first ambulance crew dashboard
- `/admin` - traffic administrator dashboard

The crew dashboard starts a trip, shares browser GPS location, shows the
calculated route and ETA, reports road issues, and sends a hospital notification.
The admin dashboard monitors the active crew trip, analyzes ambulance images or videos,
controls the green wave, and advances the route.

## Deploy the web app

GitHub Pages only hosts static files; it cannot run this Python server or its API.
That is why the GitHub Pages URL shows the repository README instead of the working
dashboard. Deploy the app as a web service to run both the dashboard and API:

1. Push this repository, including `render.yaml`, to GitHub.
2. In [Render](https://render.com/), choose **New +** → **Blueprint** and connect
   this GitHub repository. Render reads `render.yaml` to create the web service.
   If you already created the Blueprint, you do not need to create it again.
3. Open the service named `emergency-vehicle-green-wave`. When its status is
   **Live**, open its `onrender.com` URL. That is the public dashboard URL; the
   GitHub Pages URL will still show static content.

The Render build command in `render.yaml` installs the requirements and trains
the YOLO ambulance detector from the images in this repository. The checked-in
dataset currently contains ambulance examples only, so before the next deployment:

1. Add at least two non-ambulance images under
   `ambulance_dataset/not_ambulance/`. A larger, varied set is recommended.
2. Commit and push those images to GitHub. Keep ambulance examples directly in
   `ambulance_dataset/`, outside the `not_ambulance/` folder.
3. Render will deploy the pushed changes and train the model. If it does not
   deploy automatically, open the Blueprint in Render and use **Manual sync**.
4. Wait for the deployment to finish successfully, then reload the dashboard and
   try **Analyze selected media** again.

If the service is already running but **Analyze selected media** says the model is not
trained, that is expected until the non-ambulance examples are added and a
successful deployment completes. The free service may take a little time to wake
up after inactivity.

## Demonstration flow

### Ambulance crew dashboard

1. Open `/crew`.
2. Enter the ambulance ID, crew name, hospital, current junction, and hospital junction.
3. Start the emergency trip.
4. Use **Share live location** to send browser GPS updates.
5. Submit a road issue if needed.
6. Notify the hospital before arrival.

### Traffic administrator dashboard

1. Open `/admin`.
2. Monitor the active crew trip, GPS location, hospital notice, and reports.
3. Click **Turn camera on** and allow camera access.
4. Hold an ambulance image in front of the camera and click **Capture and analyze**.
5. Review the ambulance/not-ambulance result and confidence score.
6. Optionally use the image-file fallback or adjust the detection threshold.
7. Select an origin and destination.
8. Click **Start green wave** if an ambulance is detected.
9. Use **Advance vehicle** to move through the corridor.
10. Use **Reset system** to restore normal signals.

Camera access requires browser permission and works on `localhost` or HTTPS.
Camera inference requires trained weights at
`models/yolo/ambulance/weights/best.pt`; train them using the YOLO training
instructions above if the model is missing.

## Test

```powers
python -m unittest -v
```
