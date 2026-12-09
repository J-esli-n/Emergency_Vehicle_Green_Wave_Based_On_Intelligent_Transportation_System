# Changelog

This file summarizes the changes recorded in the Git history. Dataset additions
are described by category rather than listing every image individually.

## 2026-12-09

### Deployment model training (`fbb3d8e`)

- Updated the Render build command to install project dependencies and train the
  ambulance image classifier before starting the web app.

## 2026-12-05

### Web app deployment (`2570de6`)

- Added Render Blueprint configuration for running the Python web app as a
  hosted service.
- Updated the app to use the hosting platform's port and adjusted deployment
  dependencies and instructions.

### Detection threshold (`696203d`)

- Lowered the ambulance detector's default confidence threshold.

### Machine-learning features (`99c135e`)

- Added a HOG-feature and Random Forest ambulance image classifier, image
  prediction support, and a model-training script.
- Added a Random Forest arrival-time estimator and a training script for
  historical trip data.
- Integrated image analysis and model-based arrival-time estimates into the
  web app and green-wave controller, with a route-time baseline when no
  arrival-time model has been trained.
- Added the arrival-time CSV template, ML dependencies, model and training
  tests, citations, and an expanded ambulance image dataset.
- Updated project documentation and ignored generated model artifacts.

## 2026-11-25

### Green-wave progression and dataset (`b26396c`)

- Improved the green-wave signal progression and added ambulance dataset
  images.
- Updated the controller tests and project documentation.

### Initial prototype (`0058c73`)

- Added the Python web server and interactive dashboard for a simulated
  emergency-vehicle green wave.
- Implemented junction/network state, route selection, congestion estimates,
  signal control, and reset behavior.
- Added the project presentation, initial documentation, and controller tests.
