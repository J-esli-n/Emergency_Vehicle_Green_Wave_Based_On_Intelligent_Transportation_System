let cameraStream = null;

async function refresh() {
  const status = await api("/api/status");
  document.querySelector("#eventText").textContent = status.event;
  document.querySelector("#detectionMetric").textContent =
    status.detected ? `${Math.round(status.confidence * 100)}% confident` : "Not detected";
  document.querySelector("#junctionMetric").textContent =
    status.route.length ? status.route.length : "--";
  document.querySelector("#crewMetric").textContent =
    status.crew.active ? status.crew.ambulance_id : "None";
  document.querySelector("#crewHospitalMetric").textContent =
    status.crew.active ? status.crew.hospital : "--";
  document.querySelector("#crewLocationMetric").textContent =
    status.crew.location
      ? `${status.crew.location.latitude.toFixed(4)}, ${status.crew.location.longitude.toFixed(4)}`
      : "Not shared";
  document.querySelector("#crewNoticeMetric").textContent =
    status.crew.hospital_notified ? "Sent" : "Not sent";
  document.querySelector("#crewReportsMetric").textContent =
    status.crew.reports.length;

  const state = document.querySelector("#systemState");
  state.textContent = status.active ? "Green wave active" : "System ready";
  state.className = `status ${status.active ? "status-active" : "status-ready"}`;
  document.querySelector("#startButton").disabled = !status.detected;
  document.querySelector("#tickButton").disabled = !status.active;
  document.querySelector("#activeTrip").textContent =
    status.crew.active ? `Crew trip: ${status.crew.ambulance_id}` : "No active trip";
  document.querySelector("#routeLabel").textContent =
    status.route.length ? `Route: ${status.route.join(" → ")}` : "No route selected";
  renderNetworkStatus(status);
}

document.querySelector("#confidence").addEventListener("input", (event) => {
  document.querySelector("#confidenceValue").textContent = `${event.target.value}%`;
});

function showDetectionResult(result) {
  const container = document.querySelector("#detectionResult");
  container.classList.toggle("detected", result.detected);
  container.classList.toggle("not-detected", !result.detected);
  document.querySelector("#detectionResultText").textContent = result.detected
    ? `Ambulance detected · ${Math.round(result.confidence * 100)}% confidence`
    : `No ambulance detected · ${Math.round(result.confidence * 100)}% confidence`;
}

async function analyzeImage(blob) {
  const threshold = Number(document.querySelector("#confidence").value) / 100;
  const result = await api(`/api/detect-image?threshold=${threshold}`, {
    method: "POST",
    headers: {"Content-Type": blob.type || "image/jpeg"},
    body: blob,
  });
  showDetectionResult(result);
  await refresh();
}

function mediaTypeForFile(file) {
  if (file.type.startsWith("video/") || file.type.startsWith("image/")) {
    return file.type;
  }
  const extension = file.name.split(".").pop().toLowerCase();
  const videoTypes = {
    mp4: "video/mp4",
    mov: "video/quicktime",
    webm: "video/webm",
    avi: "video/x-msvideo",
    mkv: "video/x-matroska",
  };
  return videoTypes[extension] || file.type;
}

function formatTimestamp(seconds) {
  const minutes = Math.floor(seconds / 60);
  const remainingSeconds = (seconds % 60).toFixed(2).padStart(5, "0");
  return `${minutes}:${remainingSeconds}`;
}

async function analyzeMedia(file) {
  const threshold = Number(document.querySelector("#confidence").value) / 100;
  const mediaType = mediaTypeForFile(file);
  const isVideo = mediaType.startsWith("video/");
  const result = await api(`/api/detect-${isVideo ? "video" : "image"}?threshold=${threshold}`, {
    method: "POST",
    headers: {"Content-Type": mediaType || "application/octet-stream"},
    body: file,
  });

  showDetectionResult(result);
  const detections = document.querySelector("#frameDetections");
  detections.replaceChildren();
  if (isVideo) {
    const summary = document.createElement("p");
    summary.textContent = result.detected
      ? `Ambulance found in ${result.frame_detections.length} frame(s).`
      : "No ambulance found in the analyzed frames.";
    detections.appendChild(summary);
    result.frame_detections.forEach((detection) => {
      const button = document.createElement("button");
      button.className = "frame-detection";
      button.type = "button";
      button.textContent = `${formatTimestamp(detection.timestamp_seconds)} — ${Math.round(detection.confidence * 100)}%`;
      button.addEventListener("click", () => {
        const video = document.querySelector("#videoPreview");
        video.currentTime = detection.timestamp_seconds;
        video.play();
      });
      detections.appendChild(button);
    });
  }
  await refresh();
}

document.querySelector("#startCameraButton").addEventListener("click", async () => {
  const status = document.querySelector("#cameraStatus");
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    status.textContent = "Camera access is unavailable. Open this page on localhost or HTTPS in a supported browser.";
    return;
  }

  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({
      video: {facingMode: {ideal: "environment"}},
      audio: false,
    });
    const video = document.querySelector("#cameraFeed");
    video.srcObject = cameraStream;
    video.hidden = false;
    await video.play();
    document.querySelector("#captureButton").disabled = false;
    document.querySelector("#startCameraButton").hidden = true;
    document.querySelector("#stopCameraButton").hidden = false;
    status.textContent = "Camera is on. Hold the ambulance image in front of the camera.";
  } catch (error) {
    status.textContent = error.name === "NotAllowedError"
      ? "Camera permission was denied. Allow camera access in your browser and try again."
      : `Could not start camera: ${error.message}`;
  }
});

document.querySelector("#captureButton").addEventListener("click", async () => {
  const video = document.querySelector("#cameraFeed");
  const status = document.querySelector("#cameraStatus");
  const button = document.querySelector("#captureButton");
  if (!video.videoWidth || !video.videoHeight) {
    status.textContent = "Camera is still starting. Wait a moment and try again.";
    return;
  }

  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
  const capturedFrame = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.9));
  if (!capturedFrame) {
    status.textContent = "Could not capture a camera frame. Try again.";
    return;
  }

  button.disabled = true;
  status.textContent = "Analyzing captured frame…";
  try {
    await analyzeImage(capturedFrame);
    status.textContent = "Frame analyzed. Show another image and capture again to test it.";
  } catch (error) {
    status.textContent = error.message;
  } finally {
    button.disabled = false;
  }
});

document.querySelector("#stopCameraButton").addEventListener("click", () => {
  if (cameraStream) cameraStream.getTracks().forEach((track) => track.stop());
  cameraStream = null;
  const video = document.querySelector("#cameraFeed");
  video.srcObject = null;
  video.hidden = true;
  document.querySelector("#captureButton").disabled = true;
  document.querySelector("#startCameraButton").hidden = false;
  document.querySelector("#stopCameraButton").hidden = true;
  document.querySelector("#cameraStatus").textContent = "Camera is off.";
});

let previewUrl;

document.querySelector("#mediaInput").addEventListener("change", (event) => {
  const file = event.target.files[0];
  const imagePreview = document.querySelector("#imagePreview");
  const videoPreview = document.querySelector("#videoPreview");
  document.querySelector("#frameDetections").replaceChildren();
  document.querySelector("#detectButton").disabled = !file;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  if (!file) {
    imagePreview.hidden = true;
    videoPreview.hidden = true;
    imagePreview.removeAttribute("src");
    videoPreview.removeAttribute("src");
    return;
  }
  previewUrl = URL.createObjectURL(file);
  if (mediaTypeForFile(file).startsWith("video/")) {
    imagePreview.hidden = true;
    videoPreview.src = previewUrl;
    videoPreview.hidden = false;
  } else {
    videoPreview.hidden = true;
    videoPreview.removeAttribute("src");
    imagePreview.src = previewUrl;
    imagePreview.hidden = false;
  }
});

document.querySelector("#detectButton").addEventListener("click", async () => {
  try {
    const file = document.querySelector("#mediaInput").files[0];
    if (!file) return;
    await analyzeMedia(file);
  } catch (error) {
    document.querySelector("#cameraStatus").textContent = error.message;
  }
});

document.querySelector("#startButton").addEventListener("click", async () => {
  try {
    const result = await api("/api/start", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        start: document.querySelector("#start").value,
        destination: document.querySelector("#destination").value,
      }),
    });
    document.querySelector("#timeMetric").textContent =
      result.estimated_time_source === "random_forest"
        ? `${result.estimated_time} min (ML prediction)`
        : `${result.estimated_time} sec (route baseline)`;
    await refresh();
  } catch (error) {
    alert(error.message);
  }
});

document.querySelector("#tickButton").addEventListener("click", async () => {
  try {
    await api("/api/tick", {method: "POST"});
    await refresh();
  } catch (error) {
    alert(error.message);
  }
});

document.querySelector("#resetButton").addEventListener("click", async () => {
  await api("/api/reset", {method: "POST"});
  document.querySelector("#timeMetric").textContent = "--";
  await refresh();
});

loadNetwork().then(refresh);

window.addEventListener("beforeunload", () => {
  if (cameraStream) cameraStream.getTracks().forEach((track) => track.stop());
});
