const svgNS = "http://www.w3.org/2000/svg";

async function api(path, options = {}) {
  const response = await fetch(path, options);
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || "Request failed");
  return payload;
}

function svgElement(name, attributes = {}) {
  const element = document.createElementNS(svgNS, name);
  Object.entries(attributes).forEach(([key, value]) => element.setAttribute(key, value));
  return element;
}

async function loadNetwork() {
  const network = await api("/api/network");
  drawNetwork(network);
  return network;
}

let networkData;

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

function drawNetwork(network) {
  networkData = network;
  const edgeGroup = document.querySelector("#edges");
  const junctionGroup = document.querySelector("#junctions");
  edgeGroup.innerHTML = "";
  junctionGroup.innerHTML = "";

  network.edges.forEach((edge) => {
    if (edge.from > edge.to) return;
    const from = network.junctions.find((item) => item.id === edge.from);
    const to = network.junctions.find((item) => item.id === edge.to);
    edgeGroup.appendChild(svgElement("line", {
      id: `edge-${edge.from}-${edge.to}`,
      class: "network-edge",
      x1: from.x * 920,
      y1: 80 + from.y * 480,
      x2: to.x * 920,
      y2: 80 + to.y * 480,
    }));
  });

  network.junctions.forEach((junction) => {
    const group = svgElement("g", {
      id: `junction-${junction.id}`,
      transform: `translate(${junction.x * 920} ${80 + junction.y * 480})`,
    });
    group.appendChild(svgElement("circle", { r: 31, class: "junction-ring" }));
    const label = svgElement("text", { y: 6, class: "junction-label" });
    label.textContent = junction.id;
    const name = svgElement("text", { y: 48, class: "junction-name" });
    name.textContent = junction.name;
    group.appendChild(label);
    group.appendChild(name);
    junctionGroup.appendChild(group);
  });
}

async function refresh() {
  const status = await api("/api/status");
  document.querySelector("#eventText").textContent = status.event;
  document.querySelector("#detectionMetric").textContent =
    status.detected ? `${Math.round(status.confidence * 100)}% confident` : "Not detected";
  document.querySelector("#junctionMetric").textContent =
    status.route.length ? status.route.length : "--";

  const state = document.querySelector("#systemState");
  state.textContent = status.active ? "Green wave active" : "System ready";
  state.className = `status ${status.active ? "status-active" : "status-ready"}`;
  document.querySelector("#startButton").disabled = !status.detected;
  document.querySelector("#tickButton").disabled = !status.active;

  document.querySelector("#routeLabel").textContent =
    status.route.length ? `Route: ${status.route.join(" → ")}` : "No route selected";

  document.querySelectorAll(".junction-ring").forEach((ring) => ring.classList.remove("green"));
  status.junctions.forEach((junction) => {
    const ring = document.querySelector(`#junction-${junction.id} .junction-ring`);
    if (junction.phase === "green") ring.classList.add("green");
  });

  document.querySelectorAll(".network-edge").forEach((edge) => edge.classList.remove("route"));
  for (let index = 0; index < status.route.length - 1; index++) {
    const first = status.route[index];
    const second = status.route[index + 1];
    const edge = document.querySelector(`#edge-${first}-${second}`) ||
      document.querySelector(`#edge-${second}-${first}`);
    if (edge) edge.classList.add("route");
  }
}

document.querySelector("#confidence").addEventListener("input", (event) => {
  document.querySelector("#confidenceValue").textContent = `${event.target.value}%`;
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
    const threshold = Number(document.querySelector("#confidence").value) / 100;
    const mediaType = mediaTypeForFile(file);
    const isVideo = mediaType.startsWith("video/");
    const result = await api(`/api/detect-${isVideo ? "video" : "image"}?threshold=${threshold}`, {
      method: "POST",
      headers: {"Content-Type": mediaType || "application/octet-stream"},
      body: file,
    });
    const detections = document.querySelector("#frameDetections");
    detections.replaceChildren();
    if (isVideo) {
      const summary = document.createElement("p");
      summary.textContent = result.detected
        ? `Ambulance found in ${result.frame_detections.length} frame(s) across ${result.frames_processed} analyzed frames.`
        : `No ambulance found in ${result.frames_processed} analyzed frames.`;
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
  } catch (error) {
    alert(error.message);
  }
});

function formatTimestamp(seconds) {
  const minutes = Math.floor(seconds / 60);
  const remainingSeconds = (seconds % 60).toFixed(2).padStart(5, "0");
  return `${minutes}:${remainingSeconds}`;
}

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
    const timeLabel = result.estimated_time_source === "random_forest"
      ? `${result.estimated_time} min (ML prediction)`
      : `${result.estimated_time} sec (route baseline; train ETA model)`;
    document.querySelector("#timeMetric").textContent = timeLabel;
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
