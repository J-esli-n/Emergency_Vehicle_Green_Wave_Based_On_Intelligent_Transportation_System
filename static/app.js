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

document.querySelector("#imageInput").addEventListener("change", (event) => {
  const file = event.target.files[0];
  const preview = document.querySelector("#imagePreview");
  document.querySelector("#detectButton").disabled = !file;
  if (!file) {
    preview.hidden = true;
    preview.removeAttribute("src");
    return;
  }
  preview.src = URL.createObjectURL(file);
  preview.hidden = false;
});

document.querySelector("#detectButton").addEventListener("click", async () => {
  try {
    const file = document.querySelector("#imageInput").files[0];
    if (!file) return;
    const threshold = Number(document.querySelector("#confidence").value) / 100;
    await api(`/api/detect-image?threshold=${threshold}`, {
      method: "POST",
      headers: {"Content-Type": file.type || "application/octet-stream"},
      body: file,
    });
    await refresh();
  } catch (error) {
    alert(error.message);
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
