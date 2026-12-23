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

function drawNetwork(network) {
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

function renderNetworkStatus(status) {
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
