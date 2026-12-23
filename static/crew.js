let locationWatchId = null;

function setTripVisible(active) {
  document.querySelector("#tripSetup").hidden = active;
  document.querySelector("#tripWorkspace").hidden = !active;
  const badge = document.querySelector("#tripBadge");
  badge.textContent = active ? "Trip active" : "No active trip";
  badge.className = `status ${active ? "status-active" : "status-ready"}`;
}

async function refreshCrew() {
  const status = await api("/api/status");
  setTripVisible(status.crew.active);
  if (!status.crew.active) return;

  document.querySelector("#crewRoute").textContent =
    status.route.length ? status.route.join(" → ") : "--";
  document.querySelector("#crewRouteLabel").textContent =
    status.route.length ? `Route: ${status.route.join(" → ")}` : "No route selected";
  document.querySelector("#crewAmbulance").textContent = status.crew.ambulance_id;
  document.querySelector("#crewHospital").textContent = status.crew.hospital;
  document.querySelector("#crewEvent").textContent = status.event;
  document.querySelector("#notifyStatus").textContent =
    status.crew.hospital_notified ? "Hospital notified." : "Hospital not notified.";
  document.querySelector("#notifyButton").disabled = status.crew.hospital_notified;
  renderNetworkStatus(status);
}

document.querySelector("#startTripButton").addEventListener("click", async () => {
  try {
    const result = await api("/api/crew/start", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        ambulance_id: document.querySelector("#ambulanceId").value,
        crew_name: document.querySelector("#crewName").value,
        hospital: document.querySelector("#hospital").value,
        start: document.querySelector("#crewStart").value,
        destination: document.querySelector("#crewDestination").value,
      }),
    });
    document.querySelector("#crewEta").textContent =
      result.estimated_time_source === "random_forest"
        ? `${result.estimated_time} min`
        : `${result.estimated_time} sec`;
    await refreshCrew();
  } catch (error) {
    alert(error.message);
  }
});

document.querySelector("#gpsButton").addEventListener("click", () => {
  if (!navigator.geolocation) {
    document.querySelector("#gpsStatus").textContent = "GPS is not supported by this browser.";
    return;
  }

  locationWatchId = navigator.geolocation.watchPosition(
    async (position) => {
      try {
        await api("/api/crew/location", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({
            latitude: position.coords.latitude,
            longitude: position.coords.longitude,
            speed: position.coords.speed ?? 0,
            accuracy: position.coords.accuracy ?? 0,
          }),
        });
        document.querySelector("#gpsStatus").textContent =
          `Sharing location · accuracy ${Math.round(position.coords.accuracy)} m`;
        document.querySelector("#gpsButton").hidden = true;
        document.querySelector("#stopGpsButton").hidden = false;
      } catch (error) {
        document.querySelector("#gpsStatus").textContent = error.message;
      }
    },
    (error) => {
      document.querySelector("#gpsStatus").textContent =
        `Location unavailable: ${error.message}`;
    },
    {enableHighAccuracy: true, maximumAge: 5000, timeout: 10000}
  );
});

document.querySelector("#stopGpsButton").addEventListener("click", () => {
  if (locationWatchId !== null) navigator.geolocation.clearWatch(locationWatchId);
  locationWatchId = null;
  document.querySelector("#gpsStatus").textContent = "Location sharing is stopped.";
  document.querySelector("#gpsButton").hidden = false;
  document.querySelector("#stopGpsButton").hidden = true;
});

document.querySelector("#notifyButton").addEventListener("click", async () => {
  try {
    await api("/api/crew/notify", {method: "POST"});
    await refreshCrew();
  } catch (error) {
    alert(error.message);
  }
});

document.querySelector("#reportButton").addEventListener("click", async () => {
  try {
    const message = document.querySelector("#reportMessage").value.trim();
    if (!message) throw new Error("Enter report details");
    await api("/api/crew/report", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        type: document.querySelector("#reportType").value,
        message,
      }),
    });
    document.querySelector("#reportMessage").value = "";
    await refreshCrew();
  } catch (error) {
    alert(error.message);
  }
});

loadNetwork().then(refreshCrew);
