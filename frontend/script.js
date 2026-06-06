(function () {
  const videoFeed = document.getElementById("videoFeed");
  const loadingOverlay = document.getElementById("loadingOverlay");
  const startBtn = document.getElementById("startBtn");
  const stopBtn = document.getElementById("stopBtn");
  const statusIndicator = document.getElementById("statusIndicator");
  const predictionText = document.getElementById("predictionText");
  const confidenceFill = document.getElementById("confidenceFill");
  const confidencePct = document.getElementById("confidencePct");
  const buildingPhrase = document.getElementById("buildingPhrase");
  const cameraBanner = document.getElementById("cameraBanner");

  const fetchOpts = { credentials: "same-origin" };

  let statusTimer = null;
  let snapshotTimer = null;
  let snapshotBusy = false;

  function setLoading(on) {
    if (!loadingOverlay) return;
    loadingOverlay.style.display = on ? "flex" : "none";
  }

  function setBanner(text) {
    if (!cameraBanner) return;
    if (text) {
      cameraBanner.style.display = "block";
      cameraBanner.textContent = text;
    } else {
      cameraBanner.style.display = "none";
      cameraBanner.textContent = "";
    }
  }

  function stopSnapshotLoop() {
    if (snapshotTimer) {
      clearInterval(snapshotTimer);
      snapshotTimer = null;
    }
    snapshotBusy = false;
    if (videoFeed) {
      const prev = videoFeed.dataset.blobUrl;
      if (prev) {
        try {
          URL.revokeObjectURL(prev);
        } catch (_) {}
        delete videoFeed.dataset.blobUrl;
      }
      videoFeed.removeAttribute("src");
      videoFeed.src = "";
    }
  }

  function startSnapshotLoop() {
    stopSnapshotLoop();
    if (!videoFeed) return;

    const tick = async function () {
      if (snapshotBusy) return;
      snapshotBusy = true;
      try {
        const res = await fetch("/api/snapshot?t=" + Date.now(), fetchOpts);
        if (!res.ok) {
          if (res.status === 401) {
            setBanner("Session expired — refresh and sign in again.");
            stopSnapshotLoop();
          }
          return;
        }
        const blob = await res.blob();
        if (!blob || blob.size < 10) return;
        const url = URL.createObjectURL(blob);
        const prev = videoFeed.dataset.blobUrl;
        if (prev) {
          try {
            URL.revokeObjectURL(prev);
          } catch (_) {}
        }
        videoFeed.dataset.blobUrl = url;
        videoFeed.src = url;
        setLoading(false);
      } catch (e) {
        console.warn("snapshot", e);
      } finally {
        snapshotBusy = false;
      }
    };

    tick();
    snapshotTimer = window.setInterval(tick, 45);
  }

  async function fetchState() {
    try {
      const res = await fetch("/api/state", fetchOpts);
      const data = await res.json();
      if (data.error === "unauthorized") return;

      if (buildingPhrase) {
        const t = (data.building_phrase || "").trim();
        buildingPhrase.textContent = t.length ? t : "_";
      }
      if (predictionText) predictionText.textContent = data.prediction || "No sign detected";

      const c = Math.min(1, Math.max(0, Number(data.confidence) || 0));
      if (confidenceFill) confidenceFill.style.width = c * 100 + "%";
      if (confidencePct) confidencePct.textContent = Math.round(c * 1000) / 10 + "%";

      if (data.is_running && data.camera_error && !data.camera_live) {
        setBanner("Camera: " + data.camera_error);
      } else if (data.is_running && data.camera_error) {
        setBanner("Warning: " + data.camera_error);
      } else {
        setBanner("");
      }

      if (statusIndicator) {
        statusIndicator.classList.remove("idle", "detecting");
        const label = statusIndicator.querySelector("span:last-child");
        if (data.is_running) {
          statusIndicator.classList.add("detecting");
          if (label) label.textContent = data.camera_live ? "LIVE_STREAM" : "STANDBY";
        } else {
          statusIndicator.classList.add("idle");
          if (label) label.textContent = "IDLE";
        }
      }

      if (startBtn && stopBtn) {
        if (data.is_running) {
          startBtn.style.display = "none";
          stopBtn.style.display = "inline-flex";
        } else {
          startBtn.style.display = "inline-flex";
          stopBtn.style.display = "none";
        }
      }
    } catch (e) {
      console.warn("state", e);
    }
  }

  window.toggleCamera = async function () {
    const running = stopBtn && stopBtn.style.display !== "none";
    try {
      if (running) {
        stopSnapshotLoop();
        await fetch("/api/stop_camera", Object.assign({ method: "POST" }, fetchOpts));
        setLoading(true);
        setBanner("");
      } else {
        setLoading(true);
        setBanner("");
        const res = await fetch("/api/start_camera", Object.assign({ method: "POST" }, fetchOpts));
        let data = {};
        try {
          data = await res.json();
        } catch (_) {
          data = {};
        }
        if (!res.ok || data.ok === false) {
          const msg = data.error || "Start failed (" + res.status + ")";
          setBanner(msg);
          setLoading(false);
          alert(msg);
          await fetchState();
          return;
        }
        startSnapshotLoop();
      }
      await fetchState();
    } catch (e) {
      console.error(e);
      setBanner(String(e && e.message ? e.message : e));
      setLoading(false);
      alert("Camera pipeline failed: " + (e && e.message ? e.message : e));
    }
  };

  window.endSessionAndReport = async function () {
    try {
      stopSnapshotLoop();
      const res = await fetch("/api/stop_camera", Object.assign({ method: "POST" }, fetchOpts));
      const data = await res.json().catch(function () {
        return {};
      });
      if (data.report_url) {
        window.location.href = data.report_url;
      } else {
        await fetchState();
      }
    } catch (e) {
      console.error(e);
    }
  };

  window.logout = function () {
    stopSnapshotLoop();
    window.location.href = "/logout";
  };

  if (videoFeed) {
    videoFeed.addEventListener("load", function () {
      setLoading(false);
    });
    videoFeed.addEventListener("error", function () {
      setLoading(false);
      setBanner(
        "Video preview failed to render. Try refreshing. If it persists, set env BLACKBOX_CAMERA_INDEX (0/1/2) and BLACKBOX_CAMERA_API (MSMF or DSHOW)."
      );
    });
  }

  if (statusTimer) clearInterval(statusTimer);
  statusTimer = setInterval(fetchState, 250);
  fetchState();
})();
