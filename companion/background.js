importScripts("core.js", "camera.js");
const API = "http://127.0.0.1:8765",
  predictions = new Map(),
  busy = new Set(),
  requests = new Map();
async function request(path, body) {
  const { token } = await chrome.storage.local.get("token");
  if (!token) throw new Error("Pair the companion with the local model first.");
  const response = await fetch(API + path, {
    method: body ? "POST" : "GET",
    headers: { "X-Companion-Token": token, "Content-Type": "application/json" },
    body: body ? JSON.stringify(body) : undefined,
    signal: AbortSignal.timeout(60000),
  });
  const data = await response.json();
  if (!response.ok)
    throw new Error(data.error || "Local model request failed.");
  return data;
}
async function active(tabId) {
  const tab = await chrome.tabs.get(tabId),
    win = await chrome.windows.get(tab.windowId);
  if (!tab.active || !win.focused || !GeoMlCore.supported(tab.url))
    throw new Error("Keep the game tab active in the foreground.");
  return tab;
}
async function mapAction(tabId, kind, anchor) {
  await active(tabId);
  const results = await chrome.scripting.executeScript({
    target: { tabId },
    world: "MAIN",
    func: (kind, anchor) => {
      const bridge = window.__geoMlMapBridge;
      if (!bridge)
        throw new Error(
          "Map companion not installed in this page. Refresh the game once.",
        );
      return kind === "info"
        ? bridge.info()
        : bridge.place(anchor.latitude, anchor.longitude);
    },
    args: [kind, anchor || null],
  });
  if (!results?.[0]?.result) throw new Error("The game map did not answer.");
  return results[0].result;
}
async function cameraFrame(tabId) {
  await active(tabId);
  if (
    !(await chrome.permissions.contains({
      origins: ["https://www.google.com/*", "https://google.com/*"],
    }))
  )
    throw new Error(
      "Enable camera comparison from the extension popup first. Single-view mode still works.",
    );
  const frames = await chrome.scripting.executeScript({
    target: { tabId, allFrames: true },
    func: geoMlCameraControl,
    args: ["probe"],
  });
  const matches = frames.filter((frame) => frame.result?.cameraReady);
  if (matches.length !== 1)
    throw new Error(
      "Exactly one street camera with rotation controls is required.",
    );
  return matches[0].frameId;
}
async function turnCamera(tabId, frameId, direction) {
  await active(tabId);
  const results = await chrome.scripting.executeScript({
    target: { tabId, frameIds: [frameId] },
    func: geoMlCameraControl,
    args: [direction],
  });
  if (!results?.[0]?.result?.cameraTurnRequested)
    throw new Error("Camera control disappeared. Stopped.");
}
async function checkRequest(tabId, nonce) {
  await active(tabId);
  if (requests.get(tabId) !== nonce) throw new Error("Stopped.");
}
async function settleCamera(tabId, nonce, milliseconds) {
  const end = Date.now() + milliseconds;
  while (Date.now() < end) {
    await new Promise((resolve) =>
      setTimeout(resolve, Math.min(150, end - Date.now())),
    );
    await checkRequest(tabId, nonce);
  }
}
async function revealCapturePanel(tabId, view, total) {
  await chrome.scripting.executeScript({
    target: { tabId, frameIds: [0] },
    func: (view, total) => {
      const controller = globalThis.__geoMlController;
      if (controller?.captureComplete) controller.captureComplete(view, total);
      else controller?.show?.();
      return { panelVisible: true };
    },
    args: [view || 0, total || 0],
  });
}
chrome.runtime.onMessage.addListener((message, sender, reply) => {
  (async () => {
    if (sender.id !== chrome.runtime.id) throw new Error("Unknown sender.");
    if (message.type === "pair") {
      if (sender.tab || !sender.url?.startsWith(chrome.runtime.getURL("")))
        throw new Error("Pair through the extension popup.");
      if (
        typeof message.token !== "string" ||
        message.token.length < 20 ||
        message.token.length > 200
      )
        throw new Error("Paste the pairing token printed by Python.");
      await chrome.storage.local.set({ token: message.token.trim() });
      return await request("/companion/info");
    }
    if (message.type === "open") {
      if (sender.tab || !sender.url?.startsWith(chrome.runtime.getURL("")))
        throw new Error("Open controls from the extension popup.");
      const [tab] = await chrome.tabs.query({
        active: true,
        currentWindow: true,
      });
      if (!tab || !GeoMlCore.supported(tab.url))
        throw new Error("Open a GeoGuessr or OpenGuessr round first.");
      let ready;
      try {
        ready = await chrome.tabs.sendMessage(
          tab.id,
          { type: "show" },
          { frameId: 0 },
        );
      } catch {}
      if (!ready?.controllerReady) {
        await chrome.scripting.executeScript({
          target: { tabId: tab.id },
          files: ["core.js", "content.js"],
        });
        ready = await chrome.tabs.sendMessage(
          tab.id,
          { type: "show" },
          { frameId: 0 },
        );
      }
      if (!ready?.controllerReady) {
        const diagnostic = await chrome.scripting.executeScript({
          target: { tabId: tab.id, frameIds: [0] },
          func: () => {
            globalThis.__geoMlController?.show?.();
            return {
              controllerReady:
                typeof globalThis.__geoMlController?.show === "function",
              error: globalThis.__geoMlStartupError,
              version: globalThis.__geoMlController?.version,
              panel: !!document.getElementById("geo-ml-companion"),
            };
          },
        });
        ready = diagnostic?.[0]?.result;
        if (!ready?.controllerReady)
          throw new Error(
            `Page controls did not load: ${ready?.error || JSON.stringify(ready)}. Refresh the game.`,
          );
      }
      return { ok: true };
    }
    if (!sender.tab || !GeoMlCore.supported(sender.tab.url))
      throw new Error("Unsupported game page.");
    const tabId = sender.tab.id;
    if (message.type === "discard") {
      predictions.delete(tabId);
      requests.delete(tabId);
      return { ok: true };
    }
    if (message.type === "map-info") return await mapAction(tabId, "info");
    if (message.type === "predict") {
      const count = message.view_count ?? 1;
      if (![1, 4].includes(count))
        throw new Error("Choose one or four camera views.");
      if (busy.has(tabId)) throw new Error("A prediction is already running.");
      busy.add(tabId);
      predictions.delete(tabId);
      const nonce = crypto.randomUUID();
      requests.set(tabId, nonce);
      try {
        const tab = await active(tabId);
        const frameId = count === 4 ? await cameraFrame(tabId) : null;
        const frames = [],
          attempts = [];
        let turns = 0;
        for (let index = 0; index < count; index++) {
          await checkRequest(tabId, nonce);
          if (index) {
            await turnCamera(tabId, frameId, "right");
            turns++;
            await settleCamera(tabId, nonce, 1000);
          }
          let captured = false;
          for (let attempt = 1; attempt <= 5; attempt++) {
            await checkRequest(tabId, nonce);
            const currentMap = await mapAction(tabId, "info");
            const preparedFrames = await chrome.scripting.executeScript({
              target: { tabId, frameIds: [0] },
              func: (map) => {
                if (!globalThis.__geoMlController?.prepareCapture)
                  throw new Error("Page capture guard is not available.");
                return globalThis.__geoMlController.prepareCapture(map);
              },
              args: [currentMap],
            });
            const prepared = preparedFrames?.[0]?.result;
            if (!prepared?.captureHidden)
              throw new Error(
                prepared?.error || "Scene capture guard did not answer.",
              );
            await settleCamera(tabId, nonce, 100);
            const image = await chrome.tabs.captureVisibleTab(tab.windowId, {
              format: count === 4 ? "jpeg" : "png",
              quality: 90,
            });
            const frame = {
              frame: image.split(",")[1],
              crop: message.crop,
              viewport: message.viewport,
            };
            // The pixels are captured; keep Stop reachable during the local check.
            await revealCapturePanel(tabId);
            const quality = await request("/companion/check-frame", frame);
            await checkRequest(tabId, nonce);
            if (quality.ready === true) {
              frames.push(frame);
              attempts.push(attempt);
              captured = true;
              break;
            }
            // The next attempt hides the panel again before capturing pixels.
            if (attempt < 5) await settleCamera(tabId, nonce, 1000);
          }
          if (!captured)
            throw new Error(
              "Street image stayed blank after five captures. No prediction or map input sent.",
            );
          await revealCapturePanel(tabId, index + 1, count);
        }
        // Reverse exactly the turns requested, without reading the camera heading.
        for (let index = 0; index < turns; index++) {
          await checkRequest(tabId, nonce);
          await turnCamera(tabId, frameId, "left");
          await settleCamera(tabId, nonce, 1000);
        }
        await checkRequest(tabId, nonce);
        const result = await request(
          "/companion/predict",
          count === 1 ? frames[0] : { frames },
        );
        result.capture_attempts = attempts;
        await active(tabId);
        if (requests.get(tabId) !== nonce) throw new Error("Stopped.");
        const id = crypto.randomUUID();
        predictions.set(tabId, { id, result, created: Date.now() });
        return { id, ...result };
      } finally {
        await revealCapturePanel(tabId).catch(() => {});
        busy.delete(tabId);
        requests.delete(tabId);
      }
    }
    if (message.type === "place") {
      const saved = predictions.get(tabId);
      if (
        !saved ||
        saved.id !== message.id ||
        Date.now() - saved.created > 120000
      )
        throw new Error("Prediction expired. Capture this round again.");
      const anchor = saved.result.coordinate_guess;
      if (!anchor) throw new Error("The local model has no country anchor.");
      predictions.delete(tabId); // Each prediction can place at most one pin.
      return await mapAction(tabId, "place", anchor);
    }
    throw new Error("Unknown companion command.");
  })().then(
    (value) => reply({ ok: true, value }),
    (error) => reply({ ok: false, error: error.message }),
  );
  return true;
});
chrome.tabs.onRemoved.addListener((id) => {
  predictions.delete(id);
  requests.delete(id);
});
chrome.tabs.onUpdated.addListener((id, change) => {
  if (change.status === "loading") {
    predictions.delete(id);
    requests.delete(id);
  }
});
