importScripts("core.js");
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
        ready = await chrome.tabs.sendMessage(tab.id, { type: "show" });
      } catch {}
      if (!ready?.controllerReady) {
        await chrome.scripting.executeScript({
          target: { tabId: tab.id },
          files: ["core.js", "content.js"],
        });
        ready = await chrome.tabs.sendMessage(tab.id, { type: "show" });
      }
      if (!ready?.controllerReady)
        throw new Error(
          "The page controller did not load. Refresh the game and reopen the companion.",
        );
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
      if (busy.has(tabId)) throw new Error("A prediction is already running.");
      busy.add(tabId);
      predictions.delete(tabId);
      const nonce = crypto.randomUUID();
      requests.set(tabId, nonce);
      try {
        const tab = await active(tabId);
        const image = await chrome.tabs.captureVisibleTab(tab.windowId, {
          format: "png",
        });
        await chrome.tabs.sendMessage(tabId, { type: "capture-complete" });
        await active(tabId);
        if (requests.get(tabId) !== nonce) throw new Error("Stopped.");
        const result = await request("/companion/predict", {
          frame: image.split(",")[1],
          crop: message.crop,
          viewport: message.viewport,
        });
        await active(tabId);
        if (requests.get(tabId) !== nonce) throw new Error("Stopped.");
        const id = crypto.randomUUID();
        predictions.set(tabId, { id, result, created: Date.now() });
        return { id, ...result };
      } finally {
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
