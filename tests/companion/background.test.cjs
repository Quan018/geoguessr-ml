const { test } = require("node:test");
const assert = require("node:assert/strict");
const vm = require("node:vm");
const fs = require("node:fs");
const crypto = require("node:crypto");
function worker({
  focused = true,
  delayPrediction = false,
  controllerReady = true,
  controllerFails = false,
} = {}) {
  const state = {
      captures: 0,
      placements: 0,
      injections: 0,
      controllerReady,
      token: "a".repeat(32),
    },
    callbacks = {};
  const chrome = {
    runtime: {
      id: "fixture",
      getURL: (path) => "chrome-extension://fixture/" + path,
      onMessage: { addListener: (fn) => (callbacks.message = fn) },
    },
    storage: {
      local: {
        get: async () => ({ token: state.token }),
        set: async (value) => Object.assign(state, value),
      },
    },
    windows: { get: async () => ({ focused }) },
    tabs: {
      query: async () => [{ id: 1, url: "https://openguessr.com/" }],
      get: async () => ({
        id: 1,
        active: true,
        windowId: 2,
        url: "https://openguessr.com/",
      }),
      captureVisibleTab: async () => {
        state.captures++;
        return "data:image/png;base64,AAAA";
      },
      sendMessage: async (_id, message) =>
        message.type === "show"
          ? { controllerReady: state.controllerReady }
          : undefined,
      onRemoved: { addListener: () => {} },
      onUpdated: { addListener: () => {} },
    },
    scripting: {
      executeScript: async (script) => {
        if (script.files) {
          state.injections++;
          state.controllerReady = !controllerFails;
          return [];
        }
        state.placements++;
        return [{ result: { event: "map_click_requested" } }];
      },
    },
  };
  const context = vm.createContext({
    chrome,
    crypto,
    AbortSignal,
    URL,
    Date,
    Map,
    Set,
    console,
  });
  context.importScripts = () =>
    vm.runInContext(fs.readFileSync("companion/core.js", "utf8"), context);
  context.fetch = async (url, options) => {
    if (url.endsWith("/info"))
      return { ok: true, json: async () => ({ encoder: "fixture" }) };
    if (delayPrediction)
      await new Promise((resolve) => {
        state.finish = resolve;
      });
    return {
      ok: true,
      json: async () => ({
        coordinate_guess: { latitude: 1, longitude: 2 },
        predictions: [],
      }),
    };
  };
  vm.runInContext(fs.readFileSync("companion/background.js", "utf8"), context);
  const sender = {
    id: "fixture",
    url: "https://openguessr.com/",
    tab: { id: 1, url: "https://openguessr.com/" },
  };
  const send = (message, source = sender) =>
    new Promise((resolve) => callbacks.message(message, source, resolve));
  return { state, send, sender };
}
test("background refuses unrelated tab and background window capture", async () => {
  const w = worker({ focused: false });
  const reply = await w.send({ type: "predict" });
  assert.equal(reply.ok, false);
  assert.equal(w.state.captures, 0);
  const foreign = await w.send(
    { type: "predict" },
    { ...w.sender, tab: { id: 1, url: "https://example.com/" } },
  );
  assert.equal(foreign.ok, false);
  assert.equal(w.state.captures, 0);
});
test("one prediction can request exactly one map placement", async () => {
  const w = worker(),
    result = await w.send({
      type: "predict",
      viewport: { width: 100, height: 100 },
      crop: {},
    });
  assert.equal(result.ok, true);
  assert.equal((await w.send({ type: "place", id: result.value.id })).ok, true);
  assert.equal(
    (await w.send({ type: "place", id: result.value.id })).ok,
    false,
  );
  assert.equal(w.state.placements, 1);
});
test("stop during inference invalidates the eventual prediction", async () => {
  const w = worker({ delayPrediction: true }),
    pending = w.send({ type: "predict" });
  while (!w.state.finish) await new Promise((r) => setImmediate(r));
  await w.send({ type: "discard" });
  w.state.finish();
  const result = await pending;
  assert.equal(result.ok, false);
  assert.match(result.error, /Stopped/);
  assert.equal((await w.send({ type: "place", id: "anything" })).ok, false);
  assert.equal(w.state.placements, 0);
});
test("page content cannot change the pairing token", async () => {
  const w = worker();
  const result = await w.send({ type: "pair", token: "b".repeat(32) });
  assert.equal(result.ok, false);
  assert.equal(w.state.token, "a".repeat(32));
});
test("opening controls recovers a missing page controller and waits for acknowledgment", async () => {
  const w = worker({ controllerReady: false });
  const popup = { id: "fixture", url: "chrome-extension://fixture/popup.html" };
  assert.equal((await w.send({ type: "open" }, popup)).ok, true);
  assert.equal(w.state.injections, 1);
  assert.equal((await w.send({ type: "open" }, popup)).ok, true);
  assert.equal(w.state.injections, 1);
  assert.equal(w.state.captures, 0);
});
test("opening controls reports failure when injection never acknowledges", async () => {
  const w = worker({ controllerReady: false, controllerFails: true });
  const reply = await w.send(
    { type: "open" },
    { id: "fixture", url: "chrome-extension://fixture/popup.html" },
  );
  assert.equal(reply.ok, false);
  assert.match(reply.error, /controller did not load/);
  assert.equal(w.state.captures, 0);
});
