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
  cameraPermission = true,
  delayCamera = false,
  messageAck = true,
  blankChecks = 0,
} = {}) {
  const state = {
      captures: 0,
      time: 0,
      turns: [],
      frameBodies: [],
      qualityChecks: 0,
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
    permissions: { contains: async () => cameraPermission },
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
          ? messageAck
            ? { controllerReady: state.controllerReady }
            : undefined
          : message.type === "prepare-capture"
            ? { captureHidden: true }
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
        if (script.func?.name === "geoMlCameraControl") {
          if (script.args[0] === "probe")
            return [{ frameId: 2, result: { cameraReady: true } }];
          state.turns.push(script.args[0]);
          if (delayCamera && script.args[0] === "right")
            await new Promise((resolve) => (state.finishTurn = resolve));
          return [{ result: { cameraTurnRequested: script.args[0] } }];
        }
        if (script.target.frameIds?.[0] === 0) {
          if (script.args?.length === 1)
            return [{ result: { captureHidden: true } }];
          if (script.args?.length === 2)
            return [{ result: { panelVisible: true } }];
          return [
            {
              result: {
                controllerReady: state.controllerReady,
                error: controllerFails ? "fixture startup failure" : undefined,
              },
            },
          ];
        }
        if (script.args?.[0] === "info")
          return [{ result: { rect: { x: 0, y: 0, width: 20, height: 20 } } }];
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
    Date: class extends Date {
      static now() {
        return state.time;
      }
    },
    setTimeout: (fn, ms) => {
      state.time += ms;
      setImmediate(fn);
    },
    Map,
    Set,
    console,
  });
  context.importScripts = (...files) => {
    for (const file of files)
      vm.runInContext(fs.readFileSync("companion/" + file, "utf8"), context);
  };
  context.fetch = async (url, options) => {
    if (url.endsWith("/info"))
      return { ok: true, json: async () => ({ encoder: "fixture" }) };
    if (url.endsWith("/check-frame")) {
      state.qualityChecks++;
      return {ok: true, json: async () => ({ready: state.qualityChecks > blankChecks})};
    }
    state.frameBodies.push(JSON.parse(options.body));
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
  assert.match(reply.error, /Page controls did not load/);
  assert.equal(w.state.captures, 0);
});

test("four-view capture fuses four frames and reverses only its camera turns", async () => {
  const w = worker();
  const result = await w.send({
    type: "predict",
    view_count: 4,
    viewport: { width: 100, height: 100 },
    crop: {},
  });
  assert.equal(result.ok, true);
  assert.equal(w.state.captures, 4);
  assert.deepEqual(w.state.turns, [
    "right",
    "right",
    "right",
    "left",
    "left",
    "left",
  ]);
  assert.equal(w.state.frameBodies[0].frames.length, 4);
  assert.equal(w.state.placements, 0);
});
test("blank first frames are retried before inference without extra camera turns", async () => {
  const w = worker({blankChecks: 2});
  const reply = await w.send({type:"predict",view_count:4,viewport:{width:100,height:100},crop:{}});
  assert.equal(reply.ok,true);
  assert.equal(w.state.captures,6);
  assert.equal(w.state.frameBodies.length,1);
  assert.equal(w.state.frameBodies[0].frames.length,4);
  assert.deepEqual(Array.from(reply.value.capture_attempts),[3,1,1,1]);
  assert.deepEqual(w.state.turns,["right","right","right","left","left","left"]);
});
test("persistent black frames fail closed before model inference or placement", async () => {
  const w = worker({blankChecks: Infinity});
  const reply = await w.send({type:"predict",view_count:4,viewport:{width:100,height:100},crop:{}});
  assert.equal(reply.ok,false);
  assert.match(reply.error,/stayed blank/);
  assert.equal(w.state.captures,5);
  assert.equal(w.state.frameBodies.length,0);
  assert.equal(w.state.placements,0);
  assert.deepEqual(w.state.turns,[]);
});
test("Stop cancels black-frame retries without inference or another capture", async () => {
  const w = worker({blankChecks: Infinity});
  const pending = w.send({type:"predict",viewport:{width:100,height:100},crop:{}});
  while(!w.state.qualityChecks) await new Promise(r=>setImmediate(r));
  await w.send({type:"discard"});
  assert.equal((await pending).ok,false);
  assert.equal(w.state.captures,1);
  assert.equal(w.state.frameBodies.length,0);
});
test("camera comparison refuses missing optional permission before capture", async () => {
  const w = worker({ cameraPermission: false });
  assert.equal((await w.send({ type: "predict", view_count: 4 })).ok, false);
  assert.equal(w.state.captures, 0);
  assert.deepEqual(w.state.turns, []);
});
test("Stop during a camera turn prevents further capture and camera actions", async () => {
  const w = worker({ delayCamera: true });
  const pending = w.send({
    type: "predict",
    view_count: 4,
    viewport: { width: 100, height: 100 },
    crop: {},
  });
  while (!w.state.finishTurn)
    await new Promise((resolve) => setImmediate(resolve));
  await w.send({ type: "discard" });
  w.state.finishTurn();
  assert.equal((await pending).ok, false);
  assert.equal(w.state.captures, 1);
  assert.deepEqual(w.state.turns, ["right"]);
  assert.equal(w.state.placements, 0);
});

test("controls open through the isolated-world fallback when a browser omits message replies", async () => {
  const w = worker({ messageAck: false });
  const result = await w.send(
    { type: "open" },
    { id: "fixture", url: "chrome-extension://fixture/popup.html" },
  );
  assert.equal(result.ok, true);
  assert.equal(w.state.captures, 0);
  assert.equal(w.state.placements, 0);
});
