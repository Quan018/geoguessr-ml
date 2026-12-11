(() => {
  try {
    if (globalThis.__geoMlController?.version === "0.3.6") return;
    globalThis.__geoMlController?.stop();
    document.getElementById("geo-ml-companion")?.remove();
    const host = document.createElement("div");
    host.id = "geo-ml-companion";
    Object.assign(host.style, {
      position: "fixed",
      top: "16px",
      left: "16px",
      zIndex: "2147483647",
    });
    const shadow = host.attachShadow({ mode: "open" });
    shadow.innerHTML = `<style>
  :host{all:initial}:host([hidden]){display:none!important}
  section{box-sizing:border-box;width:min(310px,calc(100vw - 32px));max-height:calc(100vh - 32px);overflow:auto;padding:16px;background:#111c16f5;color:#edf2e9;border:1px solid #52624c;border-radius:14px;box-shadow:0 8px 30px #0005;font:13px/1.45 system-ui}
  h2{font-size:19px;margin:0 0 2px;letter-spacing:-.4px}small{color:#b2c0ac}p{margin:10px 0}
  button{padding:9px 11px;margin:0;border:1px solid #77896c;border-radius:7px;background:#d8ef8c;color:#162014;cursor:pointer;font:inherit;font-weight:600}
  button:hover{filter:brightness(1.08)}button:focus-visible,summary:focus-visible{outline:2px solid #d8ef8c;outline-offset:3px}
  .actions{display:grid;grid-template-columns:1fr auto;gap:7px;margin:14px 0 10px}.secondary{display:flex;gap:7px;flex-wrap:wrap}
  .secondary button,#compare,#export{background:#26352b;color:#edf2e9;border-color:#52624c;font-weight:500}
  button.stop{background:#f1c0ae;border-color:#dba38e}#close{float:right;background:none;border:0;color:#b2c0ac;font-size:20px;padding:0 3px}
  label{display:block;margin:10px 0}input{accent-color:#d8ef8c}#status{white-space:pre-wrap;overflow-wrap:anywhere;border-left:2px solid #d8ef8c;padding-left:10px;margin:14px 0}ol{padding-left:23px;margin:12px 0}li{padding:3px 0}li:first-child{color:#d8ef8c;font-weight:650}
  details{border-top:1px solid #34483b;padding-top:10px;margin-top:12px}summary{cursor:pointer;color:#b2c0ac;font-size:12px}#previews{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-top:10px}#previews img{width:100%;border-radius:4px}#first{color:#b2c0ac;font-size:12px}.note{font-size:11px;line-height:1.5;margin:12px 0 0}
  </style>
  <section aria-label="GeoGuessr ML controls"><button id="close" aria-label="Hide companion">×</button><h2>GeoGuessr ML</h2><small>Street scene → country · runs locally</small>
  <div class="actions"><button id="one">Play one round</button><button class="stop" id="stop">Stop</button></div>
  <div class="secondary"><button id="start">Start five rounds</button><button id="predict">Predict</button></div>
  <p id="status" role="status">Ready. Keep this game tab active.</p><p id="first" hidden></p><ol id="guesses"></ol>
  <details id="view-details" hidden><summary>Captured street views</summary><div id="previews"></div></details>
  <details><summary>Tools and settings</summary><p><button id="compare">Compare camera views</button></p>
  <label><input id="multi" type="checkbox"> Use four camera views for play (experimental)</label>
  <label><input id="advance" type="checkbox"> Advance singleplayer practice rounds</label>
  <p><small>For shared games, leave practice advancement off.</small></p><button id="export">Export run log</button></details>
  <p class="note"><small>The pin represents the predicted country, not an exact location. Percentages are model scores, not certainty.</small></p></section>`;
    document.documentElement.append(host);
    host.hidden = true;
    const status = shadow.getElementById("status"),
      guesses = shadow.getElementById("guesses");
    let generation = 0,
      running = false,
      lastHash = null,
      captureGuard = null;
    const events = [];
    const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
    const record = (event, data = {}) => {
      events.push({ time: new Date().toISOString(), event, ...data });
      if (events.length > 250) events.shift();
    };
    const rect = (element) => {
      const r = element.getBoundingClientRect();
      return { x: r.x, y: r.y, width: r.width, height: r.height };
    };
    function visible(element) {
      const r = element.getBoundingClientRect(),
        s = getComputedStyle(element);
      return (
        r.width > 2 &&
        r.height > 2 &&
        r.bottom > 0 &&
        r.right > 0 &&
        r.top < innerHeight &&
        r.left < innerWidth &&
        s.visibility !== "hidden" &&
        s.display !== "none"
      );
    }
    function label(element) {
      return (
        element.innerText ||
        element.value ||
        element.getAttribute("aria-label") ||
        ""
      )
        .replace(/\s+/g, " ")
        .trim()
        .toLowerCase();
    }
    function control(names, enabled = true) {
      return [
        ...document.querySelectorAll(
          'button,[role="button"],input[type="submit"]',
        ),
      ].find((element) => {
        if (!visible(element) || !names.includes(label(element))) return false;
        if (
          enabled &&
          (element.disabled || element.getAttribute("aria-disabled") === "true")
        )
          return false;
        const r = element.getBoundingClientRect(),
          hit = document.elementFromPoint(
            r.x + r.width / 2,
            r.y + r.height / 2,
          );
        return hit === element || element.contains(hit);
      });
    }
    const guess = (enabled) =>
      control([
        "guess", "make a guess", "submit guess",
        ...(enabled === false ? ["place your pin on the map"] : []),
      ], enabled);
    const next = () =>
      control(["next", "next round", "start next round", "play next", "play again", "continue"]);
    function finishedGame() {
      return !!(
        (control(["play again"]) &&
          control(["leave", "back to lobby", "return to lobby"])) ||
        (control(["game summary"]) && control(["continue"]))
      );
    }
    function finishGame(completed) {
      status.textContent = "Game finished. Start a new game when ready.";
      record("game_finished", { completed_rounds: completed });
    }
    function roundKey() {
      for (const e of document.querySelectorAll(
        '[class*="round"],[data-qa*="round"]',
      )) {
        if (!visible(e)) continue;
        const match = e.innerText
          ?.slice(0, 160)
          .match(/\bround\s*(\d+)\s*(?:\/|of)\s*(\d+)/i);
        if (match) return `${location.pathname}:${match[1]}/${match[2]}`;
      }
      return location.pathname;
    }
    function sceneElement() {
      const selectors = location.hostname.includes("openguessr")
        ? ["iframe", '[class*="panorama"]']
        : ['[class*="game-panorama"]', '[class*="panorama"]'];
      for (const selector of selectors) {
        const elements = [...document.querySelectorAll(selector)]
          .filter(visible)
          .filter((e) => {
            const r = e.getBoundingClientRect();
            return r.width > 250 && r.height > 200;
          });
        if (elements.length)
          return elements.sort((a, b) => {
            const x = a.getBoundingClientRect(),
              y = b.getBoundingClientRect();
            return y.width * y.height - x.width * x.height;
          })[0];
      }
      throw new Error(
        "Street-view element not recognized. This site adapter needs a live adjustment.",
      );
    }
    function ensure(id) {
      if (id !== generation || document.visibilityState !== "visible")
        throw new Error("Stopped or game tab hidden.");
    }
    async function send(message) {
      const reply = await chrome.runtime.sendMessage(message);
      if (!reply?.ok)
        throw new Error(reply?.error || "Companion worker did not respond.");
      return reply.value;
    }
    function show(result) {
      const first = shadow.getElementById("first");
      first.hidden = result.view_count !== 4;
      const baseline = result.first_view_predictions?.[0];
      first.textContent = baseline
        ? `First view alone: ${baseline.country} · ${(baseline.probability * 100).toFixed(1)}%. Below: combined views.`
        : "";
      const previews = shadow.getElementById("previews");
      previews.replaceChildren();
      for (const [index, source] of (result.view_previews || []).entries()) {
        const image = document.createElement("img");
        image.src = source;
        image.alt = `Captured street view ${index + 1}`;
        previews.append(image);
      }
      shadow.getElementById("view-details").hidden =
        !previews.childElementCount;
      guesses.replaceChildren();
      for (const prediction of result.predictions.slice(0, 3)) {
        const li = document.createElement("li");
        li.textContent = `${prediction.country} · ${(prediction.probability * 100).toFixed(1)}%`;
        guesses.append(li);
      }
    }
    async function playOne(id, submit, viewCount = 1) {
      ensure(id);
      if (!guess(false) || next())
        throw new Error(
          "A street round with a visible Guess control is required.",
        );
      guesses.replaceChildren();
      shadow.getElementById("first").hidden = true;
      shadow.getElementById("previews").replaceChildren();
      shadow.getElementById("view-details").hidden = true;
      const beforeKey = roundKey(),
        element = sceneElement();
      const map = await send({ type: "map-info" });
      ensure(id);
      const viewport = { width: innerWidth, height: innerHeight };
      const crop = GeoMlCore.sceneRect(rect(element), map.rect, viewport);
      const layout = JSON.stringify({ viewport, crop });
      status.textContent = "Capturing street pixels and predicting…";
      captureGuard = { id, beforeKey, element, layout };
      host.hidden = true;
      let result;
      try {
        await new Promise((resolve) =>
          requestAnimationFrame(() => requestAnimationFrame(resolve)),
        );
        ensure(id);
        result = await send({
          type: "predict",
          crop,
          viewport,
          view_count: viewCount,
        });
      } finally {
        host.hidden = false;
        captureGuard = null;
      }
      ensure(id);
      const currentMap = await send({ type: "map-info" });
      ensure(id);
      const nowViewport = { width: innerWidth, height: innerHeight };
      const nowCrop = GeoMlCore.sceneRect(
        rect(element),
        currentMap.rect,
        nowViewport,
      );
      if (
        beforeKey !== roundKey() ||
        layout !== JSON.stringify({ viewport: nowViewport, crop: nowCrop }) ||
        !guess(false) ||
        next()
      )
        throw new Error(
          "Round or layout changed during prediction. Capture again.",
        );
      show(result);
      const hash = result.image_hashes?.[0] || result.image_sha256?.[0];
      if (submit && hash && hash === lastHash)
        throw new Error(
          "This scene was already submitted. Waiting for a fresh round.",
        );
      record("prediction_locked", {
        round: beforeKey,
        model_id: result.model_id,
        predictions: result.predictions.slice(0, 5),
        first_view_predictions: result.first_view_predictions?.slice(0, 5),
        view_count: result.view_count,
        captures: result.captures,
        capture_attempts: result.capture_attempts,
        coordinate_guess: result.coordinate_guess,
        capture: result.capture,
        image_sha256: result.image_sha256,
      });
      if (!submit) {
        status.textContent =
          viewCount === 4
            ? "Four-view prediction ready. No map action sent."
            : "Prediction ready. No map action sent.";
        return;
      }
      status.textContent = "Placing the model’s country anchor…";
      ensure(id);
      const placed = await send({ type: "place", id: result.id });
      ensure(id);
      record("map_click_requested", placed);
      await sleep(600);
      ensure(id);
      const button = guess(true);
      if (!button || roundKey() !== beforeKey || next())
        throw new Error(
          "Guess button is not ready after map placement. Stopped before submission.",
        );
      button.click();
      record("submission_clicked", { round: beforeKey });
      lastHash = hash;
      status.textContent = "Submission clicked. Waiting for the game result…";
      const deadline = Date.now() + 30000;
      while (Date.now() < deadline) {
        ensure(id);
        if (next() || !guess(false) || roundKey() !== beforeKey) {
          record("result_transition_observed");
          status.textContent = "Game transition observed.";
          return;
        }
        await sleep(300);
      }
      throw new Error(
        "No result transition observed. Inspect the game before continuing.",
      );
    }
    async function start(count, submit, viewCount = 1) {
      if (running) return;
      running = true;
      const id = ++generation;
      try {
        for (let i = 0; i < count; i++) {
          if (finishedGame()) {
            finishGame(i);
            return;
          }
          if (i) {
            status.textContent = "Waiting for the next round…";
            const end = Date.now() + 180000;
            let advanced = false;
            while (Date.now() < end) {
              ensure(id);
              if (finishedGame()) {
                finishGame(i);
                return;
              }
              const button = next();
              if (
                button &&
                shadow.getElementById("advance").checked &&
                !advanced
              ) {
                button.click();
                record("practice_next_clicked");
                advanced = true;
                await sleep(1200);
              }
              if (!next() && guess(false)) break;
              await sleep(500);
            }
            ensure(id);
            if (next() || !guess(false))
              throw new Error("No next round became ready.");
          }
          await playOne(id, submit, viewCount);
        }
        if (count > 1) status.textContent = `Finished ${count} rounds. Ready for a new game.`;
      } catch (error) {
        if (id === generation) {
          status.textContent = error.message;
          record("stopped", { reason: error.message });
        }
      } finally {
        if (id === generation) running = false;
      }
    }
    function stop() {
      generation++;
      captureGuard = null;
      running = false;
      host.hidden = false;
      status.textContent = "Stopped.";
      record("user_stopped");
      send({ type: "discard" }).catch(() => {});
    }
    shadow.getElementById("predict").onclick = () => start(1, false);
    shadow.getElementById("one").onclick = () =>
      start(1, true, shadow.getElementById("multi").checked ? 4 : 1);
    shadow.getElementById("compare").onclick = () => start(1, false, 4);
    shadow.getElementById("start").onclick = () =>
      start(5, true, shadow.getElementById("multi").checked ? 4 : 1);
    shadow.getElementById("stop").onclick = stop;
    shadow.getElementById("close").onclick = () => {
      stop();
      host.hidden = true;
    };
    shadow.getElementById("export").onclick = () => {
      const a = document.createElement("a"),
        url = URL.createObjectURL(
          new Blob([JSON.stringify(events, null, 2)], {
            type: "application/json",
          }),
        );
      a.href = url;
      a.download = "geoguessr-ml-run.json";
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    };
    function prepareCapture(map) {
      const guard = captureGuard;
      if (!guard) throw new Error("Capture was stopped.");
      ensure(guard.id);
      if (!map?.rect)
        throw new Error("Current guessing-map bounds are required.");
      const viewport = { width: innerWidth, height: innerHeight };
      const crop = GeoMlCore.sceneRect(rect(guard.element), map.rect, viewport);
      if (
        !guard.element.isConnected ||
        guard.beforeKey !== roundKey() ||
        guard.layout !== JSON.stringify({ viewport, crop }) ||
        !guess(false) ||
        next()
      )
        throw new Error("Round or layout changed between camera views.");
      host.hidden = true;
      ensure(guard.id);
      return { captureHidden: true };
    }
    function captureComplete(view, total) {
      host.hidden = false;
      if (view && total === 4 && captureGuard?.id === generation)
        status.textContent = `Captured street view ${view}/4…`;
    }
    chrome.runtime.onMessage.addListener((message, _sender, reply) => {
      if (message.type === "prepare-capture") {
        send({ type: "map-info" })
          .then((map) => prepareCapture(map))
          .then(reply, (error) => {
            host.hidden = false;
            reply({ error: error.message });
          });
        return true;
      }
      if (message.type === "show" || message.type === "capture-complete") {
        host.hidden = false;
        if (
          message.view &&
          message.total === 4 &&
          captureGuard?.id === generation
        )
          status.textContent = `Captured street view ${message.view}/4…`;
        if (message.type === "show" && typeof reply === "function")
          reply({ controllerReady: true });
      }
      return false;
    });
    globalThis.__geoMlController = {
      stop,
      prepareCapture,
      captureComplete,
      show: () => {
        host.hidden = false;
      },
      version: "0.3.6",
    };
  } catch (error) {
    globalThis.__geoMlStartupError = error.message;
    throw error;
  }
})();
