const { test } = require("node:test");
const assert = require("node:assert/strict");
const { sceneRect, intersect, supported } = require("../../companion/core.js");
test("capture tracks viewport and avoids an expanded hover map", () => {
  for (const width of [900, 1440, 2200]) {
    const scene = { x: 0, y: 0, width, height: 900 },
      map = { x: width * 0.55, y: 180, width: width * 0.45, height: 600 };
    const crop = sceneRect(scene, map, { width, height: 900 });
    assert.equal(intersect(crop, map), null);
    assert.ok(crop.x >= 0 && crop.x + crop.width <= width);
  }
});
test("partially scrolled scene is clipped to visible viewport", () => {
  const r = sceneRect({ x: -100, y: -100, width: 1000, height: 1000 }, null, {
    width: 800,
    height: 600,
  });
  assert.ok(
    r.x >= 0 && r.y >= 0 && r.x + r.width <= 800 && r.y + r.height <= 600,
  );
});
test("host lookalikes and unrelated tabs are rejected", () => {
  assert.equal(supported("https://www.geoguessr.com/game/abc"), true);
  for (const url of [
    "https://geoguessr.com.attacker.test",
    "https://example.com",
    "http://openguessr.com",
    "file:///tmp/a",
  ])
    assert.equal(supported(url), false);
});
test("occluded or tiny scenes stop", () => {
  assert.throws(() =>
    sceneRect({ x: 0, y: 0, width: 100, height: 100 }, null, {
      width: 100,
      height: 100,
    }),
  );
});
