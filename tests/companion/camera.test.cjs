const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
function camera(
  host = "www.google.com",
  path = "/maps/embed/v1/streetview",
  duplicate = false,
) {
  const clicks = [];
  const button = (name) => ({
    disabled: false,
    getAttribute: (key) => (key === "aria-label" ? name : null),
    getBoundingClientRect: () => ({ width: 20, height: 20 }),
    click: () => clicks.push(name),
  });
  const buttons = [
    button("Rotate clockwise"),
    button("Rotate counterclockwise"),
    button("Go North"),
  ];
  if (duplicate) buttons.push(button("Rotate clockwise"));
  const location = { hostname: host, pathname: path };
  Object.defineProperty(location, "search", {
    get() {
      throw Error("Query strings must not be read");
    },
  });
  const context = vm.createContext({
    location,
    document: {
      querySelectorAll(selector) {
        assert.match(selector, /button/);
        return buttons;
      },
    },
    getComputedStyle: () => ({ display: "block", visibility: "visible" }),
  });
  vm.runInContext(fs.readFileSync("companion/camera.js", "utf8"), context);
  return { run: (action) => context.geoMlCameraControl(action), clicks };
}
test("camera uses only named public rotate controls, without reading URL queries", () => {
  const c = camera();
  assert.equal(c.run("probe").cameraReady, true);
  c.run("right");
  c.run("left");
  assert.deepEqual(c.clicks, ["Rotate clockwise", "Rotate counterclockwise"]);
});
test("unrelated Google pages and ambiguous controls receive no input", () => {
  for (const c of [
    camera("www.google.com", "/search"),
    camera("example.com"),
    camera("www.google.com", "/maps/embed", true),
  ]) {
    assert.equal(c.run("right"), null);
    assert.deepEqual(c.clicks, []);
  }
});
