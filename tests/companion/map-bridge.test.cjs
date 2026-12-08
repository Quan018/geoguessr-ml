const { test } = require("node:test");
const assert = require("node:assert/strict");
const vm = require("node:vm");
const fs = require("node:fs");
const source = fs.readFileSync("companion/map-bridge.js", "utf8");
function fixture() {
  class Element {
    constructor() {
      this.isConnected = true;
    }
    getBoundingClientRect() {
      return { x: 20, y: 40, width: 500, height: 300, right: 520, bottom: 340 };
    }
  }
  const context = vm.createContext({
    HTMLElement: Element,
    MouseEvent: class {},
    document: { getElementById: () => null },
  });
  context.window = context;
  vm.runInContext(source, context);
  return { context, Element };
}
test("Google guessing map receives model anchor through public click event", () => {
  const { context, Element } = fixture(),
    calls = [];
  class Map {
    constructor(element) {
      this.element = element;
    }
    panTo(value) {
      calls.push(["pan", value.lat, value.lng]);
    }
  }
  context.google = { maps: {} };
  context.google.maps.Map = Map;
  context.google.maps.LatLng = class {
    constructor(lat, lng) {
      this.lat = lat;
      this.lng = lng;
    }
  };
  context.google.maps.event = {
    trigger: (map, event, payload) =>
      calls.push([event, payload.latLng.lat, payload.latLng.lng]),
  };
  new context.google.maps.Map(new Element());
  assert.equal(context.__geoMlMapBridge.info().kind, "google");
  const result = context.__geoMlMapBridge.place(12, -34);
  assert.deepEqual(calls, [
    ["pan", 12, -34],
    ["click", 12, -34],
  ]);
  assert.equal(result.event, "map_click_requested");
  assert.throws(() => context.__geoMlMapBridge.place(NaN, 2));
});
test("disconnected and ambiguous maps stop instead of selecting an arbitrary map", () => {
  const { context, Element } = fixture();
  context.google = { maps: { Map: class {} } };
  const a = new Element();
  new context.google.maps.Map(a);
  a.isConnected = false;
  assert.throws(() => context.__geoMlMapBridge.info(), /not connected/);
  new context.google.maps.Map(new Element());
  new context.google.maps.Map(new Element());
  assert.throws(() => context.__geoMlMapBridge.info(), /Multiple/);
});
test("bridge never accesses a StreetViewPanorama API", () => {
  const { context } = fixture();
  const maps = {};
  Object.defineProperty(maps, "StreetViewPanorama", {
    get() {
      throw Error("Forbidden panorama metadata access");
    },
  });
  context.google = { maps };
  assert.throws(() => context.__geoMlMapBridge.info(), /not connected/);
});
test("Leaflet map click uses only supplied coordinates", () => {
  const { context, Element } = fixture(),
    calls = [];
  const element = new Element();
  context.L = {
    map: () => ({
      getContainer: () => element,
      panTo: () => {},
      latLngToContainerPoint: () => ({ x: 1, y: 2 }),
      fire: (name, event) =>
        calls.push([name, event.latlng.lat, event.latlng.lng]),
    }),
    latLng: (lat, lng) => ({ lat, lng }),
  };
  context.L.map();
  context.__geoMlMapBridge.place(-12, 45);
  assert.deepEqual(calls, [["click", -12, 45]]);
});
