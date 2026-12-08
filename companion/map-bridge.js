/* Guessing-map public APIs only. Runs in the TOP game frame, never inside a
   Street View iframe. No panorama APIs, game stores, responses, or answers. */
(() => {
  if (window.__geoMlMapBridge) return;
  const maps = [],
    wrapped = new WeakMap();
  function register(map, element, kind, library) {
    if (element instanceof HTMLElement)
      maps.push({ map, element, kind, library });
  }
  function constructor(Original, kind, library) {
    if (typeof Original !== "function") return Original;
    if (wrapped.has(Original)) return wrapped.get(Original);
    function MapWrapper(...args) {
      const instance = Reflect.construct(
        Original,
        args,
        new.target === MapWrapper ? Original : new.target || Original,
      );
      let element = kind === "google" ? args[0] : args[0]?.container;
      if (typeof element === "string")
        element = document.getElementById(element);
      register(instance, element, kind, library);
      return instance;
    }
    MapWrapper.prototype = Original.prototype;
    Object.setPrototypeOf(MapWrapper, Original);
    wrapped.set(Original, MapWrapper);
    return MapWrapper;
  }
  // Observe public namespace assignment at document start, before map creation.
  function observe(object, key, transform) {
    if (!object || (typeof object !== "object" && typeof object !== "function"))
      return;
    const descriptor = Object.getOwnPropertyDescriptor(object, key);
    if (
      descriptor &&
      (!descriptor.configurable || descriptor.get || descriptor.set)
    )
      return;
    let value = transform(object[key]);
    Object.defineProperty(object, key, {
      configurable: true,
      enumerable: descriptor?.enumerable ?? true,
      get: () => value,
      set: (next) => {
        value = transform(next);
      },
    });
  }
  observe(window, "google", (google) => {
    observe(google, "maps", (library) => {
      observe(library, "Map", (Original) =>
        constructor(Original, "google", library),
      );
      return library;
    });
    return google;
  });
  for (const name of ["maplibregl", "mapboxgl"])
    observe(window, name, (library) => {
      observe(library, "Map", (Original) =>
        constructor(Original, "maplibre", library),
      );
      return library;
    });
  observe(window, "L", (library) => {
    observe(library, "map", (factory) => {
      if (typeof factory !== "function") return factory;
      return function (...args) {
        const map = factory.apply(this, args);
        register(map, map.getContainer(), "leaflet", library);
        return map;
      };
    });
    return library;
  });
  function selected() {
    const visible = maps.filter(({ element }) => {
      const r = element.getBoundingClientRect();
      return (
        element.isConnected &&
        r.width > 60 &&
        r.height > 40 &&
        r.bottom > 0 &&
        r.right > 0
      );
    });
    if (visible.length !== 1)
      throw new Error(
        visible.length
          ? "Multiple guessing maps found; stopped."
          : "Guessing map not connected. Refresh the game after enabling the companion.",
      );
    return visible[0];
  }
  window.__geoMlMapBridge = Object.freeze({
    info() {
      const { element, kind } = selected(),
        r = element.getBoundingClientRect();
      return {
        kind,
        rect: { x: r.x, y: r.y, width: r.width, height: r.height },
      };
    },
    place(latitude, longitude) {
      if (
        !Number.isFinite(latitude) ||
        !Number.isFinite(longitude) ||
        Math.abs(latitude) > 90 ||
        Math.abs(longitude) > 180
      )
        throw new Error("Invalid model anchor.");
      const { map, kind, library } = selected();
      if (kind === "google") {
        const latLng = new library.LatLng(latitude, longitude);
        map.panTo(latLng);
        library.event.trigger(map, "click", { latLng });
      } else if (kind === "leaflet") {
        const latlng = library.latLng(latitude, longitude);
        map.panTo(latlng);
        map.fire("click", {
          latlng,
          containerPoint: map.latLngToContainerPoint(latlng),
          originalEvent: new MouseEvent("click"),
        });
      } else {
        const lngLat = { lng: longitude, lat: latitude };
        map.panTo([longitude, latitude]);
        map.fire("click", {
          lngLat,
          point: map.project([longitude, latitude]),
          originalEvent: new MouseEvent("click"),
        });
      }
      return { event: "map_click_requested", kind, latitude, longitude };
    },
  });
})();
