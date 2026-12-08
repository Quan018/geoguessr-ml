/* Pure viewport geometry, shared by the content controller and tests. */
(() => {
  function intersect(a, b) {
    const x = Math.max(a.x, b.x),
      y = Math.max(a.y, b.y),
      r = Math.min(a.x + a.width, b.x + b.width),
      d = Math.min(a.y + a.height, b.y + b.height);
    return r > x && d > y ? { x, y, width: r - x, height: d - y } : null;
  }
  function sceneRect(scene, map, viewport) {
    let rect = intersect(scene, {
      x: 0,
      y: 0,
      width: viewport.width,
      height: viewport.height,
    });
    if (!rect) throw new Error("Street view is outside the visible tab.");
    // Exclude common panorama header and bottom controls using element-relative bounds.
    rect = {
      x: rect.x + rect.width * 0.02,
      y: rect.y + rect.height * 0.14,
      width: rect.width * 0.96,
      height: rect.height * 0.74,
    };
    const overlap = map && intersect(rect, map);
    if (overlap) {
      const r = rect,
        candidates = [
          { x: r.x, y: r.y, width: overlap.x - r.x, height: r.height },
          {
            x: overlap.x + overlap.width,
            y: r.y,
            width: r.x + r.width - overlap.x - overlap.width,
            height: r.height,
          },
          { x: r.x, y: r.y, width: r.width, height: overlap.y - r.y },
          {
            x: r.x,
            y: overlap.y + overlap.height,
            width: r.width,
            height: r.y + r.height - overlap.y - overlap.height,
          },
        ];
      rect = candidates.sort(
        (a, b) => b.width * b.height - a.width * a.height,
      )[0];
    }
    if (rect.width < 120 || rect.height < 120)
      throw new Error(
        "Street view is too obscured. Move the pointer away from the map and try again.",
      );
    return rect;
  }
  function supported(url) {
    try {
      const u = new URL(url);
      return (
        u.protocol === "https:" &&
        [
          "openguessr.com",
          "www.openguessr.com",
          "geoguessr.com",
          "www.geoguessr.com",
        ].includes(u.hostname)
      );
    } catch {
      return false;
    }
  }
  const api = { sceneRect, intersect, supported };
  if (typeof module !== "undefined") module.exports = api;
  else globalThis.GeoMlCore = Object.freeze(api);
})();
