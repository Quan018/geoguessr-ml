/* Executed in a page's isolated world. Only public camera buttons are used.
   Never reads panorama APIs, links, URL query strings, or game state. */
function geoMlCameraControl(action) {
  const host = location.hostname;
  const embed =
    ["www.google.com", "google.com"].includes(host) &&
    (location.pathname === "/maps/embed" ||
      location.pathname.startsWith("/maps/embed/"));
  const game = [
    "openguessr.com",
    "www.openguessr.com",
    "geoguessr.com",
    "www.geoguessr.com",
  ].includes(host);
  if (!embed && !game) return null;
  const find = (name) =>
    [...document.querySelectorAll("button[aria-label],button[title]")].filter(
      (button) => {
        const label = (
          button.getAttribute("aria-label") ||
          button.getAttribute("title") ||
          ""
        )
          .trim()
          .toLowerCase();
        const r = button.getBoundingClientRect(),
          style = getComputedStyle(button);
        return (
          label === name &&
          !button.disabled &&
          r.width > 0 &&
          r.height > 0 &&
          style.display !== "none" &&
          style.visibility !== "hidden"
        );
      },
    );
  const right = find("rotate clockwise"),
    left = find("rotate counterclockwise");
  if (right.length !== 1 || left.length !== 1) return null;
  if (action === "probe") return { cameraReady: true };
  if (!["right", "left"].includes(action))
    throw new Error("Unknown camera action.");
  (action === "right" ? right[0] : left[0]).click();
  return { cameraTurnRequested: action };
}
if (typeof module !== "undefined") module.exports = { geoMlCameraControl };
