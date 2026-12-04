"use strict";
const $ = (id) => document.getElementById(id);
let files = [],
  urls = [];
function message(text, error = false) {
  $("status").textContent = text;
  $("status").className = error ? "muted error" : "muted";
}
function renderFiles() {
  urls.forEach(URL.revokeObjectURL);
  urls = [];
  $("previews").replaceChildren();
  files.forEach((file, index) => {
    const figure = document.createElement("figure"),
      img = document.createElement("img"),
      caption = document.createElement("figcaption"),
      remove = document.createElement("button");
    const url = URL.createObjectURL(file);
    urls.push(url);
    img.src = url;
    img.alt = "Street view " + (index + 1);
    caption.textContent = index + 1 + ". " + file.name;
    remove.className = "remove";
    remove.textContent = "×";
    remove.setAttribute("aria-label", "Remove view " + (index + 1));
    remove.onclick = () => {
      files.splice(index, 1);
      renderFiles();
      clearResults();
    };
    figure.append(img, remove, caption);
    $("previews").append(figure);
  });
  $("dropzone").style.minHeight = files.length ? "100px" : "220px";
  $("predict").disabled = !files.length;
  $("view-count").textContent = files.length
    ? files.length + " / 4 views"
    : "Up to 4 views";
}
function clearResults() {
  $("guesses").replaceChildren();
  $("view-results").replaceChildren();
  $("empty").hidden = false;
  $("empty").style.display = "flex";
  $("score-note").hidden = true;
  $("mode").textContent = "Awaiting scene";
}
function addFiles(incoming) {
  const selected = Array.from(incoming);
  if (
    selected.some(
      (f) =>
        !["image/jpeg", "image/png", "image/webp"].includes(f.type) ||
        f.size > 15 * 1024 * 1024,
    )
  ) {
    message("Choose JPEG, PNG, or WebP images under 15 MB each.", true);
    return;
  }
  if (files.length + selected.length > 4) {
    message("Use at most four views of the same location.", true);
    return;
  }
  files.push(...selected);
  renderFiles();
  clearResults();
  message("Ready. Use views from the same location.");
}
$("files").onchange = () => {
  addFiles($("files").files);
  $("files").value = "";
};
$("dropzone").onkeydown = (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    $("files").click();
  }
};
for (const event of ["dragover", "dragenter"])
  $("dropzone").addEventListener(event, (e) => {
    e.preventDefault();
    $("dropzone").classList.add("over");
  });
for (const event of ["dragleave", "drop"])
  $("dropzone").addEventListener(event, (e) => {
    e.preventDefault();
    $("dropzone").classList.remove("over");
  });
$("dropzone").addEventListener("drop", (e) => addFiles(e.dataTransfer.files));
const encode = (file) =>
  new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(",")[1]);
    reader.onerror = () => reject(new Error("Could not read an image."));
    reader.readAsDataURL(file);
  });
$("predict").onclick = async () => {
  $("predict").disabled = true;
  $("files").disabled = true;
  $("dropzone").style.pointerEvents = "none";
  document.querySelectorAll(".remove").forEach((b) => (b.disabled = true));
  message("Reading the scene…");
  try {
    const images = await Promise.all(files.map(encode));
    const response = await fetch("/scene", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ images }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Prediction failed.");
    $("empty").hidden = true;
    $("empty").style.display = "none";
    $("guesses").replaceChildren();
    data.predictions.slice(0, 5).forEach((g, i) => {
      const row = document.createElement("div");
      row.className = "guess";
      const top = document.createElement("div");
      top.className = "guess-top";
      const name = document.createElement("span"),
        score = document.createElement("span");
      name.textContent = i + 1 + ". " + g.country;
      score.textContent = (g.probability * 100).toFixed(1) + "%";
      const bar = document.createElement("div"),
        fill = document.createElement("div");
      bar.className = "bar";
      fill.className = "fill";
      fill.style.width = g.probability * 100 + "%";
      bar.append(fill);
      top.append(name, score);
      row.append(top, bar);
      $("guesses").append(row);
    });
    $("view-results").replaceChildren();
    if (data.view_count > 1)
      data.views.forEach((v, i) => {
        const row = document.createElement("div");
        row.className = "view-summary";
        row.textContent =
          "View " +
          (i + 1) +
          ": " +
          v.code +
          " · " +
          (v.probability * 100).toFixed(1) +
          "%";
        $("view-results").append(row);
      });
    $("mode").textContent =
      data.view_count === 1 ? "Single view" : data.view_count + " camera views";
    $("score-note").hidden = false;
    message("Prediction complete.");
  } catch (e) {
    message(e.message, true);
  } finally {
    $("predict").disabled = !files.length;
    $("files").disabled = false;
    $("dropzone").style.pointerEvents = "";
    document.querySelectorAll(".remove").forEach((b) => (b.disabled = false));
  }
};
fetch("/info")
  .then((r) => {
    if (!r.ok) throw new Error();
    return r.json();
  })
  .then((info) => {
    $("connection").textContent = "Model ready";
    $("model-name").textContent = info.encoder;
    $("country-stat").textContent = info.countries.length;
    $("first-stat").textContent = (info.metrics.top1 * 100).toFixed(1) + "%";
    $("three-stat").textContent = (info.metrics.top3 * 100).toFixed(1) + "%";
    $("countries").textContent = info.countries
      .map((c) => c.country)
      .join(" · ");
    $("version").textContent = "Checkpoint " + info.model_id.slice(0, 12);
  })
  .catch(() => {
    $("connection").textContent = "Model unavailable";
    message("Could not connect to the model. Check the local server.", true);
  });
