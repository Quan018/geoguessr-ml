const status = document.getElementById("status");
async function send(message) {
  try {
    const response = await chrome.runtime.sendMessage(message);
    if (!response?.ok)
      throw new Error(response?.error || "No extension response.");
    return response.value;
  } catch (error) {
    status.textContent = error.message;
    throw error;
  }
}
document.getElementById("pair").onclick = async () => {
  status.textContent = "Connecting…";
  try {
    const info = await send({
      type: "pair",
      token: document.getElementById("token").value,
    });
    document.getElementById("token").value = "";
    status.textContent = `Connected: ${info.encoder}\n${info.country_count} countries`;
  } catch {}
};
const tokenField = document.getElementById("token");
tokenField.focus();
tokenField.addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    event.preventDefault();
    document.getElementById("pair").click();
  }
});
status.textContent = "Paste the pairing token, then press Enter.";
document.getElementById("open").onclick = async () => {
  try {
    await send({ type: "open" });
    window.close();
  } catch {}
};

document.getElementById("camera").onclick = async () => {
  try {
    const allowed = await chrome.permissions.request({
      origins: ["https://www.google.com/*", "https://google.com/*"],
    });
    status.textContent = allowed
      ? "Camera access enabled. Open game controls, then Compare camera views."
      : "Camera access was not enabled. Single-view mode remains available.";
  } catch (error) {
    status.textContent = error.message;
  }
};
