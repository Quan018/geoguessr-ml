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
document.getElementById("open").onclick = async () => {
  try {
    await send({ type: "open" });
    window.close();
  } catch {}
};
