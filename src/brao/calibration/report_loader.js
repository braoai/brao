const statusLine = document.getElementById("load-status");
const fileInput = document.getElementById("report-file");

function displayReport(data) {
  renderReport(data);
  document.getElementById("report-content").hidden = false;
  document.getElementById("report-loading").hidden = true;
}

function loadError(error) {
  statusLine.textContent = "Could not open report.json. " + error.message;
}

if (location.protocol === "file:") {
  statusLine.textContent = "Choose report.json from this folder to open the funnel.";
  fileInput.hidden = false;
  fileInput.onchange = async () => {
    const file = fileInput.files[0];
    if (!file) return;
    try {
      displayReport(JSON.parse(await file.text()));
    } catch (error) {
      loadError(error);
    }
  };
} else {
  fetch("./report.json", {cache: "no-store"})
    .then(response => {
      if (!response.ok) throw new Error("HTTP " + response.status);
      return response.json();
    })
    .then(displayReport)
    .catch(loadError);
}
