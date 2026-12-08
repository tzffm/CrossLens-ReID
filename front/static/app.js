const assistant = document.getElementById("assistant");
const assistantFab = document.getElementById("assistantFab");
const assistantClose = document.getElementById("assistantClose");
const assistantForm = document.getElementById("assistantForm");
const assistantInput = document.getElementById("assistantInput");
const assistantMessages = document.getElementById("assistantMessages");

assistantFab.addEventListener("click", () => assistant.classList.toggle("open"));
assistantClose.addEventListener("click", () => assistant.classList.remove("open"));

assistantForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const message = assistantInput.value.trim();
    if (!message) return;

    const userMessage = document.createElement("p");
    userMessage.className = "user";
    userMessage.textContent = message;
    assistantMessages.appendChild(userMessage);
    assistantInput.value = "";

    const response = await fetch("/api/assistant", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({message})
    });
    const data = await response.json();
    const reply = document.createElement("p");
    reply.textContent = data.reply;
    assistantMessages.appendChild(reply);
    assistantMessages.scrollTop = assistantMessages.scrollHeight;
});

const fileInput = document.getElementById("file");
const uploadZone = document.querySelector(".upload-zone");
if (fileInput && uploadZone) {
    fileInput.addEventListener("change", () => {
        if (fileInput.files.length) {
            uploadZone.querySelector("strong").textContent = fileInput.files[0].name;
        }
    });
}
