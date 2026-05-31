const form = document.querySelector("form");
const textarea = document.querySelector("textarea");
const resultBox = document.querySelector(".result");

form.addEventListener("submit", async function (e) {
    e.preventDefault(); // stop page reload

    resultBox.innerHTML = "Checking...";
    resultBox.className = "result";

    const response = await fetch("/predict", {
        method: "POST",
        headers: {
            "Content-Type": "application/x-www-form-urlencoded"
        },
        body: "message=" + encodeURIComponent(textarea.value)
    });

    const data = await response.text();
    document.body.innerHTML = data;
});
