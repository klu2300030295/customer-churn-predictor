document.getElementById("churnForm").addEventListener("submit", async function(e) {
    e.preventDefault();

    const formData = new FormData(this);
    const data = {};

    formData.forEach((value, key) => {
        if (isNaN(value)) {
            data[key] = value;
        } else {
            data[key] = parseFloat(value);
        }
    });
    
    const resultBox = document.getElementById("result");
    resultBox.classList.remove("hidden");
    resultBox.innerHTML = "⏳ Predicting...";

    try {
        const response = await fetch("/predict", {   // <-- use relative path
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(data)
        });

        const result = await response.json();

        if (result.error) {
            resultBox.className = "result-box";
            resultBox.innerHTML = `<strong style="color:red;">Error:</strong> ${result.error}`;
            return;
        }

        const riskPercent = (result.churn_probability * 100).toFixed(2);

        // Reset classes
        resultBox.className = "result-box";

        let title = "";
        let boxClass = "";

        if (result.prediction === "High Risk") {
            title = "⚠ High Risk Customer";
            boxClass = "churn";
        } 
        else if (result.prediction === "Medium Risk") {
            title = "🟠 Medium Risk Customer";
            boxClass = "medium";
        } 
        else {
            title = "✅ Low Risk Customer";
            boxClass = "safe";
        }

        resultBox.classList.add(boxClass);

        resultBox.innerHTML = `
            <h3>${title}</h3>
            <p><strong>Churn Probability:</strong> ${riskPercent}%</p>

            <p><strong>Top Reasons:</strong></p>
            <ul>
                ${(result.explanation || []).map(e => `<li>${e}</li>`).join("")}
            </ul>

            <br>
            <a href="${result.action_url}" target="_blank" class="action-link">
                🔗 Click here for recommended action
            </a>
        `;

        resultBox.scrollIntoView({ behavior: "smooth" });

    } catch (error) {
        resultBox.className = "result-box";
        resultBox.innerHTML = "⚠ Unable to connect to backend.";
    }
});