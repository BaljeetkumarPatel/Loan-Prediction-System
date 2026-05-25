const form = document.getElementById("loanForm");
const resultCard = document.getElementById("resultCard");
const resultStatus = document.getElementById("resultStatus");
const confidence = document.getElementById("confidence");
const explanation = document.getElementById("explanation");
const loader = document.getElementById("loader");
const predictBtn = document.getElementById("predictBtn");

form.addEventListener("submit", async (e) => {
  e.preventDefault();

  const payload = Object.fromEntries(new FormData(form).entries());

  // Show animated loading state.
  resultCard.classList.remove("hidden", "approved", "rejected");
  loader.classList.remove("hidden");
  resultStatus.textContent = "Running AI model prediction...";
  confidence.textContent = "";
  explanation.textContent = "";
  predictBtn.disabled = true;
  predictBtn.textContent = "Predicting...";

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    const data = await response.json();
    loader.classList.add("hidden");

    if (!response.ok || data.error) {
      throw new Error(data.error || "Something went wrong.");
    }

    const approved = data.prediction === "Approved";
    resultCard.classList.add(approved ? "approved" : "rejected");

    resultStatus.textContent = approved
      ? "Loan Approved"
      : "Loan Rejected";
    confidence.textContent = `Confidence Score: ${data.confidence}`;
    explanation.textContent = data.explanation;

    resultCard.animate(
      [
        { transform: "scale(0.98)", opacity: 0.7 },
        { transform: "scale(1)", opacity: 1 },
      ],
      { duration: 320, easing: "ease-out" }
    );
  } catch (err) {
    loader.classList.add("hidden");
    resultCard.classList.add("rejected");
    resultStatus.textContent = "Prediction Failed";
    confidence.textContent = "";
    explanation.textContent = err.message;
  } finally {
    predictBtn.disabled = false;
    predictBtn.textContent = "Predict Loan Eligibility";
  }
});
