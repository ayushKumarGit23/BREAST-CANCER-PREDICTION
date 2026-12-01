function predict() {

    const loader = document.getElementById("loader");
    const result = document.getElementById("result");

    loader.classList.remove("hidden");
    result.innerText = "Result: Processing...";
    result.className = "result";

    const data = {
        features: [
            +document.getElementById("f1").value,
            +document.getElementById("f2").value,
            +document.getElementById("f3").value,
            +document.getElementById("f4").value,
            +document.getElementById("f5").value,
            +document.getElementById("f6").value,
            +document.getElementById("f7").value,
            +document.getElementById("f8").value,
            +document.getElementById("f9").value
        ]
    };

 fetch("http://localhost:8080/api/predict", {
    method: "POST",
    headers: {
        "Content-Type": "application/json"
    },
    body: JSON.stringify(data)
})
.then(async res => {

    console.log("STATUS:", res.status);

    const text = await res.text();
    console.log("RAW RESPONSE:", text);

    return text;
})
.then(text => {

    let prediction;

    try {
        const json = JSON.parse(text);
        prediction = json.prediction;
    } catch (e) {
        prediction = text;
    }

    document.getElementById("result").innerText =
        "Result: " + (prediction ?? "NO RESPONSE");

    document.getElementById("loader").classList.add("hidden");
})
.catch(err => {
    console.log("ERROR:", err);
    document.getElementById("result").innerText = "Error occurred";
});


}
function generateRandom() {
    // 50% chance of generating a benign sample, 50% malignant
    const isBenign = Math.random() < 0.5;

    for (let i = 1; i <= 9; i++) {
        if (isBenign) {
            // Benign features are mostly 1-2, occasionally 3
            document.getElementById("f" + i).value = Math.floor(Math.random() * 2) + 1;
        } else {
            // Malignant features are mostly 5-10
            document.getElementById("f" + i).value = Math.floor(Math.random() * 6) + 5;
        }
    }
}