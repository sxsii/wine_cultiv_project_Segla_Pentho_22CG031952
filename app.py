from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load trained model
model = joblib.load("model/wine_cultivar_model.pkl")

FEATURE_NAMES = [
    "alcohol",
    "malic_acid",
    "alcalinity_of_ash",
    "total_phenols",
    "color_intensity",
    "proline"
]

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None

    if request.method == "POST":
        values = [float(request.form[f]) for f in FEATURE_NAMES]
        data = np.array(values).reshape(1, -1)
        pred_class = model.predict(data)[0]
        prediction = f"Cultivar {pred_class + 1}"

    return render_template(
        "index.html",
        features=FEATURE_NAMES,
        prediction=prediction
    )
