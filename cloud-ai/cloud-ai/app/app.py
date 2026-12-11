"""Web app that uses the model and reloads it when the file changes."""
import os

import joblib
from flask import Flask, render_template, request

MODEL_PATH = os.getenv("MODEL_PATH", "model/model.joblib")
app = Flask(__name__)
_cache = {"mtime": None, "model": None}


def get_model():
    mtime = os.path.getmtime(MODEL_PATH)
    if mtime != _cache["mtime"]:  # new or updated model
        _cache["model"] = joblib.load(MODEL_PATH)
        _cache["mtime"] = mtime
    return _cache["model"]


def predict(text):
    model = get_model()
    probabilities = model.predict_proba([text])[0]
    best = probabilities.argmax()
    label = "positive" if model.classes_[best] == "pos" else "negative"
    return label, round(float(probabilities[best]) * 100, 1)


@app.route("/", methods=["GET", "POST"])
def home():
    text = request.form.get("message", "").strip()
    result = error = None
    if text:
        try:
            result = predict(text)
        except FileNotFoundError:
            error = "No model yet. Run the training container first."
    return render_template("index.html", text=text, result=result, error=error)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
