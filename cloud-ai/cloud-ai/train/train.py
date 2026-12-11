"""Train the sentiment model. Saves it only if it scores well enough."""
import os
import sys

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

DATA_PATH = os.getenv("DATA_PATH", "data/sentiment.tsv")
MODEL_PATH = os.getenv("MODEL_PATH", "model/model.joblib")
MIN_ACCURACY = float(os.getenv("MIN_ACCURACY", "0.65"))


def main():
    data = pd.read_csv(DATA_PATH, sep="\t", header=None, names=["label", "text"]).dropna()
    x_train, x_test, y_train, y_test = train_test_split(
        data["text"], data["label"], test_size=0.2, random_state=42, stratify=data["label"]
    )

    # Text cleaning and classifier are saved together in one object
    model = make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=1000))
    model.fit(x_train, y_train)

    accuracy = accuracy_score(y_test, model.predict(x_test))
    print(f"Accuracy: {accuracy:.3f} (minimum {MIN_ACCURACY})")
    if accuracy < MIN_ACCURACY:
        sys.exit("Model rejected: the old model is kept.")

    # Write to a temporary file first, so the app never reads a half-written model
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(model, MODEL_PATH + ".tmp")
    os.replace(MODEL_PATH + ".tmp", MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
