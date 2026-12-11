import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

import app as webapp


def test_prediction_page(tmp_path, monkeypatch):
    model = make_pipeline(TfidfVectorizer(), LogisticRegression())
    model.fit(["good great", "bad awful"], ["pos", "neg"])
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    monkeypatch.setattr(webapp, "MODEL_PATH", str(path))

    response = webapp.app.test_client().post("/", data={"message": "great"})

    assert response.status_code == 200
    assert b"positive" in response.data
