import os
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
import requests
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier
from streamlit.testing.v1 import AppTest

from app import app
from predict import COLUMNS, predict_output

PROFILE = dict(age=30, weight=65, height=1.7, smoker=False, city="Mumbai",
               occupation="private_job", income_lpa=10)


class AppTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(directory) / "model.pkl"
        self.enterContext(patch.dict(os.environ, {"MODEL_PATH": str(self.path)}))

    def create_fixture(self):
        # Exercise actual sklearn serialization without using personal data.
        rows = pd.DataFrame([[22, "adult", "low", 1, 10, "private_job"]] * 3, columns=COLUMNS)
        model = DummyClassifier(strategy="prior").fit(rows, ["Low", "High", "Low"])
        self.path.write_bytes(pickle.dumps(model))

    def test_missing_model(self):
        with TestClient(app) as client:
            self.assertFalse(client.get("/health").json()["model_loaded"])
            self.assertEqual(client.get("/ready").status_code, 503)
            self.assertEqual(client.post("/predict", json=PROFILE).status_code, 503)
            self.assertEqual(client.post("/preview", json=PROFILE).json()["city_tier"], 1)

    def test_corrupt_file(self):
        self.path.write_bytes(b"broken")
        with self.assertLogs("predict", level="ERROR"), TestClient(app) as client:
            self.assertEqual(client.get("/ready").status_code, 503)

    def test_model_round_trip(self):
        self.create_fixture()
        with TestClient(app) as client:
            self.assertEqual(client.get("/ready").status_code, 200)
            data = client.post("/predict", json=PROFILE).json()
            self.assertEqual(data["features"], client.post("/preview", json=PROFILE).json())
            self.assertEqual(data["response"]["predicted_category"], "Low")
            self.assertAlmostEqual(data["response"]["confidence"], 2/3)

    def test_selected_probability(self):
        model = Mock(classes_=["Low", "High"])
        model.predict.return_value = ["High"]
        model.predict_proba.return_value = [[.6, .4]]
        self.assertEqual(predict_output(model, {})["confidence"], .4)
        model.predict_proba.return_value = [[.5, .9]]
        with self.assertRaises(ValueError):
            predict_output(model, {})

    def test_feature_rules(self):
        with TestClient(app) as client:
            for age, band in [(24, "young"), (25, "adult"), (45, "middle_aged"), (60, "senior")]:
                inputs = dict(PROFILE, city=" Bengaluru ", age=age, weight=95, smoker=True)
                features = client.post("/preview", json=inputs).json()
                self.assertEqual(features["age_group"], band)
                self.assertEqual(features["city_tier"], 1)
                self.assertEqual(features["lifestyle_risk"], "high")

    def test_invalid_inputs(self):
        with TestClient(app) as client:
            for change in [dict(city="  "), dict(height=2.5), dict(age=120), dict(weight=0)]:
                self.assertEqual(client.post("/predict", json=PROFILE | change).status_code, 422)

    def test_safe_failure(self):
        with TestClient(app) as client, self.assertLogs("app", level="ERROR"):
            app.state.model = Mock()
            app.state.model.predict.side_effect = RuntimeError("private path")
            response = client.post("/predict", json=PROFILE)
            self.assertEqual(response.status_code, 500)
            self.assertNotIn("private path", response.text)

    def dashboard(self):
        with TestClient(app) as client:
            def post(url, json, timeout):
                return client.post("/" + url.split("/")[-1], json=json)
            with patch("requests.post", side_effect=post):
                ui = AppTest.from_file("frontend.py", default_timeout=15).run()
                ui.button[0].click().run()
                self.assertFalse(ui.exception)
                self.assertEqual([m.value for m in ui.metric if m.label == "City tier"], ["1", "2"])
                return ui

    def test_preview_ui(self):
        ui = self.dashboard()
        self.assertEqual(len(ui.info), 2)
        ui.number_input[0].set_value(45).run()
        self.assertFalse(ui.metric)

    def test_comparison_ui(self):
        self.create_fixture()
        ui = self.dashboard()
        self.assertEqual(len(ui.table), 1)
        self.assertEqual(len(ui.get("progress")), 4)

    def test_timeout(self):
        with patch("requests.post", side_effect=requests.Timeout):
            ui = AppTest.from_file("frontend.py", default_timeout=15).run()
            ui.button[0].click().run()
            self.assertIn("too long", ui.error[0].value)
