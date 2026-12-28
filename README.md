# Insurance premium explorer

Compare two fictional profiles that differ only by city. Inspect the six features
that reach a scikit-learn classifier, then compare category scores in percentage
points when a trained classifier is available. The output is an educational
category estimate. It does not calculate a premium amount.

## Run locally

Use Python 3.12 in a virtual environment. From the project root run

```sh
python -m pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

In another terminal with the same environment activated, start the dashboard.

```sh
python -m streamlit run frontend.py
```

Open [Streamlit](http://localhost:8501) or [interactive API docs](http://localhost:8000/docs).
Set API_URL to the backend base URL if using a different host or port.

## Two-minute walkthrough

1. Keep the default sample and click **Analyze profile**. Mumbai maps to tier 1
   and Ranchi to tier 2. All five other model inputs remain fixed.
2. Change the second city to Pune. The previous results clear immediately.
   Analyze again. Both cities map to tier 1, so the feature vectors are identical.
3. Expand **How the inputs are calculated**. Explain the distinction between the
   hand-written feature rules and the learned classifier. Unknown cities fall
   into tier 3, so typos can change the input.
4. With a model installed, compare scores. A change from 0.30 to 0.42 is an
   increase of 12 percentage points. This is an illustrative calculation.
   A controlled input change demonstrates model sensitivity, not causation.

## Model contract and limitations

The trained model is excluded from Git. A fresh clone starts in feature preview
mode with no synthetic predictions. Place a trusted model.pkl beside predict.py
or set MODEL_PATH to a trusted local file and restart the API. Pickle can execute
code on load. Never use an artifact from an untrusted source.

The estimator must expose classes_, predict and predict_proba. Input is a
one-row pandas DataFrame ordered as follows.

| Feature | Input rule |
| --- | --- |
| bmi | Weight in kg divided by squared height in metres |
| age_group | young, adult, middle_aged or senior at boundaries 25, 45 and 60 |
| lifestyle_risk | high for smokers with BMI above 30, otherwise medium for smokers or BMI above 27, otherwise low |
| city_tier | Configured tier 1 or 2, otherwise 3 |
| income_lpa | Annual income in lakh rupees |
| occupation | One of the seven categories in the request schema |

The city lists and lifestyle flags are project-specific assumptions. The training
data, evaluation split and calibration report are absent from this repository.
Use fictional inputs only. Avoid real underwriting decisions or accuracy claims.

## API

| Route | Behavior |
| --- | --- |
| GET /health | Service status, configured version and model_loaded |
| GET /ready | 200 for a loaded classifier, 503 in preview mode |
| POST /preview | Validated feature vector, no model required |
| POST /predict | Existing response object plus the exact features used |

The prediction response contains predicted_category, confidence for that
specific label and class_probabilities keyed by the estimator's class order.
Invalid profiles return 422. Missing models return 503. Inference failures
return a generic 500 without exposing exception text.

## Tests

```sh
python -m pip install -r requirements-test.txt
python -m unittest -v
```

The tests exercise API and Streamlit behavior with temporary files and a
scikit-learn DummyClassifier. No production artifact is read. These checks
measure software behavior only.

## Docker and deployment

Run `docker compose up --build` to start the frontend on port 8501 and FastAPI
on the internal network at http://backend:8000. The current backend Dockerfile
copies the project directory, including model.pkl if present. Keep images with
private models in a private registry or mount the artifact at runtime.

The original project used Docker Hub and an AWS EC2 instance in Mumbai.
The [previous deployment](http://13.233.131.56:8501) uses a changeable public
IP and plain HTTP. Its availability and version are unverified. Use the local
build for the walkthrough.
