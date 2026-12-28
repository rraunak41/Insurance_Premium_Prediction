"""Session-local comparison tool. The API owns all feature rules."""
import os

import requests
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
JOBS = ["private_job", "government_job", "business_owner", "freelancer",
        "student", "retired", "unemployed"]


def analyze(profile):
    try:
        result = requests.post(f"{API}/predict", json=profile, timeout=(3, 12))
        if result.status_code == 503:
            preview = requests.post(f"{API}/preview", json=profile, timeout=(3, 12))
            preview.raise_for_status()
            return {"features": preview.json()}
        if result.status_code == 422:
            st.error("Check the profile fields and units before submitting.")
            return None
        result.raise_for_status()
        return result.json()
    except requests.Timeout:
        st.error("The API took too long. Try again.")
    except (requests.RequestException, ValueError):
        st.error("Unable to analyze this profile. Check the FastAPI service and API_URL.")
    return None


def display(result):
    features = result["features"]
    prediction = result.get("response")
    if prediction:
        category = prediction["predicted_category"]
        st.subheader(f"Predicted category · {category}")
        st.caption("Model scores by category. These scores have no demonstrated calibration.")
        scores = prediction["class_probabilities"]
        for label, value in sorted(scores.items(), key=lambda item: -item[1]):
            st.progress(float(value), text=f"{label}   {value:.1%}")
    else:
        st.info("Feature preview only. No trained model is loaded.")
    st.markdown("#### Inputs to the classifier")
    first, second = st.columns(2)
    first.metric("BMI", f"{features['bmi']:.2f}")
    second.metric("City tier", features["city_tier"])
    st.write("Age band", features["age_group"].replace("_", " ").title())
    st.write("Lifestyle flag", features["lifestyle_risk"].title())
    st.write("Annual income", f"₹{features['income_lpa']:g} lakh")
    st.write("Occupation", features["occupation"].replace("_", " ").title())
    if features["city_tier"] == 3:
        st.caption("Tier 3 is the default for any city outside the two configured lists.")


st.set_page_config(page_title="Premium explorer", layout="wide")
st.title("Insurance premium explorer")
st.caption("Educational demo · Use fictional data. Results are category estimates, not quotes.")
with st.sidebar:
    st.header("Sample profile")
    age = st.number_input("Age in years", 1, 119, 30)
    weight = st.number_input("Weight (kg)", min_value=1.0, value=65.0)
    height = st.number_input("Height (m)", 0.5, 2.49, 1.7, step=0.01)
    income = st.number_input("Annual income (₹ lakh)", min_value=0.1, value=10.0)
    smoker = st.checkbox("Smoker")
    occupation = st.selectbox("Occupation", JOBS, format_func=lambda x: x.replace("_", " ").title())
    city = st.text_input("City", "Mumbai").strip()
    compare = st.checkbox("Compare a second city", value=True)
    other = st.text_input("Second city", "Ranchi").strip() if compare else None
    run = st.button("Analyze profile", type="primary", use_container_width=True)

profile = dict(age=age, weight=weight, height=height, income_lpa=income,
               smoker=smoker, occupation=occupation, city=city)
signature = (profile, other)
if st.session_state.get("signature") != signature:
    st.session_state.pop("results", None)
if run:
    st.session_state.pop("results", None)
    if not city or (compare and not other):
        st.error("Enter a name for each selected city.")
    else:
        with st.spinner("Preparing model inputs…"):
            results = [analyze(profile)]
            if compare and results[0]:
                results.append(analyze(dict(profile, city=other)))
            if all(results):
                st.session_state.results = results
                st.session_state.signature = signature

if "results" in st.session_state:
    results = st.session_state.results
    for column, name, result in zip(st.columns(len(results)), (city, other), results):
        with column.container(border=True):
            st.subheader(name)
            display(result)
    if compare:
        left, right = results
        changes = [key for key in left["features"] if left["features"][key] != right["features"][key]]
        st.write("Changed model inputs", ", ".join(changes) or "None. Both cities map to the same tier.")
        if "response" in left and "response" in right:
            a, b = [r["response"]["class_probabilities"] for r in results]
            if a.keys() == b.keys():
                st.subheader("Score change from first city to second")
                st.table([{"Category": k, "Percentage points": f"{100 * (b[k] - a[k]):+.2f}"} for k in a])
else:
    st.subheader("What changes when only the city changes?")
    st.write("Select Analyze profile to compare Mumbai and Ranchi using the same sample details.")
    st.info("Without a model file you can still inspect and compare all six features.")

with st.expander("How the inputs are calculated"):
    st.write("BMI divides weight in kilograms by squared height in metres. Age bands start at 25, 45 and 60.")
    st.write("The code assigns a high lifestyle flag for smokers with BMI above 30. "
             "Otherwise it assigns medium for smoking or BMI above 27, and low for the rest.")
    st.write("These are hand-written project rules. A comparison shows the model's sensitivity "
             "to a changed input. It cannot establish a causal effect or explain an insurer's pricing.")
