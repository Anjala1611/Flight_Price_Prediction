import os
import re
from datetime import datetime, date
from flask import Flask, request, render_template, jsonify
import joblib
import numpy as np
import pandas as pd
import traceback
import shap  # <-- ADDED SHAP

app = Flask(__name__, template_folder="templates")

# ------------------ Try multiple filename candidates (safe-loading) ------------------
MODEL_CANDIDATES = [
    "models/xgb_model.pkl", "models/xgb_model.joblib", "models/model.pkl",
    "models/vexmodels.pkl", "models/vexmodels.pickle", "models/vexmodels.joblib",
    "models/model.joblib"
]
ENCODERS_CANDIDATES = [
    "models/encoders_dict.pkl", "models/encoders_dict.joblib",
    "models/encodersdict.pkl", "models/encodersdict.pickle",
    "models/encoders.pkl"
]
DURATION_CANDIDATES = [
    "models/le_duration.pkl", "models/leduration.pkl", "models/le_duration.joblib",
    "models/le_duration.pickle"
]

def load_first_existing(candidates):
    for p in candidates:
        if os.path.exists(p):
            try:
                # Attempt joblib load first
                return joblib.load(p), p
            except Exception:
                # Fallback to pickle for robustness
                try:
                    import pickle
                    with open(p, "rb") as f:
                        return pickle.load(f), p
                except Exception:
                    continue # Try next candidate
    return None, None

model, model_path = load_first_existing(MODEL_CANDIDATES)
encoders, enc_path = load_first_existing(ENCODERS_CANDIDATES)
le_duration, dur_path = load_first_existing(DURATION_CANDIDATES)

if model is None:
    raise FileNotFoundError(f"No model file found. Searched: {MODEL_CANDIDATES}")
if encoders is None:
    print("Warning: no encoders dictionary found. Searched:", ENCODERS_CANDIDATES)

print("Loaded model:", model_path)
print("Loaded encoders:", enc_path)
print("Loaded duration encoder:", dur_path)

# ------------------ SHAP Initialization (Model Explainability) ------------------
explainer = None
base_price_log = 0.0

try:
    # We assume a tree-based model (XGBoost, RandomForest) which is common for this dataset
    explainer = shap.TreeExplainer(model)
    base_price_log = explainer.expected_value
    print("SHAP Explainer initialized successfully.")
except Exception as e:
    print(f"Warning: SHAP Explainer failed to initialize ({type(model)}): {e}")

# Calculate the human-readable base price from the log scale
try:
    # Models often predict log(price + 1), so we use np.expm1
    base_price = round(float(np.expm1(base_price_log)), 2)
except Exception:
    # If the model predicts price directly, use the log value as-is (unlikely but safe)
    base_price = round(float(base_price_log), 2)


# ------------------ Helpers ------------------
def extract_iata(code_like: str):
    if not isinstance(code_like, str):
        return None
    m = re.search(r"\(([A-Za-z0-9]{2,4})\)", code_like)
    if m:
        return m.group(1).strip()
    return code_like.strip()

def find_encoder(encoders_dict, key_keyword):
    if not encoders_dict:
        return None
    for k in encoders_dict.keys():
        if k == key_keyword:
            return encoders_dict[k]
    key_keyword = key_keyword.lower()
    for k in encoders_dict.keys():
        if key_keyword in k.lower() or k.lower() in key_keyword:
            return encoders_dict[k]
    for k in encoders_dict.keys():
        for token in key_keyword.split("_"):
            if token and token in k.lower():
                return encoders_dict[k]
    return None

def safe_label_transform(le, value, fallback=0):
    if value is None:
        return fallback
    vals_to_try = []
    if isinstance(value, str):
        vals_to_try.extend([
            value, value.strip(), value.strip().title(),
            value.strip().upper(), value.strip().lower(),
            extract_iata(value)
        ])
    else:
        vals_to_try.append(value)
    try:
        if hasattr(le, "classes_"):
            classes = list(le.classes_)
            for v in vals_to_try:
                if v in classes:
                    return int(le.transform([v])[0])
            return fallback
        if hasattr(le, "categories_"):
            for v in vals_to_try:
                for cat_list in le.categories_:
                    if v in cat_list:
                        try:
                            return int(np.where(cat_list == v)[0][0])
                        except Exception:
                            pass
            return fallback
        for v in vals_to_try:
            try:
                return int(le.transform([v])[0])
            except Exception:
                continue
    except Exception:
        pass
    return fallback

# ------------------ Feature/order used during training ------------------
FEATURE_ORDER = [
    'airline_encoded', 'source_city_encoded', 'destination_city_encoded',
    'departure_time_encoded', 'class_encoded',
    'stops_encoded', 'duration_encoded', 'days_left'
]

# Map flight_mode -> stops + duration_cat
flight_mode_mapping = {
    "direct": {"stops_encoded": 0, "duration_cat": "Fast"},
    "one_stop": {"stops_encoded": 1, "duration_cat": "Moderate"},
    "two_or_more": {"stops_encoded": 2, "duration_cat": "Slow"}
}

def compute_days_left(departure_date_str):
    try:
        dep = datetime.strptime(departure_date_str, "%Y-%m-%d").date()
    except Exception:
        return 0
    days_left = (dep - date.today()).days
    return max(days_left, 0)

# ------------------ Routes ------------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/search.html")
def search_redirect():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    global base_price # Use the globally calculated base price

    try:
        source = request.form.get("source_city", "").strip()
        destination = request.form.get("destination_city", "").strip()
        airline = request.form.get("airline", "").strip()
        cls = request.form.get("class", "").strip()
        departure_time = request.form.get("departure_time", "").strip()
        depart_date = request.form.get("date", "").strip()
        flight_mode = request.form.get("flight_mode", "").strip().lower() or "direct"

        days_left = compute_days_left(depart_date)
        if flight_mode not in flight_mode_mapping:
            flight_mode = "direct"

        stops_val = flight_mode_mapping[flight_mode]['stops_encoded']
        duration_cat = flight_mode_mapping[flight_mode]['duration_cat']

        enc_airline = find_encoder(encoders, "airline")
        enc_source = find_encoder(encoders, "source")
        enc_destination = find_encoder(encoders, "destination")
        enc_class = find_encoder(encoders, "class")
        enc_dep_time = find_encoder(encoders, "departure_time") or find_encoder(encoders, "departure")

        source_for_enc = extract_iata(source) or source
        dest_for_enc = extract_iata(destination) or destination

        airline_enc = safe_label_transform(enc_airline, airline, fallback=0) if enc_airline else 0
        source_enc = safe_label_transform(enc_source, source_for_enc, fallback=0) if enc_source else 0
        dest_enc = safe_label_transform(enc_destination, dest_for_enc, fallback=0) if enc_destination else 0
        class_enc = safe_label_transform(enc_class, cls, fallback=0) if enc_class else 0
        dep_time_enc = safe_label_transform(enc_dep_time, departure_time, fallback=0) if enc_dep_time else 0

        duration_enc = 0
        if le_duration is not None:
            duration_enc = safe_label_transform(le_duration, duration_cat, fallback=0)
        else:
            mapping = {'Fast': 0, 'Moderate': 1, 'Slow': 2}
            duration_enc = mapping.get(duration_cat, 0)

        feature_row = {
            'airline_encoded': int(airline_enc),
            'source_city_encoded': int(source_enc),
            'destination_city_encoded': int(dest_enc),
            'departure_time_encoded': int(dep_time_enc),
            'class_encoded': int(class_enc),
            'stops_encoded': int(stops_val),
            'duration_encoded': int(duration_enc),
            'days_left': int(days_left)
        }

        X_new = pd.DataFrame([feature_row])
        for col in FEATURE_ORDER:
            if col not in X_new.columns:
                X_new[col] = 0
        X_new = X_new[FEATURE_ORDER]

        log_pred = model.predict(X_new)
        try:
            price_pred = float(np.expm1(log_pred)[0])
        except Exception:
            price_pred = float(log_pred[0])

        if price_pred <= 0 or price_pred > 10_000_000:
            try:
                alt = float(np.exp(log_pred)[0])
                if 0 < alt < 10_000_000:
                    price_pred = alt
            except Exception:
                pass

        # ------------------ XAI (SHAP) Calculation ------------------
        explanation_data = []

        if explainer is not None:
            # Calculate SHAP values for the new data point
            # shap_values_raw is on the log(price+1) scale
            shap_values_raw = explainer.shap_values(X_new)
            
            if isinstance(shap_values_raw, list):
                shap_values_raw = shap_values_raw[0]

            for i, feature_name in enumerate(FEATURE_ORDER):
                log_contribution = shap_values_raw[0][i]
                
                # Get the human-readable value
                if feature_name == 'days_left': human_value = f"{days_left} days"
                elif feature_name == 'stops_encoded': human_value = f"{stops_val} stop{'s' if stops_val != 1 else ''}"
                elif feature_name == 'duration_encoded': human_value = duration_cat 
                elif feature_name == 'airline_encoded': human_value = airline
                elif feature_name == 'class_encoded': human_value = cls
                elif feature_name == 'source_city_encoded': human_value = source
                elif feature_name == 'destination_city_encoded': human_value = destination
                elif feature_name == 'departure_time_encoded': human_value = departure_time
                else: human_value = str(X_new.iloc[0][feature_name])
                
                # Approximate the price contribution from the log scale
                # contribution_to_price ≈ exp(base + log_contrib) - exp(base)
                # Using base_price_log (expected_value) defined globally
                try:
                    price_push = np.expm1(base_price_log + log_contribution) - np.expm1(base_price_log)
                    price_contribution = round(float(price_push), 2)
                except Exception:
                    price_contribution = 0.0 # Fallback if math fails
                
                explanation_data.append({
                    'feature_display': feature_name.replace('_encoded', '').replace('_', ' ').title(),
                    'value': human_value,
                    'contribution': price_contribution
                })

        # ------------------ Return to results.html with all details ------------------
        return render_template(
            "results.html",
            prediction=round(float(price_pred), 2),
            source_city=source,
            destination_city=destination,
            airline=airline,
            flight_class=cls,
            departure_time=departure_time,
            depart_date=depart_date,
            flight_mode=flight_mode,
            days_left=days_left,
            stops=stops_val,
            
            # SHAP DATA ADDITIONS
            base_price=base_price,
            explanation=explanation_data
        )

    except Exception as e:
        tb = traceback.format_exc()
        print("ERROR in /predict:", e, tb)
        return jsonify({"error": str(e), "trace": tb}), 500


if __name__ == "__main__":
    app.run(debug=True)