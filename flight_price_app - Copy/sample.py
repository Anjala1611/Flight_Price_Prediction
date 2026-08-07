# app.py
from flask import Flask, request, render_template, jsonify
import joblib
import numpy as np
import pandas as pd
from datetime import datetime, date

app = Flask(__name__, template_folder="templates")

# --- 1. Load model & encoders (from models folder) ---
MODEL_PATH = "models/xgb_model.pkl"
ENCODERS_PATH = "models/encoders_dict.pkl"   # dictionary {col_name: LabelEncoder}
DURATION_ENCODER_PATH = "models/le_duration.pkl"  # optional

model = joblib.load(MODEL_PATH)
encoders = joblib.load(ENCODERS_PATH)
try:
    le_duration = joblib.load(DURATION_ENCODER_PATH)
except:
    le_duration = encoders.get('duration')

# --- 2. Mapping: user duration choice -> stops + duration category string ---
duration_to_features = {
    "Fast": {"stops_encoded": 0, "duration_cat": "Fast"},
    "Moderate": {"stops_encoded": 1, "duration_cat": "Moderate"},
    "Slow": {"stops_encoded": 2, "duration_cat": "Slow"}
}

# features order used during training (NO arrival_time)
FEATURE_ORDER = [
    'airline_encoded', 'source_city_encoded', 'destination_city_encoded',
    'departure_time_encoded', 'class_encoded',
    'stops_encoded', 'duration_encoded', 'days_left'
]

# --- helper: safe label encode ---
def safe_label_transform(le, value, fallback=0):
    try:
        if value in list(le.classes_):
            return int(le.transform([value])[0])
        else:
            return fallback
    except Exception:
        return fallback

# --- helper: compute days_left ---
def compute_days_left(departure_date_str):
    try:
        dep = datetime.strptime(departure_date_str, "%Y-%m-%d").date()
    except ValueError:
        dep = date.today()
    days_left = (dep - date.today()).days
    return max(days_left, 0)

# --- routes ---
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # get form inputs
        source = request.form.get("source_city")
        destination = request.form.get("destination_city")
        airline = request.form.get("airline")
        cls = request.form.get("class")
        departure_time = request.form.get("departure_time")
        depart_date = request.form.get("date")
        duration_choice = request.form.get("duration_choice")

        days_left = compute_days_left(depart_date)

        # Map duration_choice -> stops + duration category
        if duration_choice not in duration_to_features:
            return "Invalid duration selection", 400
        stops_val = duration_to_features[duration_choice]['stops_encoded']
        duration_cat = duration_to_features[duration_choice]['duration_cat']

        # Encode categorical inputs
        source_enc = safe_label_transform(encoders['source_city'], source)
        dest_enc = safe_label_transform(encoders['destination_city'], destination)
        airline_enc = safe_label_transform(encoders['airline'], airline) if 'airline' in encoders else 0
        class_enc = safe_label_transform(encoders['class'], cls)
        dep_time_enc = safe_label_transform(encoders['departure_time'], departure_time)

        if le_duration is not None:
            duration_enc = safe_label_transform(le_duration, duration_cat)
        else:
            mapping = {'Fast': 0, 'Moderate': 1, 'Slow': 2}
            duration_enc = mapping.get(duration_cat, 0)

        # Build feature row
        feature_row = {
            'airline_encoded': airline_enc,
            'source_city_encoded': source_enc,
            'destination_city_encoded': dest_enc,
            'departure_time_encoded': dep_time_enc,
            'class_encoded': class_enc,
            'stops_encoded': stops_val,
            'duration_encoded': duration_enc,
            'days_left': days_left
        }

        X_new = pd.DataFrame([feature_row])[FEATURE_ORDER]

        # Predict (log → real INR)
        log_pred = model.predict(X_new)
        price_pred = np.expm1(log_pred)[0]

        return jsonify({
            "predicted_price": round(float(price_pred), 2),
            "currency": "INR"
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)
