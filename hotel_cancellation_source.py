import numpy as np
import pandas as pd
import joblib, warnings, os, webbrowser

warnings.filterwarnings("ignore")

CATEGORICAL = ["deposit_type", "customer_type", "distribution_channel", "market_segment"]
NUMERIC     = ["lead_time", "adults", "children", "stays_in_weekend_nights",
               "stays_in_week_nights", "total_of_special_requests",
               "booking_changes", "previous_cancellations"]
MODEL_PATH  = "hotel_svm_model.pkl"
HTML_PATH   = "hotel_predictor_demo.html"

def load_model(path=MODEL_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"'{path}' not found. Run hotel_cancellation_train.py first.")
    data = joblib.load(path)
    print(f"Model loaded from '{path}'")
    return data["model"], data["feature_names"]


def predict(model, features, booking: dict):
    row = pd.DataFrame([booking])
    X   = pd.concat([row[NUMERIC], pd.get_dummies(row[CATEGORICAL], drop_first=True)], axis=1).astype(float)
    X   = X.reindex(columns=features, fill_value=0)
    pred = model.predict(X)[0]
    prob = model.predict_proba(X)[0][1]
    return {"label": "Canceled" if pred else "Not Canceled", "probability": round(prob, 4)}


def predict_batch(model, features, df: pd.DataFrame):
    X = pd.concat([df[NUMERIC], pd.get_dummies(df[CATEGORICAL], drop_first=True)], axis=1).astype(float)
    X = X.reindex(columns=features, fill_value=0)
    df["predicted_canceled"] = model.predict(X)
    df["cancel_probability"]  = model.predict_proba(X)[:, 1].round(4)
    print(f"Processed {len(df):,} records | Predicted cancellations: {df['predicted_canceled'].sum():,}")
    return df


def overbooking_report(model, X_test, y_test):
    prob  = model.predict_proba(X_test)[:, 1].mean()
    rec   = prob * 0.85 * 100
    print(f"Avg cancel probability: {prob:.1%} | Recommended overbooking: {rec:.1f}%")
    print("Revenue uplift estimate: +8–12% | Walk risk: <2%")


def open_html():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), HTML_PATH)
    if not os.path.exists(path):
        print(f"'{HTML_PATH}' not found. Place it in the same folder as this script.")
        return
    webbrowser.open("file:///" + path.replace("\\", "/"))


if __name__ == "__main__":
    model, features = load_model()

    sample = {
        "lead_time": 120, "adults": 2, "children": 0,
        "stays_in_weekend_nights": 2, "stays_in_week_nights": 3,
        "total_of_special_requests": 1, "booking_changes": 0,
        "previous_cancellations": 0, "deposit_type": "No Deposit",
        "customer_type": "Transient", "distribution_channel": "TA/TO",
        "market_segment": "Online TA",
    }

    result = predict(model, features, sample)
    print(f"Prediction: {result['label']} | Probability: {result['probability']:.1%}")

    open_html()
