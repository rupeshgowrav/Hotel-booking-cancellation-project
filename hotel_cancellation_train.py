import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
import joblib, warnings, os

warnings.filterwarnings("ignore")
np.random.seed(42)

CATEGORICAL = ["deposit_type", "customer_type", "distribution_channel", "market_segment"]
NUMERIC     = ["lead_time", "adults", "children", "stays_in_weekend_nights",
               "stays_in_week_nights", "total_of_special_requests",
               "booking_changes", "previous_cancellations"]

# ── Data ─────────────────────────────────────────────────────
def load_data(csv="hotel_bookings.csv", n=50_000):
    if os.path.exists(csv):
        df = pd.read_csv(csv)
    else:
        rng   = np.random.default_rng(42)
        lead  = rng.exponential(90, n).clip(0, 700).astype(int)
        sp    = rng.choice([0,1,2,3,4,5], n, p=[0.45,0.25,0.15,0.08,0.05,0.02])
        dep   = rng.choice(["No Deposit","Non Refund","Refundable"], n, p=[0.87,0.11,0.02])
        cust  = rng.choice(["Transient","Contract","Group","Transient-Party"], n, p=[0.75,0.10,0.05,0.10])
        dist  = rng.choice(["TA/TO","Direct","Corporate","GDS","Undefined"], n, p=[0.75,0.16,0.07,0.01,0.01])
        mkt   = rng.choice(["Online TA","Offline TA/TO","Direct","Corporate","Groups","Complementary"], n, p=[0.47,0.20,0.15,0.11,0.06,0.01])
        prev  = rng.choice([0,1,2], n, p=[0.85,0.10,0.05])
        bchg  = rng.choice([0,1,2,3], n, p=[0.70,0.18,0.08,0.04])
        logit = -3.0 + 0.005*lead + 1.8*(dep=="Non Refund") - 0.4*sp + 0.4*(cust=="Group") \
                + 0.3*(dist=="TA/TO") + 0.6*(mkt=="Online TA") + 0.3*prev - 0.3*bchg
        df = pd.DataFrame({
            "lead_time": lead, "adults": rng.choice([1,2,3,4],n,p=[0.2,0.55,0.15,0.10]),
            "children": rng.choice([0,1,2],n,p=[0.7,0.2,0.1]),
            "stays_in_weekend_nights": rng.integers(0,5,n),
            "stays_in_week_nights": rng.integers(0,15,n),
            "total_of_special_requests": sp, "booking_changes": bchg,
            "previous_cancellations": prev, "deposit_type": dep,
            "customer_type": cust, "distribution_channel": dist, "market_segment": mkt,
            "is_canceled": (rng.random(n) < 1/(1+np.exp(-logit))).astype(int),
        })
    df = df.sample(frac=0.3, random_state=42).reset_index(drop=True)
    print(f"Rows: {len(df):,} | Cancellation rate: {df['is_canceled'].mean():.1%}")
    return df

def preprocess(df):
    df = df.dropna(subset=NUMERIC+CATEGORICAL+["is_canceled"]).copy()
    X  = pd.concat([df[NUMERIC], pd.get_dummies(df[CATEGORICAL], drop_first=True)], axis=1).astype(float)
    return X, df["is_canceled"].astype(int)

# ── Train ─────────────────────────────────────────────────────
def train(X, y):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = Pipeline([("sc", StandardScaler()),
                      ("svm", SVC(kernel="linear", C=1.0, probability=True, max_iter=1000))])
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    y_prob = model.predict_proba(X_te)[:, 1]
    print(f"Accuracy: {accuracy_score(y_te,y_pred):.2%} | F1: {f1_score(y_te,y_pred):.4f} | AUC: {roc_auc_score(y_te,y_prob):.4f}")
    print(classification_report(y_te, y_pred, target_names=["Not Canceled","Canceled"]))
    return model, X_te, y_te, y_pred, y_prob

# ── Plots ─────────────────────────────────────────────────────
def plot(model, X_te, y_te, y_pred, y_prob, features, out="plots"):
    os.makedirs(out, exist_ok=True)
    sns.heatmap(confusion_matrix(y_te,y_pred), annot=True, fmt="d", cmap="Blues",
                xticklabels=["Not Canceled","Canceled"], yticklabels=["Not Canceled","Canceled"])
    plt.title("Confusion Matrix"); plt.tight_layout()
    plt.savefig(f"{out}/confusion_matrix.png", dpi=150); plt.close()

    fpr, tpr, _ = roc_curve(y_te, y_prob)
    plt.plot(fpr, tpr, label=f"AUC={roc_auc_score(y_te,y_prob):.3f}"); plt.plot([0,1],[0,1],"k--")
    plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("ROC Curve"); plt.legend()
    plt.tight_layout(); plt.savefig(f"{out}/roc_curve.png", dpi=150); plt.close()

    coef = model.named_steps["svm"].coef_[0]
    imp  = pd.DataFrame({"feature":features,"coef":coef}).sort_values("coef",key=abs,ascending=False).head(15)
    colors = ["#065A82" if c>0 else "#B85042" for c in imp["coef"][::-1]]
    plt.barh(imp["feature"][::-1], imp["coef"][::-1], color=colors)
    plt.title("Top 15 Feature Importances"); plt.tight_layout()
    plt.savefig(f"{out}/feature_importance.png", dpi=150); plt.close()
    print(f"Plots saved to '{out}/'")

# ── Main ──────────────────────────────────────────────────────
if __name__ == "__main__":
    df              = load_data()
    X, y            = preprocess(df)
    model, X_te, y_te, y_pred, y_prob = train(X, y)
    plot(model, X_te, y_te, y_pred, y_prob, X.columns.tolist())
    joblib.dump({"model": model, "feature_names": X.columns.tolist()}, "hotel_svm_model.pkl")
    print("Model saved → hotel_svm_model.pkl")
