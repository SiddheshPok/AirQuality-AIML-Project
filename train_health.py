# train_health.py
import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# 1. Load dataset
df = pd.read_csv("air_quality_dataset.csv")
df.dropna(subset=["SO2", "NO2", "SPM", "STATE", "AREA_TYPE", "YEAR", "MONTH", "AQI"], inplace=True)

# 2. Load encoders from train_aqi if exist (to ensure consistency)
import os, pickle
if os.path.exists("state_encoder.pkl") and os.path.exists("area_encoder.pkl"):
    with open("state_encoder.pkl", "rb") as f:
        state_enc = pickle.load(f)
    with open("area_encoder.pkl", "rb") as f:
        area_enc = pickle.load(f)
else:
    from sklearn.preprocessing import LabelEncoder
    state_enc = LabelEncoder().fit(df["STATE"])
    area_enc = LabelEncoder().fit(df["AREA_TYPE"])

df["STATE_enc"] = state_enc.transform(df["STATE"])
df["AREA_enc"] = area_enc.transform(df["AREA_TYPE"])

# 3. Create health risk label (example threshold)
# 0 -> low/normal risk, 1 -> high risk
df["health_risk"] = (df["AQI"] >= 200).astype(int)

# Ensure both classes present
if df["health_risk"].nunique() < 2:
    print("Warning: health_risk has only one class in dataset. Adjust threshold or dataset.")
# 4. Features
health_features = ["SO2", "NO2", "SPM", "STATE_enc", "AREA_enc", "YEAR", "MONTH"]
X = df[health_features]
y = df["health_risk"]

# 5. Scale features
scaler_h = StandardScaler()
X_scaled = scaler_h.fit_transform(X)

# 6. Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)

# 7. Train logistic regression
clf = LogisticRegression(max_iter=200)
clf.fit(X_train, y_train)

# 8. Evaluate
y_pred = clf.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# 9. Save artifacts
with open("health_model.pkl", "wb") as f:
    pickle.dump(clf, f)
with open("health_scaler.pkl", "wb") as f:
    pickle.dump(scaler_h, f)
with open("health_feature_cols.pkl", "wb") as f:
    pickle.dump(health_features, f)

print("✅ Health Risk Model Trained Successfully!")
