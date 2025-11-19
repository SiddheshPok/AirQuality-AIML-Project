# train_aqi.py
import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# 1. Load dataset
df = pd.read_csv("air_quality_dataset.csv")

# 2. Basic cleaning - drop rows missing required columns
df.dropna(subset=["SO2", "NO2", "SPM", "STATE", "AREA_TYPE", "YEAR", "MONTH", "AQI"], inplace=True)

# 3. Create encoded columns (keep originals for record)
state_enc = LabelEncoder()
area_enc = LabelEncoder()
df["STATE_enc"] = state_enc.fit_transform(df["STATE"])
df["AREA_enc"] = area_enc.fit_transform(df["AREA_TYPE"])

# 4. Features and target
feature_cols = ["SO2", "NO2", "SPM", "STATE_enc", "AREA_enc", "YEAR", "MONTH"]
X = df[feature_cols]
y = df["AQI"]

# 5. Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 6. Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# 7. Build ANN
model = Sequential([
    Dense(64, input_dim=X_train.shape[1], activation="relu"),
    Dense(32, activation="relu"),
    Dense(16, activation="relu"),
    Dense(1, activation="linear")
])

model.compile(optimizer="adam", loss="mean_squared_error", metrics=["mae"])

# 8. Train
history = model.fit(X_train, y_train, epochs=50, batch_size=32, validation_split=0.15, verbose=1)

# 9. Evaluate
y_pred = model.predict(X_test).flatten()
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"Mean Absolute Error: {mae:.3f}")
print(f"R2 Score: {r2:.3f}")

# 10. Save artifacts
# Save model in Keras native format (.keras) to avoid legacy h5 issues
model.save("air_quality_model.keras")
with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
with open("state_encoder.pkl", "wb") as f:
    pickle.dump(state_enc, f)
with open("area_encoder.pkl", "wb") as f:
    pickle.dump(area_enc, f)
with open("feature_cols.pkl", "wb") as f:
    pickle.dump(feature_cols, f)

print("✅ AQI Model Training Completed & Saved!")
