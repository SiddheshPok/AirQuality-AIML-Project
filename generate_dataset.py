# generate_dataset.py
import pandas as pd
import numpy as np

np.random.seed(42)

states = [
    "Maharashtra", "Delhi", "Gujarat", "Karnataka",
    "Andhra Pradesh", "Tamil Nadu", "Rajasthan", "Uttar Pradesh"
]
area_types = ["Urban", "Rural", "Industrial Area"]

rows = 3000
data = []
for _ in range(rows):
    year = np.random.randint(1995, 2026)
    month = np.random.randint(1, 13)

    # realistic ranges (approx)
    so2 = np.random.uniform(2, 80)      # µg/m3
    no2 = np.random.uniform(5, 120)     # µg/m3
    spm = np.random.uniform(20, 600)    # µg/m3

    state = np.random.choice(states)
    area = np.random.choice(area_types)

    # create AQI-like synthetic value (weighted)
    aqi = round(0.25 * so2 + 0.35 * no2 + 0.40 * spm + np.random.normal(0, 5), 2)
    if aqi < 0:
        aqi = abs(aqi)

    data.append([so2, no2, spm, state, area, year, month, aqi])

df = pd.DataFrame(data, columns=["SO2", "NO2", "SPM", "STATE", "AREA_TYPE", "YEAR", "MONTH", "AQI"])
df.to_csv("air_quality_dataset.csv", index=False)
print("Generated air_quality_dataset.csv with", len(df), "rows.")
