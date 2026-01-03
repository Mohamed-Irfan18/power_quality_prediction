import pandas as pd
import numpy as np

np.random.seed(42)

rows = []

# -----------------------------
# NORMAL OPERATION (label = 0)
# -----------------------------
for _ in range(400):
    voltage = np.random.normal(230, 3)
    current = np.random.normal(5, 0.2)
    power = voltage * current
    rows.append([voltage, current, power, 0])

# -----------------------------
# VOLTAGE SAG (label = 1)
# -----------------------------
for _ in range(300):
    voltage = np.random.normal(200, 5)
    current = np.random.normal(6, 0.3)
    power = voltage * current
    rows.append([voltage, current, power, 1])

# -----------------------------
# VOLTAGE SWELL (label = 2)
# -----------------------------
for _ in range(300):
    voltage = np.random.normal(255, 5)
    current = np.random.normal(4.5, 0.3)
    power = voltage * current
    rows.append([voltage, current, power, 2])

# -----------------------------
# CREATE DATAFRAME
# -----------------------------
df = pd.DataFrame(
    rows,
    columns=["voltage", "current", "power", "label"]
)

# SHUFFLE DATA
df = df.sample(frac=1).reset_index(drop=True)

# SAVE
df.to_csv("data/power_quality.csv", index=False)

print("✅ Synthetic power quality dataset generated")
print(df["label"].value_counts())
