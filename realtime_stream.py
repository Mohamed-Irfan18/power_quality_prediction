import numpy as np
import time
import joblib
from collections import deque
from tensorflow.keras.models import load_model

# -----------------------------
# CONFIG
# -----------------------------
MODEL_PATH = "lstm_power_quality.keras"
SCALER_PATH = "scaler.save"
TIME_STEPS = 20
DELAY = 1  # seconds between readings

# -----------------------------
# LOAD MODEL & SCALER
# -----------------------------
model = load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

print("✅ Real-time system started")

labels = {0: "Normal", 1: "Voltage Sag", 2: "Voltage Swell"}

# -----------------------------
# BUFFER FOR STREAMING WINDOW
# -----------------------------
window = deque(maxlen=TIME_STEPS)

# -----------------------------
# SIMULATE LIVE DATA
# -----------------------------
def get_live_reading():
    voltage = np.random.normal(270, 6)   # HIGH voltage
    current = np.random.normal(4.0, 0.3) # LOWER current
    return [voltage, current]

# -----------------------------
# STREAM LOOP
# -----------------------------
while True:
    reading = get_live_reading()
    window.append(reading)

    print(f"📥 New Reading → Voltage: {reading[0]:.2f}, Current: {reading[1]:.2f}")

    if len(window) == TIME_STEPS:
        data = np.array(window)
        data_scaled = scaler.transform(data)
        X_input = data_scaled.reshape(1, TIME_STEPS, 2)

        pred = model.predict(X_input)[0]
        pred_class = np.argmax(pred)
        confidence = pred[pred_class] * 100

        print(f"⚠️  Prediction: {labels[pred_class]} ({confidence:.2f}%)")

    time.sleep(DELAY)
