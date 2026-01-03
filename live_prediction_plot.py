import numpy as np
import matplotlib.pyplot as plt
import joblib
import time
from collections import deque
from tensorflow.keras.models import load_model

# -----------------------------
# CONFIG
# -----------------------------
MODEL_PATH = "lstm_power_quality.keras"
SCALER_PATH = "scaler.save"
TIME_STEPS = 20
INTERVAL = 1  # seconds

# -----------------------------
# LOAD MODEL & SCALER
# -----------------------------
model = load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

labels = {0: "Normal", 1: "Voltage Sag", 2: "Voltage Swell"}

# -----------------------------
# DATA BUFFERS
# -----------------------------
voltage_buffer = deque(maxlen=TIME_STEPS)
current_buffer = deque(maxlen=TIME_STEPS)

voltage_plot = []
current_plot = []

# -----------------------------
# SIMULATE LIVE INPUT
# (Change values to test sag/swell)
# -----------------------------
def get_live_reading():
    voltage = np.random.normal(230, 8)   # Normal condition
    current = np.random.normal(5.5, 0.4)
    return voltage, current

# -----------------------------
# SETUP PLOT
# -----------------------------
plt.ion()
fig, ax = plt.subplots(figsize=(9, 4))

line_v, = ax.plot([], [], label="Voltage (V)", color="blue")
line_c, = ax.plot([], [], label="Current (A)", color="red")

prediction_text = ax.text(
    0.5, 0.9, "", transform=ax.transAxes,
    ha="center", fontsize=12, bbox=dict(facecolor="white")
)

ax.set_xlabel("Time")
ax.set_ylabel("Value")
ax.set_title("Live Power Quality Prediction")
ax.legend()
ax.grid(True)

# -----------------------------
# LIVE LOOP
# -----------------------------
t = 0
while True:
    voltage, current = get_live_reading()

    voltage_buffer.append([voltage, current])
    voltage_plot.append(voltage)
    current_plot.append(current)

    line_v.set_data(range(len(voltage_plot)), voltage_plot)
    line_c.set_data(range(len(current_plot)), current_plot)

    ax.set_xlim(0, max(50, len(voltage_plot)))
    ax.set_ylim(0, max(voltage_plot) + 50)

    # Predict only when window is full
    if len(voltage_buffer) == TIME_STEPS:
        data = np.array(voltage_buffer)
        data_scaled = scaler.transform(data)
        X_input = data_scaled.reshape(1, TIME_STEPS, 2)

        pred = model.predict(X_input, verbose=0)[0]
        pred_class = np.argmax(pred)
        confidence = pred[pred_class] * 100

        prediction_text.set_text(
            f"Prediction: {labels[pred_class]} ({confidence:.2f}%)"
        )

    plt.pause(0.01)
    time.sleep(INTERVAL)
    t += 1
