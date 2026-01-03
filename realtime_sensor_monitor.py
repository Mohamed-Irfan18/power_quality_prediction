import numpy as np
import time
import joblib
from collections import deque
from datetime import datetime
from tensorflow.keras.models import load_model

from sensor_interface import read_voltage, read_current
from email_service import send_email_alert

# ---------------------------------
# CONFIG
# ---------------------------------
MODEL_PATH = "lstm_power_quality.keras"
SCALER_PATH = "scaler.save"
TIME_STEPS = 5
DELAY = 1
LOG_FILE = "alerts.log"

# ---------------------------------
# LOAD MODEL & SCALER
# ---------------------------------
model = load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

labels = {
    0: "Normal",
    1: "Voltage Sag",
    2: "Voltage Swell"
}

print("✅ ETAP-Based Power Quality Monitoring Started")

window = deque(maxlen=TIME_STEPS)

def raise_alert(voltage, current, condition, confidence):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    alert_msg = (
        f"POWER QUALITY ALERT\n"
        f"Condition : {condition}\n"
        f"Voltage   : {voltage:.2f} V\n"
        f"Current   : {current:.2f} A\n"
        f"Confidence: {confidence:.2f}%\n"
        f"Time      : {timestamp}"
    )

    print("\n🚨", alert_msg, "\n")

    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(alert_msg + "\n\n")

    send_email_alert(alert_msg)

# ---------------------------------
# REAL-TIME LOOP
# ---------------------------------
while True:
    voltage = read_voltage()
    current = read_current()

    window.append([voltage, current])

    print(f"📥 ETAP Data → Voltage: {voltage:.2f} V | Current: {current:.2f} A")

    if len(window) == TIME_STEPS:
        data = np.array(window)
        data_scaled = scaler.transform(data)
        X = data_scaled.reshape(1, TIME_STEPS, 2)

        pred = model.predict(X, verbose=0)[0]
        pred_class = np.argmax(pred)
        confidence = pred[pred_class] * 100
        condition = labels[pred_class]

        print(f"🔮 Power Quality: {condition} ({confidence:.2f}%)")

        if condition != "Normal":
            raise_alert(voltage, current, condition, confidence)

    time.sleep(DELAY)
