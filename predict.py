import numpy as np
import joblib
from tensorflow.keras.models import load_model

# -----------------------------
# CONFIG
# -----------------------------
MODEL_PATH = "lstm_power_quality.keras"
SCALER_PATH = "scaler.save"
TIME_STEPS = 20

# -----------------------------
# LOAD MODEL & SCALER
# -----------------------------
model = load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

print("✅ Model & scaler loaded")

# -----------------------------
# SAMPLE INPUT WINDOW
# -----------------------------
sample_data = np.array([
    [260, 4.5], [262, 4.4], [264, 4.3], [266, 4.2],
    [268, 4.1], [270, 4.0], [272, 3.9], [274, 3.8],
    [276, 3.7], [278, 3.6], [280, 3.5], [282, 3.4],
    [284, 3.3], [286, 3.2], [288, 3.1], [290, 3.0],
    [292, 2.9], [294, 2.8], [296, 2.7], [298, 2.6]
])


# -----------------------------
# PREPROCESS
# -----------------------------
sample_scaled = scaler.transform(sample_data)
X_input = sample_scaled.reshape(1, TIME_STEPS, 2)

# -----------------------------
# PREDICTION
# -----------------------------
pred = model.predict(X_input)[0]
pred_class = np.argmax(pred)
confidence = pred[pred_class] * 100

labels = {0: "Normal", 1: "Voltage Sag", 2: "Voltage Swell"}

print("\n==============================")
print(f"🔮 Predicted State : {labels[pred_class]}")
print(f"📊 Confidence      : {confidence:.2f}%")
print("==============================")
