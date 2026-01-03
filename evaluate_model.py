import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from sklearn.metrics import confusion_matrix, classification_report

MODEL_PATH = "lstm_power_quality.keras"
SCALER_PATH = "scaler.save"
DATA_PATH = "data/power_quality.csv"
TIME_STEPS = 20

LABELS = ["Normal", "Voltage Sag", "Voltage Swell"]

model = load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

data = pd.read_csv(DATA_PATH)

X = data[["voltage", "current"]].values
y = data["label"].values.astype(int)

X = scaler.transform(X)

def create_sequences(X, y, time_steps):
    Xs, ys = [], []
    for i in range(len(X) - time_steps):
        Xs.append(X[i:i + time_steps])
        ys.append(np.bincount(y[i:i + time_steps]).argmax())
    return np.array(Xs), np.array(ys)

X_seq, y_seq = create_sequences(X, y, TIME_STEPS)

split = int(0.8 * len(X_seq))
X_test = X_seq[split:]
y_test = y_seq[split:]

y_pred = np.argmax(model.predict(X_test), axis=1)

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
plt.imshow(cm, cmap="Blues")
plt.colorbar()

plt.xticks(range(len(LABELS)), LABELS)
plt.yticks(range(len(LABELS)), LABELS)

for i in range(len(LABELS)):
    for j in range(len(LABELS)):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Confusion Matrix - Power Quality Detection")

plt.tight_layout()
plt.savefig("evaluation/confusion_matrix.png")
plt.show()

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, target_names=LABELS))
