import joblib
import pandas as pd
import numpy as np

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical

# -----------------------------
# CONFIG
# -----------------------------
DATA_PATH = "data/power_quality.csv"
TIME_STEPS = 20
EPOCHS = 25
BATCH_SIZE = 32

# -----------------------------
# LOAD DATA
# -----------------------------
data = pd.read_csv(DATA_PATH)

# -----------------------------
# CLEAN DATA
# -----------------------------
data = data.replace("...", np.nan)
data = data.dropna()

cols = ["voltage", "current", "label"]
for col in cols:
    data[col] = pd.to_numeric(data[col], errors="coerce")

data = data.dropna()

print(data.dtypes)
print(data.head())

# -----------------------------
# FEATURES & LABELS
# (power removed – redundant)
# -----------------------------
X = data[["voltage", "current"]].values
y = data["label"].values.astype(int)

# -----------------------------
# FEATURE SCALING
# -----------------------------
scaler = MinMaxScaler()
X = scaler.fit_transform(X)
joblib.dump(scaler, "scaler.save")
print("✅ Scaler saved")


# -----------------------------
# WINDOW-BASED SEQUENCE CREATION
# (KEY FIX)
# -----------------------------
def create_sequences(X, y, time_steps):
    Xs, ys = [], []
    for i in range(len(X) - time_steps):
        Xs.append(X[i:i + time_steps])
        # Majority label in the window
        ys.append(np.bincount(y[i:i + time_steps]).argmax())
    return np.array(Xs), np.array(ys)

X_seq, y_seq = create_sequences(X, y, TIME_STEPS)

# -----------------------------
# ONE-HOT ENCODING
# -----------------------------
y_seq = to_categorical(y_seq)
NUM_CLASSES = y_seq.shape[1]

# -----------------------------
# TIME-SERIES SPLIT (NO SHUFFLE)
# -----------------------------
split = int(0.8 * len(X_seq))

X_train, X_test = X_seq[:split], X_seq[split:]
y_train, y_test = y_seq[:split], y_seq[split:]

print("Training samples:", X_train.shape)
print("Testing samples:", X_test.shape)

# -----------------------------
# STRONG LSTM MODEL
# -----------------------------
model = Sequential([
    LSTM(
        64,
        return_sequences=True,
        input_shape=(TIME_STEPS, X_train.shape[2])
    ),
    Dropout(0.3),

    LSTM(32),
    Dropout(0.3),

    Dense(32, activation="relu"),
    Dense(NUM_CLASSES, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# -----------------------------
# TRAIN
# -----------------------------
model.fit(
    X_train,
    y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(X_test, y_test)
)

# -----------------------------
# EVALUATE
# -----------------------------
loss, acc = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {acc * 100:.2f}%")

# -----------------------------
# SAVE MODEL
# -----------------------------
model.save("lstm_power_quality.keras")
print("✅ Window-based LSTM model trained and saved")
