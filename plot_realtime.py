import numpy as np
import matplotlib.pyplot as plt
import time

# -----------------------------
# SIMULATE REAL-TIME DATA
# -----------------------------
TIME_POINTS = 50
voltage_data = []
current_data = []

for t in range(TIME_POINTS):
    voltage = np.random.normal(230, 10)   # simulate voltage
    current = np.random.normal(5.5, 0.5)  # simulate current

    voltage_data.append(voltage)
    current_data.append(current)

    time.sleep(0.05)

# -----------------------------
# PLOT LINE GRAPH
# -----------------------------
plt.figure(figsize=(8, 4))

plt.plot(voltage_data, label="Voltage (V)", color="blue")
plt.plot(current_data, label="Current (A)", color="red")

plt.xlabel("Time")
plt.ylabel("Value")
plt.title("Voltage and Current vs Time")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()
