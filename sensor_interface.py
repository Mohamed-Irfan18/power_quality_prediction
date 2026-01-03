import pandas as pd

# Load ETAP simulated data
data = pd.read_csv("data/etap_data.csv")
index = 0

def read_voltage():
    global index
    return data.iloc[index]["voltage"]

def read_current():
    global index
    value = data.iloc[index]["current"]
    index = (index + 1) % len(data)  # loop data
    return value
