import sys
import numpy as np
import joblib

# Load model & scaler
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

# Read input from command line
data = list(map(float, sys.argv[1:]))

# Convert to array
input_data = np.array(data).reshape(1, -1)

# Scale
input_data = scaler.transform(input_data)

# Predict
prediction = model.predict(input_data)[0]

# Output result
print(int(prediction))