# predict.py

import joblib
import pandas as pd

# Load Model
model = joblib.load("crop_model.pkl")


# Prediction Function
def predict_crop(N, P, K, temperature, humidity, ph, rainfall):

    input_data = pd.DataFrame(
        [[N, P, K, temperature, humidity, ph, rainfall]],
        columns=[
            "N", "P", "K",
            "temperature", "humidity",
            "ph", "rainfall"
        ]
    )

    prediction = model.predict(input_data)

    return prediction[0]


# Run Prediction Directly
if __name__ == "__main__":

    N = float(input("Enter Nitrogen: "))
    P = float(input("Enter Phosphorus: "))
    K = float(input("Enter Potassium: "))
    temperature = float(input("Enter Temperature: "))
    humidity = float(input("Enter Humidity: "))
    ph = float(input("Enter Soil pH: "))
    rainfall = float(input("Enter Rainfall: "))

    result = predict_crop(
        N, P, K,
        temperature, humidity,
        ph, rainfall
    )

    print("\nRecommended Crop:", result)
