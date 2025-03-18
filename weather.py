import joblib
import pandas as pd

# Load trained models
rf_temp = joblib.load("rf_temperature.pkl")
rf_humidity = joblib.load("rf_humidity.pkl")
rf_rainfall = joblib.load("rf_rainfall.pkl")

def predict_weather(day, month, year):
    """
    Takes day, month, year as input and returns predicted temperature, humidity, and rainfall.
    """
    features = pd.DataFrame([[day, month, year]], columns=["day", "month", "year"])

    temp_pred = rf_temp.predict(features)[0]
    humidity_pred = rf_humidity.predict(features)[0]
    rainfall_pred = rf_rainfall.predict(features)[0]

    return {
        "temperature": round(temp_pred, 2),
        "humidity": round(humidity_pred, 2),
        "rainfall": round(rainfall_pred, 2),
    }
