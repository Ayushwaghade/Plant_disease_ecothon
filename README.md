# AgroHelp — Crop Disease & Weather Inference API

Python Flask + PyTorch + scikit-learn inference service for AgroHelp, predicting crop leaf diseases from uploaded images and forecasting temperature, humidity, and rainfall conditions.

## Tech Stack

- **API:** Python, Flask, Flask-CORS
- **Computer Vision:** PyTorch, torchvision, Pillow, OpenCV
- **Weather & Crop Models:** scikit-learn / joblib (`rf_temperature.pkl`, `rf_humidity.pkl`, `rf_rainfall.pkl`), Pandas, NumPy

## Setup

```bash
pip install flask flask-cors torch torchvision pillow opencv-python pandas numpy joblib scikit-learn
python app2.py
```

See [Agrohelp_frontend](https://github.com/Ayushwaghade/Agrohelp_frontend) for the React client UI.
