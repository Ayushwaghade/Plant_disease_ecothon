from flask import Flask, request, jsonify
import torch
import joblib
from torchvision import models, transforms
from PIL import Image
import pandas as pd
import io
import json
import cv2
import numpy as np
from crop_data import get_crop_info
from weather import predict_weather
from flask_cors import CORS 
import datetime 

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Load trained models
rf_temp = joblib.load("rf_temperature.pkl")
rf_humidity = joblib.load("rf_humidity.pkl")
rf_rainfall = joblib.load("rf_rainfall.pkl")

# Load the trained model
MODEL_PATH = "plants9615_checkpoint.pth"
model = models.resnet152()
classifier = torch.nn.Sequential(
    torch.nn.Linear(2048, 512),
    torch.nn.ReLU(),
    torch.nn.Linear(512, 39),
    torch.nn.LogSoftmax(dim=1)
)
model.fc = classifier

# Load the checkpoint
checkpoint = torch.load(MODEL_PATH, map_location=torch.device('cpu'))
state_dict = checkpoint['state_dict']

# Rename keys if necessary
new_state_dict = {}
for key in state_dict.keys():
    new_key = key.replace("fc.fc1", "fc.0").replace("fc.fc2", "fc.2")
    new_state_dict[new_key] = state_dict[key]

model.load_state_dict(new_state_dict)
model.eval()

# Load class-to-index mapping
if 'class_to_idx' in checkpoint:
    class_to_idx = checkpoint['class_to_idx']
else:
    raise KeyError("class_to_idx not found in checkpoint!")

# Reverse the mapping: {index: class_name}
idx_to_class = {v: k for k, v in class_to_idx.items()}

# Define image preprocessing
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def process_image(image_bytes):
    """Convert image bytes into a preprocessed tensor."""
    image = Image.open(io.BytesIO(image_bytes))
    return transform(image).unsqueeze(0)

def contains_leaf(image_bytes):
    """Check if the image contains a leaf using color segmentation."""
    image = Image.open(io.BytesIO(image_bytes))
    image = np.array(image)

    if image.ndim == 2:  # Convert grayscale images to RGB
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)

    # Define green color range (adjust if needed)
    lower_green = np.array([25, 40, 40])  
    upper_green = np.array([90, 255, 255])

    mask = cv2.inRange(hsv, lower_green, upper_green)
    leaf_pixels = cv2.countNonZero(mask)

    return leaf_pixels > 5000  # Minimum threshold for leaf presence

@app.route('/getCropInfo', methods=['GET'])
def cropDocInfo():
    crop_name = request.args.get("crop_name")  # Get crop name from query params
    if not crop_name:
        return jsonify({"error": "Missing crop_name parameter"}), 400
    
    crop_info = get_crop_info(crop_name)
    
    if crop_info:
        return jsonify({"crop_name": crop_name, "details": crop_info})
    else:
        return jsonify({"error": "Crop not found"}), 404

df = pd.read_csv("crop_data.csv")  # Replace with your actual CSV file path

@app.route('/getCrops', methods=['GET'])
def get_crops():
    crop_names = df["Crop Name"].unique().tolist()  # Extract unique crop names
    return jsonify(crop_names)  # Return as JSON

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    img_bytes = file.read()

    # ✅ Step 1: Check if the image contains a leaf before prediction
    if not contains_leaf(img_bytes):
        return jsonify({'prediction': "No Leaf Detected", 'confidence': 0.0})

    # ✅ Step 2: Process image and make prediction
    image_tensor = process_image(img_bytes)

    with torch.no_grad():
        output = model(image_tensor)
        probabilities = torch.nn.functional.softmax(output, dim=1)  # Convert logits to probabilities
        confidence, predicted = torch.max(probabilities, 1)
        pred_idx = predicted.item()
        confidence = confidence.item()

        print(f"Predicted Index: {pred_idx}, Confidence: {confidence:.2f}")

        class_name = idx_to_class.get(pred_idx, "Unknown Class")

    return jsonify({'prediction': class_name, 'confidence': round(confidence, 2)})

@app.route("/weather", methods=["POST"])
def weather():
    try:
        data = request.get_json()
        date_str = data.get("date")

        if not date_str:
            return jsonify({"error": "Date is required"}), 400

        # ✅ Parse the date string
        date = datetime.datetime.strptime(date_str, "%Y-%m-%d")
        day, month, year = date.day, date.month, date.year

        # Create input DataFrame
        features = pd.DataFrame([[day, month, year]], columns=["day", "month", "year"])

        # Predict values
        temp_pred = rf_temp.predict(features)[0]
        humidity_pred = rf_humidity.predict(features)[0]
        rainfall_pred = rf_rainfall.predict(features)[0]

        return jsonify({
            "temperature": round(temp_pred, 2),
            "humidity": round(humidity_pred, 2),
            "rainfall": round(rainfall_pred, 2)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)
