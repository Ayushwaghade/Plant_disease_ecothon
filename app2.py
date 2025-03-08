from flask import Flask, request, jsonify
import torch
from torchvision import models, transforms
from PIL import Image
import io
import json

app = Flask(__name__)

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
    image = Image.open(io.BytesIO(image_bytes))
    return transform(image).unsqueeze(0)

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    img_bytes = file.read()
    image_tensor = process_image(img_bytes)
    
    with torch.no_grad():
        output = model(image_tensor)
        _, predicted = torch.max(output, 1)
        pred_idx = predicted.item()
        
        print("Predicted Index:", pred_idx)
        print("Available Indices:", idx_to_class.keys())
        
        class_name = idx_to_class.get(pred_idx, "Unknown Class")
    
    return jsonify({'prediction': class_name})

if __name__ == '__main__':
    app.run(debug=True)