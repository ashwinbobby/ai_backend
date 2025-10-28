from flask import Flask, request, jsonify
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import io
from flask_cors import CORS
import traceback

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "http://localhost:3000"}})

# ================================
# CONFIG
# ================================
NUM_CLASSES = 15
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================================
# CLASS LABELS
# ================================
CLASS_NAMES = [
    'Pepper__bell___Bacterial_spot', 'Pepper__bell___healthy',
    'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy',
    'Tomato_Bacterial_spot', 'Tomato_Early_blight', 'Tomato_Late_blight',
    'Tomato_Leaf_Mold', 'Tomato_Septoria_leaf_spot',
    'Tomato_Spider_mites_Two_spotted_spider_mite', 'Tomato__Target_Spot',
    'Tomato__Tomato_YellowLeaf__Curl_Virus', 'Tomato__Tomato_mosaic_virus',
    'Tomato_healthy'
]

# ================================
# TRANSFORMS
# ================================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# ================================
# MODEL LOADER
# ================================
teacher_model = None

def get_teacher_model():
    global teacher_model
    if teacher_model is None:
        print("🔄 Loading TEACHER model...")
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)

        try:
            state_dict = torch.load("teacher.pth", map_location=DEVICE)
            # handle models saved with DataParallel
            if "module." in list(state_dict.keys())[0]:
                state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
            model.load_state_dict(state_dict)
        except Exception as e:
            print("❌ Error loading model:", e)
            raise e

        model.to(DEVICE)
        model.eval()
        teacher_model = model
        print("✅ Teacher model loaded successfully on", DEVICE)
    return teacher_model

# ================================
# ROUTES
# ================================
@app.route("/health", methods=["GET"])
def check_health():
    return jsonify({"status": "Teacher model server running"})

@app.route("/predict", methods=["POST"])
def predict():
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file uploaded"}), 400

        file = request.files["file"]
        if file.filename == "":
            return jsonify({"error": "Empty filename"}), 400

        # Read and preprocess image
        img_bytes = file.read()
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        img_tensor = transform(img).unsqueeze(0).to(DEVICE)

        # Get model
        model = get_teacher_model()

        # Predict
        with torch.no_grad():
            outputs = model(img_tensor)
            _, predicted = torch.max(outputs, 1)
            class_id = predicted.item()
            class_name = CLASS_NAMES[class_id]

        print(f"✅ Prediction: {class_name} (ID: {class_id})")

        return jsonify({
            "prediction": class_name,
            "class_id": class_id
        })

    except Exception as e:
        print("❌ Prediction failed:", traceback.format_exc())
        return jsonify({"error": str(e)}), 500

# ================================
# RUN
# ================================
if __name__ == "__main__":
    app.run(debug=True, port=5001)
