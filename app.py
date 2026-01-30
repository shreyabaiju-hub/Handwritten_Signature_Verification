from flask import Flask, render_template, request
import numpy as np
import joblib
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from PIL import Image, UnidentifiedImageError
import os

app = Flask(__name__)

resnet_model = ResNet50(weights='imagenet', include_top=False, pooling='avg')
svm_model = joblib.load("svm_model.pkl")
pca_model = joblib.load("pca_model.pkl")
scaler = joblib.load("scaler.pkl")

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

def extract_features(img_path):
    """Extract deep features from an image using ResNet50."""
    img = image.load_img(img_path, target_size=(224, 224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)
    features = resnet_model.predict(x)
    return features.flatten()

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return render_template("index.html", prediction="No file selected!")

    file = request.files["file"]

    if file.filename == "":
        return render_template("index.html", prediction="No image uploaded!")

    try:
        
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
        file.save(filepath)

        try:
            img = Image.open(filepath)
            img.verify()
        except UnidentifiedImageError:
            os.remove(filepath)
            return render_template("index.html", prediction="Invalid image file format!")

        features = extract_features(filepath)
        features_scaled = scaler.transform([features])
        features_pca = pca_model.transform(features_scaled)

        probabilities = svm_model.predict_proba(features_pca)[0]
        prediction_class = svm_model.predict(features_pca)[0]
        confidence_percent = np.max(probabilities) * 100

        threshold = 80.0 
        if confidence_percent < threshold:
            label = "Unknown image"
        else:
            label = "Genuine Signature" if prediction_class == 1 else "Forged Signature"

        return render_template(
            "index.html",
            prediction=label,
            confidence=f"{confidence_percent:.2f}",
            image_path=f"/{filepath}"
        )

    except Exception as e:
        return render_template("index.html", prediction=f"Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)
