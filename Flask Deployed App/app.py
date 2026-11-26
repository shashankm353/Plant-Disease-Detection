import os
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from flask import Flask, render_template, request
from PIL import Image, UnidentifiedImageError
from werkzeug.utils import secure_filename
import torchvision.transforms.functional as TF
import CNN

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "static" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = BASE_DIR / "plant_disease_model_1_latest.pt"
MODEL_URL = os.environ.get(
    "MODEL_URL",
    "https://huggingface.co/gopalkumr/Plant-disease-detection/resolve/main/plant_disease_model_1_latest.pt",
)
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "8"))
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

# Load CSV data relative to this file, not the shell's current directory.
disease_info = pd.read_csv(BASE_DIR / "disease_info.csv", encoding="cp1252")
supplement_info = pd.read_csv(BASE_DIR / "supplement_info.csv", encoding="cp1252")

def ensure_model_file():
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 10_000_000:
        return
    print("Downloading trained model weights (about 210 MB)...")
    temporary_path = MODEL_PATH.with_suffix(".download")
    try:
        urllib.request.urlretrieve(MODEL_URL, temporary_path)
        if temporary_path.stat().st_size < 10_000_000:
            raise RuntimeError("Downloaded model file appears incomplete.")
        temporary_path.replace(MODEL_PATH)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

ensure_model_file()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CNN.CNN(39)
state_dict = torch.load(MODEL_PATH, map_location=device, weights_only=True)
model.load_state_dict(state_dict)
model.to(device)
model.eval()


def prediction(image_path):
    with Image.open(image_path) as image:
        image = image.convert("RGB").resize((224, 224))
        input_tensor = TF.to_tensor(image).unsqueeze(0).to(device)
    with torch.inference_mode():
        output = model(input_tensor)
    return int(torch.argmax(output, dim=1).item())


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route("/")
def home_page():
    return render_template("home.html")

@app.route("/contact")
def contact():
    return render_template("contact-us.html")

@app.route("/index")
def ai_engine_page():
    return render_template("index.html")

@app.route("/submit", methods=["GET", "POST"])
def submit():
    if request.method == "GET":
        return render_template("index.html")
    image = request.files.get("image")
    if not image or not image.filename:
        return render_template("index.html", error="Please choose an image first.")
    if not allowed_file(image.filename):
        return render_template("index.html", error="Upload a JPG, PNG, or WEBP image.")
    filename = secure_filename(image.filename)
    # Avoid overwriting files when different users upload the same name.
    stem, ext = os.path.splitext(filename)
    filename = f"{stem}_{os.urandom(5).hex()}{ext.lower()}"
    file_path = UPLOAD_DIR / filename
    image.save(file_path)
    try:
        pred = prediction(file_path)
    except (UnidentifiedImageError, OSError, ValueError):
        file_path.unlink(missing_ok=True)
        return render_template("index.html", error="That file is not a valid image. Please try another.")
    title = disease_info["disease_name"][pred]
    description = disease_info["description"][pred]
    prevent = disease_info["Possible Steps"][pred]
    image_url = disease_info["image_url"][pred]
    supplement_name = supplement_info["supplement name"][pred]
    supplement_image_url = supplement_info["supplement image"][pred]
    supplement_buy_link = supplement_info["buy link"][pred]
    return render_template("submit.html", title=title, desc=description, prevent=prevent,
                           image_url=image_url, pred=pred, sname=supplement_name,
                           simage=supplement_image_url, buy_link=supplement_buy_link)

@app.route("/market", methods=["GET", "POST"])
def market():
    return render_template("market.html", supplement_image=list(supplement_info["supplement image"]),
                           supplement_name=list(supplement_info["supplement name"]),
                           disease=list(disease_info["disease_name"]), buy=list(supplement_info["buy link"]))

@app.errorhandler(413)
def too_large(_error):
    return "Image too large. Please upload an image under 8 MB.", 413

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), debug=False)
