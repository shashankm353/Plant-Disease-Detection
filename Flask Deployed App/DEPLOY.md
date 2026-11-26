# Deploy / run this Plant Disease Detection project

## The trained model
The application automatically downloads `plant_disease_model_1_latest.pt` (about 210 MB) from the configured Hugging Face model repository on first startup. The download is cached beside `app.py` on persistent/local storage. Set `MODEL_URL` if you have your own model file URL.

## Run locally (Windows)
1. Install Python 3.10 or 3.11.
2. Open a terminal in this folder.
3. Run `py -m venv .venv` then `.venv\Scripts\activate`.
4. Run `pip install -r requirements.txt`.
5. Run `python app.py`.
6. Visit http://127.0.0.1:5000. The first launch downloads the model.

## Deploy
This app needs a large PyTorch model and significant RAM; small free web-service plans may restart or fail due to memory limits. Use a host that supports Python, outbound downloads, and enough RAM for PyTorch inference.

Build command: `pip install -r requirements.txt`
Start command: `gunicorn --workers 1 --threads 2 --timeout 120 app:app`
Root directory: `Flask Deployed App`

Do not add the 210 MB model weights to a normal GitHub commit. The app downloads them at startup instead.
