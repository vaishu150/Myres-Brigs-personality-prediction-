"""
Myers-Briggs Personality Type Predictor — Flask App
────────────────────────────────────────────────────
Run:
    pip install -r requirements.txt
    python app.py

Optional: place mbti_500.csv in the same folder to train on real data.
Dataset: https://www.kaggle.com/datasets/datasnaek/mbti-type
"""

import logging
import sys
from pathlib import Path

from flask import Flask, jsonify, request
from model import load_model, predict, build_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("MBTIApp")

# ── Resolve paths ──────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent
STATIC_DIR  = BASE_DIR / "static"
INDEX_HTML  = STATIC_DIR / "index.html"
CSV_PATH    = BASE_DIR / "mbti_500.csv"

# ── Flask app ──────────────────────────────────────────────────────────────────
app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")

# ── Load / train model on startup ─────────────────────────────────────────────
model = load_model(str(CSV_PATH) if CSV_PATH.exists() else None)
log.info("Model ready.")


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    """Serve index.html directly from the static/ folder."""
    with open(INDEX_HTML, "r", encoding="utf-8") as f:
        return f.read(), 200, {"Content-Type": "text/html; charset=utf-8"}


@app.route("/predict", methods=["POST"])
def predict_route():
    data = request.get_json(force=True)
    text = data.get("text", "").strip()
    if not text:
        return jsonify({"error": "No text provided."}), 400
    result = predict(model, text)
    if "error" in result:
        return jsonify(result), 422
    return jsonify(result)


@app.route("/retrain", methods=["POST"])
def retrain():
    global model
    try:
        model = build_model(str(CSV_PATH) if CSV_PATH.exists() else None)
        return jsonify({"status": "Model retrained successfully."})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model": "loaded"})


# ── Entry ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    log.info(f"Server     →  http://localhost:{port}")
    log.info(f"Static dir →  {STATIC_DIR}")
    log.info(f"index.html →  {'FOUND' if INDEX_HTML.exists() else 'MISSING !'}")
    app.run(host="0.0.0.0", port=port, debug=True)
