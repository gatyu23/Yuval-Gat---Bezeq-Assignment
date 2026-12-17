"""
api.py
A minimal REST API that serves the trained review model.

One route:
    POST /predict
        body: {"text": "the review text"}
        returns: {"stars": 1-5, "reply_probability": float, "developer_will_reply": bool}

The model is loaded once at startup (via inference.py) and reused for every request.

Run:
    pip install flask
    python3 api.py
    # server starts at http://127.0.0.1:8000

Test:
    curl -X POST http://127.0.0.1:8000/predict \
         -H "Content-Type: application/json" \
         --data '{"text": "This app keeps crashing, please fix"}'
"""

from flask import Flask, request, jsonify

# Importing inference.py loads the trained model + tokenizer once (module-level).
from inference import predict

app = Flask(__name__)


@app.route("/", methods=["GET"])
def health():
    """Simple health check."""
    return jsonify({"status": "ok", "message": "Review model API is running."})


@app.route("/predict", methods=["POST"])
def predict_route():
    """Return the model's prediction for a single review."""
    data = request.get_json(force=True, silent=True) or {}
    text = data.get("text", "").strip()

    if not text:
        return jsonify({"error": "Missing or empty 'text' field"}), 400

    result = predict(text)        # {"stars", "reply_probability", "developer_will_reply"}
    return jsonify(result)


if __name__ == "__main__":
    # host=0.0.0.0 makes it reachable from other machines; use 127.0.0.1 for local-only
    app.run(host="127.0.0.1", port=8000, debug=False)