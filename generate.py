
import os
from io import BytesIO
from flask import Flask, request, jsonify, send_file
from huggingface_hub import InferenceClient

app = Flask(__name__)

@app.after_request
def add_cors(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response

@app.route("/")
def home():
    return "SHERU AI STUDIO Backend is running!"

@app.route("/health")
def health():
    return jsonify({"status": "ok"})

@app.route("/generate", methods=["POST", "OPTIONS"])
def generate():
    if request.method == "OPTIONS":
        return "", 204

    token = os.environ.get("HF_TOKEN")
    if not token:
        return jsonify({"error": "HF_TOKEN is missing in Render environment variables"}), 500

    data = request.get_json(silent=True) or {}
    prompt = data.get("prompt", "").strip()

    if not prompt:
        return jsonify({"error": "Please enter a prompt"}), 400

    try:
        client = InferenceClient(
            provider="auto",
            api_key=token,
            timeout=600
        )

        video = client.text_to_video(
            prompt,
            model="Wan-AI/Wan2.2-TI2V-5B"
        )

        return send_file(
            BytesIO(video),
            mimetype="video/mp4",
            as_attachment=True,
            download_name="sheru-video.mp4"
        )

    except Exception as error:
        return jsonify({"error": str(error)}), 500
