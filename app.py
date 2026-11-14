import os
import tempfile

import cv2
from flask import Flask, jsonify, request
from werkzeug.utils import secure_filename


MAX_UPLOAD_SIZE = 5 * 1024 * 1024
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_SIZE


@app.route("/", methods=["GET"])
def home():
    """Provide a simple status message until the frontend is integrated."""
    return jsonify(
        {
            "message": "AI-Based Fake Document Screening API is running.",
            "upload_endpoint": "POST /predict",
        }
    )


@app.errorhandler(413)
def request_too_large(_error):
    """Return a clear response when the request exceeds Flask's size limit."""
    return jsonify({"error": "The uploaded file must not exceed 5 MB."}), 413


@app.route("/predict", methods=["POST"])
def predict():
    # The frontend should send the image as a multipart field named "file".
    uploaded_file = request.files.get("file")
    if uploaded_file is None or uploaded_file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    # Sanitize the name before checking its extension or using it for a suffix.
    safe_filename = secure_filename(uploaded_file.filename)
    if not safe_filename or "." not in safe_filename:
        return jsonify({"error": "Unsupported file extension. Use JPG, JPEG, or PNG."}), 400

    extension = safe_filename.rsplit(".", 1)[1].lower()
    if extension not in ALLOWED_EXTENSIONS:
        return jsonify({"error": "Unsupported file extension. Use JPG, JPEG, or PNG."}), 400

    temporary_path = None
    try:
        # OpenCV reads the image from disk, so use a temporary file and remove it below.
        with tempfile.NamedTemporaryFile(
            suffix="." + extension, delete=False
        ) as temporary_file:
            temporary_path = temporary_file.name

        uploaded_file.save(temporary_path)

        file_size = os.path.getsize(temporary_path)
        if file_size == 0:
            return jsonify({"error": "The uploaded file is empty."}), 400

        # Flask enforces the request limit; this also checks the saved file itself.
        if file_size > MAX_UPLOAD_SIZE:
            return jsonify({"error": "The uploaded file must not exceed 5 MB."}), 413

        try:
            image = cv2.imread(temporary_path)
        except cv2.error:
            image = None

        if image is None:
            return jsonify({"error": "The file is not a valid or readable image."}), 400

        # This endpoint validates uploads only; it does not make an ML prediction.
        return jsonify(
            {
                "message": (
                    "Image uploaded and validated successfully. "
                    "Prediction is not implemented yet."
                ),
            }
        ), 200
    finally:
        if temporary_path is not None:
            try:
                os.remove(temporary_path)
            except FileNotFoundError:
                pass


if __name__ == "__main__":
    app.run()