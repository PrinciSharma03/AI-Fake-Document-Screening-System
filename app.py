import base64
from collections import deque
from datetime import datetime
import os
import tempfile

import cv2
from flask import Flask, redirect, render_template, request, url_for
from werkzeug.utils import secure_filename

from src.prediction.predict import get_model_version, predict_image


MAX_UPLOAD_SIZE = 5 * 1024 * 1024
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_SIZE

# In-memory session log populated strictly by actual completed /predict screenings.
RECENT_SCREENINGS = deque(maxlen=20)


def _build_preview_data_uri(image, max_dim: int = 280):
    """Encode an in-memory thumbnail of the uploaded image as a JPEG data URI."""
    if image is None or getattr(image, "size", 0) == 0:
        return None
    height, width = image.shape[:2]
    if height <= 0 or width <= 0:
        return None
    scale = min(1.0, float(max_dim) / float(max(height, width)))
    if scale < 1.0:
        new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
        thumb = cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)
    else:
        thumb = image
    ok, buffer = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        return None
    encoded = base64.b64encode(buffer.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


@app.context_processor
def inject_model_version():
    """Expose the active model ('stage3' or 'e3_v1') to all templates."""
    try:
        return {"model_version": get_model_version()}
    except RuntimeError:
        return {"model_version": "stage3"}


@app.route("/", methods=["GET"])
def home():
    """Render the EduDoc dashboard and document upload workspace."""
    return render_template("index.html", recent_screenings=list(RECENT_SCREENINGS))


@app.route("/history", methods=["GET"])
def history():
    """Render actual screening records completed in the current session."""
    return render_template("history.html", recent_screenings=list(RECENT_SCREENINGS))


@app.route("/history/clear", methods=["POST"])
def clear_history():
    """Clear the in-memory session screening history."""
    RECENT_SCREENINGS.clear()
    return redirect(url_for("history"))


@app.route("/how-it-works", methods=["GET"])
def how_it_works():
    """Render the How It Works guide for the EduDoc screening workflow."""
    return render_template("how_it_works.html")


@app.route("/about", methods=["GET"])
def about():
    """Render project overview, scope, and responsible-use information."""
    return render_template("about.html")


@app.errorhandler(413)
def request_too_large(_error):
    """Show a clear frontend message when the request exceeds Flask's size limit."""
    return render_template(
        "index.html",
        error="The uploaded file must not exceed 5 MB.",
        recent_screenings=list(RECENT_SCREENINGS),
    ), 413


@app.route("/predict", methods=["POST"])
def predict():
    uploaded_file = request.files.get("file")
    if uploaded_file is None or uploaded_file.filename == "":
        return render_template(
            "index.html",
            error="No file selected.",
            recent_screenings=list(RECENT_SCREENINGS),
        ), 400

    # Sanitize the name before checking its extension or using it for a suffix.
    safe_filename = secure_filename(uploaded_file.filename)
    if not safe_filename or "." not in safe_filename:
        return render_template(
            "index.html",
            error="Unsupported file extension. Use JPG, JPEG, or PNG.",
            recent_screenings=list(RECENT_SCREENINGS),
        ), 400

    extension = safe_filename.rsplit(".", 1)[1].lower()
    if extension not in ALLOWED_EXTENSIONS:
        return render_template(
            "index.html",
            error="Unsupported file extension. Use JPG, JPEG, or PNG.",
            recent_screenings=list(RECENT_SCREENINGS),
        ), 400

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
            return render_template(
                "index.html",
                error="The uploaded file is empty.",
                recent_screenings=list(RECENT_SCREENINGS),
            ), 400

        # Flask enforces the request limit; this also checks the saved file itself.
        if file_size > MAX_UPLOAD_SIZE:
            return render_template(
                "index.html",
                error="The uploaded file must not exceed 5 MB.",
                recent_screenings=list(RECENT_SCREENINGS),
            ), 413

        try:
            image = cv2.imread(temporary_path)
        except cv2.error:
            image = None

        if image is None or image.size == 0:
            return render_template(
                "index.html",
                error="The file is not a valid or readable image.",
                recent_screenings=list(RECENT_SCREENINGS),
            ), 400

        try:
            prediction = predict_image(temporary_path)
        except ValueError as exc:
            app.logger.warning("Screening input rejected for %s: %s", safe_filename, exc)
            message = str(exc)
            if "outside image boundaries" in message:
                user_error = (
                    "The uploaded image layout or aspect ratio is not supported. "
                    "Please upload a full portrait marksheet image."
                )
            else:
                user_error = "The uploaded image could not be processed for screening."
            return render_template(
                "index.html",
                error=user_error,
                recent_screenings=list(RECENT_SCREENINGS),
            ), 400
        except (FileNotFoundError, RuntimeError) as exc:
            app.logger.error("Screening configuration/runtime error: %s", exc)
            return render_template(
                "index.html",
                error="Screening service is temporarily unavailable. Check model and OCR setup.",
                recent_screenings=list(RECENT_SCREENINGS),
            ), 500
        except Exception:
            app.logger.exception("Unexpected error during document screening")
            return render_template(
                "index.html",
                error="An unexpected error occurred while screening the document.",
                recent_screenings=list(RECENT_SCREENINGS),
            ), 500

        quality = prediction.get("quality") or {}
        preview_data_uri = _build_preview_data_uri(image)
        status_value = prediction.get("status", "Inconclusive")
        risk_value = prediction.get("risk_score")
        score_reliable_value = prediction.get("score_reliable")

        RECENT_SCREENINGS.appendleft(
            {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "filename": safe_filename,
                "status": status_value,
                "risk_score": risk_value,
                "score_reliable": score_reliable_value,
                "ocr_confidence": quality.get("ocr_confidence"),
                "blur_score": quality.get("blur_score"),
                "ood_triggered": quality.get("ood_triggered"),
            }
        )

        return render_template(
            "result.html",
            filename=safe_filename,
            preview_data_uri=preview_data_uri,
            screening_result=status_value,
            warnings=prediction.get("reasons") or [],
            risk_score=risk_value,
            score_reliable=score_reliable_value,
            quality=quality,
        )
    finally:
        if temporary_path is not None:
            try:
                os.remove(temporary_path)
            except FileNotFoundError:
                pass


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)