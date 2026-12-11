
import os
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytesseract
from PIL import Image


def configure_tesseract() -> str:
    """Resolve and configure the Tesseract OCR executable path."""
    env_cmd = (
        os.environ.get("TESSERACT_CMD")
        or os.environ.get("TESSERACT_PATH")
        or ""
    ).strip().strip('"')

    if env_cmd:
        env_path = Path(env_cmd)
        if env_path.is_file():
            pytesseract.pytesseract.tesseract_cmd = str(env_path)
            return str(env_path)

        resolved_env = shutil.which(env_cmd)
        if resolved_env:
            pytesseract.pytesseract.tesseract_cmd = resolved_env
            return resolved_env

        raise RuntimeError(
            f"Configured Tesseract OCR executable was not found: {env_cmd}. "
            "Check TESSERACT_CMD / TESSERACT_PATH or install Tesseract OCR."
        )

    on_path = shutil.which("tesseract")
    if on_path:
        pytesseract.pytesseract.tesseract_cmd = on_path
        return on_path

    if os.name == "nt":
        windows_defaults = (
            Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
            Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
            Path.home() / "AppData" / "Local" / "Programs" / "Tesseract-OCR" / "tesseract.exe",
        )
        for candidate in windows_defaults:
            if candidate.is_file():
                pytesseract.pytesseract.tesseract_cmd = str(candidate)
                return str(candidate)

    raise RuntimeError(
        "Tesseract OCR executable could not be located. "
        "Install Tesseract OCR and add it to PATH, or set the TESSERACT_CMD environment variable."
    )


def extract_features(image_path: str) -> dict:
    # Read the image
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    # Resize image to fixed width of 1000 pixels
    height, width = image.shape[:2]
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions: {image_path}")

    new_height = round(height * 1000 / width)
    if new_height <= 0:
        raise ValueError(f"Invalid resized image height for: {image_path}")

    resized = cv2.resize(image, (1000, new_height))

    # Convert image to grayscale
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    # 1. Blur score: variance of Laplacian
    blur_score = float(
        cv2.Laplacian(gray, cv2.CV_64F).var()
    )

    # 2. Noise level: standard deviation of image minus blurred image
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    noise_level = float(
        np.std(
            gray.astype(np.float64) -
            blurred.astype(np.float64)
        )
    )

    # 3. Edge density using Canny edge detection
    edges = cv2.Canny(gray, 100, 200)

    edge_density = float(
        np.count_nonzero(edges) / edges.size
    )

    # 4. Contrast: standard deviation of grayscale pixels
    contrast = float(gray.std())

    # 5. OCR confidence
    configure_tesseract()
    resized_pil = Image.fromarray(gray)

    try:
        ocr_data = pytesseract.image_to_data(
            resized_pil,
            output_type=pytesseract.Output.DICT
        )
    except (pytesseract.TesseractNotFoundError, pytesseract.TesseractError, OSError) as exc:
        raise RuntimeError(
            f"OCR analysis failed because Tesseract OCR could not run: {exc}"
        ) from exc

    valid_confidences = []

    for text, confidence in zip(
        ocr_data["text"],
        ocr_data["conf"]
    ):
        try:
            score = float(confidence)

            if text.strip() and score >= 0:
                valid_confidences.append(score)

        except (ValueError, TypeError):
            continue

    if valid_confidences:
        ocr_confidence = float(
            sum(valid_confidences) / len(valid_confidences)
        )
    else:
        ocr_confidence = 0.0

    # Return exactly five features in the required order
    features = {
        "blur_score": float(round(blur_score, 4)),
        "noise_level": float(round(noise_level, 4)),
        "edge_density": float(round(edge_density, 4)),
        "contrast": float(round(contrast, 4)),
        "ocr_confidence": float(round(ocr_confidence, 4))
    }

    return features


# Test the function
if __name__ == "__main__":
    sample_path = "ocr/sample.jpg"

    result = extract_features(sample_path)

    print("Extracted Features:")

    for name, value in result.items():
        print(f"{name}: {value}")
