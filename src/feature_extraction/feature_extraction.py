
import cv2
import numpy as np
import pytesseract
from PIL import Image

# Set the Tesseract OCR installation path
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


def extract_features(image_path: str) -> dict:
    # Read the image
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    # Resize image to fixed width of 1000 pixels
    height, width = image.shape[:2]
    new_height = round(height * 1000 / width)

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
    resized_pil = Image.fromarray(gray)

    ocr_data = pytesseract.image_to_data(
        resized_pil,
        output_type=pytesseract.Output.DICT
    )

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
