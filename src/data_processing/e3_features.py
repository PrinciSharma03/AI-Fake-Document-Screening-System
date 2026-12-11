
import sys
import cv2
import numpy as np
import pandas as pd
from pathlib import Path


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, "") and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

E3_RAW = ROOT / "data" / "raw" / "e3"
E3_OUT = ROOT / "data" / "processed" / "e3"

from src.feature_extraction.feature_extraction import extract_features


# --------------------------------------------------
# 2. BASELINE FEATURES
# --------------------------------------------------

BASE_FEATURES = [
    "blur_score",
    "noise_level",
    "edge_density",
    "contrast",
    "ocr_confidence",
]


# --------------------------------------------------
# 3. REGION COORDINATES
# --------------------------------------------------

# Coordinates are based on a 1000-pixel-wide image.

ROW_Y = [490, 550, 610, 670, 730]

REGIONS = {
    "name": (70, 226, 680, 274),
    "roll_no": (70, 276, 680, 324),
}

for i, y in enumerate(ROW_Y):
    REGIONS[f"marks_{i + 1}"] = (
        690,
        y - 26,
        810,
        y + 26
    )

REGIONS["total"] = (690, 784, 810, 836)

REGIONS["percentage"] = (70, 856, 500, 904)

REGIONS["result"] = (70, 906, 500, 954)


# --------------------------------------------------
# 4. IMAGE LOADING
# --------------------------------------------------

def load_gray(image_path):
    """
    Read an image, resize it to 1000 pixels wide,
    and convert it to grayscale.
    """

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(
            f"Cannot read image: {image_path}"
        )

    height, width = image.shape[:2]

    if width <= 0 or height <= 0:
        raise ValueError(
            f"Invalid image dimensions: {image_path}"
        )

    new_height = round(height * 1000 / width)

    if new_height <= 0:
        raise ValueError(
            f"Invalid resized image height: {image_path}"
        )

    image = cv2.resize(
        image,
        (1000, new_height)
    )

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    return gray


# --------------------------------------------------
# 5. VISUAL STATISTICS
# --------------------------------------------------

def calculate_stats(pixels, mask=None):
    """
    Calculate background intensity, ink intensity,
    noise and edge density.

    If a mask is provided, statistics are calculated
    only from the selected pixels.

    Important:
    Blur and edge calculations happen on the original
    spatial image before applying the mask.
    """

    pixels = np.asarray(
        pixels,
        dtype=np.uint8
    )

    if pixels.ndim != 2:
        raise ValueError(
            "Expected a 2D grayscale image."
        )

    if mask is None:
        mask = np.ones(
            pixels.shape,
            dtype=bool
        )
    else:
        mask = np.asarray(
            mask,
            dtype=bool
        )

        if mask.shape != pixels.shape:
            raise ValueError(
                "Mask dimensions must match image dimensions."
            )
 
    if not mask.any():
        raise ValueError(
            "No pixels selected for statistics."
        )

    # Gaussian blur on the original spatial image
    blurred = cv2.GaussianBlur(
        pixels,
        (5, 5),
        0
    )

    residual = (
        pixels.astype(np.float32)
        - blurred.astype(np.float32)
    )

    # Edge detection on original spatial image
    edges = cv2.Canny(
        pixels,
        100,
        200
    )

    # Apply mask only after spatial calculations
    selected = pixels[mask]

    selected_residual = residual[mask]

    selected_edges = edges[mask]

    return {
        "bg": float(
            np.median(selected)
        ),

        "ink": float(
            np.percentile(selected, 5)
        ),

        "noise": float(
            selected_residual.std()
        ),

        "edge": float(
            (selected_edges > 0).mean()
        ),
    }


# --------------------------------------------------
# 6. REGIONAL AND RELATIVE FEATURES
# --------------------------------------------------

def region_features(gray, box, region_name):
    """
    Extract four regional features and four relative
    features by comparing the region with nearby
    surrounding background pixels.
    """

    x0, y0, x1, y1 = box

    height, width = gray.shape

    # Check region boundaries
    if (
        x0 < 0
        or y0 < 0
        or x1 > width
        or y1 > height
    ):
        raise ValueError(
            f"Region {region_name} is outside image boundaries. "
            f"Image size: {width}x{height}, box: {box}"
        )

    # Extract target region
    patch = gray[y0:y1, x0:x1]

    if patch.size == 0:
        raise ValueError(
            f"Empty region: {region_name}"
        )

    region_stats = calculate_stats(patch)

    # --------------------------------------------------
    # Extract surrounding background band
    # --------------------------------------------------

    pad = 12

    ex0 = max(0, x0 - pad)
    ey0 = max(0, y0 - pad)

    ex1 = min(width, x1 + pad)
    ey1 = min(height, y1 + pad)

    surrounding = gray[
        ey0:ey1,
        ex0:ex1
    ]

    # Create mask:
    # True = surrounding background
    # False = original target region

    mask = np.ones(
        surrounding.shape,
        dtype=bool
    )

    mask[
        y0 - ey0:y1 - ey0,
        x0 - ex0:x1 - ex0
    ] = False

    if not mask.any():
        raise ValueError(
            f"No surrounding pixels for {region_name}"
        )

    # IMPORTANT FIX:
    # Calculate statistics on the original spatial
    # image using the mask. Do not flatten the pixels.

    background_stats = calculate_stats(
        surrounding,
        mask
    )

    # --------------------------------------------------
    # Return eight features
    # --------------------------------------------------

    return {

        # Regional features

        f"{region_name}_bg":
            region_stats["bg"],

        f"{region_name}_ink":
            region_stats["ink"],

        f"{region_name}_noise":
            region_stats["noise"],

        f"{region_name}_edge":
            region_stats["edge"],


        # Relative features

        f"{region_name}_bg_delta":
            region_stats["bg"] - background_stats["bg"],

        f"{region_name}_ink_contrast":
            background_stats["bg"] - region_stats["ink"],

        f"{region_name}_noise_delta":
            region_stats["noise"] - background_stats["noise"],

        f"{region_name}_edge_delta":
            region_stats["edge"] - background_stats["edge"],
    }


# --------------------------------------------------
# 7. PROCESS TRAIN OR TEST DATA
# --------------------------------------------------

def process_split(split):
    """
    Extract features for either the training or test split.
    """

    labels_path = (
        E3_RAW / f"labels_{split}.csv"
    )

    if not labels_path.exists():
        raise FileNotFoundError(
            f"Missing labels file: {labels_path}"
        )

    labels = pd.read_csv(labels_path)

    required = {
        "filename",
        "label",
        "group_id"
    }

    missing = required - set(labels.columns)

    if missing:
        raise ValueError(
            f"Missing columns in {labels_path.name}: {missing}"
        )

    rows = []

    for index, record in labels.iterrows():

        label = int(record["label"])

        if label not in (0, 1):
            raise ValueError(
                f"Unexpected label {label} "
                f"in {labels_path.name}"
            )

        # Determine image folder
        folder = (
            "genuine"
            if label == 0
            else "manipulated"
        )

        image_path = (
            E3_RAW
            / split
            / folder
            / str(record["filename"])
        )

        if not image_path.exists():
            raise FileNotFoundError(
                f"Missing image: {image_path}"
            )

        # --------------------------------------------------
        # Extract five baseline features
        # --------------------------------------------------

        baseline = extract_features(
            str(image_path)
        )

        if set(baseline.keys()) != set(BASE_FEATURES):
            raise ValueError(
                "Unexpected baseline feature names. "
                f"Expected: {BASE_FEATURES}; "
                f"Got: {list(baseline.keys())}"
            )

        # --------------------------------------------------
        # Extract regional and relative features
        # --------------------------------------------------

        gray = load_gray(image_path)

        regional = {}

        for region_name, box in REGIONS.items():

            regional.update(
                region_features(
                    gray,
                    box,
                    region_name
                )
            )

        # --------------------------------------------------
        # Combine all features and metadata
        # --------------------------------------------------

        row = {
            **record.to_dict(),
            **baseline,
            **regional,
        }

        rows.append(row)

        if (index + 1) % 20 == 0:
            print(
                f"{split}: "
                f"{index + 1}/{len(labels)} images processed"
            )

    result = pd.DataFrame(rows)

    # Create output directory
    E3_OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        E3_OUT / f"features_{split}.csv"
    )

    result.to_csv(
        output_path,
        index=False
    )

    print(f"\nSaved: {output_path}")

    print(
        f"Images processed: {len(result)}"
    )

    print(
        f"Feature columns: "
        f"{len(BASE_FEATURES) + len(REGIONS) * 8}"
    )

    return result


# --------------------------------------------------
# 8. MAIN
# --------------------------------------------------

def main():

    print(
        "Starting E3 feature extraction...\n"
    )

    train = process_split("train")

    test = process_split("test")

    print(
        "\nE3 feature extraction completed."
    )

    print(
        f"Training rows: {len(train)}"
    )

    print(
        f"Testing rows: {len(test)}"
    )

    print(
        f"Training columns: {len(train.columns)}"
    )

    print(
        f"Testing columns: {len(test.columns)}"
    )


if __name__ == "__main__":
    main()
