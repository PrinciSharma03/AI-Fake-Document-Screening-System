
import csv
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if __package__ in (None, "") and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_processing.generate_marksheets import (
    draw_marksheet,
    random_values,
    field_value,
    new_field_value,
    EDIT,
    DISPLAY,
    font,
    INK
)

OUT = ROOT / "data" / "raw" / "e3"

N_TRAIN = 60
N_TEST = 40

TRAIN_SEED = 1000
TEST_SEED = 5000


# ============================================================
# 2. SCAN / PHOTO SIMULATION
# Same scan process for genuine and manipulated documents
# ============================================================

def scan_params(rng):
    return {
        "angle": rng.uniform(-0.3, 0.3),
        "blur": rng.uniform(0.4, 1.2),
        "noise": rng.uniform(2.0, 8.0),
        "gain": rng.uniform(0.92, 1.08),
        "bias": rng.uniform(-10, 10),
        "jpeg": int(rng.integers(60, 91)),
    }


def scan(img, params, rng):
    h, w = img.shape[:2]

    matrix = cv2.getRotationMatrix2D(
        (w / 2, h / 2),
        params["angle"],
        1.0
    )

    output = cv2.warpAffine(
        img,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE
    )

    output = cv2.GaussianBlur(
        output,
        (0, 0),
        params["blur"]
    )

    output = (
        output.astype(np.float32) * params["gain"]
        + params["bias"]
    )

    output += rng.normal(
        0,
        params["noise"],
        output.shape
    )

    return np.clip(output, 0, 255).astype(np.uint8)


def save_jpg(path, rgb, quality):
    path.parent.mkdir(parents=True, exist_ok=True)

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    success = cv2.imwrite(
        str(path),
        bgr,
        [cv2.IMWRITE_JPEG_QUALITY, int(quality)]
    )

    if not success:
        raise RuntimeError(f"Could not save image: {path}")


# ============================================================
# 3. EDITING HELPERS
# ============================================================

def box_of(field):
    x, y, size, bold, width = EDIT[field]

    return (
        x - 10,
        y - 28,
        x + width,
        y + 28
    )


def local_background(img, box):
    x0, y0, x1, y1 = box

    pixels = img[y0:y1, x0:x1].reshape(-1, 3).astype(
        np.float32
    )

    brightness = pixels.mean(axis=1)

    paper_pixels = pixels[
        brightness >= np.percentile(brightness, 70)
    ]

    return paper_pixels.mean(axis=0)


def render_text(h, w, bg, text, size, bold, scale=1):
    image = Image.new(
        "RGB",
        (w * scale, h * scale),
        tuple(int(c) for c in bg)
    )

    ImageDraw.Draw(image).text(
        (10 * scale, h * scale // 2),
        text,
        font=font(size * scale, bold),
        fill=INK,
        anchor="lm"
    )

    return np.array(image)


# ============================================================
# 4. FORGERY STYLE 1: RETYPE
# ============================================================

def edit_retype(img, field, text, rng, page_noise):
    output = img.copy()

    box = box_of(field)
    x0, y0, x1, y1 = box

    patch = render_text(
        y1 - y0,
        x1 - x0,
        local_background(output, box),
        text,
        EDIT[field][2],
        EDIT[field][3]
    )

    patch = cv2.GaussianBlur(
        patch.astype(np.float32),
        (0, 0),
        rng.uniform(0.3, 1.0)
    )

    patch += rng.normal(
        0,
        page_noise * rng.uniform(0.2, 0.5),
        patch.shape
    )

    output[y0:y1, x0:x1] = np.clip(
        patch,
        0,
        255
    ).astype(np.uint8)

    return output


# ============================================================
# 5. FORGERY STYLE 2: PASTE
# ============================================================

def edit_paste(img, field, donor, rng):
    output = img.copy()

    x0, y0, x1, y1 = box_of(field)

    dx = int(rng.integers(-2, 3))
    dy = int(rng.integers(-2, 3))

    src = donor[
        y0 + dy:y1 + dy,
        x0 + dx:x1 + dx
    ].astype(np.float32)

    h, w = src.shape[:2]

    if src.shape[:2] != output[y0:y1, x0:x1].shape[:2]:
        raise ValueError("Donor patch dimensions do not match.")

    ramp_y = np.minimum(
        np.arange(h),
        np.arange(h)[::-1]
    ) / 4.0

    ramp_x = np.minimum(
        np.arange(w),
        np.arange(w)[::-1]
    ) / 4.0

    alpha = np.clip(
        np.minimum(
            ramp_y[:, None],
            ramp_x[None, :]
        ),
        0,
        1
    )[..., None]

    original_patch = output[
        y0:y1,
        x0:x1
    ].astype(np.float32)

    output[y0:y1, x0:x1] = (
        alpha * src
        + (1 - alpha) * original_patch
    ).astype(np.uint8)

    return output


# ============================================================
# 6. FORGERY STYLE 3: RESAMPLE
# This style is intentionally excluded from training
# ============================================================

def edit_resample(img, field, text, rng):
    output = img.copy()

    box = box_of(field)
    x0, y0, x1, y1 = box

    big = render_text(
        y1 - y0,
        x1 - x0,
        local_background(output, box),
        text,
        EDIT[field][2],
        EDIT[field][3],
        scale=2
    )

    patch = cv2.resize(
        big,
        (x1 - x0, y1 - y0),
        interpolation=cv2.INTER_AREA
    )

    quality = int(rng.integers(35, 56))

    # Convert RGB to BGR before OpenCV JPEG encoding
    patch_bgr = cv2.cvtColor(
        patch,
        cv2.COLOR_RGB2BGR
    )

    success, encoded = cv2.imencode(
        ".jpg",
        patch_bgr,
        [cv2.IMWRITE_JPEG_QUALITY, quality]
    )

    if not success:
        raise RuntimeError("Failed to encode resampled patch.")

    decoded = cv2.imdecode(
        encoded,
        cv2.IMREAD_COLOR
    )

    if decoded is None:
        raise RuntimeError("Failed to decode resampled patch.")

    patch_rgb = cv2.cvtColor(
        decoded,
        cv2.COLOR_BGR2RGB
    )

    output[y0:y1, x0:x1] = patch_rgb

    return output


# ============================================================
# 7. BUILD TRAINING / TESTING DATASET
# ============================================================

def make_split(split, n, styles, seed_base):

    print(f"\nGenerating {split.upper()} dataset...")

    genuine_dir = OUT / split / "genuine"
    manipulated_dir = OUT / split / "manipulated"

    genuine_dir.mkdir(parents=True, exist_ok=True)
    manipulated_dir.mkdir(parents=True, exist_ok=True)

    originals = []

    # Generate genuine documents first
    for i in range(1, n + 1):

        random.seed(seed_base + i)

        values = random_values()

        rng = np.random.default_rng(seed_base + i)

        params = scan_params(rng)

        page = np.array(draw_marksheet(values))

        scanned = scan(page, params, rng)

        originals.append({
            "values": values,
            "params": params,
            "scanned": scanned
        })

    # Generate genuine and manipulated pairs
    random.seed(seed_base)

    rng = np.random.default_rng(seed_base)

    rows = []

    for i, original in enumerate(originals, start=1):

        group = f"{split[:2].upper()}{i:03d}"

        genuine_name = f"{split}_{i:03d}.jpg"

        fake_name = f"{split}_{i:03d}_edit1.jpg"

        # Save genuine document
        save_jpg(
            genuine_dir / genuine_name,
            original["scanned"],
            original["params"]["jpeg"]
        )

        rows.append([
            genuine_name,
            "marksheet",
            0,
            group,
            split,
            "none"
        ])

        # Select forgery style and field
        style = styles[i % len(styles)]

        field = str(rng.choice(list(EDIT.keys())))

        # Create manipulated document
        if style == "paste":

            forged = None

            for step in range(1, n):

                donor = originals[
                    (i - 1 + step) % n
                ]

                if (
                    field_value(donor["values"], field)
                    != field_value(original["values"], field)
                ):

                    forged = edit_paste(
                        original["scanned"],
                        field,
                        donor["scanned"],
                        rng
                    )

                    break

            if forged is None:
                raise RuntimeError(
                    f"Could not create paste forgery for group {group}"
                )

        else:

            text = DISPLAY[field].format(
                new_field_value(original["values"], field)
            )

            if style == "retype":

                forged = edit_retype(
                    original["scanned"],
                    field,
                    text,
                    rng,
                    original["params"]["noise"]
                )

            elif style == "resample":

                forged = edit_resample(
                    original["scanned"],
                    field,
                    text,
                    rng
                )

            else:

                raise ValueError(
                    f"Unknown forgery style: {style}"
                )

        # Save manipulated document
        save_jpg(
            manipulated_dir / fake_name,
            forged,
            original["params"]["jpeg"]
        )

        rows.append([
            fake_name,
            "marksheet",
            1,
            group,
            split,
            style
        ])

        print(
            f"Generated pair {i}/{n}: "
            f"{group} | {style}"
        )

    # Save labels
    labels_path = OUT / f"labels_{split}.csv"

    with open(labels_path, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "filename",
            "doc_type",
            "label",
            "group_id",
            "split",
            "edit_style"
        ])

        writer.writerows(rows)

    styles_used = sorted({
        row[5]
        for row in rows
        if row[2] == 1
    })

    # Validate generated counts
    assert len(rows) == n * 2

    assert len(list(genuine_dir.glob("*.jpg"))) == n

    assert len(list(manipulated_dir.glob("*.jpg"))) == n

    print(f"\n{split.upper()} GENERATION COMPLETE")
    print(f"Genuine: {n}")
    print(f"Manipulated: {n}")
    print(f"Forgery styles: {styles_used}")
    print(f"Labels saved: {labels_path}")


# ============================================================
# 8. MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    print("=" * 55)
    print("E3 SYNTHETIC MARKSHEET DATASET GENERATOR")
    print("=" * 55)

    OUT.mkdir(parents=True, exist_ok=True)

    make_split(
        "train",
        N_TRAIN,
        ["retype", "paste"],
        TRAIN_SEED
    )

    make_split(
        "test",
        N_TEST,
        ["resample"],
        TEST_SEED
    )

    print("\n" + "=" * 55)
    print("E3 DATASET GENERATION FINISHED")
    print("=" * 55)

    print(f"Output directory: {OUT}")

    print("Total genuine documents:", N_TRAIN + N_TEST)
    print("Total manipulated documents:", N_TRAIN + N_TEST)
    print("Total images:", 2 * (N_TRAIN + N_TEST))
