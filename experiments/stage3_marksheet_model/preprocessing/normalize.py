"""Consistent, layout-agnostic preprocessing and dynamic OCR box extraction."""

from __future__ import annotations

import os
from pathlib import Path
import re
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps
import pytesseract

from src.feature_extraction.feature_extraction import configure_tesseract


_DIGIT_RE = re.compile(r"\d")


def load_normalized_rgb_and_gray(image_path: str | Path, target_width: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    """
    Load an image respecting EXIF orientation and resize aspect-preservingly to `target_width`.
    Returns `(rgb_uint8, gray_uint8)`.
    """
    with Image.open(image_path) as pil_img:
        pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
        orig_w, orig_h = pil_img.size
        if orig_w <= 0 or orig_h <= 0:
            raise ValueError(f"Invalid image dimensions for {image_path}: {orig_w}x{orig_h}")
        new_h = max(1, round(orig_h * target_width / orig_w))
        if orig_w != target_width:
            resample = Image.Resampling.BILINEAR if orig_w > target_width else Image.Resampling.BICUBIC
            pil_img = pil_img.resize((target_width, new_h), resample=resample)
        rgb = np.asarray(pil_img, dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return rgb, gray


def extract_dynamic_text_boxes(
    gray: np.ndarray,
    *,
    min_conf: float = 25.0,
) -> tuple[list[dict[str, Any]], float]:
    """
    Detect word bounding boxes dynamically via Tesseract OCR (`--psm 6`), with a
    lightweight morphological text-blob fallback if OCR returns fewer than 6 tokens.
    Returns `(tokens, mean_ocr_confidence)`.
    """
    configure_tesseract()
    h, w = gray.shape[:2]
    ocr_scale = 0.65
    ocr_gray = cv2.resize(
        gray,
        (max(1, round(w * ocr_scale)), max(1, round(h * ocr_scale))),
        interpolation=cv2.INTER_AREA,
    )
    data = pytesseract.image_to_data(
        Image.fromarray(ocr_gray),
        config="--psm 6",
        output_type=pytesseract.Output.DICT,
    )

    tokens: list[dict[str, Any]] = []
    confs: list[float] = []
    n_items = len(data.get("text", []))
    inv_scale = 1.0 / ocr_scale
    for i in range(n_items):
        txt = str(data["text"][i] or "").strip()
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            conf = -1.0
        if txt and conf >= 0:
            confs.append(conf)
        if not txt or conf < min_conf:
            continue
        bx = round(int(data["left"][i]) * inv_scale)
        by = round(int(data["top"][i]) * inv_scale)
        bw = round(int(data["width"][i]) * inv_scale)
        bh = round(int(data["height"][i]) * inv_scale)
        # Exclude extreme header/footer edges and noisy tiny/huge boxes
        if bw < 12 or bh < 8 or bw > int(w * 0.48) or bh > int(h * 0.10):
            continue
        if by < int(h * 0.08) or (by + bh) > int(h * 0.96):
            continue
        x0 = max(2, bx - 4)
        y0 = max(2, by - 4)
        x1 = min(w - 2, bx + bw + 4)
        y1 = min(h - 2, by + bh + 4)
        if (x1 - x0) < 12 or (y1 - y0) < 10:
            continue
        is_numeric = bool(_DIGIT_RE.search(txt)) or (txt.upper() in {"A+", "A", "B+", "B", "C", "D", "F", "PASS"})
        tokens.append(
            {
                "box": (x0, y0, x1, y1),
                "text": txt,
                "conf": conf,
                "is_numeric": is_numeric,
            }
        )

    mean_conf = float(np.mean(confs)) if confs else 0.0

    # Morphological fallback for blurry/photocopied inputs where OCR returns sparse boxes
    if len(tokens) < 6:
        thr = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 12)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 3))
        dil = cv2.dilate(thr, kernel, iterations=1)
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(dil)
        for lbl in range(1, num_labels):
            bx, by, bw, bh, _area = stats[lbl]
            if 14 <= bw <= int(w * 0.45) and 10 <= bh <= int(h * 0.08):
                if int(h * 0.08) <= by and (by + bh) <= int(h * 0.95):
                    tokens.append(
                        {
                            "box": (max(2, int(bx) - 3), max(2, int(by) - 3), min(w - 2, int(bx + bw) + 3), min(h - 2, int(by + bh) + 3)),
                            "text": "",
                            "conf": 0.0,
                            "is_numeric": False,
                        }
                    )
            if len(tokens) >= 40:
                break

    return tokens, mean_conf
