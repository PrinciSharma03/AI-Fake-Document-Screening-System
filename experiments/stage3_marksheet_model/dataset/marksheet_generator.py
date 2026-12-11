"""Multi-board and multi-university synthetic marksheet generator (marksheets only).

Generates realistic synthetic academic marksheets across Class 10 Board, Class 12 Board,
University Semester, and College Result templates with realistic capture/scan variation
and 6 controlled tampering mechanisms. Zero real student PII is used.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from experiments.stage3_marksheet_model.config import MarksheetTemplateSpec


FONTS_DIR = Path(r"C:\Windows\Fonts")

FIRST_NAMES = (
    "Aarav", "Meera", "Kabir", "Simran", "Rohan", "Ananya", "Arjun", "Isha", "Vikram", "Tanvi",
    "Siddharth", "Neha", "Aditya", "Priya", "Karan", "Divya", "Nikhil", "Pooja", "Rahul", "Sneha",
    "Harsh", "Kavya", "Pranav", "Riya", "Varun", "Nandini", "Deepak", "Shreya", "Gaurav", "Aditi",
)
LAST_NAMES = (
    "Sharma", "Verma", "Gill", "Mehta", "Kapoor", "Singh", "Nair", "Reddy", "Bose", "Joshi",
    "Patel", "Iyer", "Kulkarni", "Chatterjee", "Deshmukh", "Banerjee", "Saxena", "Gupta", "Menon", "Rao",
)

SUBJECT_POOLS = {
    "class10_board": (
        ("184", "English Language & Lit."),
        ("002", "Hindi Course - A"),
        ("041", "Mathematics Standard"),
        ("086", "Science"),
        ("087", "Social Science"),
        ("402", "Information Technology"),
    ),
    "class12_board": (
        ("301", "English Core"),
        ("041", "Mathematics"),
        ("042", "Physics"),
        ("043", "Chemistry"),
        ("083", "Computer Science"),
        ("048", "Physical Education"),
    ),
    "university_semester": (
        ("CS301", "Data Structures & Alg."),
        ("CS302", "Database Mgmt. Systems"),
        ("CS303", "Operating Systems"),
        ("MA301", "Discrete Mathematics"),
        ("EC304", "Computer Organization"),
        ("CS305", "Software Engineering"),
    ),
    "college_result": (
        ("UG101", "Applied Mathematics"),
        ("UG102", "Digital Electronics"),
        ("UG103", "Object Oriented Prog."),
        ("UG104", "Computer Networks"),
        ("UG105", "Communication Skills"),
        ("UG106", "Web Technologies"),
    ),
}


def load_font(font_file: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    cand = FONTS_DIR / font_file
    if cand.is_file():
        return ImageFont.truetype(str(cand), size)
    for fallback in ("arial.ttf", "times.ttf", "calibri.ttf"):
        fc = FONTS_DIR / fallback
        if fc.is_file():
            return ImageFont.truetype(str(fc), size)
    return ImageFont.load_default(size)


def _grade_from_marks(marks: int) -> str:
    if marks >= 90:
        return "A+"
    if marks >= 80:
        return "A"
    if marks >= 70:
        return "B+"
    if marks >= 60:
        return "B"
    if marks >= 50:
        return "C"
    if marks >= 40:
        return "D"
    return "F"


def generate_student_record(spec: MarksheetTemplateSpec, rng: np.random.Generator) -> dict[str, Any]:
    pool = list(SUBJECT_POOLS[spec.document_type])
    idx_perm = rng.permutation(len(pool))[:5]
    subjects = [pool[int(i)] for i in idx_perm]
    marks = [int(x) for x in rng.integers(42, 97, size=5)]
    if spec.document_type in {"class12_board", "college_result"}:
        theory = [int(round(m * 0.7)) for m in marks]
        practical = [int(m - t) for m, t in zip(marks, theory)]
    else:
        theory = list(marks)
        practical = [0] * 5

    roll = f"{int(rng.integers(21, 26))}{spec.template_id[-3:].upper()}{int(rng.integers(10000, 99999))}"
    name = f"{FIRST_NAMES[int(rng.integers(0, len(FIRST_NAMES)))]} {LAST_NAMES[int(rng.integers(0, len(LAST_NAMES)))]}"
    father_name = f"{FIRST_NAMES[int(rng.integers(0, len(FIRST_NAMES)))]} {name.split()[-1]}"
    return {
        "name": name,
        "father_name": father_name,
        "roll_no": roll,
        "semester_or_year": f"Sem {int(rng.integers(1, 9))}" if spec.document_type in {"university_semester", "college_result"} else f"Year {int(rng.integers(2022, 2027))}",
        "subjects": subjects,
        "marks": marks,
        "theory": theory,
        "practical": practical,
        "total": int(sum(marks)),
        "percentage": round(sum(marks) / 5.0, 1),
        "sgpa": round(min(9.9, max(4.5, sum(marks) / 50.0)), 2),
        "result": "PASS" if min(marks) >= 35 else "COMPARTMENT",
    }


def render_clean_marksheet(
    spec: MarksheetTemplateSpec,
    record: dict[str, Any],
    rng: np.random.Generator,
) -> tuple[Image.Image, dict[str, dict[str, Any]]]:
    """
    Render a clean synthetic marksheet image and return editable field boxes
    plus exact typography metadata for controlled tampering simulation.
    """
    w, h = spec.size
    paper = tuple(int(np.clip(c + rng.integers(-4, 5), 225, 255)) for c in spec.paper_rgb)
    ink = (int(rng.integers(16, 36)), int(rng.integers(16, 36)), int(rng.integers(18, 40)))

    img = Image.new("RGB", (w, h), paper)
    # Subtle paper background texture so background is realistic rather than flat constant
    arr = np.array(img, dtype=np.int16)
    texture = rng.normal(0, 1.3, size=(h, w, 1)).astype(np.int16)
    arr = np.clip(arr + texture, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    draw = ImageDraw.Draw(img)

    # Outer document border (varies by layout style)
    margin = 22 if spec.style_variant in {"bordered_ledger", "classic_board"} else 12
    border_w = 4 if spec.style_variant == "bordered_ledger" else 3
    draw.rectangle([margin, margin, w - margin, h - margin], outline=spec.header_rgb, width=border_w)
    if spec.style_variant == "bordered_ledger":
        draw.rectangle([margin + 6, margin + 6, w - margin - 6, h - margin - 6], outline=spec.accent_rgb, width=2)

    # Top header banner
    banner_h = int(h * 0.105)
    if spec.style_variant == "compact_college":
        draw.rectangle([margin + 4, margin + 4, w - margin - 4, margin + banner_h], fill=spec.accent_rgb, outline=spec.header_rgb, width=2)
        title_fill = spec.header_rgb
    else:
        draw.rectangle([margin, margin, w - margin, margin + banner_h], fill=spec.header_rgb)
        title_fill = (255, 255, 255)

    f_hdr = load_font(spec.header_font, max(24, int(w * 0.030)))
    f_sub = load_font(spec.body_font, max(18, int(w * 0.020)))
    f_lbl = load_font(spec.body_font, max(19, int(w * 0.021)))
    f_val = load_font(spec.body_font, max(20, int(w * 0.022)))
    f_bold = load_font(spec.header_font, max(20, int(w * 0.022)))

    draw.text((w // 2, margin + int(banner_h * 0.45)), spec.board_name, font=f_hdr, fill=title_fill, anchor="mm")
    sub_y = margin + banner_h + int(h * 0.032)
    draw.text((w // 2, sub_y), spec.subtitle, font=f_sub, fill=spec.header_rgb, anchor="mm")

    # Student info block
    info_y0 = sub_y + int(h * 0.045)
    left_x = int(w * 0.075)
    right_col_x = int(w * 0.57)
    row_step = int(h * 0.036)

    name_box_w = int(w * 0.38)
    roll_box_w = int(w * 0.25)
    box_h = int(h * 0.031)

    draw.text((left_x, info_y0), "Candidate Name:", font=f_lbl, fill=ink, anchor="lm")
    name_val_x = left_x + int(w * 0.165)
    draw.text((name_val_x, info_y0), record["name"], font=f_bold, fill=ink, anchor="lm")

    draw.text((right_col_x, info_y0), "Roll No:", font=f_lbl, fill=ink, anchor="lm")
    roll_val_x = right_col_x + int(w * 0.105)
    draw.text((roll_val_x, info_y0), record["roll_no"], font=f_bold, fill=ink, anchor="lm")

    info_y1 = info_y0 + row_step
    draw.text((left_x, info_y1), f"Guardian: {record['father_name']}", font=f_lbl, fill=ink, anchor="lm")
    draw.text((right_col_x, info_y1), f"Session: {record['semester_or_year']}", font=f_lbl, fill=ink, anchor="lm")

    editable_fields: dict[str, dict[str, Any]] = {
        "name": {
            "box": (name_val_x - 6, info_y0 - box_h // 2, min(w - margin - 8, name_val_x + name_box_w), info_y0 + box_h // 2),
            "text": record["name"],
            "font_size": max(20, int(w * 0.022)),
            "font_file": spec.header_font,
            "alt_font": spec.alt_font,
            "ink": ink,
            "kind": "text",
        },
        "roll_no": {
            "box": (roll_val_x - 6, info_y0 - box_h // 2, min(w - margin - 8, roll_val_x + roll_box_w), info_y0 + box_h // 2),
            "text": record["roll_no"],
            "font_size": max(20, int(w * 0.022)),
            "font_file": spec.header_font,
            "alt_font": spec.alt_font,
            "ink": ink,
            "kind": "roll",
        },
    }

    # Marks table
    tbl_x0 = int(w * 0.065)
    tbl_x1 = w - int(w * 0.065)
    tbl_y0 = info_y1 + int(h * 0.048)
    tbl_hdr_h = int(h * 0.042)
    draw.rectangle([tbl_x0, tbl_y0, tbl_x1, tbl_y0 + tbl_hdr_h], fill=spec.accent_rgb, outline=spec.header_rgb, width=2)

    if spec.style_variant == "theory_practical":
        cols = [
            ("Code", tbl_x0 + 14),
            ("Subject", tbl_x0 + int((tbl_x1 - tbl_x0) * 0.13)),
            ("Th(70)", tbl_x0 + int((tbl_x1 - tbl_x0) * 0.56)),
            ("Pr(30)", tbl_x0 + int((tbl_x1 - tbl_x0) * 0.68)),
            ("Total", tbl_x0 + int((tbl_x1 - tbl_x0) * 0.80)),
            ("Grade", tbl_x0 + int((tbl_x1 - tbl_x0) * 0.91)),
        ]
    elif spec.style_variant == "university_credits":
        cols = [
            ("Course", tbl_x0 + 14),
            ("Course Title", tbl_x0 + int((tbl_x1 - tbl_x0) * 0.15)),
            ("Cr", tbl_x0 + int((tbl_x1 - tbl_x0) * 0.58)),
            ("Max", tbl_x0 + int((tbl_x1 - tbl_x0) * 0.68)),
            ("Marks", tbl_x0 + int((tbl_x1 - tbl_x0) * 0.79)),
            ("Grade", tbl_x0 + int((tbl_x1 - tbl_x0) * 0.90)),
        ]
    else:
        cols = [
            ("Sub Code", tbl_x0 + 14),
            ("Subject Name", tbl_x0 + int((tbl_x1 - tbl_x0) * 0.16)),
            ("Max", tbl_x0 + int((tbl_x1 - tbl_x0) * 0.60)),
            ("Marks", tbl_x0 + int((tbl_x1 - tbl_x0) * 0.73)),
            ("Grade", tbl_x0 + int((tbl_x1 - tbl_x0) * 0.87)),
        ]

    hdr_mid_y = tbl_y0 + tbl_hdr_h // 2
    for label, cx in cols:
        draw.text((cx, hdr_mid_y), label, font=f_bold, fill=ink, anchor="lm")

    row_h = int(h * 0.056)
    marks_x = cols[-2][1]
    grade_x = cols[-1][1]
    field_w = int((tbl_x1 - tbl_x0) * 0.095)

    for i in range(5):
        ry = tbl_y0 + tbl_hdr_h + int((i + 0.5) * row_h)
        code, subj_name = record["subjects"][i]
        m = record["marks"][i]
        g = _grade_from_marks(m)

        draw.text((cols[0][1], ry), code, font=f_val, fill=ink, anchor="lm")
        draw.text((cols[1][1], ry), subj_name, font=f_val, fill=ink, anchor="lm")
        if spec.style_variant == "theory_practical":
            draw.text((cols[2][1], ry), str(record["theory"][i]), font=f_val, fill=ink, anchor="lm")
            draw.text((cols[3][1], ry), str(record["practical"][i]), font=f_val, fill=ink, anchor="lm")
        elif spec.style_variant == "university_credits":
            draw.text((cols[2][1], ry), "4", font=f_val, fill=ink, anchor="lm")
            draw.text((cols[3][1], ry), "100", font=f_val, fill=ink, anchor="lm")
        else:
            draw.text((cols[2][1], ry), "100", font=f_val, fill=ink, anchor="lm")

        draw.text((marks_x, ry), str(m), font=f_val, fill=ink, anchor="lm")
        draw.text((grade_x, ry), g, font=f_val, fill=ink, anchor="lm")

        row_bottom = tbl_y0 + tbl_hdr_h + (i + 1) * row_h
        draw.line([tbl_x0, row_bottom, tbl_x1, row_bottom], fill=(175, 180, 188), width=1)

        editable_fields[f"marks_{i + 1}"] = {
            "box": (marks_x - 6, ry - box_h // 2, marks_x + field_w, ry + box_h // 2),
            "text": str(m),
            "font_size": max(20, int(w * 0.022)),
            "font_file": spec.body_font,
            "alt_font": spec.alt_font,
            "ink": ink,
            "kind": "marks",
        }
        editable_fields[f"grade_{i + 1}"] = {
            "box": (grade_x - 6, ry - box_h // 2, min(tbl_x1 - 4, grade_x + int(field_w * 0.8)), ry + box_h // 2),
            "text": g,
            "font_size": max(20, int(w * 0.022)),
            "font_file": spec.body_font,
            "alt_font": spec.alt_font,
            "ink": ink,
            "kind": "grade",
        }

    tbl_bottom = tbl_y0 + tbl_hdr_h + 5 * row_h
    draw.rectangle([tbl_x0, tbl_y0, tbl_x1, tbl_bottom], outline=spec.header_rgb, width=2)

    # Summary block (Total / Percentage / SGPA / Result)
    sum_y = tbl_bottom + int(h * 0.055)
    draw.text((tbl_x0 + 14, sum_y), "Grand Total (Max 500):", font=f_bold, fill=ink, anchor="lm")
    total_x = marks_x
    draw.text((total_x, sum_y), str(record["total"]), font=f_bold, fill=ink, anchor="lm")
    editable_fields["total"] = {
        "box": (total_x - 8, sum_y - box_h // 2, total_x + int(field_w * 1.2), sum_y + box_h // 2),
        "text": str(record["total"]),
        "font_size": max(20, int(w * 0.022)),
        "font_file": spec.header_font,
        "alt_font": spec.alt_font,
        "ink": ink,
        "kind": "total",
    }

    sum_y2 = sum_y + int(h * 0.045)
    pct_label = f"SGPA: {record['sgpa']:.2f}" if spec.style_variant == "university_credits" else f"Percentage: {record['percentage']:.1f}%"
    pct_val_str = f"{record['sgpa']:.2f}" if spec.style_variant == "university_credits" else f"{record['percentage']:.1f}%"
    pct_prefix = "SGPA: " if spec.style_variant == "university_credits" else "Percentage: "
    draw.text((tbl_x0 + 14, sum_y2), pct_prefix, font=f_lbl, fill=ink, anchor="lm")
    pct_x = tbl_x0 + 14 + int(w * 0.145)
    draw.text((pct_x, sum_y2), pct_val_str, font=f_bold, fill=ink, anchor="lm")
    editable_fields["percentage"] = {
        "box": (pct_x - 6, sum_y2 - box_h // 2, pct_x + int(w * 0.14), sum_y2 + box_h // 2),
        "text": pct_val_str,
        "font_size": max(20, int(w * 0.022)),
        "font_file": spec.header_font,
        "alt_font": spec.alt_font,
        "ink": ink,
        "kind": "percentage",
    }

    res_y = sum_y2 + int(h * 0.045)
    draw.text((tbl_x0 + 14, res_y), "Final Result:", font=f_lbl, fill=ink, anchor="lm")
    res_x = tbl_x0 + 14 + int(w * 0.145)
    draw.text((res_x, res_y), record["result"], font=f_bold, fill=ink, anchor="lm")

    # Signature & official seal stamp (pure geometric circle + label; no real signatures)
    foot_y = h - margin - int(h * 0.085)
    stamp_cx, stamp_cy = int(w * 0.45), foot_y
    stamp_r = int(w * 0.042)
    draw.ellipse([stamp_cx - stamp_r, stamp_cy - stamp_r, stamp_cx + stamp_r, stamp_cy + stamp_r], outline=spec.header_rgb, width=2)
    draw.ellipse([stamp_cx - stamp_r + 6, stamp_cy - stamp_r + 6, stamp_cx + stamp_r - 6, stamp_cy + stamp_r - 6], outline=spec.header_rgb, width=1)
    draw.text((stamp_cx, stamp_cy), "VERIFIED", font=load_font(spec.body_font, max(11, int(w * 0.011))), fill=spec.header_rgb, anchor="mm")

    draw.text((tbl_x0 + 14, foot_y), f"Date: 15-07-202{int(rng.integers(2, 7))}", font=f_sub, fill=ink, anchor="lm")
    sig_x0 = int(w * 0.64)
    draw.line([sig_x0, foot_y - 10, tbl_x1 - 10, foot_y - 10], fill=(70, 70, 70), width=2)
    draw.text(((sig_x0 + tbl_x1 - 10) // 2, foot_y + 14), "Controller of Examinations", font=load_font(spec.body_font, max(16, int(w * 0.016))), fill=(70, 70, 70), anchor="mm")

    return img, editable_fields


def sample_capture_params(rng: np.random.Generator) -> dict[str, Any]:
    return {
        "angle": float(rng.uniform(-1.6, 1.6)),
        "blur": float(rng.uniform(0.35, 1.15)),
        "noise": float(rng.uniform(2.0, 7.5)),
        "gain": float(rng.uniform(0.92, 1.07)),
        "bias": float(rng.uniform(-9.0, 9.0)),
        "illumination_slope": float(rng.uniform(-0.06, 0.06)),
        "jpeg_quality": int(rng.integers(64, 93)),
        "photocopy_mix": float(rng.uniform(0.0, 0.25)) if rng.random() < 0.18 else 0.0,
    }


def apply_capture_simulation(rgb: np.ndarray, params: dict[str, Any], rng: np.random.Generator) -> np.ndarray:
    """Apply realistic camera/scanner illumination, rotation skew, blur, noise, and codec compression."""
    h, w = rgb.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), params["angle"], 1.0)
    out = cv2.warpAffine(rgb, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    out = cv2.GaussianBlur(out, (0, 0), params["blur"])

    # Gentle uneven lighting gradient across the page
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grad = 1.0 + params["illumination_slope"] * ((xx / max(w, 1)) - 0.5 + (yy / max(h, 1)) - 0.5)
    out_f = out.astype(np.float32) * grad[..., None] * params["gain"] + params["bias"]

    if params["photocopy_mix"] > 0.0:
        gray_3 = cv2.cvtColor(np.clip(out_f, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        gray_3 = cv2.cvtColor(gray_3, cv2.COLOR_GRAY2RGB).astype(np.float32)
        mix = params["photocopy_mix"]
        out_f = (1.0 - mix) * out_f + mix * gray_3

    out_f += rng.normal(0.0, params["noise"], out_f.shape).astype(np.float32)
    out_u8 = np.clip(out_f, 0, 255).astype(np.uint8)

    # Round-trip through matched JPEG compression so genuine & base-for-manipulated share realistic JPEG block structure
    bgr = cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR)
    ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(params["jpeg_quality"])])
    if ok:
        dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        if dec is not None:
            return cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)
    return out_u8


def _sample_replacement_value(meta: dict[str, Any], rng: np.random.Generator) -> str:
    kind = meta["kind"]
    old_txt = meta["text"]
    if kind == "marks":
        old_val = int(old_txt)
        new_val = min(99, old_val + int(rng.integers(10, 28)))
        if new_val == old_val:
            new_val = max(45, old_val - 12)
        return str(new_val)
    if kind == "total":
        return str(int(old_txt) + int(rng.integers(15, 55)))
    if kind == "percentage":
        try:
            val = float(old_txt.replace("%", ""))
            suffix = "%" if "%" in old_txt else ""
            if val <= 10.0:
                return f"{min(9.95, val + rng.uniform(0.6, 1.4)):.2f}"
            return f"{min(98.8, val + rng.uniform(4.5, 11.5)):.1f}{suffix}"
        except ValueError:
            return "89.4%"
    if kind == "grade":
        return "A+" if old_txt != "A+" else "A"
    if kind == "roll":
        return old_txt[:-3] + str(int(rng.integers(100, 999)))
    return f"{FIRST_NAMES[int(rng.integers(0, len(FIRST_NAMES)))]} {LAST_NAMES[int(rng.integers(0, len(LAST_NAMES)))]}"


def _local_paper_color(rgb: np.ndarray, box: tuple[int, int, int, int]) -> tuple[int, int, int]:
    x0, y0, x1, y1 = box
    patch = rgb[y0:y1, x0:x1].reshape(-1, 3).astype(np.float32)
    lum = patch.mean(axis=1)
    bright = patch[lum >= np.percentile(lum, 72)]
    if len(bright) == 0:
        return (248, 248, 244)
    col = np.median(bright, axis=0)
    return tuple(int(np.clip(c, 180, 255)) for c in col)


def _feathered_paste(dst: np.ndarray, src: np.ndarray, box: tuple[int, int, int, int], feather_px: int = 3) -> np.ndarray:
    x0, y0, x1, y1 = box
    out = dst.copy()
    bh, bw = y1 - y0, x1 - x0
    ry = np.minimum(np.arange(bh), np.arange(bh)[::-1]) / float(max(1, feather_px))
    rx = np.minimum(np.arange(bw), np.arange(bw)[::-1]) / float(max(1, feather_px))
    alpha = np.clip(np.minimum(ry[:, None], rx[None, :]), 0.0, 1.0)[..., None].astype(np.float32)
    blended = alpha * src.astype(np.float32) + (1.0 - alpha) * out[y0:y1, x0:x1].astype(np.float32)
    out[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


def apply_controlled_tampering(
    scanned_rgb: np.ndarray,
    editable_fields: dict[str, dict[str, Any]],
    manipulation_type: str,
    page_params: dict[str, Any],
    rng: np.random.Generator,
    donor_rgb: np.ndarray | None = None,
) -> tuple[np.ndarray, str]:
    """
    Apply one of 6 realistic localized marksheet manipulations on a scanned document.
    Returns (tampered_rgb, edited_field_name).
    """
    numeric_keys = [k for k in editable_fields if k.startswith("marks_") or k in {"total", "percentage"}]
    if manipulation_type == "copy_move_patch" and donor_rgb is not None:
        pool_keys = [k for k in editable_fields if k.startswith("marks_") or k == "total"]
    else:
        pool_keys = numeric_keys or list(editable_fields.keys())
    target_key = pool_keys[int(rng.integers(0, len(pool_keys)))]
    meta = editable_fields[target_key]

    h_img, w_img = scanned_rgb.shape[:2]
    x0, y0, x1, y1 = meta["box"]
    x0, y0 = max(2, int(x0)), max(2, int(y0))
    x1, y1 = min(w_img - 2, int(x1)), min(h_img - 2, int(y1))
    box = (x0, y0, x1, y1)
    bw, bh = x1 - x0, y1 - y0
    new_text = _sample_replacement_value(meta, rng)
    bg = _local_paper_color(scanned_rgb, box)

    # Subtle font or baseline offset mimics common PDF/image editor tampering
    use_alt = rng.random() < 0.45
    font_name = meta["alt_font"] if use_alt else meta["font_file"]
    f_size = max(14, int(meta["font_size"]) + int(rng.choice([-1, 0, 0, 1])))
    dy_off = int(rng.choice([-1, 0, 0, 1, 2]))

    if manipulation_type == "retype_patch":
        patch_img = Image.new("RGB", (bw, bh), bg)
        ImageDraw.Draw(patch_img).text((6, bh // 2 + dy_off), new_text, font=load_font(font_name, f_size), fill=meta["ink"], anchor="lm")
        patch = np.array(patch_img, dtype=np.float32)
        patch = cv2.GaussianBlur(patch, (0, 0), float(rng.uniform(0.25, 0.75)))
        patch += rng.normal(0.0, page_params["noise"] * float(rng.uniform(0.15, 0.45)), patch.shape)
        return _feathered_paste(scanned_rgb, np.clip(patch, 0, 255).astype(np.uint8), box, feather_px=2), target_key

    if manipulation_type == "copy_move_patch":
        src_img = donor_rgb if donor_rgb is not None and donor_rgb.shape == scanned_rgb.shape else scanned_rgb
        # Shift or pull from sibling marks row if donor unavailable
        if donor_rgb is None or donor_rgb.shape != scanned_rgb.shape:
            sib_keys = [k for k in editable_fields if k.startswith("marks_") and k != target_key]
            src_box = editable_fields[sib_keys[0]]["box"] if sib_keys else box
            sx0, sy0, sx1, sy1 = src_box
            src_patch = cv2.resize(src_img[sy0:sy1, sx0:sx1], (bw, bh))
        else:
            dx = int(rng.integers(-2, 3))
            dy = int(rng.integers(-2, 3))
            sx0 = int(np.clip(x0 + dx, 0, w_img - bw))
            sy0 = int(np.clip(y0 + dy, 0, h_img - bh))
            src_patch = src_img[sy0 : sy0 + bh, sx0 : sx0 + bw].copy()
        return _feathered_paste(scanned_rgb, src_patch, box, feather_px=3), target_key

    if manipulation_type == "resample_jpeg_patch":
        scale = int(rng.choice([2, 3]))
        big = Image.new("RGB", (bw * scale, bh * scale), bg)
        ImageDraw.Draw(big).text((6 * scale, (bh // 2 + dy_off) * scale), new_text, font=load_font(font_name, f_size * scale), fill=meta["ink"], anchor="lm")
        patch = cv2.resize(np.array(big, dtype=np.uint8), (bw, bh), interpolation=cv2.INTER_AREA)
        patch_bgr = cv2.cvtColor(patch, cv2.COLOR_RGB2BGR)
        q_patch = int(rng.integers(32, 56))
        ok, enc = cv2.imencode(".jpg", patch_bgr, [cv2.IMWRITE_JPEG_QUALITY, q_patch])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if dec is not None:
                patch = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)
        return _feathered_paste(scanned_rgb, patch, box, feather_px=2), target_key

    if manipulation_type == "erase_and_overwrite":
        # Simulate smudge/inpaint erasure followed by crisp new digits
        erased = scanned_rgb[y0:y1, x0:x1].copy()
        erased = cv2.medianBlur(erased, 9)
        erased = cv2.GaussianBlur(erased, (0, 0), 3.0)
        mean_bg = tuple(int(c) for c in np.percentile(erased.reshape(-1, 3), 80, axis=0))
        overlay = Image.new("RGB", (bw, bh), mean_bg)
        over_arr = (0.35 * erased.astype(np.float32) + 0.65 * np.array(overlay, dtype=np.float32)).astype(np.uint8)
        ov_img = Image.fromarray(over_arr)
        ImageDraw.Draw(ov_img).text((6, bh // 2 + dy_off), new_text, font=load_font(font_name, f_size), fill=meta["ink"], anchor="lm")
        patch = np.array(ov_img, dtype=np.float32)
        patch += rng.normal(0.0, page_params["noise"] * 0.25, patch.shape)
        return _feathered_paste(scanned_rgb, np.clip(patch, 0, 255).astype(np.uint8), box, feather_px=2), target_key

    if manipulation_type == "brightness_contrast_splice":
        patch_img = Image.new("RGB", (bw, bh), bg)
        ImageDraw.Draw(patch_img).text((6, bh // 2 + dy_off), new_text, font=load_font(font_name, f_size), fill=meta["ink"], anchor="lm")
        patch = np.array(patch_img, dtype=np.float32)
        patch = cv2.GaussianBlur(patch, (0, 0), float(rng.uniform(0.35, 0.85)))
        tint_shift = rng.uniform(-14.0, 14.0, size=(1, 1, 3)).astype(np.float32)
        gain = float(rng.uniform(0.92, 1.09))
        patch = patch * gain + tint_shift + rng.normal(0.0, page_params["noise"] * 0.6, patch.shape)
        return _feathered_paste(scanned_rgb, np.clip(patch, 0, 255).astype(np.uint8), box, feather_px=2), target_key

    if manipulation_type == "local_sharpen_or_blur_tamper":
        patch_img = Image.new("RGB", (bw, bh), bg)
        ImageDraw.Draw(patch_img).text((6, bh // 2 + dy_off), new_text, font=load_font(font_name, f_size), fill=meta["ink"], anchor="lm")
        patch = np.array(patch_img, dtype=np.float32)
        if rng.random() < 0.5:
            # Extra unsharp mask over-sharpened edit
            blur_p = cv2.GaussianBlur(patch, (0, 0), 1.0)
            patch = cv2.addWeighted(patch, 1.8, blur_p, -0.8, 0.0)
        else:
            # Extra local blur edit
            patch = cv2.GaussianBlur(patch, (0, 0), float(rng.uniform(1.1, 1.8)))
        patch += rng.normal(0.0, page_params["noise"] * 0.5, patch.shape)
        return _feathered_paste(scanned_rgb, np.clip(patch, 0, 255).astype(np.uint8), box, feather_px=2), target_key

    raise ValueError(f"Unsupported Stage 3 manipulation_type: {manipulation_type}")
