"""Unified ingestion and validation for JPG, JPEG, PNG, digital PDFs, and scanned PDFs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
from pathlib import Path
import shutil
import tempfile
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from src.v2.config import (
    DEFAULT_PDF_RENDER_DPI,
    DIGITAL_PDF_MIN_TEXT_CHARS,
    MAX_IMAGE_FILE_BYTES,
    MAX_PDF_FILE_BYTES,
    MAX_PDF_PAGES,
    MIN_IMAGE_HEIGHT,
    MIN_IMAGE_WIDTH,
    SUPPORTED_IMAGE_EXTENSIONS,
    SUPPORTED_PDF_EXTENSIONS,
    V2_RENDERED_PAGES_DIR,
)


class DocumentValidationError(ValueError):
    """Base error raised when an input document fails ingestion validation."""


class UnsupportedFormatError(DocumentValidationError):
    """Raised when file extension or magic bytes are unsupported or mismatched."""


class FileSizeLimitError(DocumentValidationError):
    """Raised when an input document exceeds the allowed byte size or is empty."""


class CorruptedDocumentError(DocumentValidationError):
    """Raised when an image or PDF cannot be parsed cleanly."""


class EncryptedDocumentError(DocumentValidationError):
    """Raised when a password-protected or encrypted PDF cannot be opened."""


class PageLimitError(DocumentValidationError):
    """Raised when a PDF exceeds the maximum allowed page count."""


@dataclass
class IngestedPage:
    page_index: int
    width: int
    height: int
    resolution: str
    dpi: int | None
    has_text_layer: bool
    text_char_count: int
    fonts: list[str] = field(default_factory=list)
    embedded_image_count: int = 0
    rendered_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class IngestionResult:
    source_path: str
    image_format: str
    pdf_kind: str
    page_count: int
    file_size_bytes: int
    sha256: str
    pages: list[IngestedPage]
    embedded_metadata_flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["pages"] = [page.to_dict() for page in self.pages]
        return payload


def _compute_sha256_bytes(raw_bytes: bytes) -> str:
    return hashlib.sha256(raw_bytes).hexdigest()


def _detect_magic_kind(raw_bytes: bytes) -> str | None:
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if raw_bytes.lstrip().startswith(b"%PDF-"):
        return "pdf"
    return None


def _validate_extension_and_magic(path: Path, raw_bytes: bytes) -> str:
    ext = path.suffix.lower()
    if ext not in SUPPORTED_IMAGE_EXTENSIONS | SUPPORTED_PDF_EXTENSIONS:
        raise UnsupportedFormatError(
            f"Unsupported file extension '{ext or '<none>'}' for {path.name}. "
            "Supported formats: .jpg, .jpeg, .png, .pdf."
        )

    magic = _detect_magic_kind(raw_bytes)
    if ext in {".jpg", ".jpeg"}:
        if magic != "jpeg":
            raise UnsupportedFormatError(
                f"File header does not match JPEG extension for {path.name}."
            )
        return ext.lstrip(".")
    if ext == ".png":
        if magic != "png":
            raise UnsupportedFormatError(
                f"File header does not match PNG extension for {path.name}."
            )
        return "png"
    if ext == ".pdf":
        if magic != "pdf":
            raise UnsupportedFormatError(
                f"File header does not match PDF extension for {path.name}."
            )
        return "pdf"

    raise UnsupportedFormatError(f"Unsupported format for {path.name}.")


def _ingest_image(
    path: Path,
    raw_bytes: bytes,
    declared_format: str,
    sha256: str,
    min_width: int,
    min_height: int,
) -> IngestionResult:
    if len(raw_bytes) > MAX_IMAGE_FILE_BYTES:
        raise FileSizeLimitError(
            f"Image {path.name} is {len(raw_bytes)} bytes, exceeding limit {MAX_IMAGE_FILE_BYTES}."
        )

    try:
        with Image.open(path) as verify_img:
            verify_img.verify()
        with Image.open(path) as img:
            transposed = ImageOps.exif_transpose(img)
            transposed.load()
            width, height = transposed.size
            info_dpi = transposed.info.get("dpi")
            dpi = int(round(info_dpi[0])) if isinstance(info_dpi, tuple) and info_dpi else None
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise CorruptedDocumentError(
            f"Image file {path.name} is corrupted or unreadable: {exc}"
        ) from exc

    decoded = cv2.imread(str(path))
    if decoded is None or decoded.size == 0:
        raise CorruptedDocumentError(f"OpenCV could not decode image {path.name}.")

    if width < min_width or height < min_height:
        raise CorruptedDocumentError(
            f"Image {path.name} resolution {width}x{height} is below minimum {min_width}x{min_height}."
        )

    page = IngestedPage(
        page_index=1,
        width=int(width),
        height=int(height),
        resolution=f"{int(width)}x{int(height)}",
        dpi=dpi,
        has_text_layer=False,
        text_char_count=0,
        fonts=[],
        embedded_image_count=1,
        rendered_path=None,
    )

    return IngestionResult(
        source_path=str(path),
        image_format=declared_format,
        pdf_kind="none",
        page_count=1,
        file_size_bytes=len(raw_bytes),
        sha256=sha256,
        pages=[page],
    )


def _ingest_pdf(
    path: Path,
    raw_bytes: bytes,
    sha256: str,
    render_output_dir: Path | None,
    dpi: int,
    max_pages: int,
    min_width: int,
    min_height: int,
    save_rendered_pages: bool,
    overwrite_existing: bool = False,
) -> IngestionResult:
    if len(raw_bytes) > MAX_PDF_FILE_BYTES:
        raise FileSizeLimitError(
            f"PDF {path.name} is {len(raw_bytes)} bytes, exceeding limit {MAX_PDF_FILE_BYTES}."
        )

    try:
        import pymupdf
    except ImportError as exc:
        raise RuntimeError(
            "PyMuPDF ('pymupdf') is required for PDF ingestion. Install pymupdf."
        ) from exc

    try:
        doc = pymupdf.open(stream=raw_bytes, filetype="pdf")
    except Exception as exc:
        raise CorruptedDocumentError(
            f"PDF file {path.name} is corrupted or unreadable: {exc}"
        ) from exc

    target_dir = (
        Path(render_output_dir)
        if render_output_dir is not None
        else V2_RENDERED_PAGES_DIR / f"{path.stem}_{sha256[:12]}"
    )

    pages: list[IngestedPage] = []
    digital_pages = 0
    scanned_pages = 0
    staged_pairs: list[tuple[Path, Path]] = []

    try:
        if getattr(doc, "needs_pass", False):
            raise EncryptedDocumentError(
                f"PDF file {path.name} is password-protected / encrypted."
            )

        page_count = len(doc)
        if page_count <= 0:
            raise CorruptedDocumentError(f"PDF file {path.name} contains no pages.")
        if page_count > max_pages:
            raise PageLimitError(
                f"PDF file {path.name} has {page_count} pages, exceeding limit {max_pages}."
            )

        final_paths = [
            target_dir / f"{path.stem}_{sha256[:12]}_p{idx + 1:03d}.png"
            for idx in range(page_count)
        ]

        if save_rendered_pages and not overwrite_existing:
            existing_collisions = [fp for fp in final_paths if fp.exists()]
            if existing_collisions:
                raise FileExistsError(
                    f"Rendered page output already exists and overwrite_existing=False: {existing_collisions[0]}"
                )

        # Render all pages into an isolated staging directory first so any failure
        # leaves zero partial outputs in target_dir.
        with tempfile.TemporaryDirectory(prefix="edudoc_pdf_stage_") as stage_root:
            stage_dir = Path(stage_root)
            for idx in range(page_count):
                try:
                    page = doc[idx]
                    text = (page.get_text("text") or "").strip()
                    text_chars = len(text)
                    fonts = sorted(
                        {
                            font[3]
                            for font in page.get_fonts(full=False)
                            if len(font) > 3 and font[3]
                        }
                    )
                    embedded_images = len(page.get_images(full=False))
                    has_text_layer = text_chars >= DIGITAL_PDF_MIN_TEXT_CHARS
                    if has_text_layer:
                        digital_pages += 1
                    else:
                        scanned_pages += 1

                    pix = page.get_pixmap(dpi=dpi, alpha=False)
                except CorruptedDocumentError:
                    raise
                except Exception as exc:
                    raise CorruptedDocumentError(
                        f"Failed to render page {idx + 1} of PDF {path.name}: {exc}"
                    ) from exc

                width, height = int(pix.width), int(pix.height)
                if width < min_width or height < min_height:
                    raise CorruptedDocumentError(
                        f"Rendered page {idx + 1} of {path.name} has resolution {width}x{height}, "
                        f"below minimum {min_width}x{min_height}."
                    )

                arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(height, width, pix.n)
                if pix.n == 1:
                    arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
                elif pix.n == 4:
                    arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)

                rendered_path: str | None = None
                if save_rendered_pages:
                    staged_file = stage_dir / final_paths[idx].name
                    Image.fromarray(arr).save(staged_file, format="PNG")
                    staged_pairs.append((staged_file, final_paths[idx]))
                    rendered_path = str(final_paths[idx])

                pages.append(
                    IngestedPage(
                        page_index=idx + 1,
                        width=width,
                        height=height,
                        resolution=f"{width}x{height}",
                        dpi=int(dpi),
                        has_text_layer=has_text_layer,
                        text_char_count=text_chars,
                        fonts=fonts,
                        embedded_image_count=embedded_images,
                        rendered_path=rendered_path,
                    )
                )

            # Commit all staged pages atomically once every page rendered and validated.
            if save_rendered_pages and staged_pairs:
                target_dir_existed = target_dir.exists()
                committed_files: list[Path] = []
                try:
                    target_dir.mkdir(parents=True, exist_ok=True)
                    for staged_file, final_file in staged_pairs:
                        if not overwrite_existing and final_file.exists():
                            raise FileExistsError(
                                f"Destination file appeared before commit: {final_file}"
                            )
                        shutil.copy2(staged_file, final_file)
                        committed_files.append(final_file)
                except Exception:
                    for committed in committed_files:
                        try:
                            if committed.exists():
                                committed.unlink()
                        except OSError:
                            pass
                    if not target_dir_existed and target_dir.exists():
                        try:
                            if not any(target_dir.iterdir()):
                                target_dir.rmdir()
                        except OSError:
                            pass
                    raise
    finally:
        doc.close()

    if digital_pages > 0 and scanned_pages == 0:
        pdf_kind = "digital_text"
        image_format = "digital_pdf"
    elif digital_pages > 0 and scanned_pages > 0:
        pdf_kind = "hybrid"
        image_format = "digital_pdf"
    else:
        pdf_kind = "scanned_raster"
        image_format = "scanned_pdf"

    return IngestionResult(
        source_path=str(path),
        image_format=image_format,
        pdf_kind=pdf_kind,
        page_count=page_count,
        file_size_bytes=len(raw_bytes),
        sha256=sha256,
        pages=pages,
    )


def ingest_document(
    source_path: str | Path,
    *,
    render_output_dir: str | Path | None = None,
    dpi: int = DEFAULT_PDF_RENDER_DPI,
    max_pages: int = MAX_PDF_PAGES,
    min_width: int = MIN_IMAGE_WIDTH,
    min_height: int = MIN_IMAGE_HEIGHT,
    save_rendered_pages: bool = True,
    reject_pii_metadata: bool = False,
    overwrite_existing: bool = False,
) -> IngestionResult:
    """Validate an image or PDF document and extract page metadata without altering the source."""
    path = Path(source_path)
    if not path.is_file():
        raise FileNotFoundError(f"Document not found: {path}")

    raw_bytes = path.read_bytes()
    if not raw_bytes:
        raise FileSizeLimitError(f"Document {path.name} is empty (0 bytes).")

    declared = _validate_extension_and_magic(path, raw_bytes)
    sha256 = _compute_sha256_bytes(raw_bytes)

    if declared == "pdf":
        result = _ingest_pdf(
            path=path,
            raw_bytes=raw_bytes,
            sha256=sha256,
            render_output_dir=Path(render_output_dir) if render_output_dir is not None else None,
            dpi=dpi,
            max_pages=max_pages,
            min_width=min_width,
            min_height=min_height,
            save_rendered_pages=save_rendered_pages,
            overwrite_existing=overwrite_existing,
        )
    else:
        result = _ingest_image(
            path=path,
            raw_bytes=raw_bytes,
            declared_format=declared,
            sha256=sha256,
            min_width=min_width,
            min_height=min_height,
        )

    from src.v2.dataset.privacy import inspect_file_metadata_pii

    meta_flags = inspect_file_metadata_pii(path)
    result.embedded_metadata_flags = meta_flags
    if reject_pii_metadata and meta_flags:
        raise DocumentValidationError(
            f"Embedded metadata privacy check failed for {path.name}: {meta_flags}"
        )

    return result
