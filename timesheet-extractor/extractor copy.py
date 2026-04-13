import os
import io
import base64
import logging
from pathlib import Path
from typing import Tuple, List, Dict, Any

import boto3
from dotenv import load_dotenv
from langchain_aws import ChatBedrock
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import JsonOutputParser
# File parsing
from pypdf import PdfReader
import docx
import openpyxl
from pptx import Presentation
from PIL import Image
import csv

load_dotenv()

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (Path(__file__).parent.parent / "promptdetails/systemprompt.txt").read_text()

MAX_FILE_SIZE_MB = int(os.getenv("MAX_FILE_SIZE_MB", "20"))
MAX_PAGE_COUNT = int(os.getenv("MAX_PAGE_COUNT", "25"))
MIN_IMAGE_MIN_SIDE_PX = int(os.getenv("MIN_IMAGE_MIN_SIDE_PX", "800"))
MIN_IMAGE_TOTAL_PX = int(os.getenv("MIN_IMAGE_TOTAL_PX", str(1200 * 800)))
BLUR_SHARPNESS_THRESHOLD = float(os.getenv("BLUR_SHARPNESS_THRESHOLD", "12.0"))
MIN_PDF_TEXT_CHARS_FOR_TEXT_MODE = int(os.getenv("MIN_PDF_TEXT_CHARS_FOR_TEXT_MODE", "250"))
MAX_PDF_RENDER_PAGES = int(os.getenv("MAX_PDF_RENDER_PAGES", str(MAX_PAGE_COUNT)))

SUPPORTED_EXTENSIONS = {
    "pdf", "png", "jpg", "jpeg", "webp", "gif", "bmp", "tiff",
    "doc", "docx", "xlsx", "xls", "csv", "ppt", "pptx", "txt"
}
IMAGE_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "gif", "bmp", "tiff"}


def get_bedrock_llm() -> ChatBedrock:
    return ChatBedrock(
        model_id=os.getenv("BEDROCK_MODEL_ID", "us.meta.llama4-maverick-17b-instruct-v1:0"),
        region_name=os.getenv("AWS_REGION", "us-east-1"),
        model_kwargs={"temperature": 0, "max_tokens": 4096},
    )


# ---------------------------------------------------------------------------
# Text extraction per file type
# ---------------------------------------------------------------------------

def _b64_png_from_pil(pil_img: Image.Image) -> str:
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


def _estimate_sharpness(pil_img: Image.Image) -> float:
    """
    Heuristic blur detection without numpy/opencv.
    Higher is sharper. Low values often indicate blur/low detail.
    """
    from PIL import ImageFilter, ImageStat

    gray = pil_img.convert("L")
    edges = gray.filter(ImageFilter.FIND_EDGES)
    stat = ImageStat.Stat(edges)
    # mean edge magnitude as a simple sharpness proxy
    return float(stat.mean[0]) if stat.mean else 0.0


def _cropping_heuristic(pil_img: Image.Image) -> bool:
    """
    Heuristic: if non-white content touches image borders, it may be cropped/cut-off.
    """
    from PIL import ImageOps

    gray = pil_img.convert("L")
    # Invert so content becomes bright, background dark; then find bbox
    inv = ImageOps.invert(gray)
    bbox = inv.getbbox()
    if not bbox:
        return False
    left, top, right, bottom = bbox
    w, h = pil_img.size
    margin_x = max(2, int(0.02 * w))
    margin_y = max(2, int(0.02 * h))
    touches_left = left <= margin_x
    touches_top = top <= margin_y
    touches_right = right >= (w - margin_x)
    touches_bottom = bottom >= (h - margin_y)
    return bool(touches_left or touches_top or touches_right or touches_bottom)


def validate_image_quality(pil_img: Image.Image) -> List[str]:
    flags: List[str] = []
    w, h = pil_img.size
    if min(w, h) < MIN_IMAGE_MIN_SIDE_PX or (w * h) < MIN_IMAGE_TOTAL_PX:
        flags.append("low_resolution")
    sharpness = _estimate_sharpness(pil_img)
    if sharpness < BLUR_SHARPNESS_THRESHOLD:
        flags.append("blurry_or_low_detail")
    if _cropping_heuristic(pil_img):
        flags.append("possibly_cropped_or_cutoff")
    return flags


def count_image_frames(file_bytes: bytes) -> int:
    try:
        img = Image.open(io.BytesIO(file_bytes))
        return int(getattr(img, "n_frames", 1) or 1)
    except Exception:
        return 1


def render_pdf_pages_to_images_b64(file_bytes: bytes, max_pages: int) -> List[str]:
    """
    Render PDF pages to PNG (base64) using pypdfium2.
    Used for scanned/image-based PDFs where pypdf text extraction is empty/low.
    """
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(file_bytes)
    n_pages = len(doc)
    take = min(n_pages, max_pages)
    images_b64: List[str] = []
    for i in range(take):
        page = doc[i]
        # Render at decent resolution; tradeoff performance vs quality
        pil = page.render(scale=2).to_pil()
        images_b64.append(_b64_png_from_pil(pil))
    return images_b64


def extract_text_from_pdf(file_bytes: bytes) -> Tuple[str, list, int]:
    """
    Returns (raw_text, page_images_b64, page_count).

    - Extracts text via pypdf.
    - If text is insufficient (likely scanned PDF), renders pages to images for Vision LLM.
    Also prepends PDF metadata (author, creator, producer) to the text
    so the LLM can use it to identify vendor/company names from document properties.
    """
    reader = PdfReader(io.BytesIO(file_bytes))

    if reader.is_encrypted:
        raise ValueError("Password-protected PDF — cannot extract content.")

    page_count = len(reader.pages)
    if page_count > MAX_PAGE_COUNT:
        raise ValueError(f"PDF exceeds max page count ({page_count} > {MAX_PAGE_COUNT}).")

    # Prepend PDF metadata — often contains creator app or company name
    meta_lines = []
    if reader.metadata:
        for key in ["/Author", "/Creator", "/Producer", "/Title", "/Subject"]:
            val = reader.metadata.get(key)
            if val and str(val).strip():
                meta_lines.append(f"{key.strip('/')}: {val}")
    meta_block = ("--- PDF METADATA ---\n" + "\n".join(meta_lines) + "\n--- END METADATA ---\n\n") if meta_lines else ""

    pages_text = []
    for page in reader.pages:
        text = page.extract_text() or ""
        pages_text.append(text.strip())

    full_text = meta_block + "\n\n--- PAGE BREAK ---\n\n".join(pages_text)

    # If the PDF looks scanned (little/no extractable text), render to images for vision
    page_images = []
    if len(full_text.strip()) < MIN_PDF_TEXT_CHARS_FOR_TEXT_MODE:
        try:
            page_images = render_pdf_pages_to_images_b64(file_bytes, max_pages=MAX_PDF_RENDER_PAGES)
        except Exception as e:
            logger.warning(f"PDF page render failed; continuing with text-only: {e}")
            page_images = []

    return full_text, page_images, page_count


def extract_text_from_image(file_bytes: bytes) -> Tuple[str, str, List[str], tuple]:
    """Returns ('', base64_image, quality_flags, (w,h)) — image sent directly to Vision LLM"""
    pil_img = Image.open(io.BytesIO(file_bytes))
    pil_img.load()
    flags = validate_image_quality(pil_img)
    b64 = _b64_png_from_pil(pil_img.convert("RGB"))
    return "", b64, flags, pil_img.size


def extract_text_from_docx(file_bytes: bytes) -> str:
    doc = docx.Document(io.BytesIO(file_bytes))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    tables = []
    for table in doc.tables:
        for row in table.rows:
            tables.append(" | ".join(cell.text.strip() for cell in row.cells))
    return "\n".join(paragraphs + tables)


def extract_text_from_xlsx(file_bytes: bytes) -> str:
    wb = openpyxl.load_workbook(io.BytesIO(file_bytes), data_only=True)
    rows = []
    for sheet in wb.worksheets:
        rows.append(f"[Sheet: {sheet.title}]")
        for row in sheet.iter_rows(values_only=True):
            row_text = " | ".join(str(c) if c is not None else "" for c in row)
            if row_text.strip(" |"):
                rows.append(row_text)
    return "\n".join(rows)


def extract_text_from_csv(file_bytes: bytes) -> str:
    text = file_bytes.decode("utf-8", errors="replace")
    reader = csv.reader(io.StringIO(text))
    return "\n".join(" | ".join(row) for row in reader)


def extract_text_from_pptx(file_bytes: bytes) -> str:
    prs = Presentation(io.BytesIO(file_bytes))
    lines = []
    for i, slide in enumerate(prs.slides):
        lines.append(f"[Slide {i+1}]")
        for shape in slide.shapes:
            if shape.has_text_frame:
                for para in shape.text_frame.paragraphs:
                    t = para.text.strip()
                    if t:
                        lines.append(t)
    return "\n".join(lines)


def extract_text_from_txt(file_bytes: bytes) -> str:
    return file_bytes.decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Main extraction dispatcher
# ---------------------------------------------------------------------------

def precheck_file(filename: str, file_bytes: bytes) -> Dict[str, Any]:
    """
    Lightweight pre-validation for Pipeline 1.
    Returns structured info used for UI + logs.
    Raises ValueError for hard-fail cases that must route to MANUAL_REVIEW.
    """
    if not file_bytes or len(file_bytes) == 0:
        raise ValueError("Empty or corrupted file.")

    ext = filename.rsplit(".", 1)[-1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: .{ext}")

    if len(file_bytes) > (MAX_FILE_SIZE_MB * 1024 * 1024):
        raise ValueError(f"File exceeds {MAX_FILE_SIZE_MB}MB limit.")

    page_count = None
    quality_flags: List[str] = []
    meta: Dict[str, Any] = {}

    # Format-specific readability checks
    try:
        if ext == "pdf":
            reader = PdfReader(io.BytesIO(file_bytes))
            if reader.is_encrypted:
                raise ValueError("Password-protected PDF — cannot extract content.")
            page_count = len(reader.pages)
            if page_count > MAX_PAGE_COUNT:
                raise ValueError(f"PDF exceeds max page count ({page_count} > {MAX_PAGE_COUNT}).")
        elif ext in IMAGE_EXTENSIONS:
            img = Image.open(io.BytesIO(file_bytes))
            img.load()
            page_count = int(getattr(img, "n_frames", 1) or 1)
            if page_count > MAX_PAGE_COUNT:
                raise ValueError(f"Image exceeds max page/frame count ({page_count} > {MAX_PAGE_COUNT}).")
            quality_flags = validate_image_quality(img)
            meta = {"image_size": {"width": img.size[0], "height": img.size[1]}}
        elif ext in ("docx", "doc"):
            # docx.Document will throw for unreadable content
            _ = docx.Document(io.BytesIO(file_bytes))
        elif ext in ("xlsx", "xls"):
            _ = openpyxl.load_workbook(io.BytesIO(file_bytes), data_only=True)
        elif ext in ("pptx", "ppt"):
            _ = Presentation(io.BytesIO(file_bytes))
        elif ext == "csv":
            _ = file_bytes.decode("utf-8", errors="strict")
        elif ext == "txt":
            _ = file_bytes.decode("utf-8", errors="replace")
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"Unreadable or corrupted file content: {e}")

    return {
        "ext": ext,
        "page_count": page_count,
        "quality_flags": quality_flags,
        "meta": meta,
    }


def extract_raw_content(filename: str, file_bytes: bytes) -> dict:
    ext = filename.rsplit(".", 1)[-1].lower()

    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: .{ext}")

    if ext == "pdf":
        raw_text, page_images, page_count = extract_text_from_pdf(file_bytes)
        return {
            "raw_text": raw_text,
            "page_images": page_images,
            "file_type": "pdf",
            "is_image": False,
            "page_count": page_count,
        }

    elif ext in IMAGE_EXTENSIONS:
        ocr_text, b64, quality_flags, size = extract_text_from_image(file_bytes)
        return {
            "raw_text": ocr_text,
            "page_images": [b64],
            "file_type": ext,
            "is_image": True,
            "page_count": 1,
            "quality_flags": quality_flags,
            "image_size": {"width": size[0], "height": size[1]},
        }

    elif ext in ("docx", "doc"):
        return {"raw_text": extract_text_from_docx(file_bytes), "page_images": [], "file_type": "docx", "is_image": False}

    elif ext in ("xlsx", "xls"):
        return {"raw_text": extract_text_from_xlsx(file_bytes), "page_images": [], "file_type": "xlsx", "is_image": False}

    elif ext == "csv":
        return {"raw_text": extract_text_from_csv(file_bytes), "page_images": [], "file_type": "csv", "is_image": False}

    elif ext in ("pptx", "ppt"):
        return {"raw_text": extract_text_from_pptx(file_bytes), "page_images": [], "file_type": "pptx", "is_image": False}

    elif ext == "txt":
        return {"raw_text": extract_text_from_txt(file_bytes), "page_images": [], "file_type": "txt", "is_image": False}

    raise ValueError(f"Unhandled extension: .{ext}")


# ---------------------------------------------------------------------------
# Bedrock LLM invocation
# ---------------------------------------------------------------------------

def build_llm_messages(raw_content: dict) -> list:
    system = SystemMessage(content=SYSTEM_PROMPT)

    has_text   = bool((raw_content.get("raw_text") or "").strip())
    has_images = bool(raw_content.get("page_images"))

    if has_text:
        # Always prefer text path — reliable, no vision confusion
        human = HumanMessage(content=(
            "Below is the raw extracted content from a timesheet document.\n"
            "Field labels may vary — use semantic understanding to map them correctly.\n\n"
            f"--- RAW DOCUMENT CONTENT ---\n{raw_content['raw_text']}\n--- END ---\n\n"
            "Return only the JSON object as instructed."
        ))

    elif has_images:
        # Pure image file (jpg, png, etc.) — no text extractable
        content_parts = [{
            "type": "text",
            "text": "Extract timesheet data from the following image(s). Return only the JSON object as instructed."
        }]
        for b64_img in raw_content["page_images"]:
            content_parts.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64_img}"}
            })
        human = HumanMessage(content=content_parts)

    else:
        raise ValueError("No extractable content found in file.")

    return [system, human]


def fill_missing_days(result_dict: dict) -> dict:
    """
    Ensures all calendar days between start_date and end_date exist in daily_entries.
    Days missing from LLM output are added with hours_worked = 0.0.
    """
    from datetime import date, timedelta

    start = result_dict.get("start_date")
    end   = result_dict.get("end_date")
    entries = result_dict.get("daily_entries") or []

    if not start or not end or not entries:
        return result_dict

    try:
        start_d = date.fromisoformat(str(start))
        end_d   = date.fromisoformat(str(end))
    except ValueError:
        return result_dict

    all_dates = {
        str(start_d + timedelta(days=i))
        for i in range((end_d - start_d).days + 1)
    }

    for proj in entries:
        existing_dates = {str(d["work_date"]) for d in (proj.get("daily_entries") or [])}
        missing_dates  = sorted(all_dates - existing_dates)
        for md in missing_dates:
            proj["daily_entries"].append({"work_date": md, "hours_worked": 0.0})
        # Sort by date
        proj["daily_entries"] = sorted(proj["daily_entries"], key=lambda d: str(d["work_date"]))

    return result_dict


def invoke_bedrock_extraction(raw_content: dict) -> tuple[dict, dict]:
    """
    Uses with_structured_output to constrain LLM response directly to Pydantic schema.
    Returns (validated_dict, audit_payload).
    """
    from schemas import TimesheetReviewResponseSchema

    llm = get_bedrock_llm()
    structured_llm = llm.with_structured_output(TimesheetReviewResponseSchema)
    messages = build_llm_messages(raw_content)

    sent_payload = {
        "file_type":  raw_content["file_type"],
        "is_image":   raw_content["is_image"],
        "has_images": bool(raw_content.get("page_images")),
        "raw_text":   (raw_content.get("raw_text") or "").strip(),
        "page_count": raw_content.get("page_count"),
        "quality_flags": raw_content.get("quality_flags", []),
    }

    try:
        result = structured_llm.invoke(messages)

        # Confirm the response is actually a Pydantic model instance
        is_pydantic = isinstance(result, TimesheetReviewResponseSchema)

        if is_pydantic:
            result_dict = result.model_dump(mode="json")
            schema_mode = "with_structured_output → Pydantic instance ✅"
        else:
            logger.warning("with_structured_output returned a dict, not a Pydantic instance. Validating manually.")
            result_dict = TimesheetReviewResponseSchema(**result).model_dump(mode="json")
            schema_mode = "with_structured_output → raw dict, manually validated ⚠️"

        # Fill any missing days with 0.0 hours
        result_dict = fill_missing_days(result_dict)

        return result_dict, {
            "sent": sent_payload,
            "schema_enforcement": schema_mode,
            "validated_response": result_dict,
        }

    except Exception as e:
        logger.error(f"Bedrock structured invocation failed: {e}")
        raise


# ---------------------------------------------------------------------------
# Post-extraction validation
# ---------------------------------------------------------------------------

def validate_required_fields(extracted: dict) -> list:
    missing = []
    for field in ["employee_name", "client_name", "vendor_name", "total_hours"]:
        if not extracted.get(field):
            missing.append(field)
    if not extracted.get("timesheet_status") and not extracted.get("approver_signature"):
        missing.append("timesheet_status_or_approver_signature")
    return missing
