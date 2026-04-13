import os
import io
import re
import base64
import logging
import difflib
from pathlib import Path
from datetime import date
from typing import Tuple, List, Dict, Any

import boto3
from dotenv import load_dotenv
from langchain_aws import ChatBedrock
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import JsonOutputParser
from pydantic import ValidationError
# File parsing
from pypdf import PdfReader
import docx
import openpyxl
from pptx import Presentation
from PIL import Image
import csv

load_dotenv()

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    Path(__file__).parent.parent / "promptdetails/systemprompt.txt"
).read_text(encoding="utf-8")

MAX_FILE_SIZE_MB = int(os.getenv("MAX_FILE_SIZE_MB", "20"))
MAX_PAGE_COUNT = int(os.getenv("MAX_PAGE_COUNT", "25"))
MIN_IMAGE_MIN_SIDE_PX = int(os.getenv("MIN_IMAGE_MIN_SIDE_PX", "800"))
MIN_IMAGE_TOTAL_PX = int(os.getenv("MIN_IMAGE_TOTAL_PX", str(1200 * 800)))
BLUR_SHARPNESS_THRESHOLD = float(os.getenv("BLUR_SHARPNESS_THRESHOLD", "9.0"))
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


def _pil_from_b64_png(b64_img: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64_img)))


def _upscale_page_images_b64(page_images: List[str], scale: float = 2.0, max_side: int = 3200) -> List[str]:
    """
    Upscale page images for better small-text readability before sending to vision models.
    """
    upscaled: List[str] = []
    for b64_img in page_images or []:
        try:
            pil = _pil_from_b64_png(b64_img).convert("RGB")
            w, h = pil.size
            new_w = int(w * scale)
            new_h = int(h * scale)
            longest = max(new_w, new_h)
            if longest > max_side and longest > 0:
                ratio = max_side / float(longest)
                new_w = max(1, int(new_w * ratio))
                new_h = max(1, int(new_h * ratio))
            pil_up = pil.resize((new_w, new_h), Image.Resampling.LANCZOS)
            upscaled.append(_b64_png_from_pil(pil_up))
        except Exception:
            upscaled.append(b64_img)
    return upscaled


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

    # Many valid full-page scans/screenshots touch all edges.
    # Treat this as not cropped to reduce false positives.
    if touches_left and touches_top and touches_right and touches_bottom:
        return False

    # Flag only if edge-touch is asymmetric with clear opposite margin.
    x_gap_right = max(0, w - right)
    x_gap_left = max(0, left)
    y_gap_bottom = max(0, h - bottom)
    y_gap_top = max(0, top)

    x_gap_ratio = 0.08
    y_gap_ratio = 0.08

    if touches_left and (not touches_right) and (x_gap_right > w * x_gap_ratio):
        return True
    if touches_right and (not touches_left) and (x_gap_left > w * x_gap_ratio):
        return True
    if touches_top and (not touches_bottom) and (y_gap_bottom > h * y_gap_ratio):
        return True
    if touches_bottom and (not touches_top) and (y_gap_top > h * y_gap_ratio):
        return True

    # Corner-touch + large opposite margins can indicate corner crop.
    if touches_left and touches_top and (not touches_right) and (not touches_bottom):
        if x_gap_right > w * x_gap_ratio and y_gap_bottom > h * y_gap_ratio:
            return True
    if touches_right and touches_top and (not touches_left) and (not touches_bottom):
        if x_gap_left > w * x_gap_ratio and y_gap_bottom > h * y_gap_ratio:
            return True
    if touches_left and touches_bottom and (not touches_right) and (not touches_top):
        if x_gap_right > w * x_gap_ratio and y_gap_top > h * y_gap_ratio:
            return True
    if touches_right and touches_bottom and (not touches_left) and (not touches_top):
        if x_gap_left > w * x_gap_ratio and y_gap_top > h * y_gap_ratio:
            return True

    return False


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

def _sanitize_summary_lists_for_schema(payload: dict) -> dict:
    """
    Normalize LLM JSON quirks before WeeklySummaryEntry / MonthlySummaryEntry validation.
    Coerces empty or string-null date/month fields to None for optional Pydantic fields.
    """
    if not isinstance(payload, dict):
        return payload
    for w in payload.get("weekly_entries") or []:
        if not isinstance(w, dict):
            continue
        for k in ("week_start_date", "week_end_date"):
            v = w.get(k)
            if v in ("", None, "null") or (
                isinstance(v, str) and not str(v).strip()
            ) or (isinstance(v, str) and str(v).strip().lower() in ("null", "none")):
                w[k] = None
        wl = w.get("week_label")
        if wl in ("", None, "null"):
            w["week_label"] = None
        elif isinstance(wl, str):
            w["week_label"] = wl.strip() or None
    for m in payload.get("monthly_entries") or []:
        if not isinstance(m, dict):
            continue
        mv = m.get("month")
        if mv in ("", None, "null") or (
            isinstance(mv, str) and str(mv).strip().lower() in ("null", "none", "")
        ):
            m["month"] = None
        ml = m.get("month_label")
        if ml in ("", None, "null"):
            m["month_label"] = None
        elif isinstance(ml, str):
            m["month_label"] = ml.strip() or None
    for proj in payload.get("daily_entries") or []:
        if not isinstance(proj, dict):
            continue
        for d in proj.get("daily_entries") or []:
            if not isinstance(d, dict):
                continue
            wv = d.get("work_date")
            if wv in ("", None, "null") or (
                isinstance(wv, str) and str(wv).strip().lower() in ("null", "none", "")
            ):
                d["work_date"] = None
            elif isinstance(wv, str):
                d["work_date"] = _coerce_date_str(wv)
            elif hasattr(wv, "isoformat"):
                try:
                    d["work_date"] = wv.isoformat()
                except Exception:
                    d["work_date"] = None
            dn = d.get("day_name")
            if dn in ("", None, "null"):
                d["day_name"] = None
            elif isinstance(dn, str):
                d["day_name"] = dn.strip() or None
    for key in ("start_date", "end_date"):
        v = payload.get(key)
        if v in ("", None, "null") or (
            isinstance(v, str) and str(v).strip().lower() in ("null", "none", "")
        ):
            payload[key] = None
    return payload


def build_llm_messages(raw_content: dict) -> list:
    system = SystemMessage(content=SYSTEM_PROMPT)

    has_text   = bool((raw_content.get("raw_text") or "").strip())
    has_images = bool(raw_content.get("page_images"))
    file_type = str(raw_content.get("file_type") or "").lower()
    zoom_hint = bool(raw_content.get("zoom_hint"))

    # For scanned/image-based PDFs, prefer vision path when rendered page images are available.
    # This matches the intent: if python text extraction is insufficient, use page images with the LLM.
    if file_type == "pdf" and has_images:
        prompt_text = (
            "Extract timesheet data from the following PDF page image(s). "
            "Use visible table/header/labels in the images as primary source and "
            "return only the JSON object as instructed. "
            "If dates are column headers and hours are in a row such as ST /Hr or Straight Time, "
            "output every column date (use 0.0 for '-', blank, or 0.00). "
            "Use printed Period / Start / End fields only for start_date and end_date; if only Ending Date exists, set end_date and leave start_date null. "
            "If the day grid lists only weekday names without calendar dates, output work_date null and day_name per row. "
            "For timesheet_type, use visible generic period words (weekly, week, monthly, month, daily, day, bi-weekly) — not date span alone."
        )
        if zoom_hint:
            prompt_text += " Treat these as zoomed images; read small text carefully row by row."
        rt = (raw_content.get("raw_text") or "").strip()
        if rt:
            # Vision path previously dropped PDF text; headers often say Weekly / Bi-Weekly / Monthly.
            cap = 20000
            snippet = rt if len(rt) <= cap else rt[:cap] + "\n... [truncated]"
            prompt_text += (
                "\n\nSupplementary text extracted from the PDF (use with the page images). "
                "If period type appears here or in the images, set timesheet_type exactly to "
                "Weekly, Bi-Weekly, or Monthly per system instructions:\n"
                f"--- EXTRACTED PDF TEXT ---\n{snippet}\n--- END EXTRACTED TEXT ---\n"
            )
        content_parts = [{"type": "text", "text": prompt_text}]
        for b64_img in raw_content["page_images"]:
            content_parts.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64_img}"}
            })
        human = HumanMessage(content=content_parts)

    elif has_text:
        # Always prefer text path — reliable, no vision confusion
        human = HumanMessage(content=(
            "Below is the raw extracted content from a timesheet document.\n"
            "Field labels may vary — use semantic understanding to map them correctly.\n\n"
            f"--- RAW DOCUMENT CONTENT ---\n{raw_content['raw_text']}\n--- END ---\n\n"
            "Return only the JSON object as instructed."
        ))

    elif has_images:
        # Pure image file (jpg, png, etc.) — no text extractable
        img_prompt = (
            "Extract timesheet data from the following image(s). Return only the JSON object as instructed. "
            "If headers, titles, or labels show period type Weekly, Bi-Weekly / Biweekly, or Monthly, "
            'set timesheet_type exactly to \"Weekly\", \"Bi-Weekly\", or \"Monthly\" (see system prompt). '
            "For columnar day grids, read the ST /Hr (or similar) row for every date column; use 0.0 for dashes or 0.00. "
            "Set start_date/end_date only from explicit Period or Start/End fields visible in the image. "
            "If the day table has only weekday names (Monday…) and no calendar dates per row, use daily_entries with "
            "work_date null and day_name set; leave start_date null when no start is printed (e.g. only Ending Date). "
            "Set timesheet_type from visible wording: weekly/week, monthly/month, daily/day, bi-weekly (not from date span alone)."
        )
        if zoom_hint:
            img_prompt += " These are zoomed images; read small text carefully and extract row-level details."
        content_parts = [{
            "type": "text",
            "text": img_prompt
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

    for proj in entries:
        for d in (proj.get("daily_entries") or []):
            if not _coerce_date_str(d.get("work_date")):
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


def _extract_declared_period_from_raw_text(text: str) -> tuple[str | None, str | None]:
    """
    Parse explicit reporting period from PDF/text layer (e.g. Fannie Mae style:
    'Period: 12/14/2025 to 12/27/2025'). Returns (start_iso, end_iso) or (None, None).
    Uses conservative patterns first to avoid random date pairs in the body text.
    """
    if not text or len(text.strip()) < 12:
        return None, None
    flat = re.sub(r"\s+", " ", text)

    patterns = [
        re.compile(
            r"period\s*[:#]?\s*(\d{1,2}/\d{1,2}/\d{4})\s*(?:to|through|–|-|—)\s*(\d{1,2}/\d{1,2}/\d{4})",
            re.I,
        ),
        re.compile(
            r"reporting\s+period\s*[:#]?\s*(\d{1,2}/\d{1,2}/\d{4})\s*(?:to|through|–|-|—)\s*(\d{1,2}/\d{1,2}/\d{4})",
            re.I,
        ),
        re.compile(
            r"time\s*sheet\s+period\s*[:#]?\s*(\d{1,2}/\d{1,2}/\d{4})\s*(?:to|through|–|-|—)\s*(\d{1,2}/\d{1,2}/\d{4})",
            re.I,
        ),
        re.compile(
            r"(\d{4}-\d{2}-\d{2})\s*(?:to|through|–|-|—)\s*(\d{4}-\d{2}-\d{2})",
            re.I,
        ),
    ]
    for pat in patterns:
        m = pat.search(flat)
        if not m:
            continue
        a = _coerce_date_str(m.group(1))
        b = _coerce_date_str(m.group(2))
        if a and b:
            return (a, b) if a <= b else (b, a)
    return None, None


def _extract_week_ending_single_date_from_raw_text(text: str) -> str | None:
    """
    Single printed week end anchor, e.g. 'Ending Date: 01/04/2026'.
    Parsed with _coerce_date_str (tries MM/DD before DD/MM for slash dates).
    """
    if not text or len(text.strip()) < 8:
        return None
    flat = re.sub(r"\s+", " ", text)
    patterns = [
        re.compile(
            r"ending\s+date\s*[:#]?\s*(\d{1,2}[/-]\d{1,2}[/-]\d{4})",
            re.I,
        ),
        re.compile(
            r"week\s+ending\s*[:#]?\s*(\d{1,2}[/-]\d{1,2}[/-]\d{4})",
            re.I,
        ),
    ]
    for pat in patterns:
        m = pat.search(flat)
        if not m:
            continue
        token = m.group(1).replace("-", "/")
        iso = _coerce_date_str(token)
        if iso:
            return iso
    return None


def _apply_week_ending_anchor_from_raw_text(out: dict, raw_text: str) -> None:
    """
    When raw text names an ending date (e.g. 'Ending Date: 01/04/2026'), set top-level
    end_date only. Do not infer start_date from week math — documents often omit start.
    """
    if not (raw_text or "").strip():
        return
    if out.get("weekly_entries"):
        return
    ts = str(out.get("timesheet_type") or "").lower()
    if "bi-weekly" in ts or "biweekly" in ts:
        return
    if "week" not in ts:
        return

    end_decl = _extract_week_ending_single_date_from_raw_text(raw_text)
    if not end_decl:
        return
    out["end_date"] = end_decl


def _coerce_date_str(value: Any) -> str | None:
    """Parse common date formats and return ISO date string."""
    from datetime import datetime

    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None

    # Common formats seen in timesheets.
    formats = [
        "%Y-%m-%d",
        "%m/%d/%Y",
        "%m-%d-%Y",
        "%d/%m/%Y",
        "%d-%m-%Y",
        "%b %d, %Y",
        "%B %d, %Y",
    ]
    for fmt in formats:
        try:
            return datetime.strptime(s, fmt).date().isoformat()
        except Exception:
            continue

    # Last chance: already ISO-like.
    try:
        from datetime import date

        return date.fromisoformat(s).isoformat()
    except Exception:
        return None


def has_day_only_weekday_rows(payload: dict) -> bool:
    """
    True when daily_entries exist, no row has a calendar work_date, and at least one
    row uses day_name (weekday label only — document had no per-row dates).
    """
    days: list[dict] = []
    for proj in (payload.get("daily_entries") or []):
        for day in (proj.get("daily_entries") or []):
            if isinstance(day, dict):
                days.append(day)
    if not days:
        return False
    for day in days:
        if _coerce_date_str(day.get("work_date")):
            return False
    return any(str(day.get("day_name") or "").strip() for day in days)


def _infer_period_from_daily_entries(result_dict: dict) -> dict:
    """
    If top-level start/end are missing, derive from extracted day-level dates.
    Also normalize alternate date keys (date/day/entry_date/time_date) to work_date.
    """
    start = result_dict.get("start_date")
    end = result_dict.get("end_date")

    all_dates: list[str] = []
    date_keys = ("work_date", "date", "day", "entry_date", "time_date")

    for proj in (result_dict.get("daily_entries") or []):
        days = proj.get("daily_entries") or []
        for day in days:
            if not isinstance(day, dict):
                continue
            found_iso = None
            for k in date_keys:
                if k in day:
                    found_iso = _coerce_date_str(day.get(k))
                    if found_iso:
                        break
            if found_iso:
                # Ensure schema-compatible key exists in parsed payload.
                day["work_date"] = found_iso
                all_dates.append(found_iso)

    if all_dates and not has_day_only_weekday_rows(result_dict):
        all_dates = sorted(set(all_dates))
        if not start:
            result_dict["start_date"] = all_dates[0]
        if not end:
            result_dict["end_date"] = all_dates[-1]
    return result_dict


def _infer_period_from_images_with_llm(raw_content: dict, llm: ChatBedrock) -> tuple[str | None, str | None]:
    """
    Secondary fallback for scanned/image PDFs when top-level dates are missing.
    Ask the vision model for visible day dates and derive period bounds.
    """
    if not raw_content.get("page_images"):
        return None, None

    prompt = (
        "Extract visible work dates from this timesheet image and return strict JSON only.\n"
        "Output format:\n"
        "{\n"
        '  "daily_dates": ["YYYY-MM-DD", "..."]\n'
        "}\n"
        "Rules:\n"
        "- Include only dates clearly visible in table rows.\n"
        "- Do not infer missing dates.\n"
        "- If no date is readable, return an empty array."
    )
    content_parts = [{"type": "text", "text": prompt}]
    for b64_img in raw_content["page_images"]:
        content_parts.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64_img}"},
            }
        )

    try:
        parser = JsonOutputParser()
        resp = llm.invoke([HumanMessage(content=content_parts)])
        parsed = parser.parse(resp.content if hasattr(resp, "content") else str(resp))
        dates = []
        for d in (parsed.get("daily_dates") or []):
            iso = _coerce_date_str(d)
            if iso:
                dates.append(iso)
        if not dates:
            return None, None
        dates = sorted(set(dates))
        return dates[0], dates[-1]
    except Exception:
        return None, None


def _extract_day_rows_from_images_with_llm(raw_content: dict, llm: ChatBedrock) -> list[dict]:
    """
    Focused fallback for image/grid documents: extract row-level hours with calendar
    dates when visible, otherwise weekday labels only.
    Returns rows as {"work_date": iso | null, "day_name": str | null, "hours_worked": float}.
    """
    if not raw_content.get("page_images"):
        return []

    prompt = (
        "Extract per-day hours from this timesheet image.\n"
        "Return strict JSON only in this format:\n"
        "{\n"
        '  "rows": [\n'
        '    {"work_date":"YYYY-MM-DD","day_name":null,"hours_worked":8.0},\n'
        '    {"work_date":null,"day_name":"Monday","hours_worked":8.0}\n'
        "  ]\n"
        "}\n"
        "Rules:\n"
        "- If each row shows a calendar date (or column headers are dates), set work_date (YYYY-MM-DD). "
        "If weekday text is also visible (Mon/Tue/.../Monday), include day_name too.\n"
        "- If rows show ONLY weekday names (Monday, Tuesday, …) with NO calendar dates in the table, set work_date null "
        "and day_name to the visible weekday; do NOT invent dates from Ending Date or other headers.\n"
        "- If dates are COLUMN HEADERS and hours are in a row such as 'ST /Hr', 'Straight Time', "
        "or 'Billable Total', emit one row per column date using that hours row (not only days with positive hours).\n"
        "- Map dash '-', blank, or non-work markers to hours_worked 0.0 when the column date is visible.\n"
        "- Include explicit 0.00 cells as 0.0.\n"
        "- Also read any printed Period / date range line and include every day in that span that appears as a column.\n"
        "- Do not invent dates that are not shown as headers or row labels."
    )
    content_parts = [{"type": "text", "text": prompt}]
    for b64_img in raw_content["page_images"]:
        content_parts.append(
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_img}"}}
        )

    try:
        parser = JsonOutputParser()
        resp = llm.invoke([HumanMessage(content=content_parts)])
        parsed = parser.parse(resp.content if hasattr(resp, "content") else str(resp))
        rows: list[dict] = []
        for r in (parsed.get("rows") or []):
            if not isinstance(r, dict):
                continue
            wd = _coerce_date_str(r.get("work_date") or r.get("date"))
            dn = (str(r.get("day_name") or r.get("weekday") or "").strip() or None)
            if not wd and not dn:
                continue
            try:
                hv = float(r.get("hours_worked"))
            except Exception:
                continue
            if hv < 0 or hv > 24:
                continue
            rows.append(
                {
                    "work_date": wd,
                    "day_name": dn,
                    "hours_worked": round(hv, 2),
                }
            )

        dated = [rr for rr in rows if rr.get("work_date")]
        if dated:
            best: dict[str, dict] = {}
            for rr in dated:
                d = str(rr["work_date"])
                cur = best.get(d)
                rr_day = (rr.get("day_name") or "").strip() or None
                if not cur:
                    best[d] = {"hours_worked": rr["hours_worked"], "day_name": rr_day}
                    continue
                if rr["hours_worked"] > float(cur.get("hours_worked", 0.0)):
                    cur["hours_worked"] = rr["hours_worked"]
                if (not cur.get("day_name")) and rr_day:
                    cur["day_name"] = rr_day
            return [
                {
                    "work_date": d,
                    "day_name": (
                        best[d].get("day_name")
                        or date.fromisoformat(d).strftime("%a")
                    ),
                    "hours_worked": float(best[d].get("hours_worked", 0.0)),
                }
                for d in sorted(best.keys())
            ]
        # Weekday-only rows: preserve order, dedupe by day_name keeping max hours
        order: list[str] = []
        best_dn: dict[str, float] = {}
        for rr in rows:
            key = (rr.get("day_name") or "").strip()
            if not key:
                continue
            if key not in best_dn:
                order.append(key)
            best_dn[key] = max(best_dn.get(key, 0.0), rr["hours_worked"])
        return [
            {"work_date": None, "day_name": k, "hours_worked": best_dn[k]}
            for k in order
        ]
    except Exception:
        return []


def _extract_period_rows_from_images_with_llm(raw_content: dict, llm: ChatBedrock) -> dict:
    """
    Extract week/month period-total rows from grid-like image documents.
    Returns:
      {
        "weekly_entries": [{"week_start_date":"YYYY-MM-DD","week_end_date":"YYYY-MM-DD","total_hours":40.0}],
        "monthly_entries": [{"month":"YYYY-MM","total_hours":160.0}]
      }
    """
    if not raw_content.get("page_images"):
        return {"weekly_entries": [], "monthly_entries": []}

    def _run_once(page_images: list[str], zoom_hint: bool = False) -> dict:
        prompt = (
            "From this timesheet image, extract visible period-total rows.\n"
            "Examples of period rows:\n"
            "- week(start_date - end_date) with total hours\n"
            "- month(start_date - end_date) with total hours\n"
            "Return STRICT JSON only:\n"
            "{\n"
            '  "weekly_entries": [\n'
            '    {"week_start_date":"YYYY-MM-DD","week_end_date":"YYYY-MM-DD","total_hours":40.0}\n'
            "  ],\n"
            '  "monthly_entries": [\n'
            '    {"month":"YYYY-MM","total_hours":160.0}\n'
            "  ]\n"
            "}\n"
            "Rules:\n"
            "- Include only rows clearly visible in the image.\n"
            "- Normalize dates to YYYY-MM-DD.\n"
            "- month must be YYYY-MM.\n"
            "- For each week row, use the start/end dates EXACTLY as printed (week may start Sunday, Monday, or other); "
            "do NOT rewrite to ISO Monday–Sunday weeks.\n"
            "- Do not infer missing rows."
        )
        if zoom_hint:
            prompt += " These are zoomed images; read small text carefully."
        content_parts = [{"type": "text", "text": prompt}]
        for b64_img in page_images:
            content_parts.append(
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_img}"}}
            )

        parser = JsonOutputParser()
        resp = llm.invoke([HumanMessage(content=content_parts)])
        parsed = parser.parse(resp.content if hasattr(resp, "content") else str(resp))

        weekly_src = parsed.get("weekly_entries") or []
        monthly_src = parsed.get("monthly_entries") or []

        weekly_out = []
        for w in weekly_src:
            if not isinstance(w, dict):
                continue
            ws = _coerce_date_str(w.get("week_start_date"))
            we = _coerce_date_str(w.get("week_end_date"))
            try:
                th = float(w.get("total_hours"))
            except Exception:
                continue
            if not ws or not we or th < 0:
                continue
            weekly_out.append({"week_start_date": ws, "week_end_date": we, "total_hours": round(th, 2)})

        monthly_out = []
        for m in monthly_src:
            if not isinstance(m, dict):
                continue
            month_key = str(m.get("month") or "").strip()
            if not (len(month_key) == 7 and month_key[4] == "-"):
                continue
            try:
                _y = int(month_key[:4])
                _m = int(month_key[5:7])
                th = float(m.get("total_hours"))
            except Exception:
                continue
            if not (1 <= _m <= 12) or th < 0:
                continue
            monthly_out.append({"month": month_key, "total_hours": round(th, 2)})

        return {"weekly_entries": weekly_out, "monthly_entries": monthly_out}

    def _consensus(p1: dict, p2: dict) -> dict:
        """
        Strict anti-hallucination merge:
        - Keep only rows present in BOTH passes.
        - If same period has different totals across passes, drop that row.
        """
        wk1: dict[tuple[str, str], float] = {}
        wk2: dict[tuple[str, str], float] = {}
        for w in (p1.get("weekly_entries") or []):
            try:
                k = (str(w.get("week_start_date")), str(w.get("week_end_date")))
                wk1[k] = round(float(w.get("total_hours")), 2)
            except Exception:
                continue
        for w in (p2.get("weekly_entries") or []):
            try:
                k = (str(w.get("week_start_date")), str(w.get("week_end_date")))
                wk2[k] = round(float(w.get("total_hours")), 2)
            except Exception:
                continue

        weekly_out = []
        for k in sorted(set(wk1.keys()).intersection(wk2.keys())):
            t1 = wk1[k]
            t2 = wk2[k]
            if abs(t1 - t2) > 0.01:
                continue
            weekly_out.append(
                {"week_start_date": k[0], "week_end_date": k[1], "total_hours": t1}
            )

        mo1: dict[str, float] = {}
        mo2: dict[str, float] = {}
        for m in (p1.get("monthly_entries") or []):
            try:
                k = str(m.get("month"))
                mo1[k] = round(float(m.get("total_hours")), 2)
            except Exception:
                continue
        for m in (p2.get("monthly_entries") or []):
            try:
                k = str(m.get("month"))
                mo2[k] = round(float(m.get("total_hours")), 2)
            except Exception:
                continue

        monthly_out = []
        for k in sorted(set(mo1.keys()).intersection(mo2.keys())):
            t1 = mo1[k]
            t2 = mo2[k]
            if abs(t1 - t2) > 0.01:
                continue
            monthly_out.append({"month": k, "total_hours": t1})

        return {"weekly_entries": weekly_out, "monthly_entries": monthly_out}

    try:
        base_images = raw_content.get("page_images") or []
        pass1 = _run_once(base_images, zoom_hint=False)
        pass2 = _run_once(_upscale_page_images_b64(base_images), zoom_hint=True)
        agreed = _consensus(pass1, pass2)
        return agreed
    except Exception:
        return {"weekly_entries": [], "monthly_entries": []}


def _period_span_days(start: Any, end: Any) -> int | None:
    try:
        from datetime import date

        s = date.fromisoformat(str(start))
        e = date.fromisoformat(str(end))
        return (e - s).days + 1
    except Exception:
        return None


def _critical_missing_count(payload: dict) -> int:
    missing = 0
    for k in ("employee_name", "client_name", "vendor_name"):
        if not payload.get(k):
            missing += 1
    if not (payload.get("daily_entries") or []):
        missing += 1
    return missing


# Bi-weekly detection: \bweekly\b incorrectly matches the tail of "bi-weekly" / "Bi-weekly Total".
_BIWEEKLY_DETECT_PATTERNS: tuple[str, ...] = (
    r"\bbiweekly\b",
    r"\bbi\s*[-\u2013\u2014\u2212]\s*weekly\b",
    r"\bbi\s*[-\u2013\u2014\u2212]\s*week\b",
    r"\bbi[\s_-]+weekly\b",
    r"\bbi[\s_-]+week\b",
    r"\bbi[\s_-]*week\b",
)


def _text_mentions_biweekly(t: str) -> bool:
    """
    True if text clearly indicates bi-weekly (any common spelling/dash), so we do not
    classify it as plain Weekly.
    """
    if not t or not str(t).strip():
        return False
    s = str(t).lower()
    return any(re.search(p, s) for p in _BIWEEKLY_DETECT_PATTERNS)


def _strip_biweekly_spans(s: str) -> str:
    """Remove bi-weekly phrases so \\bweekly\\b is not matched inside them."""
    x = str(s).lower()
    for p in _BIWEEKLY_DETECT_PATTERNS:
        x = re.sub(p, " ", x)
    return x


def _infer_timesheet_type_from_text(text: str) -> str | None:
    """
    Detect period wording from extracted text using generic keywords only (weekly, week,
    monthly, month, daily, day, bi-weekly, etc.). No vendor- or product-specific phrases.

    Bi-Weekly is detected before Weekly so 'Bi-weekly Total' is not misread as Weekly.
    """
    if not text or not str(text).strip():
        return None
    t = str(text).lower()

    if _text_mentions_biweekly(t):
        return "Bi-Weekly"

    if (
        re.search(r"\bmonthly\b", t)
        or re.search(r"\bmonth\s+wise\b", t)
        or re.search(r"\bper\s+month\b", t)
        or re.search(r"\bthis\s+month\b", t)
        or re.search(r"\bmonth\s+total\b", t)
        or re.search(r"\bmonth\s+period\b", t)
    ):
        return "Monthly"
    if re.search(r"(?<![a-z])\bmonth\b(?![a-z])", t):
        return "Monthly"

    tw = _strip_biweekly_spans(t)
    if (
        re.search(r"\bweekly\b", tw)
        or re.search(r"\bweek\s+wise\b", tw)
        or re.search(r"\bper\s+week\b", tw)
        or re.search(r"\bthis\s+week\b", tw)
        or re.search(r"\bweek\s+total\b", tw)
        or re.search(r"\bweek\s+ending\b", tw)
        or re.search(r"\bweek\s+of\b", tw)
    ):
        return "Weekly"
    if re.search(r"(?<![a-z])\bweek\b(?![a-z])", tw):
        return "Weekly"

    if (
        re.search(r"\bdaily\b", t)
        or re.search(r"\bday\s+wise\b", t)
        or re.search(r"\bper\s+day\b", t)
        or re.search(r"\bday\s+total\b", t)
        or re.search(r"\beach\s+day\b", t)
    ):
        return "Daily"
    if re.search(r"(?<![a-z])\bday\b(?![a-z])", t):
        return "Daily"

    return None


def _canonicalize_timesheet_type(val: Any) -> str | None:
    """Map LLM or noisy strings to Weekly | Bi-Weekly | Monthly | Daily when clearly intended."""
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    low = s.lower()
    if _text_mentions_biweekly(low):
        return "Bi-Weekly"
    if "monthly" in low or low in ("month", "per month"):
        return "Monthly"
    if re.search(r"\bweekly\b", low) or low == "week":
        return "Weekly"
    if "daily" in low or low == "day":
        return "Daily"
    return s


def _apply_timesheet_type_rules(out: dict, raw_content: dict) -> None:
    """
    Prefer explicit wording from raw_text when present; otherwise normalize LLM output.
    Mutates out in place.
    """
    text = raw_content.get("raw_text") or ""
    inferred = _infer_timesheet_type_from_text(text)
    if inferred:
        out["timesheet_type"] = inferred
        return
    cur = out.get("timesheet_type")
    canon = _canonicalize_timesheet_type(cur)
    if canon:
        out["timesheet_type"] = canon


def _sanitize_party_fields(out: dict, raw_content: dict) -> None:
    """
    Guardrail: prevent clearly non-party labels from being used as client/vendor names.
    These values commonly appear in timesheet grids/status areas and are frequent LLM
    misclassifications on UI screenshots.
    """
    bad_tokens = {
        "vacation",
        "personal",
        "sick",
        "sick family",
        "holiday",
        "processed",
        "approved",
        "submitted",
        "charges",
        "total",
        "total time",
        "time worked",
        "day in",
        "day out",
        "lunch in",
        "lunch out",
    }
    txt = str(raw_content.get("raw_text") or "").lower()
    eqf = list(out.get("extraction_quality_flags") or [])
    compact_txt = re.sub(r"\s+", " ", txt)

    def _tokenize(s: str) -> list[str]:
        tokens = re.findall(r"[a-z0-9]+", s.lower())
        return [t for t in tokens if len(t) >= 3]

    def _is_plausibly_present_in_text(candidate: str, text: str) -> bool:
        """
        Conservative fuzzy check to tolerate OCR noise and minor truncation while
        still blocking hallucinated party names.
        """
        if not candidate or not text:
            return False
        cand = re.sub(r"\s+", " ", candidate.strip().lower())
        body = re.sub(r"\s+", " ", text.strip().lower())
        if not cand or not body:
            return False
        if cand in body:
            return True

        cand_tokens = _tokenize(cand)
        text_tokens = set(_tokenize(body))
        if not cand_tokens or not text_tokens:
            return False

        overlap = sum(1 for t in cand_tokens if t in text_tokens)
        overlap_ratio = overlap / max(1, len(cand_tokens))
        if overlap >= 2 and overlap_ratio >= 0.6:
            return True

        if len(cand) >= 8:
            ratio = difflib.SequenceMatcher(None, cand, body).ratio()
            if ratio >= 0.86:
                return True
        return False

    for fld in ("client_name", "vendor_name"):
        v = out.get(fld)
        if not isinstance(v, str):
            continue
        vv = re.sub(r"\s+", " ", v.strip().lower())
        if not vv:
            out[fld] = None
            continue
        if vv in bad_tokens:
            out[fld] = None
            flag = f"{fld}_cleared_non_party_label"
            if flag not in eqf:
                eqf.append(flag)
            continue
        # If text exists, require the chosen value to be present in text for
        # identity fields. Prefer null over hallucinated party names.
        if txt:
            if not _is_plausibly_present_in_text(vv, compact_txt):
                out[fld] = None
                flag = f"{fld}_cleared_not_in_text"
                if flag not in eqf:
                    eqf.append(flag)

    if eqf:
        out["extraction_quality_flags"] = eqf


def _identity_region_candidates_from_image(b64_img: str) -> list[str]:
    """
    Build candidate regions likely to contain identity fields:
    full page, header band, and footer band.
    """
    out: list[str] = []
    try:
        pil = _pil_from_b64_png(b64_img).convert("RGB")
        w, h = pil.size
        out.append(_b64_png_from_pil(pil))
        top_h = max(120, int(h * 0.22))
        bottom_h = max(120, int(h * 0.18))
        top = pil.crop((0, 0, w, min(h, top_h)))
        bottom = pil.crop((0, max(0, h - bottom_h), w, h))
        out.append(_b64_png_from_pil(top))
        out.append(_b64_png_from_pil(bottom))
    except Exception:
        out.append(b64_img)
    return out


def _clean_identity_name(v: Any, *, person_only: bool = False) -> str | None:
    if not isinstance(v, str):
        return None
    s = re.sub(r"\s+", " ", v.strip())
    if not s:
        return None
    if person_only:
        if re.fullmatch(r"[A-Za-z][A-Za-z .'-]{2,80}", s) and len(s.split()) >= 2:
            return s
        return None
    if len(s) < 2 or len(s) > 120:
        return None
    return s


def _recover_identity_fields_from_image_regions(raw_content: dict, llm: ChatBedrock) -> dict:
    """
    Recover identity fields from UI screenshots where values may appear in header,
    footer, letterhead, or body.
    """
    page_images = raw_content.get("page_images") or []
    if not page_images:
        return {}

    first = page_images[0]
    region_candidates = _identity_region_candidates_from_image(first)
    try:
        upscaled = _upscale_page_images_b64(region_candidates, scale=2.2, max_side=3600)
        candidates = region_candidates + upscaled
    except Exception:
        candidates = region_candidates

    prompt = (
        "Extract identity fields from this timesheet image region.\n"
        "Return strict JSON only:\n"
        "{\"employee_name\": string|null, \"client_name\": string|null, \"vendor_name\": string|null}\n"
        "Rules:\n"
        "- Read header, footer, letterhead, and body if visible.\n"
        "- employee_name should be a person's display/full name.\n"
        "- client_name/vendor_name should be organization/company names.\n"
        "- Ignore app/site chrome words (SharePoint, Home, Views, Edit, Search).\n"
        "- Ignore status/action words (Approved, Processed, Submitted).\n"
        "- If uncertain, return null."
    )
    parser = JsonOutputParser()
    best = {"employee_name": None, "client_name": None, "vendor_name": None}

    for b64_img in candidates:
        try:
            parts = [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_img}"}},
            ]
            resp = llm.invoke([HumanMessage(content=parts)])
            parsed = parser.parse(resp.content if hasattr(resp, "content") else str(resp))
            if not isinstance(parsed, dict):
                continue

            emp = _clean_identity_name(parsed.get("employee_name"), person_only=True)
            cli = _clean_identity_name(parsed.get("client_name"), person_only=False)
            ven = _clean_identity_name(parsed.get("vendor_name"), person_only=False)
            if emp and not best["employee_name"]:
                best["employee_name"] = emp
            if cli and not best["client_name"]:
                best["client_name"] = cli
            if ven and not best["vendor_name"]:
                best["vendor_name"] = ven
            if best["employee_name"] and best["client_name"] and best["vendor_name"]:
                break
        except Exception:
            continue
    return best


def _postprocess_dates(payload: dict, raw_content: dict, llm: ChatBedrock) -> dict:
    out = _infer_period_from_daily_entries(payload)
    _apply_timesheet_type_rules(out, raw_content)
    if bool(raw_content.get("page_images")):
        recovered = _recover_identity_fields_from_image_regions(raw_content, llm)
        eqf = list(out.get("extraction_quality_flags") or [])
        if (not (out.get("employee_name") or "").strip()) and recovered.get("employee_name"):
            out["employee_name"] = recovered["employee_name"]
            if "employee_name_recovered_from_image_regions" not in eqf:
                eqf.append("employee_name_recovered_from_image_regions")
        if (not (out.get("client_name") or "").strip()) and recovered.get("client_name"):
            out["client_name"] = recovered["client_name"]
            if "client_name_recovered_from_image_regions" not in eqf:
                eqf.append("client_name_recovered_from_image_regions")
        if (not (out.get("vendor_name") or "").strip()) and recovered.get("vendor_name"):
            out["vendor_name"] = recovered["vendor_name"]
            if "vendor_name_recovered_from_image_regions" not in eqf:
                eqf.append("vendor_name_recovered_from_image_regions")
        if eqf:
            out["extraction_quality_flags"] = eqf
    _sanitize_party_fields(out, raw_content)

    has_images = bool(raw_content.get("page_images"))
    no_day_rows = not bool(out.get("daily_entries"))
    ts_type = str(out.get("timesheet_type") or "").strip().lower()
    span = _period_span_days(out.get("start_date"), out.get("end_date"))
    suspicious_weekly_period = ts_type in ("weekly", "bi-weekly", "biweekly") and (span is None or span > 14)

    day_only = has_day_only_weekday_rows(out)

    # For image-based inputs, derive period bounds from visible calendar dates only.
    # Skip when rows are weekday-label-only (no fabricated calendar range).
    if (
        has_images
        and (not day_only)
        and (
            not out.get("start_date")
            or not out.get("end_date")
            or no_day_rows
            or suspicious_weekly_period
        )
    ):
        s2, e2 = _infer_period_from_images_with_llm(raw_content, llm)
        if s2:
            out["start_date"] = s2
        if e2:
            out["end_date"] = e2

    day_only = has_day_only_weekday_rows(out)

    if has_images and no_day_rows:
        rows = _extract_day_rows_from_images_with_llm(raw_content, llm)
        # Accept day-row fallback only when rows look credible (avoid noisy 0-hour artifacts).
        has_positive = any(float(r.get("hours_worked", 0.0)) > 0 for r in rows)
        if rows and len(rows) >= 3 and has_positive:
            out["daily_entries"] = [
                {
                    "project_name": None,
                    "billing_type": None,
                    "daily_entries": rows,
                }
            ]
            w0 = _coerce_date_str(rows[0].get("work_date"))
            w1 = _coerce_date_str(rows[-1].get("work_date"))
            if w0 and not out.get("start_date"):
                out["start_date"] = w0
            if w1 and not out.get("end_date"):
                out["end_date"] = w1
            if out.get("total_hours") in (None, ""):
                out["total_hours"] = round(sum(r["hours_worked"] for r in rows), 2)

    # If daily rows are still not available on image/grid docs, try extracting period rows.
    # This handles patterns like:
    #   week(start-end) 8h
    #   week(start-end) 20h
    if has_images and not (out.get("daily_entries") or []):
        period_rows = _extract_period_rows_from_images_with_llm(raw_content, llm)
        if period_rows.get("weekly_entries"):
            out["weekly_entries"] = period_rows["weekly_entries"]
        if period_rows.get("monthly_entries"):
            out["monthly_entries"] = period_rows["monthly_entries"]
        if out.get("total_hours") in (None, ""):
            total_from_periods = 0.0
            for w in out.get("weekly_entries") or []:
                total_from_periods += float(w.get("total_hours") or 0.0)
            for m in out.get("monthly_entries") or []:
                total_from_periods += float(m.get("total_hours") or 0.0)
            if total_from_periods > 0:
                out["total_hours"] = round(total_from_periods, 2)

    has_period_rows = bool(out.get("weekly_entries") or out.get("monthly_entries"))

    # If we already have period rows (week/month totals), keep day-wise empty unless
    # credible day-level rows were explicitly extracted.
    if not has_period_rows:
        out = _add_period_summaries(out)
    else:
        out["daily_entries"] = out.get("daily_entries") or []

    out = _normalize_period_bounds(out)

    # Explicit period in document text (common on columnar vendor timesheets) overrides
    # narrowed bounds when the model only returned days with positive hours.
    hdr_s, hdr_e = _extract_declared_period_from_raw_text(raw_content.get("raw_text") or "")
    if hdr_s and hdr_e and not has_day_only_weekday_rows(out):
        out["start_date"] = hdr_s
        out["end_date"] = hdr_e
    else:
        _apply_week_ending_anchor_from_raw_text(out, raw_content.get("raw_text") or "")

    # When we have a declared range and at least one day row, pad missing dates with 0.0
    # so the grid matches the printed period (zeros and weekend dashes).
    if (
        not has_period_rows
        and (out.get("daily_entries") or [])
        and out.get("start_date")
        and out.get("end_date")
    ):
        out = fill_missing_days(out)

    _reconcile_total_hours_with_daily_grid(out, raw_content.get("raw_text") or "")

    if has_day_only_weekday_rows(out):
        # Weekday-only rows must not produce inferred calendar ranges.
        # Keep date values only when explicitly present in document text.
        raw_txt = raw_content.get("raw_text") or ""
        d_s, d_e = _extract_declared_period_from_raw_text(raw_txt)
        wk_end = _extract_week_ending_single_date_from_raw_text(raw_txt)
        if d_s and d_e:
            out["start_date"] = d_s
            out["end_date"] = d_e
        else:
            out["start_date"] = None
            out["end_date"] = wk_end or None

    return out


_TOTAL_HOURS_RECONCILE_EPS = 0.05


def _calculate_total_from_daily_entries(out: dict) -> float | None:
    """Calculate total hours from extracted daily_entries only."""
    entries = out.get("daily_entries") or []
    if not entries:
        return None

    if has_day_only_weekday_rows(out):
        total = 0.0
        has_any = False
        for proj in entries:
            for d in (proj.get("daily_entries") or []):
                try:
                    hv = float(d.get("hours_worked"))
                except Exception:
                    continue
                total += max(0.0, min(24.0, hv))
                has_any = True
        return round(total, 2) if has_any else None

    flat = _flatten_day_rows(out)
    if not flat:
        return None

    start = _coerce_date_str(out.get("start_date"))
    end = _coerce_date_str(out.get("end_date"))
    if start and end:
        try:
            from datetime import date
            sd = date.fromisoformat(start)
            ed = date.fromisoformat(end)
            total = sum(
                r["hours_worked"]
                for r in flat
                if sd <= date.fromisoformat(r["work_date"]) <= ed
            )
            return round(total, 2)
        except Exception:
            pass
    return round(sum(r["hours_worked"] for r in flat), 2)


def _raw_text_mentions_total_hours(raw_text: str, total_hours: float | None) -> bool:
    """Best-effort check whether total_hours appears explicitly in text layer."""
    if total_hours is None:
        return False
    txt = (raw_text or "").lower()
    if not txt.strip():
        return False
    if not re.search(r"\b(total\s*(hours?|time)|hours?\s*total)\b", txt):
        return False

    candidates = {
        f"{total_hours:g}".lower(),
        f"{total_hours:.1f}".lower(),
        f"{total_hours:.2f}".lower(),
    }
    txt_compact = re.sub(r"[,\s]", "", txt)
    for c in candidates:
        cc = re.sub(r"[,\s]", "", c)
        if cc and cc in txt_compact:
            return True
    return False


def _reconcile_total_hours_with_daily_grid(out: dict, raw_text: str) -> None:
    """
    Strict rule:
    - If total_hours is not explicitly written, compute only from daily_entries.
    - If calculation is not possible, keep null.
    """
    if out.get("weekly_entries") or out.get("monthly_entries"):
        return

    calc_total = _calculate_total_from_daily_entries(out)
    th = out.get("total_hours")
    try:
        th_f = float(th) if th is not None and th != "" else None
    except (TypeError, ValueError):
        th_f = None

    explicit = _raw_text_mentions_total_hours(raw_text, th_f)

    if th_f is None:
        if calc_total is not None:
            out["total_hours"] = calc_total
        return

    if calc_total is None:
        return

    if (not explicit) and abs(th_f - calc_total) > _TOTAL_HOURS_RECONCILE_EPS:
        out["total_hours"] = calc_total


def _flatten_day_rows(payload: dict) -> list[dict]:
    rows: list[dict] = []
    for proj in (payload.get("daily_entries") or []):
        for day in (proj.get("daily_entries") or []):
            wd = _coerce_date_str(day.get("work_date"))
            if not wd:
                continue
            try:
                hv = float(day.get("hours_worked"))
            except Exception:
                hv = 0.0
            rows.append({"work_date": wd, "hours_worked": max(0.0, min(24.0, hv))})
    # aggregate by date
    agg: dict[str, float] = {}
    for r in rows:
        agg[r["work_date"]] = round(agg.get(r["work_date"], 0.0) + r["hours_worked"], 2)
    return [{"work_date": d, "hours_worked": agg[d]} for d in sorted(agg.keys())]


def _add_period_summaries(payload: dict) -> dict:
    """
    Derive month rollups from day rows when timesheet_type is monthly.

    Never synthesize weekly_entries from daily rows: employers use different week
    boundaries (Sunday start, Monday start, custom pay periods). Those dates must
    come only from the document — main LLM extraction or period-row vision fallback.
    """
    from datetime import date

    rows = _flatten_day_rows(payload)
    ts_type = str(payload.get("timesheet_type") or "").strip().lower()

    if not rows:
        payload["monthly_entries"] = []
        if not (payload.get("weekly_entries") or []):
            payload["weekly_entries"] = []
        return payload

    month_map: dict[str, float] = {}
    for r in rows:
        d = date.fromisoformat(r["work_date"])
        month_key = f"{d.year:04d}-{d.month:02d}"
        month_map[month_key] = round(month_map.get(month_key, 0.0) + r["hours_worked"], 2)

    if "month" in ts_type:
        payload["monthly_entries"] = [
            {"month": m, "total_hours": month_map[m]}
            for m in sorted(month_map.keys())
        ]
        payload["weekly_entries"] = []
    elif "week" in ts_type:
        payload["monthly_entries"] = []
        payload["weekly_entries"] = list(payload.get("weekly_entries") or [])
    else:
        payload["weekly_entries"] = []
        payload["monthly_entries"] = []
    return payload


def _normalize_period_bounds(payload: dict) -> dict:
    """
    Set top-level start_date/end_date for the reporting period.

    When day-level rows exist, widen bounds to include BOTH the min/max of extracted
    work_date values AND any start_date/end_date the LLM already set (e.g. from a
    printed Period line). Otherwise sparse extraction (only positive-hour days) shrinks
    the range incorrectly.
    """
    from datetime import date, timedelta

    if has_day_only_weekday_rows(payload):
        return payload

    flat = _flatten_day_rows(payload)
    day_dates_set: set[str] = set()
    for r in flat:
        d = _coerce_date_str(r.get("work_date"))
        if d:
            day_dates_set.add(d)
    day_dates = sorted(day_dates_set)
    if day_dates:
        cand_s = [day_dates[0]]
        cand_e = [day_dates[-1]]
        ps = _coerce_date_str(payload.get("start_date"))
        pe = _coerce_date_str(payload.get("end_date"))
        if ps:
            cand_s.append(ps)
        if pe:
            cand_e.append(pe)
        payload["start_date"] = min(cand_s)
        payload["end_date"] = max(cand_e)
        return payload

    starts: list[str] = []
    ends: list[str] = []

    for m in (payload.get("monthly_entries") or []):
        month_key = str((m or {}).get("month") or "").strip()
        if len(month_key) == 7 and month_key[4] == "-":
            try:
                y = int(month_key[:4])
                mo = int(month_key[5:7])
                first = date(y, mo, 1)
                if mo == 12:
                    next_month = date(y + 1, 1, 1)
                else:
                    next_month = date(y, mo + 1, 1)
                last = next_month - timedelta(days=1)
                starts.append(first.isoformat())
                ends.append(last.isoformat())
            except Exception:
                pass

    if starts:
        payload["start_date"] = sorted(starts)[0]
        payload["end_date"] = sorted(ends)[-1]
        return payload

    for w in (payload.get("weekly_entries") or []):
        ws = _coerce_date_str((w or {}).get("week_start_date"))
        we = _coerce_date_str((w or {}).get("week_end_date"))
        if ws:
            starts.append(ws)
        if we:
            ends.append(we)

    if starts:
        payload["start_date"] = sorted(starts)[0]
    if ends:
        payload["end_date"] = sorted(ends)[-1]
    return payload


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

    def _sanitize_hours(result: dict) -> dict:
        """
        Best-effort repair for invalid model outputs to satisfy schema constraints.
        If hours_worked exceeds 24 or is non-numeric, coerce to 0.0.
        """
        try:
            projects = result.get("daily_entries") or []
            for proj in projects:
                days = proj.get("daily_entries") or []
                for d in days:
                    hv = d.get("hours_worked", 0.0)
                    try:
                        hv_f = float(hv)
                    except Exception:
                        hv_f = 0.0
                    if hv_f < 0 or hv_f > 24:
                        d["hours_worked"] = 0.0
                    else:
                        d["hours_worked"] = hv_f
        except Exception:
            # If anything goes sideways, return as-is (validation will still fail and surface)
            return result
        return result

    # Primary path: strict structured output
    try:
        result = structured_llm.invoke(messages)

        is_pydantic = isinstance(result, TimesheetReviewResponseSchema)
        if is_pydantic:
            result_dict = result.model_dump(mode="json")
            schema_mode = "with_structured_output → Pydantic instance ✅"
        else:
            logger.warning("with_structured_output returned a dict, not a Pydantic instance. Validating manually.")
            raw_r = result if isinstance(result, dict) else {}
            result_dict = TimesheetReviewResponseSchema(
                **_sanitize_summary_lists_for_schema(raw_r)
            ).model_dump(mode="json")
            schema_mode = "with_structured_output → raw dict, manually validated ⚠️"

        result_dict = _postprocess_dates(result_dict, raw_content, llm)

        # Conditional zoom retry only for low-readability image inputs.
        if bool(raw_content.get("page_images")) and _critical_missing_count(result_dict) >= 3:
            retry_content = {**raw_content}
            retry_content["zoom_hint"] = True
            retry_content["page_images"] = _upscale_page_images_b64(raw_content.get("page_images") or [])
            retry_messages = build_llm_messages(retry_content)
            retry_result = structured_llm.invoke(retry_messages)
            if isinstance(retry_result, TimesheetReviewResponseSchema):
                retry_dict = retry_result.model_dump(mode="json")
            else:
                raw_rr = retry_result if isinstance(retry_result, dict) else {}
                retry_dict = TimesheetReviewResponseSchema(
                    **_sanitize_summary_lists_for_schema(raw_rr)
                ).model_dump(mode="json")
            retry_dict = _postprocess_dates(retry_dict, retry_content, llm)
            if _critical_missing_count(retry_dict) < _critical_missing_count(result_dict):
                result_dict = retry_dict
                schema_mode = schema_mode + " + conditional_zoom_retry ✅"

        return result_dict, {
            "sent": sent_payload,
            "schema_enforcement": schema_mode,
            "validated_response": result_dict,
        }

    except Exception as e:
        logger.error(f"Bedrock structured invocation failed: {e}")

    # Fallback path: raw JSON parse + sanitize + validate
    try:
        parser = JsonOutputParser()
        raw_resp = llm.invoke(messages)
        parsed = parser.parse(raw_resp.content if hasattr(raw_resp, "content") else str(raw_resp))
        parsed = _sanitize_summary_lists_for_schema(parsed if isinstance(parsed, dict) else {})
        parsed = _sanitize_hours(parsed if isinstance(parsed, dict) else {})
        parsed = _postprocess_dates(parsed, raw_content, llm)

        if bool(raw_content.get("page_images")) and _critical_missing_count(parsed) >= 3:
            retry_content = {**raw_content}
            retry_content["zoom_hint"] = True
            retry_content["page_images"] = _upscale_page_images_b64(raw_content.get("page_images") or [])
            retry_messages = build_llm_messages(retry_content)
            retry_resp = llm.invoke(retry_messages)
            retry_parsed = parser.parse(retry_resp.content if hasattr(retry_resp, "content") else str(retry_resp))
            retry_parsed = _sanitize_summary_lists_for_schema(
                retry_parsed if isinstance(retry_parsed, dict) else {}
            )
            retry_parsed = _sanitize_hours(retry_parsed if isinstance(retry_parsed, dict) else {})
            retry_parsed = _postprocess_dates(retry_parsed, retry_content, llm)
            if _critical_missing_count(retry_parsed) < _critical_missing_count(parsed):
                parsed = retry_parsed

        validated = TimesheetReviewResponseSchema(**parsed).model_dump(mode="json")
        return validated, {
            "sent": sent_payload,
            "schema_enforcement": "fallback_json_parse + sanitize + pydantic validate ⚠️",
            "validated_response": validated,
        }
    except ValidationError as ve:
        logger.error(f"Bedrock fallback validation failed: {ve}")
        raise
    except Exception as e:
        logger.error(f"Bedrock fallback parse failed: {e}")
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
    if has_day_only_weekday_rows(extracted):
        missing.append("day_only_weekday_rows")
    if not extracted.get("start_date") and not extracted.get("end_date"):
        missing.append("start_date_or_end_date")
    return missing
