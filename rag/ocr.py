"""OCR des pages sans texte exploitable (Tesseract fr + ar)."""
import io
import pymupdf
import pytesseract
from PIL import Image


def ocr_page(data: bytes, page_number: int, lang: str = "fra+ara") -> str:
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        page = pdf[page_number - 1]
        pix = page.get_pixmap(dpi=200)
        image = Image.open(io.BytesIO(pix.tobytes("png")))
        return pytesseract.image_to_string(image, lang=lang)


def ocr_pages(data: bytes, pages: list[int], lang: str = "fra+ara") -> dict[int, str]:
    return {n: ocr_page(data, n, lang) for n in pages}
