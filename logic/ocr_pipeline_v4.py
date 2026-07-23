"""
Pipeline OCR expérimental n°4 -- variante de logic/ocr_pipeline_v3.py
proposée par un tiers : mêmes idées de départ (top-hat, high pass,
adaptive threshold, closing, upscale) mais sans étape Sobel, avec un
flou léger à la place, et des paramètres plus fins (noyaux plus petits).

Étapes, dans cet ordre :
  1. Top-hat (noyau 9x9 par défaut -- plus petit que le v3)
  2. High Pass (unsharp masking, sigma 3, poids 1.6/-0.6)
  3. Blur léger (Gaussian, noyau 3x3, sigma 0.5)
  4. Adaptive Threshold (gaussian, block 21, C 4)
  5. Morphology : closing (dilate puis erode, noyau 2x2)
  6. Upscale (après binarisation, x2 cubique)

Piloté par config.yaml, section ocr_reading_v4.
"""

import logging
import cv2
import numpy as np
import pytesseract
from pytesseract import Output

from logic.ocr_reader import get_roi_gray, parse_arc_value

logger = logging.getLogger(__name__)

_easyocr_reader = None  # instance EasyOCR mise en cache -- chargement lent


def preprocess_v4(gray: np.ndarray, cfg: dict) -> np.ndarray:
    """Les 6 étapes ci-dessus, dans l'ordre."""
    # 1. Top-hat
    tophat_ksize = cfg.get("tophat_kernel_size", 9)
    kernel_tophat = cv2.getStructuringElement(cv2.MORPH_RECT, (tophat_ksize, tophat_ksize))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel_tophat)

    # 2. High Pass (unsharp masking)
    hp_sigma = cfg.get("high_pass_sigma", 3)
    low = cv2.GaussianBlur(tophat, (0, 0), hp_sigma)
    high = cv2.addWeighted(tophat, cfg.get("high_pass_weight", 1.6), low, -cfg.get("high_pass_weight_low", 0.6), 0)

    # 3. Blur léger
    blur_ksize = cfg.get("blur_kernel_size", 3)
    if blur_ksize % 2 == 0:
        blur_ksize += 1
    blur_sigma = cfg.get("blur_sigma", 0.5)
    blurred = cv2.GaussianBlur(high, (blur_ksize, blur_ksize), blur_sigma)

    # 4. Adaptive Threshold
    block_size = cfg.get("adaptive_block_size", 21)
    if block_size % 2 == 0:
        block_size += 1
    binary = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
        block_size, cfg.get("adaptive_c", 4),
    )

    # 5. Morphology : closing (dilate puis erode)
    morph_ksize = cfg.get("morph_kernel_size", 2)
    kernel2 = np.ones((morph_ksize, morph_ksize), np.uint8)
    binary = cv2.dilate(binary, kernel2, iterations=cfg.get("dilate_iterations", 1))
    binary = cv2.erode(binary, kernel2, iterations=cfg.get("erode_iterations", 1))

    # 6. Upscale (après binarisation)
    scale = cfg.get("scale_factor", 2)
    if scale != 1:
        binary = cv2.resize(binary, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    return binary


def read_arc_number_v4_tesseract(image: np.ndarray, roi=None, cfg: dict = None) -> dict:
    """Pipeline v4 + Tesseract. Même format de retour que logic.ocr_reader.read_arc_number()."""
    if cfg is None:
        cfg = {}

    gray = get_roi_gray(image, roi)
    processed = preprocess_v4(gray, cfg)

    tess_config = f"--psm {cfg.get('tesseract_psm', 7)}"
    whitelist = cfg.get("tesseract_whitelist")
    if whitelist:
        tess_config += f" -c tessedit_char_whitelist={whitelist}"

    data = pytesseract.image_to_data(processed, config=tess_config, output_type=Output.DICT)

    words, confidences = [], []
    for text, conf in zip(data["text"], data["conf"]):
        text = text.strip()
        conf = float(conf)
        if text and conf >= 0:
            words.append(text)
            confidences.append(conf)

    result_text = "".join(words)
    result_confidence = sum(confidences) / len(confidences) if confidences else 0.0

    if not result_text:
        logger.warning("Pipeline v4 + Tesseract : aucun caractère reconnu.")

    value, valid = parse_arc_value(result_text)

    return {
        "text": result_text,
        "confidence": result_confidence,
        "value": value,
        "valid": valid,
        "processed_image": processed,
    }


def get_easyocr_reader():
    """Charge (une seule fois par process) le lecteur EasyOCR."""
    global _easyocr_reader
    if _easyocr_reader is None:
        import easyocr
        logger.info("Chargement du modèle EasyOCR (peut prendre plusieurs secondes la première fois)...")
        _easyocr_reader = easyocr.Reader(["en"], gpu=False)
    return _easyocr_reader


def read_arc_number_v4_easyocr(image: np.ndarray, roi=None, cfg: dict = None) -> dict:
    """Pipeline v4 + EasyOCR. Même format de retour que logic.ocr_reader.read_arc_number()."""
    if cfg is None:
        cfg = {}

    gray = get_roi_gray(image, roi)
    processed = preprocess_v4(gray, cfg)

    reader = get_easyocr_reader()
    results = reader.readtext(processed, allowlist="0123456789.")

    if not results:
        logger.warning("Pipeline v4 + EasyOCR : aucun caractère reconnu.")
        return {"text": "", "confidence": 0.0, "value": None, "valid": False, "processed_image": processed}

    text = "".join(r[1] for r in results)
    confidence = 100 * sum(r[2] for r in results) / len(results)
    value, valid = parse_arc_value(text)

    return {
        "text": text,
        "confidence": confidence,
        "value": value,
        "valid": valid,
        "processed_image": processed,
    }
