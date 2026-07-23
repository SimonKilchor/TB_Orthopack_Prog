"""
Pipeline OCR expérimental n°2 -- testé en parallèle du pipeline
principal (logic/ocr_reader.py, preprocess()/enhance_relief()),
utilisable aussi bien avec Tesseract qu'EasyOCR pour comparer les deux
sur exactement le même prétraitement.

Étapes, dans cet ordre :
  0. Top-hat (optionnel, tophat_kernel_size) -- soustrait le fond flou
     (basses fréquences) pour ne garder que les détails fins plus clairs
     que leur voisinage local (le contour brillant de la gravure),
     et supprimer les variations lentes d'éclairage AVANT equalizeHist.
  1. Equalize Histogram
  2. Gaussian Blur (0.5-1 px)
  3. High Pass (rayon 2-4 px)
  4. Adaptive Threshold (mean ou gaussian)
  5. Morphology : erode (1-2 itérations)

Piloté par config.yaml, section ocr_reading_v2.
"""

import logging
import cv2
import numpy as np
import pytesseract
from pytesseract import Output

from logic.ocr_reader import get_roi_gray, parse_arc_value

logger = logging.getLogger(__name__)

_easyocr_reader = None  # instance EasyOCR mise en cache -- chargement lent


def preprocess_v2(gray: np.ndarray, cfg: dict) -> np.ndarray:
    """Les étapes ci-dessus, dans l'ordre."""
    # 0. Top-hat (optionnel) -- AVANT equalizeHist, pour enlever les
    # variations lentes d'éclairage avant d'étirer l'histogramme.
    # 0 ou absent = désactivé (comportement d'origine du pipeline v2).
    tophat_ksize = cfg.get("tophat_kernel_size", 0)
    if tophat_ksize and tophat_ksize > 1:
        kernel_tophat = cv2.getStructuringElement(cv2.MORPH_RECT, (tophat_ksize, tophat_ksize))
        gray = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel_tophat)

    # 1. Equalize Histogram
    equalized = cv2.equalizeHist(gray)

    # 2. Gaussian Blur (0.5-1 px)
    blur_sigma = cfg.get("blur_sigma", 0.75)
    blurred = cv2.GaussianBlur(equalized, (0, 0), sigmaX=blur_sigma)

    # 3. High Pass (rayon 2-4 px)
    hp_radius = cfg.get("high_pass_radius", 3)
    blurred_f = blurred.astype(np.float32)
    low_freq = cv2.GaussianBlur(blurred_f, (0, 0), sigmaX=hp_radius)
    high_pass = np.clip(blurred_f - low_freq + 128, 0, 255).astype(np.uint8)

    # 4. Adaptive Threshold (mean ou gaussian)
    adaptive_method = (
        cv2.ADAPTIVE_THRESH_MEAN_C if cfg.get("adaptive_method", "gaussian") == "mean"
        else cv2.ADAPTIVE_THRESH_GAUSSIAN_C
    )
    block_size = cfg.get("adaptive_block_size", 35)
    if block_size % 2 == 0:
        block_size += 1
    binary = cv2.adaptiveThreshold(
        high_pass, 255, adaptive_method, cv2.THRESH_BINARY,
        block_size, cfg.get("adaptive_c", 5),
    )

    # 5. Morphology : erode (1-2 itérations)
    erode_iterations = cfg.get("erode_iterations", 1)
    if erode_iterations > 0:
        kernel = np.ones((3, 3), np.uint8)
        binary = cv2.erode(binary, kernel, iterations=erode_iterations)

    return binary


def read_arc_number_v2_tesseract(image: np.ndarray, roi=None, cfg: dict = None) -> dict:
    """Pipeline v2 + Tesseract. Même format de retour que logic.ocr_reader.read_arc_number()."""
    if cfg is None:
        cfg = {}

    gray = get_roi_gray(image, roi)
    processed = preprocess_v2(gray, cfg)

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
        logger.warning("Pipeline v2 + Tesseract : aucun caractère reconnu.")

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


def read_arc_number_v2_easyocr(image: np.ndarray, roi=None, cfg: dict = None) -> dict:
    """Pipeline v2 + EasyOCR. Même format de retour que logic.ocr_reader.read_arc_number()."""
    if cfg is None:
        cfg = {}

    gray = get_roi_gray(image, roi)
    processed = preprocess_v2(gray, cfg)

    reader = get_easyocr_reader()
    results = reader.readtext(processed, allowlist="0123456789.")

    if not results:
        logger.warning("Pipeline v2 + EasyOCR : aucun caractère reconnu.")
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
