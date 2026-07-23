"""
Pipeline OCR expérimental n°6 -- reprend enhance_relief() (déjà utilisé
par le pipeline principal, logic/ocr_reader.py : high-pass -> overlay/
hard light -> courbes -> emboss optionnel) comme point de départ,
puis enchaîne avec la fin du pipeline v5 (seuillage -> closing ->
fill contours -> upscale) au lieu de repartir d'un top-hat brut.

Étapes, dans cet ordre :
  1. enhance_relief() -- cf. logic/ocr_reader.py pour le détail.
  2. Seuillage (otsu par défaut, ou adaptive).
  3. Morphology : closing -- reconnecte les fragments avant de chercher
     les contours fermés.
  4. Fill contours -- reconstruit un glyphe plein à partir du contour.
  5. Upscale (après binarisation).

Piloté par config.yaml, section ocr_reading_v6 (mélange des paramètres
d'enhance_relief -- high_pass_radius, relief_blend_mode,
relief_curve_gamma, emboss_strength -- et de la fin du pipeline v5).
"""

import logging
import cv2
import numpy as np
import pytesseract
from pytesseract import Output

from logic.ocr_reader import get_roi_gray, parse_arc_value, enhance_relief

logger = logging.getLogger(__name__)

_easyocr_reader = None  # instance EasyOCR mise en cache -- chargement lent


def preprocess_v6(gray: np.ndarray, cfg: dict) -> np.ndarray:
    """Les 5 étapes ci-dessus, dans l'ordre."""
    # 1. Relief enhancement (réutilise logic/ocr_reader.enhance_relief)
    enhanced = enhance_relief(gray, cfg)

    # 2. Seuillage
    method = cfg.get("threshold_method", "otsu")
    if method == "otsu":
        _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:  # adaptive
        block_size = cfg.get("adaptive_block_size", 25)
        if block_size % 2 == 0:
            block_size += 1
        binary = cv2.adaptiveThreshold(
            enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
            block_size, cfg.get("adaptive_c", 5),
        )

    # 3. Morphology : closing -- reconnecte les fragments du contour
    close_ksize = cfg.get("close_kernel_size", 3)
    kernel_close = np.ones((close_ksize, close_ksize), np.uint8)
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close, iterations=cfg.get("close_iterations", 2))

    # 4. Fill contours -- reconstruit un glyphe plein à partir du contour
    min_area = cfg.get("min_contour_area", 20)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(closed)
    for cnt in contours:
        if cv2.contourArea(cnt) >= min_area:
            cv2.drawContours(filled, [cnt], -1, 255, thickness=cv2.FILLED)

    # 5. Upscale (après binarisation)
    scale = cfg.get("scale_factor", 2)
    if scale != 1:
        filled = cv2.resize(filled, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    return filled


def read_arc_number_v6_tesseract(image: np.ndarray, roi=None, cfg: dict = None) -> dict:
    """Pipeline v6 + Tesseract. Même format de retour que logic.ocr_reader.read_arc_number()."""
    if cfg is None:
        cfg = {}

    gray = get_roi_gray(image, roi)
    processed = preprocess_v6(gray, cfg)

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
        logger.warning("Pipeline v6 + Tesseract : aucun caractère reconnu.")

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


def read_arc_number_v6_easyocr(image: np.ndarray, roi=None, cfg: dict = None) -> dict:
    """Pipeline v6 + EasyOCR. Même format de retour que logic.ocr_reader.read_arc_number()."""
    if cfg is None:
        cfg = {}

    gray = get_roi_gray(image, roi)
    processed = preprocess_v6(gray, cfg)

    reader = get_easyocr_reader()
    results = reader.readtext(processed, allowlist="0123456789.")

    if not results:
        logger.warning("Pipeline v6 + EasyOCR : aucun caractère reconnu.")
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
