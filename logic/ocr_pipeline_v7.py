"""
Pipeline OCR expérimental n°7 -- même constat que v5/v6 (le numéro se
distingue par un CONTOUR BRILLANT en pointillés, pas un remplissage plein),
mais v5/v6 utilisaient un noyau de fermeture morphologique trop petit
(3x3) pour reconnecter les pointillés du contour en trait continu -- en
comparant les images sauvegardées, le résultat reste fragmenté en dizaines
de petits blobs déconnectés, impossibles à lire.

v7 pousse cette idée beaucoup plus loin :
  1. Median blur -- lisse le mouchetis interne.
  2. enhance_relief() -- fait ressortir le contour (comme v6).
  3. Dilate AVANT seuillage (sur le niveau de gris, pas sur le binaire) --
     épaissit les points brillants du contour pour qu'ils se rejoignent
     dès le seuillage, au lieu de compter uniquement sur la fermeture
     après coup.
  4. Seuillage (otsu par défaut).
  5. Closing avec un GRAND noyau (11-15 px, configurable) -- referme les
     trous restants du contour.
  6. Fill contours -- reconstruit un glyphe plein (comme v5/v6).
  7. Upscale.

Piloté par config.yaml, section ocr_reading_v7.
"""

import logging
import cv2
import numpy as np
import pytesseract
from pytesseract import Output

from logic.ocr_reader import get_roi_gray, parse_arc_value, enhance_relief

logger = logging.getLogger(__name__)

_easyocr_reader = None  # instance EasyOCR mise en cache -- chargement lent


def preprocess_v7(gray: np.ndarray, cfg: dict) -> np.ndarray:
    """Les 7 étapes ci-dessus, dans l'ordre."""
    # 1. Median blur
    median_ksize = cfg.get("median_blur_ksize", 5)
    if median_ksize % 2 == 0:
        median_ksize += 1
    denoised = cv2.medianBlur(gray, median_ksize) if median_ksize > 1 else gray

    # 2. enhance_relief -- fait ressortir le contour brillant
    relief = enhance_relief(denoised, cfg)

    # 3. Dilate AVANT seuillage -- épaissit le contour en pointillés pour
    # qu'il se rejoigne dès le seuillage (au lieu de compter uniquement
    # sur le closing après coup, qui arrivait trop tard en v5/v6).
    pre_dilate_ksize = cfg.get("pre_dilate_kernel_size", 5)
    if pre_dilate_ksize > 1:
        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pre_dilate_ksize, pre_dilate_ksize))
        relief = cv2.dilate(relief, kernel_dilate, iterations=1)

    # 4. Seuillage
    method = cfg.get("threshold_method", "otsu")
    if method == "otsu":
        _, binary = cv2.threshold(relief, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:  # adaptive
        block_size = cfg.get("adaptive_block_size", 25)
        if block_size % 2 == 0:
            block_size += 1
        binary = cv2.adaptiveThreshold(
            relief, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
            block_size, cfg.get("adaptive_c", 5),
        )

    # 5. Closing avec un grand noyau -- referme les trous restants
    close_ksize = cfg.get("close_kernel_size", 11)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close, iterations=cfg.get("close_iterations", 2))

    # 6. Fill contours -- reconstruit un glyphe plein
    min_area = cfg.get("min_contour_area", 40)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(closed)
    for cnt in contours:
        if cv2.contourArea(cnt) >= min_area:
            cv2.drawContours(filled, [cnt], -1, 255, thickness=cv2.FILLED)

    # 7. Upscale (après binarisation)
    scale = cfg.get("scale_factor", 2)
    if scale != 1:
        filled = cv2.resize(filled, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    return filled


def read_arc_number_v7_tesseract(image: np.ndarray, roi=None, cfg: dict = None) -> dict:
    """Pipeline v7 + Tesseract. Même format de retour que logic.ocr_reader.read_arc_number()."""
    if cfg is None:
        cfg = {}

    gray = get_roi_gray(image, roi)
    processed = preprocess_v7(gray, cfg)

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
        logger.warning("Pipeline v7 + Tesseract : aucun caractère reconnu.")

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


def read_arc_number_v7_easyocr(image: np.ndarray, roi=None, cfg: dict = None) -> dict:
    """Pipeline v7 + EasyOCR. Même format de retour que logic.ocr_reader.read_arc_number()."""
    if cfg is None:
        cfg = {}

    gray = get_roi_gray(image, roi)
    processed = preprocess_v7(gray, cfg)

    reader = get_easyocr_reader()
    results = reader.readtext(processed, allowlist="0123456789.")

    if not results:
        logger.warning("Pipeline v7 + EasyOCR : aucun caractère reconnu.")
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
