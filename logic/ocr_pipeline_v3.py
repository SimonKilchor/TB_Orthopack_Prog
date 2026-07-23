"""
Pipeline OCR expérimental n°3 -- proposé par un tiers, adapté ici pour
être comparé avec les pipelines existants (logic/ocr_reader.py,
logic/ocr_pipeline_v2.py) et utilisable avec Tesseract ET EasyOCR.

Étapes, dans cet ordre :
  1. Top-hat (extrait le détail fin par rapport à un fond qui varie
     lentement -- utile sur une surface courbe/brillante où l'éclairage
     n'est pas uniforme)
  2. High Pass (unsharp masking)
  3. Sobel (carte de contours) -- CORRIGÉ par rapport à la version
     d'origine : calculé en CV_64F + valeur absolue avant reconversion
     en 8 bits, sinon cv2.Sobel(..., cv2.CV_8U, ...) tronque à 0 tout
     gradient négatif et perd la moitié de l'information de contour.
  4. Adaptive Threshold
  5. Morphology : closing (dilate puis erode) -- reconnecte les traits
     de gravure fragmentés, contrairement à un erode seul qui a plutôt
     tendance à les amincir/casser.
  6. Upscale (après binarisation, contrairement aux autres pipelines qui
     agrandissent avant -- choix différent, pas forcément meilleur/pire).

Piloté par config.yaml, section ocr_reading_v3.
"""

import logging
import cv2
import numpy as np
import pytesseract
from pytesseract import Output

from logic.ocr_reader import get_roi_gray, parse_arc_value

logger = logging.getLogger(__name__)

_easyocr_reader = None  # instance EasyOCR mise en cache -- chargement lent


def preprocess_v3(gray: np.ndarray, cfg: dict) -> np.ndarray:
    """Les 6 étapes ci-dessus, dans l'ordre."""
    # 1. Top-hat
    tophat_ksize = cfg.get("tophat_kernel_size", 15)
    kernel_tophat = cv2.getStructuringElement(cv2.MORPH_RECT, (tophat_ksize, tophat_ksize))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel_tophat)

    # 2. High Pass (unsharp masking)
    hp_sigma = cfg.get("high_pass_sigma", 5)
    low = cv2.GaussianBlur(tophat, (0, 0), hp_sigma)
    high = cv2.addWeighted(tophat, cfg.get("high_pass_weight", 1.8), low, -cfg.get("high_pass_weight_low", 0.8), 0)

    # 3. Sobel -- CV_64F + abs (pas CV_8U directement, qui tronquerait les
    # gradients négatifs à 0 et perdrait la moitié des contours).
    sobel_x = cv2.Sobel(high, cv2.CV_64F, 1, 0, ksize=cfg.get("sobel_ksize", 3))
    sobel_y = cv2.Sobel(high, cv2.CV_64F, 0, 1, ksize=cfg.get("sobel_ksize", 3))
    sobel = cv2.magnitude(sobel_x, sobel_y)
    sobel = cv2.normalize(sobel, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # 4. Adaptive Threshold
    block_size = cfg.get("adaptive_block_size", 25)
    if block_size % 2 == 0:
        block_size += 1
    binary = cv2.adaptiveThreshold(
        sobel, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
        block_size, cfg.get("adaptive_c", 5),
    )

    # 5. Morphology : closing (dilate puis erode)
    kernel2 = np.ones((3, 3), np.uint8)
    binary = cv2.dilate(binary, kernel2, iterations=cfg.get("dilate_iterations", 1))
    binary = cv2.erode(binary, kernel2, iterations=cfg.get("erode_iterations", 1))

    # 6. Upscale (après binarisation)
    scale = cfg.get("scale_factor", 2)
    if scale != 1:
        binary = cv2.resize(binary, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    return binary


def read_arc_number_v3_tesseract(image: np.ndarray, roi=None, cfg: dict = None) -> dict:
    """Pipeline v3 + Tesseract. Même format de retour que logic.ocr_reader.read_arc_number()."""
    if cfg is None:
        cfg = {}

    gray = get_roi_gray(image, roi)
    processed = preprocess_v3(gray, cfg)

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
        logger.warning("Pipeline v3 + Tesseract : aucun caractère reconnu.")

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


def read_arc_number_v3_easyocr(image: np.ndarray, roi=None, cfg: dict = None) -> dict:
    """Pipeline v3 + EasyOCR. Même format de retour que logic.ocr_reader.read_arc_number()."""
    if cfg is None:
        cfg = {}

    gray = get_roi_gray(image, roi)
    processed = preprocess_v3(gray, cfg)

    reader = get_easyocr_reader()
    results = reader.readtext(processed, allowlist="0123456789.")

    if not results:
        logger.warning("Pipeline v3 + EasyOCR : aucun caractère reconnu.")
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
