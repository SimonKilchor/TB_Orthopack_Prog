"""
Lecture par OCR du numéro gravé sur un arc, via EasyOCR (deep learning)
-- alternative à Tesseract (logic/ocr_reader.py), pensée pour être
comparée sur les mêmes images (tests/compare_ocr_engines.py).

Contrairement à Tesseract, EasyOCR est entraîné sur du texte "en
situation réelle" (photos, surfaces texturées, éclairage inégal) --
il n'a normalement pas besoin qu'on binarise nous-mêmes l'image en
amont, ce qui évite le maillon fragile du seuillage manuel (cf.
logic/ocr_reader.py, preprocess()).

Prérequis : pip install easyocr -- installe torch en dépendance (gros
téléchargement), et télécharge le modèle de détection/reconnaissance
au premier lancement (~100 Mo, connexion internet requise une fois).
"""

import logging
import cv2
import numpy as np

from logic.ocr_reader import get_roi_gray, parse_arc_value, enhance_relief

logger = logging.getLogger(__name__)

_reader = None  # instance EasyOCR mise en cache -- son chargement est lent (plusieurs secondes)


def get_reader():
    """Charge (une seule fois par process) le lecteur EasyOCR."""
    global _reader
    if _reader is None:
        import easyocr
        logger.info("Chargement du modèle EasyOCR (peut prendre plusieurs secondes la première fois)...")
        _reader = easyocr.Reader(["en"], gpu=False)
    return _reader


def read_arc_number_easyocr(image: np.ndarray, roi=None, scale_factor: int = 2, cfg: dict = None) -> dict:
    """
    Équivalent EasyOCR de logic.ocr_reader.read_arc_number() -- même
    format de ROI, même format de retour (text/confidence/value/valid),
    pour une comparaison directe entre moteurs.

    Contrairement à la version Tesseract, pas de CLAHE/seuillage --
    juste un agrandissement, et éventuellement enhance_relief() si
    cfg["relief_enhancement"] est activé (même config que Tesseract,
    section ocr_reading -- mais ici PAS de binarisation après : EasyOCR
    s'en sort mieux avec un niveau de gris continu qu'avec du noir/blanc pur).
    """
    if cfg is None:
        cfg = {}

    gray = get_roi_gray(image, roi)

    if scale_factor != 1:
        gray = cv2.resize(gray, None, fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_CUBIC)

    if cfg.get("relief_enhancement", False):
        gray = enhance_relief(gray, cfg)

    reader = get_reader()
    results = reader.readtext(gray, allowlist="0123456789.")

    if not results:
        logger.warning("Aucun caractère reconnu par EasyOCR sur cette image.")
        return {"text": "", "confidence": 0.0, "value": None, "valid": False, "cropped_image": gray}

    # Concatène tous les fragments détectés (normalement un seul pour un numéro isolé).
    text = "".join(r[1] for r in results)
    confidence = 100 * sum(r[2] for r in results) / len(results)  # EasyOCR renvoie 0-1, on remet en 0-100

    value, valid = parse_arc_value(text)

    if value is not None and not valid:
        logger.warning(f"Numéro reconnu ({value}) hors plage attendue -- lecture rejetée.")

    return {
        "text": text,
        "confidence": confidence,
        "value": value,
        "valid": valid,
        "cropped_image": gray,
    }
