"""
Lecture par OCR du numéro gravé sur un arc, via PaddleOCR (deep learning,
Baidu) -- 3e moteur comparé à Tesseract et EasyOCR (cf. logic/ocr_reader.py,
logic/ocr_easyocr.py).

Comme EasyOCR : entraîné sur du texte "en situation réelle" (photos,
surfaces texturées, éclairage inégal), pas besoin de binariser
nous-mêmes l'image en amont. Souvent cité comme plus précis qu'EasyOCR
sur du texte petit/dense, et plus léger/rapide sur CPU (pertinent pour
un déploiement sans GPU, ex. Neo Z100-Aero).

Prérequis : pip install paddlepaddle paddleocr -- installe son propre
framework de deep learning (PaddlePaddle) en dépendance. Comme pour
EasyOCR, à installer dans venv_ocr_compare (pas le venv principal) --
risque de conflit avec numpy<2/gxipy. Télécharge son modèle au premier
lancement (connexion internet requise une fois).
"""

import logging
import cv2
import numpy as np

from logic.ocr_reader import get_roi_gray, parse_arc_value, enhance_relief

logger = logging.getLogger(__name__)

_paddle_reader = None  # instance PaddleOCR mise en cache -- chargement lent


def get_paddle_reader():
    """Charge (une seule fois par process) le lecteur PaddleOCR."""
    global _paddle_reader
    if _paddle_reader is None:
        from paddleocr import PaddleOCR
        logger.info("Chargement du modèle PaddleOCR (peut prendre plusieurs secondes la première fois)...")
        # enable_mkldnn=False -- l'accélération CPU oneDNN/MKL-DNN plante sur
        # certains CPU avec "OneDnnContext does not have the input Filter"
        # (bug connu PaddlePaddle, pas lié à notre code). Un peu plus lent
        # sans, mais fonctionne partout.
        _paddle_reader = PaddleOCR(lang="en", enable_mkldnn=False)
    return _paddle_reader


def read_arc_number_paddleocr(image: np.ndarray, roi=None, scale_factor: int = 2, cfg: dict = None) -> dict:
    """
    Équivalent PaddleOCR de logic.ocr_reader.read_arc_number() -- même
    format de ROI, même format de retour (text/confidence/value/valid),
    pour comparaison directe entre moteurs.

    Comme EasyOCR : pas de binarisation, juste un agrandissement, et
    éventuellement enhance_relief() si cfg["relief_enhancement"] est activé.
    """
    if cfg is None:
        cfg = {}

    gray = get_roi_gray(image, roi)

    if scale_factor != 1:
        gray = cv2.resize(gray, None, fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_CUBIC)

    if cfg.get("relief_enhancement", False):
        gray = enhance_relief(gray, cfg)

    reader = get_paddle_reader()
    # PaddleOCR attend une image 3 canaux -- on duplique le niveau de
    # gris (pas de vraie couleur ici, la caméra ocr est monochrome).
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    results = reader.ocr(bgr, cls=False)

    # results est une liste (une par image) de détections [box, (texte, confiance)] --
    # aplati ici puisqu'on ne traite qu'une seule image à la fois.
    detections = results[0] if results and results[0] else []

    if not detections:
        logger.warning("Aucun caractère reconnu par PaddleOCR sur cette image.")
        return {"text": "", "confidence": 0.0, "value": None, "valid": False, "processed_image": gray}

    texts = [det[1][0] for det in detections]
    confs = [det[1][1] for det in detections]

    text = "".join(texts)
    confidence = 100 * sum(confs) / len(confs)

    value, valid = parse_arc_value(text)

    if value is not None and not valid:
        logger.warning(f"Numéro reconnu ({value}) hors plage attendue -- lecture rejetée.")

    return {
        "text": text,
        "confidence": confidence,
        "value": value,
        "valid": valid,
        "processed_image": gray,
    }
